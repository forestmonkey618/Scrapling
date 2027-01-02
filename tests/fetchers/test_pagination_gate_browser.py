"""Browser tests for the exclusivity gate of ``paginate()``.

``paginate()`` runs every step behind a gate: while a guarded step is running, ordinary operations
(``fetch()``, ``close_pages()``, ``close()``, ``save_state()``, ``load_state()``) raise, and a guarded
step cannot start while an ordinary operation is in flight. These tests pin the second half of the
contract -- the ordinary operations register with the gate for their full lifetime -- in both
orderings, with barriers on both sides, plus the release paths (success, exception, cancellation)
and shutdown of a session that failed a guard cleanup.

These tests spin up a real browser, so they are marked ``pytest.mark.browser`` and only run with the
browser test suite (for example ``pytest -m browser``), never as part of the default run.
"""

import asyncio
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from scrapling.fetchers import AsyncStealthySession, StealthySession
from scrapling.engines._browsers._page import PageInfo
from scrapling.engines._browsers._stealth import PAGINATION_FAILED_MESSAGE
from scrapling.engines._browsers._navigation_guard import (
    AsyncNavigationGuard,
    SyncNavigationGuard,
    mark_session_pagination_failed,
)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        path = self.path
        with server.lock:
            server.requests.append(path)
            hold = server.holds.get(path)
        if hold is not None:
            # Test code releases this event; cap the wait so a broken test cannot hang forever
            hold.wait(timeout=30)
        with server.lock:
            route = server.routes.get(path)
        if route is None:
            self.send_error(404, "Not Found")
            return
        status, body, headers = route
        body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)


class _Origin:
    """One HTTP origin with programmable routes and a request log."""

    def __init__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.daemon_threads = True
        self.server.routes = {}
        self.server.holds = {}
        self.server.requests = []
        self.server.lock = threading.Lock()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        host, port = self.server.server_address
        return f"http://127.0.0.1:{port}"

    def reset(self):
        with self.server.lock:
            self.server.routes.clear()
            self.server.holds.clear()
            self.server.requests.clear()

    def serve(self, path, body, status=200, headers=None):
        with self.server.lock:
            self.server.routes[path] = (status, body, dict(headers or {}))

    def hold(self, path):
        """Make requests to ``path`` wait until the returned event is set."""
        event = threading.Event()
        with self.server.lock:
            self.server.holds[path] = event
        return event

    def paths(self):
        with self.server.lock:
            return list(self.server.requests)

    def wait_for_request(self, path, timeout=10):
        """Condition barrier: return once the origin logged ``path``, or raise on timeout."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if path in self.paths():
                return
            time.sleep(0.01)
        raise AssertionError(f"the origin never received {path!r}; requests so far: {self.paths()}")

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture(scope="module")
def origins():
    origin_a, origin_b = _Origin(), _Origin()
    try:
        yield origin_a, origin_b
    finally:
        origin_a.close()
        origin_b.close()


@pytest.fixture()
def clean_origins(origins):
    a, b = origins
    a.reset()
    b.reset()
    return a, b


def _session_kwargs():
    # ``service_workers`` must be blocked for pagination; the fingerprint flags of the default
    # configuration are what the rest of the browser test suite uses
    return dict(headless=True, google_search=False, timeout=8000, additional_args={"service_workers": "block"})


def _listing(count):
    """Serve ``count`` list pages, each linking to the next one."""
    routes = {}
    for n in range(1, count + 1):
        following = f"<a href='/list?page={n + 1}'>Next</a>" if n < count else ""
        routes[f"/list?page={n}"] = (200, f"<html><body><h1>Page {n}</h1>{following}</body></html>", {})
    return routes


class _BlockingClosePage:
    """A pool page whose blocking ``close()`` pins an ordinary operation inside the gate."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def close(self):
        self.entered.set()
        assert self.release.wait(timeout=10)


def _pool_fake_page(session, fake):
    session.page_pool.pages.append(PageInfo(fake, "ready", ""))



@pytest.mark.browser
class TestSyncPaginationGate:
    def test_pagination_refused_while_save_state_in_flight(self, clean_origins, tmp_path):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        state_path = tmp_path / "state.json"
        entered = threading.Event()
        release = threading.Event()

        def fake_storage_state(path=None, indexed_db=False):
            entered.set()
            assert release.wait(timeout=10)
            return path

        with StealthySession(**_session_kwargs()) as session:
            with patch.object(session.context, "storage_state", fake_storage_state):
                thread = threading.Thread(target=session.save_state, args=(state_path,), daemon=True)
                thread.start()
                assert entered.wait(timeout=10)
                try:
                    with pytest.raises(RuntimeError, match="busy"):
                        list(session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0))
                finally:
                    release.set()
                thread.join(timeout=10)
                assert not thread.is_alive()
                # The blocked operation finished normally, and pagination can run afterwards
                assert [response.status for response in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    def test_pagination_refused_while_load_state_in_flight(self, clean_origins, tmp_path):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        state_path = tmp_path / "state.json"
        state_path.write_text("{}")
        entered = threading.Event()
        release = threading.Event()

        def fake_set_storage_state(path):
            entered.set()
            assert release.wait(timeout=10)

        with StealthySession(**_session_kwargs()) as session:
            with patch.object(session.context, "set_storage_state", fake_set_storage_state):
                thread = threading.Thread(target=session.load_state, args=(state_path,), daemon=True)
                thread.start()
                assert entered.wait(timeout=10)
                try:
                    with pytest.raises(RuntimeError, match="busy"):
                        list(session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0))
                finally:
                    release.set()
                thread.join(timeout=10)
                assert not thread.is_alive()
                assert [response.status for response in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    def test_pagination_refused_while_close_pages_in_flight(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        fake = _BlockingClosePage()
        with StealthySession(**_session_kwargs()) as session:
            _pool_fake_page(session, fake)
            thread = threading.Thread(target=session.close_pages, daemon=True)
            thread.start()
            assert fake.entered.wait(timeout=10)
            try:
                with pytest.raises(RuntimeError, match="busy"):
                    list(session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0))
            finally:
                fake.release.set()
            thread.join(timeout=10)
            assert not thread.is_alive()
            # The operation retired the pool; pagination can run afterwards
            assert [response.status for response in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    def test_pagination_refused_while_close_in_flight(self, clean_origins):
        # The synchronous Playwright connection is bound to the thread that launched it, so the session
        # itself must stay on this thread. The watchdog only refuses a paginated step (a pure gate check)
        # and releases the fake page; it never drives the browser.
        a, _ = clean_origins
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        fake = _BlockingClosePage()
        result = {}
        with StealthySession(**_session_kwargs()) as session:
            _pool_fake_page(session, fake)

            def watchdog():
                assert fake.entered.wait(timeout=10)
                try:
                    # A thread-safe probe of what a guarded step pins, from a thread that must never
                    # drive the browser itself: while close() holds the gate, pagination cannot start
                    session._pagination_gate.acquire_exclusive()
                    result["error"] = "the gate was not held while close() was in flight"
                    session._pagination_gate.release_exclusive()
                except RuntimeError as error:
                    result["error"] = str(error)
                fake.release.set()

            thread = threading.Thread(target=watchdog, daemon=True)
            thread.start()
            session.close()
            thread.join(timeout=10)
            assert "busy" in result.get("error", "")
            assert session._is_alive is False

    def test_ordinary_operations_refused_while_pagination_holds_the_gate(self, clean_origins, tmp_path):
        # The synchronous Playwright connection is bound to the thread that launched it, so a guarded step
        # cannot run on a second thread of the same session. Pinning the gate the way a running step pins it
        # is the deterministic equivalent: the exclusivity a step holds between acquire and release.
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        state_path = tmp_path / "state.json"
        with StealthySession(**_session_kwargs()) as session:
            session._pagination_gate.acquire_exclusive()
            try:
                with pytest.raises(RuntimeError, match="busy"):
                    session.close()
                assert session._is_alive is True
                assert session.context is not None
                with pytest.raises(RuntimeError, match="busy"):
                    session.close_pages()
                assert session.page_pool.pages_count == 0
                with pytest.raises(RuntimeError, match="busy"):
                    session.save_state(state_path)
                assert not state_path.exists()
                cookies_before = session.context.cookies()
                with pytest.raises(RuntimeError, match="busy"):
                    session.load_state(state_path)
                assert session.context.cookies() == cookies_before
                with pytest.raises(RuntimeError, match="busy"):
                    session.fetch(a.url + "/after")
                assert a.paths() == []
                second = session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)
                with pytest.raises(RuntimeError, match="busy"):
                    next(second)
            finally:
                session._pagination_gate.release_exclusive()
            # The gate was released, so the ordinary operations run again
            assert session.fetch(a.url + "/after").status == 200

    def test_failed_save_state_releases_the_gate(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)

        def failing_storage_state(path=None, indexed_db=False):
            raise RuntimeError("the disk is full")

        with StealthySession(**_session_kwargs()) as session:
            with patch.object(session.context, "storage_state", failing_storage_state):
                with pytest.raises(RuntimeError, match="disk is full"):
                    session.save_state("state.json")
            # The exception was not held by the gate; pagination runs now
            assert [response.status for response in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    def test_failed_load_state_releases_the_gate(self, clean_origins, tmp_path):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        state_path = tmp_path / "state.json"
        state_path.write_text("{}")

        def failing_set_storage_state(path):
            raise RuntimeError("the state is corrupt")

        with StealthySession(**_session_kwargs()) as session:
            with patch.object(session.context, "set_storage_state", failing_set_storage_state):
                with pytest.raises(RuntimeError, match="state is corrupt"):
                    session.load_state(state_path)
            assert [response.status for response in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    def test_failed_session_can_still_be_closed(self, clean_origins):
        a, _ = clean_origins
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        session = StealthySession(**_session_kwargs())
        session.start()
        try:
            mark_session_pagination_failed(session, RuntimeError("forced for the test"))
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                session.fetch(a.url + "/after")
            session.close()
            assert session._is_alive is False
        finally:
            if session._is_alive:
                session.close()


@pytest.mark.browser
@pytest.mark.asyncio
class TestAsyncPaginationGate:
    async def test_pagination_refused_while_save_state_in_flight(self, clean_origins, tmp_path):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        state_path = tmp_path / "state.json"
        entered = asyncio.Event()
        release = asyncio.Event()

        async def fake_storage_state(path=None, indexed_db=False):
            entered.set()
            await release.wait()
            return path

        async with AsyncStealthySession(**_session_kwargs()) as session:
            with patch.object(session.context, "storage_state", fake_storage_state):
                task = asyncio.create_task(session.save_state(state_path))
                await asyncio.wait_for(entered.wait(), timeout=10)
                try:
                    with pytest.raises(RuntimeError, match="busy"):
                        pages = session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)
                        [response async for response in pages]
                finally:
                    release.set()
                await task
            assert a.paths() == []
            assert [response.status async for response in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    async def test_pagination_refused_while_load_state_in_flight(self, clean_origins, tmp_path):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        state_path = tmp_path / "state.json"
        state_path.write_text("{}")
        entered = asyncio.Event()
        release = asyncio.Event()

        async def fake_set_storage_state(path):
            entered.set()
            await release.wait()

        async with AsyncStealthySession(**_session_kwargs()) as session:
            with patch.object(session.context, "set_storage_state", fake_set_storage_state):
                task = asyncio.create_task(session.load_state(state_path))
                await asyncio.wait_for(entered.wait(), timeout=10)
                try:
                    with pytest.raises(RuntimeError, match="busy"):
                        pages = session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)
                        [response async for response in pages]
                finally:
                    release.set()
                await task
            assert a.paths() == []
            assert [response.status async for response in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    async def test_pagination_refused_while_close_pages_in_flight(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        entered = asyncio.Event()
        release = asyncio.Event()
        fake = Mock()

        async def fake_close():
            entered.set()
            await release.wait()

        fake.close = fake_close
        async with AsyncStealthySession(**_session_kwargs()) as session:
            _pool_fake_page(session, fake)
            task = asyncio.create_task(session.close_pages())
            await asyncio.wait_for(entered.wait(), timeout=10)
            try:
                with pytest.raises(RuntimeError, match="busy"):
                    pages = session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)
                    [response async for response in pages]
            finally:
                release.set()
            await task
            assert [response.status async for response in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    async def test_pagination_refused_while_close_in_flight(self, clean_origins):
        a, _ = clean_origins
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        entered = asyncio.Event()
        release = asyncio.Event()
        fake = Mock()

        async def fake_close():
            entered.set()
            await release.wait()

        fake.close = fake_close
        session = AsyncStealthySession(**_session_kwargs())
        await session.start()
        _pool_fake_page(session, fake)
        task = asyncio.create_task(session.close())
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            with pytest.raises(RuntimeError, match="busy"):
                pages = session.paginate(a.url + "/after", page_limit=1, page_delay=0)
                [response async for response in pages]
            assert a.paths() == []
        finally:
            release.set()
            await asyncio.wait_for(task, timeout=10)
        assert session._is_alive is False

    async def test_ordinary_operations_refused_while_pagination_in_flight(self, clean_origins, tmp_path):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(5).items():
            a.serve(path, body, status)
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        state_path = tmp_path / "state.json"
        hold = a.hold("/list?page=2")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
            assert (await pages.__anext__()).status == 200
            step_two = asyncio.create_task(pages.__anext__())
            deadline = time.monotonic() + 10
            while "/list?page=2" not in a.paths():
                assert time.monotonic() < deadline, "the step never requested page 2"
                await asyncio.sleep(0.01)
            try:
                with pytest.raises(RuntimeError, match="busy"):
                    await session.close()
                assert session._is_alive is True
                assert session.context is not None
                with pytest.raises(RuntimeError, match="busy"):
                    await session.close_pages()
                assert session.page_pool.pages_count >= 1
                with pytest.raises(RuntimeError, match="busy"):
                    await session.save_state(state_path)
                assert not state_path.exists()
                cookies_before = await session.context.cookies()
                with pytest.raises(RuntimeError, match="busy"):
                    await session.load_state(state_path)
                assert await session.context.cookies() == cookies_before
                with pytest.raises(RuntimeError, match="busy"):
                    await session.fetch(a.url + "/after")
                assert "/after" not in a.paths()
                second = session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)
                with pytest.raises(RuntimeError, match="busy"):
                    await second.__anext__()
            finally:
                hold.set()
            assert (await step_two).status == 200
            assert (await session.fetch(a.url + "/after")).status == 200

    async def test_failed_save_state_releases_the_gate(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)

        async def failing_storage_state(path=None, indexed_db=False):
            raise RuntimeError("the disk is full")

        async with AsyncStealthySession(**_session_kwargs()) as session:
            with patch.object(session.context, "storage_state", failing_storage_state):
                with pytest.raises(RuntimeError, match="disk is full"):
                    await session.save_state("state.json")
            assert [r.status async for r in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    async def test_failed_load_state_releases_the_gate(self, clean_origins, tmp_path):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        state_path = tmp_path / "state.json"
        state_path.write_text("{}")

        async def failing_set_storage_state(path):
            raise RuntimeError("the state is corrupt")

        async with AsyncStealthySession(**_session_kwargs()) as session:
            with patch.object(session.context, "set_storage_state", failing_set_storage_state):
                with pytest.raises(RuntimeError, match="state is corrupt"):
                    await session.load_state(state_path)
            assert [r.status async for r in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    async def test_cancelled_save_state_releases_the_gate(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        entered = asyncio.Event()
        never = asyncio.Event()

        async def hanging_storage_state(path=None, indexed_db=False):
            entered.set()
            await never.wait()
            return path

        async with AsyncStealthySession(**_session_kwargs()) as session:
            with patch.object(session.context, "storage_state", hanging_storage_state):
                task = asyncio.create_task(session.save_state("state.json"))
                await asyncio.wait_for(entered.wait(), timeout=10)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                # A repeated wait on the cancelled task does not corrupt the gate either
                with pytest.raises(asyncio.CancelledError):
                    await task
            # The cancellation was not held by the gate; pagination runs now
            assert [r.status async for r in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    async def test_cancelled_close_pages_releases_the_gate(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        entered = asyncio.Event()
        never = asyncio.Event()
        fake = Mock()

        async def hanging_close():
            entered.set()
            await never.wait()

        fake.close = hanging_close
        async with AsyncStealthySession(**_session_kwargs()) as session:
            _pool_fake_page(session, fake)
            task = asyncio.create_task(session.close_pages())
            await asyncio.wait_for(entered.wait(), timeout=10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert [r.status async for r in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)] == [200]

    async def test_failed_session_can_still_be_closed(self, clean_origins):
        a, _ = clean_origins
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        session = AsyncStealthySession(**_session_kwargs())
        await session.start()
        try:
            mark_session_pagination_failed(session, RuntimeError("forced for the test"))
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                await session.fetch(a.url + "/after")
            await session.close()
            assert session._is_alive is False
        finally:
            if session._is_alive:
                await session.close()


@pytest.mark.browser
class TestSyncFailedSessionReuse:
    """A session that failed a guard cleanup is unusable, even for paginators that were created before the failure."""

    def test_paginator_created_before_failure_cannot_advance(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(2).items():
            a.serve(path, body, status)
        with StealthySession(**_session_kwargs()) as session:
            created_before = session.paginate(a.url + "/list?page=1", page_limit=2, page_delay=0)
            created_first = session.paginate(a.url + "/list?page=1", page_limit=2, page_delay=0)
            with patch.object(SyncNavigationGuard, "cleanup", side_effect=RuntimeError("cleanup is broken")):
                with pytest.raises(RuntimeError, match="cleanup is broken"):
                    next(created_first)
            assert session._pagination_failed is True
            a.reset()
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                next(created_before)
            assert a.paths() == []
            assert created_before.stop_reason == "error"
            gate = session._pagination_gate
            assert gate.exclusive is False and gate._active == 0
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                session.fetch(a.url + "/after")
            assert a.paths() == []
        assert session._is_alive is False

    def test_partially_consumed_paginator_cannot_resume(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(3).items():
            a.serve(path, body, status)
        with StealthySession(**_session_kwargs()) as session:
            created_before = session.paginate(a.url + "/list?page=1", page_limit=3, page_delay=0)
            assert next(created_before).status == 200
            created_first = session.paginate(a.url + "/list?page=1", page_limit=3, page_delay=0)
            with patch.object(SyncNavigationGuard, "cleanup", side_effect=RuntimeError("cleanup is broken")):
                with pytest.raises(RuntimeError, match="cleanup is broken"):
                    next(created_first)
            assert session._pagination_failed is True
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                next(created_before)
            # The resume attempt requested nothing further: the first page is all the origin ever served
            assert a.paths() == ["/list?page=1"] * 2
            assert created_before.stop_reason == "error"
            gate = session._pagination_gate
            assert gate.exclusive is False and gate._active == 0

    def test_new_paginators_ordinary_fetches_and_shutdown_after_failure(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        session = StealthySession(**_session_kwargs())
        session.start()
        try:
            marker = session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)
            with patch.object(SyncNavigationGuard, "cleanup", side_effect=RuntimeError("cleanup is broken")):
                with pytest.raises(RuntimeError, match="cleanup is broken"):
                    next(marker)
            a.reset()
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                session.fetch(a.url + "/list?page=1")
            assert a.paths() == []
            session.close()
            assert session._is_alive is False
        finally:
            if session._is_alive:
                session.close()


@pytest.mark.browser
@pytest.mark.asyncio
class TestAsyncFailedSessionReuse:
    """The asynchronous twins of the failed-session reuse tests."""

    async def test_paginator_created_before_failure_cannot_advance(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(2).items():
            a.serve(path, body, status)
        async with AsyncStealthySession(**_session_kwargs()) as session:
            created_before = session.paginate(a.url + "/list?page=1", page_limit=2, page_delay=0)
            created_first = session.paginate(a.url + "/list?page=1", page_limit=2, page_delay=0)
            with patch.object(AsyncNavigationGuard, "cleanup", side_effect=RuntimeError("cleanup is broken")):
                with pytest.raises(RuntimeError, match="cleanup is broken"):
                    await created_first.__anext__()
            assert session._pagination_failed is True
            a.reset()
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                await created_before.__anext__()
            assert a.paths() == []
            assert created_before.stop_reason == "error"
            gate = session._pagination_gate
            assert gate.exclusive is False and gate._active == 0
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                await session.fetch(a.url + "/after")
            assert a.paths() == []
        assert session._is_alive is False

    async def test_partially_consumed_paginator_cannot_resume(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(3).items():
            a.serve(path, body, status)
        async with AsyncStealthySession(**_session_kwargs()) as session:
            created_before = session.paginate(a.url + "/list?page=1", page_limit=3, page_delay=0)
            assert (await created_before.__anext__()).status == 200
            created_first = session.paginate(a.url + "/list?page=1", page_limit=3, page_delay=0)
            with patch.object(AsyncNavigationGuard, "cleanup", side_effect=RuntimeError("cleanup is broken")):
                with pytest.raises(RuntimeError, match="cleanup is broken"):
                    await created_first.__anext__()
            assert session._pagination_failed is True
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                await created_before.__anext__()
            assert a.paths() == ["/list?page=1"] * 2
            assert created_before.stop_reason == "error"
            gate = session._pagination_gate
            assert gate.exclusive is False and gate._active == 0

    async def test_new_paginators_ordinary_fetches_and_shutdown_after_failure(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(1).items():
            a.serve(path, body, status)
        session = AsyncStealthySession(**_session_kwargs())
        await session.start()
        try:
            marker = session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)
            with patch.object(AsyncNavigationGuard, "cleanup", side_effect=RuntimeError("cleanup is broken")):
                with pytest.raises(RuntimeError, match="cleanup is broken"):
                    await marker.__anext__()
            a.reset()
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)
            with pytest.raises(RuntimeError, match=PAGINATION_FAILED_MESSAGE):
                await session.fetch(a.url + "/list?page=1")
            assert a.paths() == []
            await session.close()
            assert session._is_alive is False
        finally:
            if session._is_alive:
                await session.close()
