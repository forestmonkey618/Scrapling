"""Browser tests for ``StealthySession.paginate()`` and ``AsyncStealthySession.paginate()``.

These tests spin up a real browser, so they are marked ``pytest.mark.browser`` and only run with the
browser test suite (for example ``pytest -m browser``), never as part of the default run.

The tests need two HTTP origins, because confining a navigation to the origin of the listing is the
point of the feature. A small two-origin harness served by threads on ephemeral ports provides them.
No external site is involved.
"""

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scrapling.fetchers import AsyncStealthySession, StealthySession
from scrapling.engines.toolbelt.pagination import AsyncPaginator, Paginator


def _listing(count):
    """Serve ``count`` list pages, each linking to the next one."""
    routes = {}
    for n in range(1, count + 1):
        following = f"<a href='/list?page={n + 1}'>Next</a>" if n < count else ""
        routes[f"/list?page={n}"] = (200, f"<html><body><h1>Page {n}</h1>{following}</body></html>", {})
    return routes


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


def _session_kwargs():
    # ``service_workers`` must be blocked for pagination; the fingerprint flags of the default
    # configuration are what the rest of the browser test suite uses
    return dict(headless=True, google_search=False, timeout=8000, additional_args={"service_workers": "block"})


@pytest.fixture()
def clean_origins(origins):
    a, b = origins
    a.reset()
    b.reset()
    return a, b


# --------------------------------------------------------------------- validation (no browser)


def test_ordinary_session_constructor_does_not_launch():
    session = StealthySession()
    assert session._is_alive is False


def test_paginate_rejects_unknown_option():
    session = StealthySession(**_session_kwargs())
    with pytest.raises(TypeError, match="does not support"):
        session.paginate("http://127.0.0.1:1/", proxy="http://127.0.0.1:9")


def test_paginate_rejects_missing_service_workers():
    session = StealthySession()
    with pytest.raises(ValueError, match="service_workers"):
        session.paginate("http://127.0.0.1:1/")


def test_paginate_rejects_cdp_url():
    session = StealthySession(cdp_url="ws://127.0.0.1:9222", **_session_kwargs())
    with pytest.raises(ValueError, match="cdp_url"):
        session.paginate("http://127.0.0.1:1/")


def test_paginate_rejects_extra_headers():
    session = StealthySession(extra_headers={"x-test": "1"}, **_session_kwargs())
    with pytest.raises(ValueError, match="headers"):
        session.paginate("http://127.0.0.1:1/")


def test_paginate_returns_a_lazy_paginator():
    session = StealthySession(**_session_kwargs())
    assert isinstance(session.paginate("http://127.0.0.1:1/", page_limit=2), Paginator)


def test_async_paginate_rejects_unknown_option():
    session = AsyncStealthySession(**_session_kwargs())
    with pytest.raises(TypeError, match="does not support"):
        session.paginate("http://127.0.0.1:1/", proxy="http://127.0.0.1:9")


def test_async_paginate_rejects_missing_service_workers():
    session = AsyncStealthySession()
    with pytest.raises(ValueError, match="service_workers"):
        session.paginate("http://127.0.0.1:1/")


def test_async_paginate_returns_a_lazy_paginator():
    session = AsyncStealthySession(**_session_kwargs())
    assert isinstance(session.paginate("http://127.0.0.1:1/", page_limit=2), AsyncPaginator)


# --------------------------------------------------------------------- sync browser behavior


@pytest.mark.browser
class TestSyncStealthPagination:
    def test_paginate_traverses_the_listing(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(4).items():
            a.serve(path, body, status)
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=10, page_delay=0)
            responses = list(pages)
        assert [response.url for response in responses] == [a.url + f"/list?page={n}" for n in range(1, 5)]
        assert pages.stop_reason == "no_next_page"

    def test_paginate_stops_at_page_limit(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(5).items():
            a.serve(path, body, status)
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=2, page_delay=0)
            responses = list(pages)
        assert [response.status for response in responses] == [200, 200]
        assert pages.stop_reason == "page_limit"

    def test_paginate_detects_a_url_loop(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(3).items():
            a.serve(path, body, status)
        a.serve("/list?page=3", "<html><body><h1>Page 3</h1><a href='/list?page=1'>Next</a></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=10, page_delay=0)
            responses = list(pages)
        assert len(responses) == 3
        assert pages.stop_reason == "loop"

    def test_paginate_never_requests_a_redirect_target(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(3).items():
            a.serve(path, body, status)
        a.serve("/list?page=2", "", status=302, headers={"Location": "/list?page=20"})
        a.serve("/list?page=20", "<html><body><h1>Never</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=10, page_delay=0)
            responses = list(pages)
        assert [response.url for response in responses] == [a.url + "/list?page=1"]
        assert pages.stop_reason == "redirect"
        assert "/list?page=20" not in a.paths()

    @pytest.mark.parametrize("status", [301, 302, 307, 308])
    def test_paginate_never_requests_a_cross_origin_redirect_target(self, clean_origins, status):
        a, b = clean_origins
        for path, (code, body, _) in _listing(3).items():
            a.serve(path, body, code)
        a.serve("/list?page=2", "", status=status, headers={"Location": f"{b.url}/collect"})
        b.serve("/collect", "<html><body><h1>C</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=10, page_delay=0)
            responses = list(pages)
        assert [response.url for response in responses] == [a.url + "/list?page=1"]
        assert pages.stop_reason == "cross_origin"
        assert b.paths() == []

    def test_paginate_next_url_callback_may_not_leave_the_origin(self, clean_origins):
        a, b = clean_origins
        a.serve("/list?page=1", "<html><body><h1>P1</h1><a rel='next' href='/nowhere'>Next</a></body></html>")
        b.serve("/collect", "<html><body><h1>C</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(
                a.url + "/list?page=1", page_limit=5, page_delay=0, next_url=lambda page: b.url + "/collect"
            )
            responses = list(pages)
        assert [response.url for response in responses] == [a.url + "/list?page=1"]
        assert pages.stop_reason == "cross_origin"
        assert b.paths() == []

    def test_paginate_blocks_script_navigation_to_another_origin(self, clean_origins):
        a, b = clean_origins
        a.serve(
            "/list?page=1", f"<html><body><h1>P1</h1><script>location.replace('{b.url}/hijack')</script></body></html>"
        )
        b.serve("/hijack", "<html><body><h1>C</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
            list(pages)
        assert b.paths() == []
        assert pages.stop_reason in ("cross_origin", "redirect")


    def test_paginate_blocks_popups_across_pages(self, clean_origins):
        # Late-popup regression: a popup opened on a later page may only be reported to the cleanup
        # by the close calls themselves; every popup stays blocked and the traversal keeps going.
        a, b = clean_origins
        for n in (1, 2, 3):
            following = f"<a href='/list?page={n + 1}'>Next</a>" if n < 3 else ""
            a.serve(
                f"/list?page={n}",
                f"<html><body><h1>P{n}</h1>{following}"
                f"<script>window.open('{b.url}/popup{n}', '_blank')</script></body></html>",
            )
            b.serve(f"/popup{n}", f"<html><body><h1>Popup {n}</h1></body></html>")
        a.serve("/benign", "<html><body><h1>Benign</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            # Snapshot the pages open before traversal; Playwright caches the Page wrapper, so
            # identity comparison is stable and detects any owned page that outlives the steps
            baseline_pages = set(session.context.pages)
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = list(pages)
            # The guarded traversal completed all three steps
            assert [response.status for response in responses] == [200, 200, 200]
            assert pages.stop_reason == "no_next_page"
            # No prohibited destination-server request was transmitted, not even during cleanup
            assert b.paths() == []
            # The guarded page pool gives back nothing of the step pages before any ordinary fetch runs
            assert session.get_pool_stats()["total_pages"] == 0
            # No owned page (step or popup) is left open in the browser context
            assert set(session.context.pages) <= baseline_pages
            # An ordinary fetch of a benign endpoint that opens no popup still works, and it keeps
            # its page in the pool, the way ordinary fetches do
            assert session.fetch(a.url + "/benign").status == 200
            assert session.get_pool_stats()["total_pages"] == 1
        assert b.paths() == []

    def test_paginate_blocks_popups(self, clean_origins):
        a, b = clean_origins
        a.serve(
            "/list?page=1",
            f"<html><body><h1>P1</h1><script>window.open('{b.url}/popup', '_blank')</script></body></html>",
        )
        b.serve("/popup", "<html><body><h1>Popup</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
            list(pages)
        assert b.paths() == []

    def test_paginate_quarantines_step_pages(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(3).items():
            a.serve(path, body, status)
        with StealthySession(**_session_kwargs()) as session:
            list(session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0))
            # No step page is reused; the pool holds nothing until an ordinary fetch runs
            assert session.get_pool_stats()["total_pages"] == 0
            response = session.fetch(a.url + "/list?page=1")
            assert response.status == 200

    def test_paginate_fails_closed_with_an_unrelated_page_open(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(3).items():
            a.serve(path, body, status)
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            stray = session.context.new_page()
            try:
                stray.goto(a.url + "/after")
            except Exception:
                pass
            try:
                with pytest.raises(RuntimeError, match="nothing was requested"):
                    list(session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0))
                assert "/list?page=1" not in a.paths()
            finally:
                stray.close()
            assert list(session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0))[0].status == 200

    def test_ordinary_fetch_after_traversal(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(2).items():
            a.serve(path, body, status)
        with StealthySession(**_session_kwargs()) as session:
            list(session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0))
            assert session.fetch(a.url + "/list?page=1").status == 200


# --------------------------------------------------------------------- async browser behavior


@pytest.mark.browser
@pytest.mark.asyncio
class TestAsyncStealthPagination:
    async def test_paginate_traverses_the_listing(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(4).items():
            a.serve(path, body, status)
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=10, page_delay=0)
            responses = [response async for response in pages]
        assert [response.url for response in responses] == [a.url + f"/list?page={n}" for n in range(1, 5)]
        assert pages.stop_reason == "no_next_page"

    async def test_paginate_stops_at_page_limit(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(5).items():
            a.serve(path, body, status)
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=2, page_delay=0)
            responses = [response async for response in pages]
        assert len(responses) == 2
        assert pages.stop_reason == "page_limit"

    async def test_paginate_never_requests_a_redirect_target(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(3).items():
            a.serve(path, body, status)
        a.serve("/list?page=2", "", status=302, headers={"Location": "/list?page=20"})
        a.serve("/list?page=20", "<html><body><h1>Never</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=10, page_delay=0)
            responses = [response async for response in pages]
        assert [response.url for response in responses] == [a.url + "/list?page=1"]
        assert pages.stop_reason == "redirect"
        assert "/list?page=20" not in a.paths()

    @pytest.mark.parametrize("status", [302, 308])
    async def test_paginate_never_requests_a_cross_origin_redirect_target(self, clean_origins, status):
        a, b = clean_origins
        for path, (code, body, _) in _listing(3).items():
            a.serve(path, body, code)
        a.serve("/list?page=2", "", status=status, headers={"Location": f"{b.url}/collect"})
        b.serve("/collect", "<html><body><h1>C</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=10, page_delay=0)
            responses = [response async for response in pages]
        assert [response.url for response in responses] == [a.url + "/list?page=1"]
        assert pages.stop_reason == "cross_origin"
        assert b.paths() == []

    async def test_paginate_next_url_callback_may_not_leave_the_origin(self, clean_origins):
        a, b = clean_origins
        a.serve("/list?page=1", "<html><body><h1>P1</h1></body></html>")
        b.serve("/collect", "<html><body><h1>C</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(
                a.url + "/list?page=1", page_limit=5, page_delay=0, next_url=lambda page: b.url + "/collect"
            )
            responses = [response async for response in pages]
        assert [response.url for response in responses] == [a.url + "/list?page=1"]
        assert pages.stop_reason == "cross_origin"
        assert b.paths() == []

    async def test_paginate_blocks_script_navigation_to_another_origin(self, clean_origins):
        a, b = clean_origins
        a.serve(
            "/list?page=1", f"<html><body><h1>P1</h1><script>location.replace('{b.url}/hijack')</script></body></html>"
        )
        b.serve("/hijack", "<html><body><h1>C</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
            [response async for response in pages]
        assert b.paths() == []
        assert pages.stop_reason in ("cross_origin", "redirect")


    async def test_paginate_blocks_popups_across_pages(self, clean_origins):
        # Late-popup regression: a popup opened on a later page may only be reported to the cleanup
        # by the close calls themselves; every popup stays blocked and the traversal keeps going.
        a, b = clean_origins
        for n in (1, 2, 3):
            following = f"<a href='/list?page={n + 1}'>Next</a>" if n < 3 else ""
            a.serve(
                f"/list?page={n}",
                f"<html><body><h1>P{n}</h1>{following}"
                f"<script>window.open('{b.url}/popup{n}', '_blank')</script></body></html>",
            )
            b.serve(f"/popup{n}", f"<html><body><h1>Popup {n}</h1></body></html>")
        a.serve("/benign", "<html><body><h1>Benign</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            # Snapshot the pages open before traversal; Playwright caches the Page wrapper, so
            # identity comparison is stable and detects any owned page that outlives the steps
            baseline_pages = set(session.context.pages)
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = [response async for response in pages]
            # The guarded traversal completed all three steps
            assert [response.status for response in responses] == [200, 200, 200]
            assert pages.stop_reason == "no_next_page"
            # No prohibited destination-server request was transmitted, not even during cleanup
            assert b.paths() == []
            # The guarded page pool gives back nothing of the step pages before any ordinary fetch runs
            assert session.get_pool_stats()["total_pages"] == 0
            # No owned page (step or popup) is left open in the browser context
            assert set(session.context.pages) <= baseline_pages
            # An ordinary fetch of a benign endpoint that opens no popup still works, and it keeps
            # its page in the pool, the way ordinary fetches do
            assert (await session.fetch(a.url + "/benign")).status == 200
            assert session.get_pool_stats()["total_pages"] == 1
        assert b.paths() == []

    async def test_paginate_blocks_popups(self, clean_origins):
        a, b = clean_origins
        a.serve(
            "/list?page=1",
            f"<html><body><h1>P1</h1><script>window.open('{b.url}/popup', '_blank')</script></body></html>",
        )
        b.serve("/popup", "<html><body><h1>Popup</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
            [response async for response in pages]
        assert b.paths() == []

    async def test_paginate_quarantines_step_pages(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(3).items():
            a.serve(path, body, status)
        async with AsyncStealthySession(**_session_kwargs()) as session:
            async for _ in session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0):
                pass
            assert session.get_pool_stats()["total_pages"] == 0
            response = await session.fetch(a.url + "/list?page=1")
            assert response.status == 200

    async def test_paginate_fails_closed_with_an_unrelated_page_open(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(3).items():
            a.serve(path, body, status)
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            stray = await session.context.new_page()
            try:
                await stray.goto(a.url + "/after")
            except Exception:
                pass
            try:
                with pytest.raises(RuntimeError, match="nothing was requested"):
                    [
                        response
                        async for response in session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
                    ]
                assert "/list?page=1" not in a.paths()
            finally:
                await stray.close()
            responses = [
                response async for response in session.paginate(a.url + "/list?page=1", page_limit=1, page_delay=0)
            ]
            assert responses[0].status == 200

    async def test_ordinary_fetch_during_a_step_raises(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(5).items():
            a.serve(path, body, status)
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        hold = a.hold("/list?page=2")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
            first = await pages.__anext__()
            assert first.status == 200
            step_two = asyncio.create_task(pages.__anext__())
            await asyncio.sleep(0.3)
            try:
                with pytest.raises(RuntimeError):
                    await session.fetch(a.url + "/after")
                with pytest.raises(RuntimeError):
                    await session.close_pages()
                with pytest.raises(RuntimeError):
                    await session.close()
            finally:
                hold.set()
            second = await step_two
            assert second.url == a.url + "/list?page=2"
            assert (await session.fetch(a.url + "/after")).status == 200

    async def test_second_paginator_during_a_step_raises(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(5).items():
            a.serve(path, body, status)
        hold = a.hold("/list?page=2")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
            await pages.__anext__()
            step_two = asyncio.create_task(pages.__anext__())
            await asyncio.sleep(0.3)
            try:
                second = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
                with pytest.raises(RuntimeError):
                    await second.__anext__()
            finally:
                hold.set()
            assert (await step_two).status == 200

    async def test_cancelling_a_step_releases_the_session(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(5).items():
            a.serve(path, body, status)
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        hold = a.hold("/list?page=2")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
            await pages.__anext__()
            step_two = asyncio.create_task(pages.__anext__())
            await asyncio.sleep(0.3)
            step_two.cancel()
            with pytest.raises(asyncio.CancelledError):
                await step_two
            hold.set()
            await asyncio.sleep(0.3)
            assert (await session.fetch(a.url + "/after")).status == 200

    async def test_two_ordinary_fetches_still_run_concurrently(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(2).items():
            a.serve(path, body, status)
        async with AsyncStealthySession(**_session_kwargs()) as session:
            results = await asyncio.gather(session.fetch(a.url + "/list?page=1"), session.fetch(a.url + "/list?page=2"))
        assert [response.status for response in results] == [200, 200]

    async def test_early_break_then_ordinary_fetch(self, clean_origins):
        a, _ = clean_origins
        for path, (status, body, _) in _listing(5).items():
            a.serve(path, body, status)
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0)
            async for _ in pages:
                break
            assert (await session.fetch(a.url + "/after")).status == 200


# --------------------------------- terminal main-frame blocks (a prohibited navigation the page sets up late)

_DELAYED_NAVIGATION = "<script>setTimeout(() => location.replace({target!r}), 100)</script>"


def _page_with_delayed_navigation(target):
    return (
        "<html><body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a>"
        + _DELAYED_NAVIGATION.format(target=target)
        + "</body></html>"
    )


@pytest.mark.browser
class TestSyncTerminalBlocks:
    def test_delayed_same_origin_navigation_ends_the_traversal(self, clean_origins):
        a, _ = clean_origins
        a.serve(
            "/list?page=1",
            _page_with_delayed_navigation("/hijack"),
        )
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        a.serve("/hijack", "<html><body><h1>hijacked</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = list(pages)
        assert responses == []
        assert pages.stop_reason == "redirect"
        assert pages.last_response is None
        # The initial navigation went through; the blocked one and every later listing page did not
        assert a.paths() == ["/list?page=1"]

    def test_delayed_cross_origin_navigation_ends_the_traversal(self, clean_origins):
        a, b = clean_origins
        a.serve("/list?page=1", _page_with_delayed_navigation(b.url + "/collect"))
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        b.serve("/collect", "<html><body><h1>B secret</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = list(pages)
        assert responses == []
        assert pages.stop_reason == "cross_origin"
        assert pages.last_response is None
        assert a.paths() == ["/list?page=1"]
        assert b.paths() == []

    def test_delayed_meta_refresh_same_origin_ends_the_traversal(self, clean_origins):
        a, _ = clean_origins
        body = (
            "<html><head><meta http-equiv='refresh' content='0; url=/hijack'></head>"
            "<body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a></body></html>"
        )
        a.serve("/list?page=1", body)
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        a.serve("/hijack", "<html><body><h1>hijacked</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = list(pages)
        assert responses == []
        assert pages.stop_reason == "redirect"
        assert pages.last_response is None
        assert a.paths() == ["/list?page=1"]

    def test_delayed_meta_refresh_cross_origin_ends_the_traversal(self, clean_origins):
        a, b = clean_origins
        body = (
            "<html><head><meta http-equiv='refresh' content='0; url="
            + b.url
            + "/collect'></head>"
            "<body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a></body></html>"
        )
        a.serve("/list?page=1", body)
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        b.serve("/collect", "<html><body><h1>B secret</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = list(pages)
        assert responses == []
        assert pages.stop_reason == "cross_origin"
        assert pages.last_response is None
        assert b.paths() == []

    def test_delayed_navigation_in_a_later_step_keeps_the_earlier_page(self, clean_origins):
        a, b = clean_origins
        a.serve("/list?page=1", "<html><body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a></body></html>")
        a.serve("/list?page=2", "<html><body><h1>P2</h1>" + _DELAYED_NAVIGATION.format(target=b.url + "/collect") + "</body></html>")
        b.serve("/collect", "<html><body><h1>B secret</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = list(pages)
        assert [response.url for response in responses] == [a.url + "/list?page=1"]
        assert pages.stop_reason == "cross_origin"
        # The earlier page is the last response the caller may rely on; the blocked step produced none
        assert pages.last_response is not None
        assert pages.last_response.url == a.url + "/list?page=1"
        assert pages.last_response.status == 200
        assert a.paths() == ["/list?page=1", "/list?page=2"]
        assert b.paths() == []

    def test_delayed_same_origin_navigation_in_a_later_step_stops_with_redirect(self, clean_origins):
        a, _ = clean_origins
        a.serve("/list?page=1", "<html><body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a></body></html>")
        a.serve("/list?page=2", "<html><body><h1>P2</h1>" + _DELAYED_NAVIGATION.format(target="/hijack") + "</body></html>")
        a.serve("/hijack", "<html><body><h1>hijacked</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = list(pages)
        assert [response.url for response in responses] == [a.url + "/list?page=1"]
        assert pages.stop_reason == "redirect"
        assert pages.last_response is not None
        assert pages.last_response.url == a.url + "/list?page=1"
        assert a.paths() == ["/list?page=1", "/list?page=2"]

    def test_popup_only_block_does_not_end_the_traversal(self, clean_origins):
        a, b = clean_origins
        a.serve(
            "/list?page=1",
            "<html><body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a>"
            f"<script>window.open('{b.url}/popup', '_blank')</script></body></html>",
        )
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        b.serve("/popup", "<html><body><h1>Popup</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = list(pages)
        assert [response.url for response in responses] == [a.url + "/list?page=1", a.url + "/list?page=2"]
        assert pages.stop_reason == "no_next_page"
        assert b.paths() == []

    def test_popup_and_main_frame_block_together_end_the_traversal(self, clean_origins):
        a, b = clean_origins
        body = (
            "<html><body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a>"
            f"<script>window.open('{b.url}/popup', '_blank')</script>"
            + _DELAYED_NAVIGATION.format(target="/hijack")
            + "</body></html>"
        )
        a.serve("/list?page=1", body)
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        a.serve("/hijack", "<html><body><h1>hijacked</h1></body></html>")
        b.serve("/popup", "<html><body><h1>Popup</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = list(pages)
        # The main-frame block is terminal; the popup block alone would not have been
        assert responses == []
        assert pages.stop_reason == "redirect"
        assert pages.last_response is None
        assert a.paths() == ["/list?page=1"]
        assert b.paths() == []

    def test_session_usable_after_a_terminal_block(self, clean_origins):
        a, _ = clean_origins
        a.serve("/list?page=1", _page_with_delayed_navigation("/hijack"))
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        a.serve("/hijack", "<html><body><h1>hijacked</h1></body></html>")
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            assert list(pages) == []
            assert pages.stop_reason == "redirect"
            # An ordinary fetch works again ...
            assert session.fetch(a.url + "/after").status == 200
            # ... and a fresh guarded step can be armed afterwards
            clean = session.paginate(a.url + "/list?page=2", page_limit=1, page_delay=0)
            assert [response.status for response in clean] == [200]


@pytest.mark.browser
@pytest.mark.asyncio
class TestAsyncTerminalBlocks:
    async def test_delayed_same_origin_navigation_ends_the_traversal(self, clean_origins):
        a, _ = clean_origins
        a.serve("/list?page=1", _page_with_delayed_navigation("/hijack"))
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        a.serve("/hijack", "<html><body><h1>hijacked</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = [response async for response in pages]
        assert responses == []
        assert pages.stop_reason == "redirect"
        assert pages.last_response is None
        assert a.paths() == ["/list?page=1"]

    async def test_delayed_cross_origin_navigation_ends_the_traversal(self, clean_origins):
        a, b = clean_origins
        a.serve("/list?page=1", _page_with_delayed_navigation(b.url + "/collect"))
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        b.serve("/collect", "<html><body><h1>B secret</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = [response async for response in pages]
        assert responses == []
        assert pages.stop_reason == "cross_origin"
        assert pages.last_response is None
        assert a.paths() == ["/list?page=1"]
        assert b.paths() == []

    async def test_delayed_meta_refresh_same_origin_ends_the_traversal(self, clean_origins):
        a, _ = clean_origins
        body = (
            "<html><head><meta http-equiv='refresh' content='0; url=/hijack'></head>"
            "<body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a></body></html>"
        )
        a.serve("/list?page=1", body)
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        a.serve("/hijack", "<html><body><h1>hijacked</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = [response async for response in pages]
        assert responses == []
        assert pages.stop_reason == "redirect"
        assert pages.last_response is None
        assert a.paths() == ["/list?page=1"]

    async def test_delayed_meta_refresh_cross_origin_ends_the_traversal(self, clean_origins):
        a, b = clean_origins
        body = (
            "<html><head><meta http-equiv='refresh' content='0; url="
            + b.url
            + "/collect'></head>"
            "<body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a></body></html>"
        )
        a.serve("/list?page=1", body)
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        b.serve("/collect", "<html><body><h1>B secret</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = [response async for response in pages]
        assert responses == []
        assert pages.stop_reason == "cross_origin"
        assert pages.last_response is None
        assert b.paths() == []

    async def test_delayed_navigation_in_a_later_step_keeps_the_earlier_page(self, clean_origins):
        a, b = clean_origins
        a.serve("/list?page=1", "<html><body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a></body></html>")
        a.serve(
            "/list?page=2", "<html><body><h1>P2</h1>" + _DELAYED_NAVIGATION.format(target=b.url + "/collect") + "</body></html>"
        )
        b.serve("/collect", "<html><body><h1>B secret</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = [response async for response in pages]
        assert [response.url for response in responses] == [a.url + "/list?page=1"]
        assert pages.stop_reason == "cross_origin"
        assert pages.last_response is not None
        assert pages.last_response.url == a.url + "/list?page=1"
        assert pages.last_response.status == 200
        assert a.paths() == ["/list?page=1", "/list?page=2"]
        assert b.paths() == []

    async def test_delayed_same_origin_navigation_in_a_later_step_stops_with_redirect(self, clean_origins):
        a, _ = clean_origins
        a.serve("/list?page=1", "<html><body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a></body></html>")
        a.serve("/list?page=2", "<html><body><h1>P2</h1>" + _DELAYED_NAVIGATION.format(target="/hijack") + "</body></html>")
        a.serve("/hijack", "<html><body><h1>hijacked</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = [response async for response in pages]
        assert [response.url for response in responses] == [a.url + "/list?page=1"]
        assert pages.stop_reason == "redirect"
        assert pages.last_response is not None
        assert pages.last_response.url == a.url + "/list?page=1"
        assert a.paths() == ["/list?page=1", "/list?page=2"]

    async def test_popup_only_block_does_not_end_the_traversal(self, clean_origins):
        a, b = clean_origins
        a.serve(
            "/list?page=1",
            "<html><body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a>"
            f"<script>window.open('{b.url}/popup', '_blank')</script></body></html>",
        )
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        b.serve("/popup", "<html><body><h1>Popup</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = [response async for response in pages]
        assert [response.url for response in responses] == [a.url + "/list?page=1", a.url + "/list?page=2"]
        assert pages.stop_reason == "no_next_page"
        assert b.paths() == []

    async def test_popup_and_main_frame_block_together_end_the_traversal(self, clean_origins):
        a, b = clean_origins
        body = (
            "<html><body><h1>P1</h1><a rel='next' href='/list?page=2'>Next</a>"
            f"<script>window.open('{b.url}/popup', '_blank')</script>"
            + _DELAYED_NAVIGATION.format(target="/hijack")
            + "</body></html>"
        )
        a.serve("/list?page=1", body)
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        a.serve("/hijack", "<html><body><h1>hijacked</h1></body></html>")
        b.serve("/popup", "<html><body><h1>Popup</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            responses = [response async for response in pages]
        assert responses == []
        assert pages.stop_reason == "redirect"
        assert pages.last_response is None
        assert a.paths() == ["/list?page=1"]
        assert b.paths() == []

    async def test_session_usable_after_a_terminal_block(self, clean_origins):
        a, _ = clean_origins
        a.serve("/list?page=1", _page_with_delayed_navigation("/hijack"))
        a.serve("/list?page=2", "<html><body><h1>P2</h1></body></html>")
        a.serve("/hijack", "<html><body><h1>hijacked</h1></body></html>")
        a.serve("/after", "<html><body><h1>After</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            pages = session.paginate(a.url + "/list?page=1", page_limit=5, page_delay=0, wait=500)
            assert [response async for response in pages] == []
            assert pages.stop_reason == "redirect"
            assert (await session.fetch(a.url + "/after")).status == 200
            clean = session.paginate(a.url + "/list?page=2", page_limit=1, page_delay=0)
            assert [response.status async for response in clean] == [200]
