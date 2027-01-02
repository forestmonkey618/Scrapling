"""Static regression coverage for the guarded pagination cleanup.

These tests pin the cleanup contract of the guarded pagination steps without a browser, so they run
in the default test suite. The browser-level contract (a blocked popup's document request never
reaches the network, a traversal keeps its pages, the pool is left empty) is covered by the browser
suites; what is pinned here is the part of the contract that is easy to break in refactors:

- a popup that is only reported because the close calls themselves pump the browser's event loop is
  still found and closed (the late-popup case), in bounded rounds;
- the request guards (the route interception and the ``page`` listener) are disarmed only after the
  owned pages are closed, never before, in both the success path and the failure path;
- a popup that cannot be closed makes the cleanup raise ``RuntimeError`` after the bounded rounds are
  exhausted, so the step fails instead of leaving the browser context dirty;
- the previously created paginators cannot reuse a session whose cleanup failed (the wiring itself is
  covered by the browser gate tests);

Both the synchronous and the asynchronous guard are exercised.
"""

import asyncio

import pytest

from scrapling.engines._browsers._navigation_guard import (
    AsyncNavigationGuard,
    SyncNavigationGuard,
)


class _FakePage:
    """A page that records its close calls into a shared event log."""

    def __init__(self, name, context):
        self.name = name
        self.context = context
        self.close_calls = 0
        self._closed = False

    def is_closed(self):
        return self._closed

    def _close(self):
        self.close_calls += 1
        self.context.events.append(f"close:{self.name}")


class _CloseRevealsPopupPage(_FakePage):
    """A step page whose close call reports a popup that was opened during the step.

    The browser delivers events queued for early popups only when the event loop is pumped, so a
    popup created early in a step may first be *visible* to the cleanup when it closes the step page.
    """

    popup_factory = None  # resolved lazily; the sync/async flavours define it

    def __init__(self, name, context, popup_name):
        super().__init__(name, context)
        self.popup_name = popup_name
        self.popup = None

    def _reveal(self):
        if self.popup is None:
            factory = self.popup_factory or _OrdinaryClose
            self.popup = factory(self.popup_name, self.context)
            self.context.pages.append(self.popup)

    def close(self):
        self._close()
        self._reveal()
        self._closed = True


class _StuckPopupPage(_FakePage):
    """A popup whose close always fails; the bounded rounds must give up on it."""

    def close(self):
        self._close()
        raise RuntimeError(f"Target {self.name} closed")

    def wait_for_timeout(self, _ms):
        return None


class _OrdinaryClose(_FakePage):
    def close(self):
        self._close()
        self._closed = True


class AsyncOrdinaryClose(_OrdinaryClose):
    async def close(self):
        self._close()
        self._closed = True

    async def wait_for_timeout(self, _ms):
        return None


class AsyncCloseRevealsPopupPage(_CloseRevealsPopupPage):
    popup_factory = AsyncOrdinaryClose  # defined below in the async flavours

    async def close(self):
        self._close()
        self._reveal()
        self._closed = True

    async def wait_for_timeout(self, _ms):
        return None


class AsyncStuckPopupPage(_StuckPopupPage):
    async def close(self):
        self._close()
        raise RuntimeError(f"Target {self.name} closed")

    async def wait_for_timeout(self, _ms):
        return None


class _FakeContext:
    def __init__(self, pages):
        self.pages = list(pages)
        self.events = []
        self.removed_listeners = []
        self.unrouted = []

    def remove_listener(self, event, handler):
        self.events.append("disarm:listener")
        self.removed_listeners.append((event, handler))


class AsyncFakeContext(_FakeContext):
    async def unroute(self, pattern, handler):
        self.events.append("disarm:route")
        self.unrouted.append((pattern, handler))


class SyncFakeContext(_FakeContext):
    def unroute(self, pattern, handler):
        self.events.append("disarm:route")
        self.unrouted.append((pattern, handler))


class _FakePool:
    def __init__(self):
        self.pages = []
        self.removed = []

    def remove_page_object(self, page):
        self.removed.append(page)


class _FakeSession:
    def __init__(self, context):
        self.context = context
        self.page_pool = _FakePool()
        self._pagination_failed = False


def _sync_guard(step, context):
    session = _FakeSession(context)
    guard = SyncNavigationGuard(session, "http://127.0.0.1/list?page=1")
    guard.step_page = step
    guard._preexisting = []
    guard._route_installed = True
    guard._listener_installed = True
    return guard, session


def _async_guard(step, context):
    session = _FakeSession(context)
    guard = AsyncNavigationGuard(session, "http://127.0.0.1/list?page=1")
    guard.step_page = step
    guard._preexisting = []
    guard._route_installed = True
    guard._listener_installed = True
    return guard, session


def _disarm_order(events):
    return [events.index(event) for event in ("disarm:listener", "disarm:route") if event in events]


def _close_order(events):
    return [index for index, event in enumerate(events) if event.startswith("close:")]


def test_sync_cleanup_closes_a_late_popup_before_disarming():
    context = SyncFakeContext([])
    step = _CloseRevealsPopupPage("step", context, "late-popup")
    context.pages.append(step)
    guard, session = _sync_guard(step, context)

    guard.cleanup()

    assert step._closed is True
    assert step.popup is not None and step.popup.is_closed()
    assert step in session.page_pool.removed
    assert step.popup in session.page_pool.removed
    assert context.unrouted == [("**/*", guard._route_handler)]
    # Every close happens before the guards are disarmed
    closes = _close_order(context.events)
    disarms = _disarm_order(context.events)
    assert closes and disarms and max(closes) < min(disarms)
    assert session._pagination_failed is False


def test_async_cleanup_closes_a_late_popup_before_disarming():
    context = AsyncFakeContext([])
    step = AsyncCloseRevealsPopupPage("step", context, "late-popup")
    context.pages.append(step)
    guard, session = _async_guard(step, context)

    asyncio.run(guard.cleanup())

    assert step._closed is True
    assert step.popup is not None and step.popup.is_closed()
    assert step in session.page_pool.removed
    assert step.popup in session.page_pool.removed
    # Every close happens before the guards are disarmed
    closes = _close_order(context.events)
    disarms = _disarm_order(context.events)
    assert closes and disarms and max(closes) < min(disarms)
    assert session._pagination_failed is False


def test_sync_cleanup_fails_when_a_popup_cannot_be_closed():
    context = SyncFakeContext([])
    step = _OrdinaryClose("step", context)
    stuck = _StuckPopupPage("stuck-popup", context)
    context.pages.extend([step, stuck])
    guard, session = _sync_guard(step, context)

    with pytest.raises(RuntimeError, match="could not be cleaned up"):
        guard.cleanup()

    assert stuck.close_calls > 0
    assert not stuck.is_closed()
    # The guards are still disarmed after the bounded rounds give up, and only after the close attempts
    closes = _close_order(context.events)
    disarms = _disarm_order(context.events)
    assert closes and disarms and max(closes) < min(disarms)
    assert session._pagination_failed is False  # cleanup itself does not mark the session; the wiring does


def test_async_cleanup_fails_when_a_popup_cannot_be_closed():
    context = AsyncFakeContext([])
    step = AsyncOrdinaryClose("step", context)
    stuck = AsyncStuckPopupPage("stuck-popup", context)
    context.pages.extend([step, stuck])
    guard, session = _async_guard(step, context)

    with pytest.raises(RuntimeError, match="could not be cleaned up"):
        asyncio.run(guard.cleanup())

    assert stuck.close_calls > 0
    assert not stuck.is_closed()
    closes = _close_order(context.events)
    disarms = _disarm_order(context.events)
    assert closes and disarms and max(closes) < min(disarms)
    assert session._pagination_failed is False


def test_sync_bounded_cleanup_gives_up_after_a_bounded_number_of_rounds():
    context = SyncFakeContext([])
    stuck = _StuckPopupPage("stuck-popup", context)
    context.pages.append(stuck)
    guard, _ = _sync_guard(None, context)

    with pytest.raises(RuntimeError, match="could not be cleaned up"):
        guard.cleanup()

    # 4 close rounds + 3 pump rounds, one close attempt each for this stuck popup
    assert stuck.close_calls == 7


def test_async_bounded_cleanup_gives_up_after_a_bounded_number_of_rounds():
    context = AsyncFakeContext([])
    stuck = AsyncStuckPopupPage("stuck-popup", context)
    context.pages.append(stuck)
    guard, _ = _async_guard(None, context)

    with pytest.raises(RuntimeError, match="could not be cleaned up"):
        asyncio.run(guard.cleanup())

    # 4 close rounds + 3 pump rounds, one close attempt each for this stuck popup
    assert stuck.close_calls == 7


def test_mark_session_pagination_failed_makes_the_session_unusable():
    from scrapling.engines._browsers._navigation_guard import (
        PAGINATION_FAILED_MESSAGE,
        mark_session_pagination_failed,
    )

    context = SyncFakeContext([])
    session = _FakeSession(context)
    assert session._pagination_failed is False
    mark_session_pagination_failed(session, RuntimeError("cleanup is broken"))
    assert session._pagination_failed is True
    assert PAGINATION_FAILED_MESSAGE  # the message the paginator surfaces to the caller
