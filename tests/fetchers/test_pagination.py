"""Tests for automatic pagination: the rules of a traversal."""

import asyncio
import gc
import threading
import warnings
import weakref
from collections.abc import AsyncIterator, Iterator
from functools import partial
from urllib.parse import urlsplit

import pytest

from scrapling.engines.toolbelt import pagination
from scrapling.engines.toolbelt.custom import Response
from scrapling.engines.toolbelt.pagination import AsyncPaginator, Paginator

ORIGIN = "https://shop.example"
START = ORIGIN + "/list?page=1"
END = object()


class Driver:
    """Drives the synchronous or the asynchronous flavour of pagination through the same calls.

    A scenario that takes the `driver` fixture is written once and runs twice, so both flavours are held to
    the same behaviour.
    """

    def __init__(self, mode):
        self.mode = mode
        self.loop = asyncio.new_event_loop() if mode == "async" else None

    def close(self):
        if self.loop is not None:
            self.loop.close()

    def wait(self, value):
        """The result of `value`, which is an awaitable in the asynchronous flavour."""
        return value if self.loop is None else self.loop.run_until_complete(value)

    def paginate(self, site, url=START, **options):
        """A paginator over a `FakeSite`."""
        if self.loop is None:
            return Paginator(site.fetch, url, **options)
        return AsyncPaginator(site.fetch_async, url, **options)

    def next(self, paginator):
        """The next page, or `END` when the iteration is over."""
        if self.loop is None:
            return next(paginator, END)

        async def step():
            try:
                return await paginator.__anext__()
            except StopAsyncIteration:
                return END

        return self.loop.run_until_complete(step())

    def pages(self, paginator):
        """All the pages that are left."""
        if self.loop is None:
            return list(paginator)

        async def collect():
            return [page async for page in paginator]

        return self.loop.run_until_complete(collect())

    def pending_tasks(self):
        """The background work that is running in the asynchronous flavour."""
        return set() if self.loop is None else {task for task in asyncio.all_tasks(self.loop) if not task.done()}


@pytest.fixture(params=["sync", "async"])
def driver(request):
    driver = Driver(request.param)
    yield driver
    driver.close()


class FakeClock:
    """Stands in for the clock and the sleep functions of the pagination module, so that no test waits."""

    def __init__(self):
        self.now = 5000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    async def sleep_async(self, seconds):
        self.sleep(seconds)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(pagination, "_monotonic", fake.monotonic)
    monkeypatch.setattr(pagination, "_sleep", fake.sleep)
    monkeypatch.setattr(pagination, "_async_sleep", fake.sleep_async)
    return fake


def make_page(url, body="", status=200, headers=None, history=None):
    """A `Response` as a session returns it."""
    return Response(
        url=url,
        content=body,
        status=status,
        reason="",
        cookies={},
        headers=headers or {},
        request_headers={},
        history=history,
        _log=False,
    )


async def within(awaitable, seconds=10):
    """The result of `awaitable`. A test that would wait for ever fails instead."""
    return await asyncio.wait_for(awaitable, seconds)


def origin_of(url):
    parts = urlsplit(url)
    return parts.scheme, parts.hostname, parts.port or {"http": 80, "https": 443}[parts.scheme]


def html(text, *links):
    """A page with a text that makes its content unique and with its links, given as (href, label) pairs."""
    anchors = "".join(f'<a href="{href}">{label}</a>' for href, label in links)
    return f"<html><body><h1>{text}</h1>{anchors}</body></html>"


def chain(count):
    """The pages `/list?page=1` to `/list?page=<count>`, each with a "Next" link to the following one."""
    pages = {}
    for number in range(1, count + 1):
        links = [(f"/list?page={number + 1}", "Next")] if number < count else []
        pages[f"/list?page={number}"] = html(f"Page {number}", *links)
    return pages


def endless(path):
    """A listing that never ends: every page links to the next one."""
    number = int(path.rpartition("=")[2])
    return html(f"Page {number}", (f"/list?page={number + 1}", "Next"))


def first_link(page):
    """A `next_url` function: the first link of the page, whatever its label."""
    return page.css("a::attr(href)").get()


class FakeSite:
    """A website kept in a dictionary, with the two functions that stand in for a session's `get()`.

    `pages` maps a path (with its query string) to the answer of the site: the HTML of the page, a
    ``(status, html)`` or ``(status, html, headers)`` tuple, a ready `Response`, or an exception to raise.
    `fallback` answers every other path of the site. Each request is recorded, and a request that the site
    cannot answer (another website, for instance) fails the test.
    """

    def __init__(self, pages=None, fallback=None, origin=ORIGIN):
        self.pages = dict(pages or {})
        self.fallback = fallback
        self.origin = origin
        self.requests = []  # The (url, options) of every request, in order
        self.on_request = None  # Called with the URL of every request, before the answer

    @property
    def urls(self):
        return [url for url, _ in self.requests]

    @property
    def paths(self):
        """What follows the origin in the requested URLs, as it was requested."""
        return [url[len(self.origin) :] for url in self.urls]

    def _answer(self, url, options):
        self.requests.append((url, options))
        if len(self.requests) > 200:
            raise AssertionError("The traversal does not end")
        if self.on_request is not None:
            self.on_request(url)
        parts = urlsplit(url)
        path = url[url.index(parts.netloc) + len(parts.netloc) :]
        if origin_of(url) != origin_of(self.origin) or not path.startswith("/"):
            raise AssertionError(f"Unexpected request for {url}")
        if path not in self.pages and self.fallback is None:
            raise AssertionError(f"Unexpected request for {url}")

        answer = self.pages[path] if path in self.pages else self.fallback(path)
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, Response):
            return answer
        if isinstance(answer, tuple):
            status, body, *headers = answer
            return make_page(url, body, status, *headers)
        return make_page(url, answer)

    def fetch(self, url, **options):
        return self._answer(url, options)

    async def fetch_async(self, url, **options):
        return self._answer(url, options)


class Abort(BaseException):
    """An interruption that is not an `Exception`, like a keyboard interrupt or a cancellation."""


async def async_next_url(page):
    return None


class AsyncCallable:
    async def __call__(self, page):
        return None


class SyncCallable:
    def __call__(self, page):
        return first_link(page)

    def method(self, page):
        return first_link(page)


VALID_START_URLS = [
    "http://shop.example/list",
    "https://shop.example/list?page=1",
    "HTTPS://SHOP.EXAMPLE:443/list",
    "https://shop.example",
    "https://shop.example:8443/list#results",
    "https://shop.example:/list",
    "https://shop.example:65535/list",
    "https://shop.example:000443/list",
    "http://127.0.0.1:8000/list",
    "http://[::1]:8000/list",
    "https://bücher.example/liste?seite=1",
    "https://shop.example/list?q=two%20words&tag=a&tag=b",
]

INVALID_START_URLS = [
    "",
    "shop.example/list",
    "/list?page=1",
    "//shop.example/list",
    "ftp://shop.example/list",
    "file:///etc/passwd",
    "javascript:alert(1)",
    "data:text/html,<a>",
    "http://",
    "http:///list",
    "https:shop.example/list",
    "https://:443/list",
    "https://user:secret@shop.example/list",
    "https://user@shop.example/list",
    "https://@shop.example/list",
    "https://shop.example@evil.example/list",
    "https://shop.example%2f@evil.example/list",
    "https://shop.example:99999/list",
    "https://shop.example:65536/list",
    "https://shop.example:port/list",
    "https://shop.example:80:80/list",
    "https://shop.example:-1/list",
    "https://shop.example:８０/list",
    "https://[::1/list",
    "https://[zz::1]/list",
    "https://[1:2:3]/list",
    "https://[::1::2]/list",
    "https://[12345::1]/list",
    "https://[.]/list",
    "https://[::1%25eth0]/list",
    "https://[shop.example]/list",
    "https://sh[op.example/list",
    "https://%73hop.example/list",
    "https://shop,example/list",
    "https://shop.exam ple/list",
    "https://shop.example/a list",
    "https://shop.example/list?q=two words",
    " https://shop.example/list",
    "https://shop.example/list ",
    "https://shop.example/li\tst",
    "https://shop.example/li\nst",
    "https://shop.example/li\rst",
    "https://shop.example/li\fst",
    "https://shop.example/li\vst",
    "ht\ntps://shop.example/list",
    "https://shop.example/\x00",
    "https://shop.example/\x1f",
    "https://shop.example/\x7f",
    "https://shop.example\\@evil.example/list",
    "https://shop.example/a\\b",
    "https:\\\\shop.example\\list",
]


class TestConfiguration:
    """Everything a caller configures is checked when the paginator is created, before any request."""

    @pytest.mark.parametrize("url", VALID_START_URLS)
    def test_http_and_https_urls_can_start_a_traversal(self, driver, url):
        site = FakeSite()
        paginator = driver.paginate(site, url)
        assert paginator.stop_reason is None
        assert site.requests == []

    @pytest.mark.parametrize(
        "url,requested",
        [
            ("https://shop.example/list?page=1", "https://shop.example/list?page=1"),
            ("https://shop.example/list?page=1#results", "https://shop.example/list?page=1"),
            ("https://shop.example/list#", "https://shop.example/list"),
            ("https://shop.example/list?", "https://shop.example/list?"),
            ("HTTPS://SHOP.EXAMPLE:443/List?Page=1", "HTTPS://SHOP.EXAMPLE:443/List?Page=1"),
            ("https://shop.example", "https://shop.example/"),
            ("https://shop.example#results", "https://shop.example/"),
            ("https://shop.example?page=1", "https://shop.example/?page=1"),
            ("https://shop.example?next=@evil.example/", "https://shop.example/?next=@evil.example/"),
            ("https://shop.example#@evil.example/", "https://shop.example/"),
            ("https://shop.example/a/../list?b=2&a=1&a=3", "https://shop.example/a/../list?b=2&a=1&a=3"),
        ],
    )
    def test_the_start_url_is_requested_as_written_without_its_fragment(self, driver, url, requested):
        """Nothing is rewritten, except that the fragment is left out and an empty path is written as "/"."""
        site = FakeSite(fallback=lambda path: html("The only page"))
        paginator = driver.paginate(site, url)
        assert len(driver.pages(paginator)) == 1
        assert site.urls == [requested]
        assert paginator.stop_reason == "no_next_page"

    @pytest.mark.parametrize("url", INVALID_START_URLS)
    def test_a_start_url_that_must_not_be_requested_is_refused(self, driver, url):
        site = FakeSite()
        with pytest.raises(ValueError, match="cannot start from this URL"):
            driver.paginate(site, url)
        assert site.requests == []

    @pytest.mark.parametrize("url", [None, 5, b"https://shop.example/list", ["https://shop.example/list"]])
    def test_the_start_url_must_be_a_string(self, driver, url):
        site = FakeSite()
        with pytest.raises(TypeError, match="must be a string"):
            driver.paginate(site, url)
        assert site.requests == []

    def test_the_error_for_a_url_with_credentials_does_not_repeat_them(self, driver):
        with pytest.raises(ValueError) as caught:
            driver.paginate(FakeSite(), "https://user:secret@shop.example/list")
        assert "credentials" in str(caught.value)
        assert "secret" not in str(caught.value)

    @pytest.mark.parametrize("page_limit", [1, 2, 10, 10**6])
    def test_a_positive_integer_is_a_page_limit(self, driver, page_limit):
        driver.paginate(FakeSite(), page_limit=page_limit)

    @pytest.mark.parametrize("page_limit", [0, -1, -100])
    def test_a_page_limit_below_one_is_refused(self, driver, page_limit):
        site = FakeSite()
        with pytest.raises(ValueError, match="page_limit must be at least 1"):
            driver.paginate(site, page_limit=page_limit)
        assert site.requests == []

    @pytest.mark.parametrize("page_limit", [None, 2.0, 10.5, float("inf"), "10", True, False, [3]])
    def test_a_page_limit_that_is_not_an_integer_is_refused(self, driver, page_limit):
        site = FakeSite()
        with pytest.raises(TypeError, match="page_limit must be an integer"):
            driver.paginate(site, page_limit=page_limit)
        assert site.requests == []

    @pytest.mark.parametrize("page_delay", [0, 0.0, 1, 2.5, 3600])
    def test_a_finite_delay_that_is_not_negative_is_accepted(self, driver, page_delay):
        driver.paginate(FakeSite(), page_delay=page_delay)

    @pytest.mark.parametrize(
        "page_delay",
        [-1, -0.001, float("nan"), float("inf"), float("-inf"), pytest.param(10**400, id="10**400")],
    )
    def test_a_negative_or_unbounded_delay_is_refused(self, driver, page_delay):
        site = FakeSite()
        with pytest.raises(ValueError, match="page_delay must be a finite number"):
            driver.paginate(site, page_delay=page_delay)
        assert site.requests == []

    @pytest.mark.parametrize("page_delay", [None, "1", True, [1], 1j])
    def test_a_delay_that_is_not_a_number_is_refused(self, driver, page_delay):
        site = FakeSite()
        with pytest.raises(TypeError, match="page_delay must be a number"):
            driver.paginate(site, page_delay=page_delay)
        assert site.requests == []

    @pytest.mark.parametrize(
        "next_url", [first_link, lambda page: None, SyncCallable(), SyncCallable().method, partial(first_link)]
    )
    def test_a_regular_callable_is_a_next_url_function(self, driver, next_url):
        driver.paginate(FakeSite(), next_url=next_url)

    @pytest.mark.parametrize("next_url", [5, "a.next", ["a.next"]])
    def test_a_next_url_that_is_not_callable_is_refused(self, driver, next_url):
        site = FakeSite()
        with pytest.raises(TypeError, match="next_url must be a function or None"):
            driver.paginate(site, next_url=next_url)
        assert site.requests == []

    @pytest.mark.parametrize("next_url", [async_next_url, partial(async_next_url), AsyncCallable()])
    def test_an_asynchronous_next_url_function_is_refused(self, driver, next_url):
        """In this version the function is a regular one for asynchronous sessions too."""
        site = FakeSite()
        with pytest.raises(TypeError, match="asynchronous callbacks are not supported"):
            driver.paginate(site, next_url=next_url)
        assert site.requests == []

    @pytest.mark.parametrize("value", [None, 0, 1, "no", "yes"])
    def test_duplicate_detection_is_switched_with_a_boolean_only(self, driver, value):
        site = FakeSite()
        with pytest.raises(TypeError, match="detect_duplicate_content must be True or False"):
            driver.paginate(site, detect_duplicate_content=value)
        assert site.requests == []


class TestLazyIteration:
    def test_nothing_is_requested_before_the_iteration_starts(self, driver):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site)
        assert site.requests == []
        assert paginator.stop_reason is None
        assert paginator.last_response is None

    def test_each_step_requests_exactly_one_page(self, driver):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site)

        for number in (1, 2, 3):
            page = driver.next(paginator)
            assert page.url == f"{ORIGIN}/list?page={number}"
            assert site.paths == [f"/list?page={n}" for n in range(1, number + 1)]
            assert paginator.last_response is page
            assert paginator.stop_reason is None

        assert driver.next(paginator) is END
        assert len(site.requests) == 3
        assert paginator.stop_reason == "no_next_page"

    def test_the_whole_listing_is_handed_over_in_order(self, driver):
        site = FakeSite(chain(4))
        paginator = driver.paginate(site)
        pages = driver.pages(paginator)
        assert [page.url for page in pages] == [f"{ORIGIN}/list?page={n}" for n in (1, 2, 3, 4)]
        assert [page.css("h1::text").get() for page in pages] == ["Page 1", "Page 2", "Page 3", "Page 4"]
        assert paginator.stop_reason == "no_next_page"
        assert paginator.last_response is pages[-1]

    def test_paginators_are_their_own_iterators(self):
        site = FakeSite(chain(1))
        sync_paginator = Paginator(site.fetch, START)
        assert iter(sync_paginator) is sync_paginator
        assert isinstance(sync_paginator, Iterator)
        assert not isinstance(sync_paginator, AsyncIterator)

        async_paginator = AsyncPaginator(site.fetch_async, START)
        assert async_paginator.__aiter__() is async_paginator
        assert isinstance(async_paginator, AsyncIterator)
        assert not isinstance(async_paginator, Iterator)
        assert site.requests == []

    def test_earlier_pages_are_not_kept(self, driver):
        """Only the last response is held, so a long listing does not pile up in memory."""
        site = FakeSite(fallback=endless)
        paginator = driver.paginate(site, page_limit=50)
        earlier = []
        for _ in range(40):
            earlier.append(weakref.ref(driver.next(paginator)))

        gc.collect()
        alive = [reference() for reference in earlier if reference() is not None]
        assert len(alive) == 1
        assert alive[0] is paginator.last_response
        assert not hasattr(paginator, "__dict__")


class TestPageLimit:
    def test_ten_pages_are_requested_by_default(self, driver):
        site = FakeSite(fallback=endless)
        paginator = driver.paginate(site)
        pages = driver.pages(paginator)
        assert len(pages) == 10
        assert site.paths == [f"/list?page={n}" for n in range(1, 11)]
        assert paginator.stop_reason == "page_limit"
        assert paginator.last_response is pages[-1]

    @pytest.mark.parametrize("page_limit", [1, 2, 5, 37])
    def test_a_custom_limit_bounds_the_requests(self, driver, page_limit):
        site = FakeSite(fallback=endless)
        paginator = driver.paginate(site, page_limit=page_limit)
        assert len(driver.pages(paginator)) == page_limit
        assert len(site.requests) == page_limit
        assert paginator.stop_reason == "page_limit"

    def test_a_listing_shorter_than_the_limit_ends_on_its_last_page(self, driver):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, page_limit=10)
        assert len(driver.pages(paginator)) == 3
        assert len(site.requests) == 3
        assert paginator.stop_reason == "no_next_page"

    def test_the_next_url_function_is_not_asked_once_the_limit_is_reached(self, driver):
        """Reaching the limit ends the traversal without looking whether more pages exist."""
        asked = []

        def next_url(page):
            asked.append(page.url)
            return first_link(page)

        site = FakeSite(fallback=endless)
        paginator = driver.paginate(site, page_limit=3, next_url=next_url)
        assert len(driver.pages(paginator)) == 3
        assert asked == [f"{ORIGIN}/list?page=1", f"{ORIGIN}/list?page=2"]
        assert paginator.stop_reason == "page_limit"

    def test_the_default_detection_is_not_run_once_the_limit_is_reached(self, driver, monkeypatch):
        searched = []
        detect = Response.next_page_url

        def counting(page):
            searched.append(page.url)
            return detect(page)

        monkeypatch.setattr(Response, "next_page_url", counting)
        site = FakeSite(fallback=endless)
        paginator = driver.paginate(site, page_limit=3)
        assert len(driver.pages(paginator)) == 3
        assert searched == [f"{ORIGIN}/list?page=1", f"{ORIGIN}/list?page=2"]

    def test_the_limit_is_the_reason_even_when_the_listing_ends_on_that_very_page(self, driver):
        """`page_limit` says that the limit was reached, not that another page exists."""
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, page_limit=3)
        pages = driver.pages(paginator)
        assert len(pages) == 3
        assert pages[-1].next_page_url() is None
        assert paginator.stop_reason == "page_limit"

    def test_a_finished_traversal_requests_nothing_more(self, driver):
        site = FakeSite(fallback=endless)
        paginator = driver.paginate(site, page_limit=2)
        driver.pages(paginator)
        for _ in range(3):
            assert driver.next(paginator) is END
        assert driver.pages(paginator) == []
        assert len(site.requests) == 2
        assert paginator.stop_reason == "page_limit"


class TestNextPage:
    def test_response_next_page_url_decides_by_default(self, driver):
        site = FakeSite(
            {
                "/list?page=1": '<html><head><link rel="next" href="/list?page=2"></head><body>One</body></html>',
                "/list?page=2": html("Two", ("/about", "About us"), ("/list?page=3", "Next page")),
                "/list?page=3": html("Three", ("/list?page=2", "Previous"), ("/item/7", "A product")),
            }
        )
        paginator = driver.paginate(site)
        pages = driver.pages(paginator)
        assert site.paths == ["/list?page=1", "/list?page=2", "/list?page=3"]
        assert [page.next_page_url() for page in pages] == [f"{ORIGIN}/list?page=2", f"{ORIGIN}/list?page=3", None]
        assert paginator.stop_reason == "no_next_page"

    def test_the_next_url_function_gets_the_pages_that_were_handed_over(self, driver):
        asked = []

        def next_url(page):
            asked.append(page)
            return first_link(page)

        site = FakeSite(chain(3))
        paginator = driver.paginate(site, next_url=next_url)
        pages = driver.pages(paginator)
        assert len(asked) == len(pages) == 3
        assert all(given is page for given, page in zip(asked, pages))
        assert paginator.stop_reason == "no_next_page"

    def test_the_next_url_function_replaces_the_default_detection(self, driver):
        site = FakeSite(
            {
                "/list?page=1": html("One", ("/promo?slide=2", "Next"), ("/list?page=2", "More results")),
                "/list?page=2": html("Two", ("/promo?slide=2", "Next")),
                "/promo?slide=2": html("A promotion"),
            }
        )
        paginator = driver.paginate(site, next_url=lambda page: page.css('a[href^="/list"]::attr(href)').get())
        driver.pages(paginator)
        assert site.paths == ["/list?page=1", "/list?page=2"]
        assert paginator.stop_reason == "no_next_page"

    @pytest.mark.parametrize(
        "result,expected",
        [
            ("?page=2", "/catalog/list?page=2"),
            ("list?page=2", "/catalog/list?page=2"),
            ("./list?page=2", "/catalog/list?page=2"),
            ("page/2", "/catalog/page/2"),
            ("/search/2", "/search/2"),
            ("../archive?page=2", "/archive?page=2"),
            ("//shop.example/other?page=2", "/other?page=2"),
            ("https://shop.example/absolute?page=2", "/absolute?page=2"),
            ("https://shop.example:443/port?page=2", ":443/port?page=2"),
            ("  /search/2\n", "/search/2"),
            ("\t\r\n\f /search/2 \f\n\r\t", "/search/2"),
            ("/search/2\u00a0", "/search/2\u00a0"),  # Only the whitespace HTML allows around a URL is removed
            ("/search/2#results", "/search/2"),
            ("/search/2#", "/search/2"),
            ("https://shop.example?page=2", "/?page=2"),  # An empty path is requested as "/"
            ("https://shop.example?next=@evil.example/", "/?next=@evil.example/"),
            ("/@evil.example/list", "/@evil.example/list"),
            ("https:list?page=2", "/catalog/list?page=2"),
            ("?page=2&sort=price&sort=date", "/catalog/list?page=2&sort=price&sort=date"),
        ],
    )
    def test_a_result_is_resolved_against_the_url_of_the_current_page(self, driver, result, expected):
        site = FakeSite(fallback=lambda path: html(f"The page {path}"))
        paginator = driver.paginate(site, ORIGIN + "/catalog/list?page=1", next_url=lambda page: result, page_limit=2)
        assert len(driver.pages(paginator)) == 2
        assert site.paths == ["/catalog/list?page=1", expected]

    def test_a_relative_result_follows_the_page_it_was_found_on(self, driver):
        """The base of a relative URL is the page that holds the link, not the first page."""
        results = iter(["/b/list?page=2", "?page=3", "../c/list?page=4"])
        site = FakeSite(fallback=lambda path: html(f"The page {path}"))
        paginator = driver.paginate(site, ORIGIN + "/a/list", next_url=lambda page: next(results, None))
        driver.pages(paginator)
        assert site.paths == ["/a/list", "/b/list?page=2", "/b/list?page=3", "/c/list?page=4"]
        assert paginator.stop_reason == "no_next_page"

    @pytest.mark.parametrize("result", [None, "", "   ", "\n\t "])
    def test_no_result_means_no_next_page(self, driver, result):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, next_url=lambda page: result)
        pages = driver.pages(paginator)
        assert len(pages) == 1
        assert len(site.requests) == 1
        assert paginator.stop_reason == "no_next_page"
        assert paginator.last_response is pages[0]

    @pytest.mark.parametrize(
        "result",
        [
            7,
            True,
            b"/list?page=2",
            ["/list?page=2"],
            {"href": "/list?page=2"},
            "javascript:void(0)",
            "mailto:sales@shop.example",
            "tel:+15550100",
            "data:text/html,page",
            "ftp://shop.example/list?page=2",
            "https://user:secret@shop.example/list?page=2",
            "https://user@shop.example/list?page=2",
            "https://shop.example:99999/list?page=2",
            "https://shop.example:port/list?page=2",
            "https://[::1/list?page=2",
            "https://%73hop.example/list?page=2",
            "/list?q=two words&page=2",
            "/li\tst?page=2",
            "/list?page=2\x00",
            "/list\\2",
            "\\\\evil.example/list?page=2",
            "https:\\\\evil.example\\list",
            "/\\evil.example/list",
        ],
    )
    def test_a_result_that_cannot_be_requested_ends_the_traversal(self, driver, result):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, next_url=lambda page: result)
        pages = driver.pages(paginator)
        assert len(pages) == 1
        assert site.paths == ["/list?page=1"]
        assert paginator.stop_reason == "invalid_next_url"
        assert paginator.last_response is pages[0]

    @pytest.mark.parametrize(
        "result",
        [
            "https://evil.example/list?page=2",
            "http://shop.example/list?page=2",
            "https://shop.example:8443/list?page=2",
            "https://www.shop.example/list?page=2",
            "https://shop.example./list?page=2",
            "https://shop.example.evil.example/list?page=2",
            "https://evil.example/https://shop.example/list?page=2",
            "//evil.example/list?page=2",
            "https://[::1]/list?page=2",
            "https://203.0.113.9/list?page=2",
        ],
    )
    def test_a_result_on_another_origin_ends_the_traversal(self, driver, result):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, next_url=lambda page: result)
        pages = driver.pages(paginator)
        assert len(pages) == 1
        assert site.paths == ["/list?page=1"]
        assert paginator.stop_reason == "cross_origin"
        assert paginator.last_response is pages[0]

    @pytest.mark.parametrize(
        "result,requested",
        [
            ("https://bücher.example/liste?seite=2", "/liste?seite=2"),
            ("HTTPS://bücher.example:443/liste?seite=2", ":443/liste?seite=2"),
            ("//bücher.example/liste?seite=2", "/liste?seite=2"),
            ("?seite=2", "/liste?seite=2"),
        ],
    )
    def test_an_international_host_name_can_be_paginated(self, driver, result, requested):
        origin = "https://bücher.example"
        site = FakeSite(fallback=lambda path: html(f"Die Seite {path}"), origin=origin)
        paginator = driver.paginate(site, origin + "/liste?seite=1", next_url=lambda page: result, page_limit=2)
        assert len(driver.pages(paginator)) == 2
        assert [url.partition("://")[2][len("bücher.example") :] for url in site.urls] == ["/liste?seite=1", requested]
        assert paginator.stop_reason == "page_limit"

    @pytest.mark.parametrize(
        "result",
        [
            "https://BÜCHER.example/liste?seite=2",
            "https://Bücher.example/liste?seite=2",
            "https://bücher.EXAMPLE/liste?seite=2",
            "https://bu\u0308cher.example/liste?seite=2",  # The letter "u" and a combining diaeresis
            "https://xn--bcher-kva.example/liste?seite=2",
            "https://bucher.example/liste?seite=2",
        ],
    )
    def test_an_international_host_name_is_compared_as_written(self, driver, result):
        """Beyond ASCII, no other spelling of a host name is taken for the same host."""
        origin = "https://bücher.example"
        site = FakeSite(fallback=lambda path: html(f"Die Seite {path}"), origin=origin)
        paginator = driver.paginate(site, origin + "/liste?seite=1", next_url=lambda page: result)
        assert len(driver.pages(paginator)) == 1
        assert site.paths == ["/liste?seite=1"]
        assert paginator.stop_reason == "cross_origin"

    def test_a_look_alike_of_an_ascii_host_name_is_another_origin(self, driver):
        """The Kelvin sign is lowercased to the letter "k", and is still not that letter in a host name."""
        assert "\u212a".lower() == "k"
        site = FakeSite(fallback=lambda path: html(f"The page {path}"), origin="https://kiwi.example")
        paginator = driver.paginate(
            site, "https://kiwi.example/list", next_url=lambda page: "https://\u212aiwi.example/list?page=2"
        )
        assert len(driver.pages(paginator)) == 1
        assert site.paths == ["/list"]
        assert paginator.stop_reason == "cross_origin"

    def test_a_coroutine_as_result_is_refused_and_closed(self, driver):
        """A function that returns a coroutine is not awaited, and no "never awaited" warning is left behind."""
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, next_url=lambda page: async_next_url(page))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert len(driver.pages(paginator)) == 1
            gc.collect()
        assert paginator.stop_reason == "invalid_next_url"
        assert [str(warning.message) for warning in caught if "never awaited" in str(warning.message)] == []


class TestLoops:
    @pytest.mark.parametrize("result", [START, "/list?page=1", "?page=1"])
    def test_a_link_to_the_page_itself_ends_the_traversal(self, driver, result):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, next_url=lambda page: result)
        pages = driver.pages(paginator)
        assert len(pages) == 1
        assert site.paths == ["/list?page=1"]
        assert paginator.stop_reason == "loop"
        assert paginator.last_response is pages[0]

    def test_two_pages_that_link_to_each_other_are_visited_once(self, driver):
        site = FakeSite(
            {
                "/list?page=1": html("One", ("/list?page=2", "Next")),
                "/list?page=2": html("Two", ("/list?page=1", "Next")),
            }
        )
        paginator = driver.paginate(site)
        assert len(driver.pages(paginator)) == 2
        assert site.paths == ["/list?page=1", "/list?page=2"]
        assert paginator.stop_reason == "loop"

    def test_a_longer_loop_is_left_before_a_page_is_requested_again(self, driver):
        site = FakeSite(
            {
                "/list?page=1": html("One", ("/list?page=2", "Next")),
                "/list?page=2": html("Two", ("/list?page=3", "Next")),
                "/list?page=3": html("Three", ("/list?page=4", "Next")),
                "/list?page=4": html("Four", ("/list?page=2", "Next")),
            }
        )
        paginator = driver.paginate(site, page_limit=50)
        assert len(driver.pages(paginator)) == 4
        assert site.paths == ["/list?page=1", "/list?page=2", "/list?page=3", "/list?page=4"]
        assert paginator.stop_reason == "loop"

    @pytest.mark.parametrize(
        "spelling",
        [
            "https://shop.example/list?page=1",
            "HTTPS://shop.example/list?page=1",
            "https://SHOP.Example/list?page=1",
            "https://shop.example:443/list?page=1",
            "https://shop.example:0443/list?page=1",
            "https://shop.example:/list?page=1",
            "https://shop.example/list?page=1#top",
            "//shop.example/list?page=1",
            "/list?page=1",
            "?page=1",
            "?page=1#",
        ],
    )
    def test_another_spelling_of_a_visited_url_is_the_same_page(self, driver, spelling):
        site = FakeSite(
            {
                "/list?page=1": html("One", ("/list?page=2", "Next")),
                "/list?page=2": html("Two", (spelling, "Next")),
            }
        )
        paginator = driver.paginate(site, next_url=lambda page: page.css("a::attr(href)").get())
        assert len(driver.pages(paginator)) == 2
        assert len(site.requests) == 2
        assert paginator.stop_reason == "loop"

    @pytest.mark.parametrize(
        "start,again",
        [
            ("https://shop.example", "https://shop.example/"),
            ("https://shop.example/", "https://shop.example"),
            ("https://shop.example/list", "/list?"),
            ("https://shop.example/list?", "/list"),
        ],
    )
    def test_an_empty_path_or_query_is_the_same_page(self, driver, start, again):
        site = FakeSite(fallback=lambda path: html(f"The page {path}"))
        paginator = driver.paginate(site, start, next_url=lambda page: again)
        assert len(driver.pages(paginator)) == 1
        assert len(site.requests) == 1
        assert paginator.stop_reason == "loop"

    @pytest.mark.parametrize(
        "other",
        [
            "/list?page=1&sort=price",  # The parameters in another order
            "/list?sort=price&page=1&page=1",  # A parameter repeated
            "/list?sort=price&sort=date&page=1",
            "/list?sort=price&page=1&",
            "/list?sort=price&page=01",
            "/list?sort=price&page=%31",  # Another percent-encoding
            "/list?sort=PRICE&page=1",
            "/list/?sort=price&page=1",  # A trailing slash
            "/LIST?sort=price&page=1",
            "/list;v=2?sort=price&page=1",
            "/list?sort=price&page=1&tag=b&tag=a",
        ],
    )
    def test_a_url_that_differs_in_path_or_query_is_another_page(self, driver, other):
        """The query string is compared as written, so pages that differ only there are not taken for one."""
        site = FakeSite(fallback=lambda path: html(f"The page {path}"))
        paginator = driver.paginate(site, ORIGIN + "/list?sort=price&page=1", next_url=lambda page: other, page_limit=2)
        pages = driver.pages(paginator)
        assert site.paths == ["/list?sort=price&page=1", other]
        assert [page.url for page in pages] == [ORIGIN + "/list?sort=price&page=1", ORIGIN + other]
        assert paginator.stop_reason == "page_limit"

    def test_the_order_of_repeated_parameters_is_kept_and_compared(self, driver):
        """`tag=a&tag=b` and `tag=b&tag=a` are two pages, each requested as written and only once."""
        site = FakeSite(
            {
                "/list?tag=a&tag=b": html("A then B", ("/list?tag=b&tag=a", "Next")),
                "/list?tag=b&tag=a": html("B then A", ("/list?tag=a&tag=b", "Next")),
            }
        )
        paginator = driver.paginate(site, ORIGIN + "/list?tag=a&tag=b")
        assert len(driver.pages(paginator)) == 2
        assert site.paths == ["/list?tag=a&tag=b", "/list?tag=b&tag=a"]
        assert paginator.stop_reason == "loop"

    def test_a_response_from_a_visited_url_is_a_loop(self, driver):
        """Should a response report a URL that was visited before, it is not taken for a new page."""
        site = FakeSite(
            {
                "/list?page=1": html("One", ("/list?page=2", "Next")),
                "/list?page=2": make_page(ORIGIN + "/list?page=1", html("One again", ("/list?page=3", "Next"))),
            }
        )
        paginator = driver.paginate(site)
        pages = driver.pages(paginator)
        assert len(pages) == 1
        assert site.paths == ["/list?page=1", "/list?page=2"]
        assert paginator.stop_reason == "loop"
        assert paginator.last_response.css("h1::text").get() == "One again"

    def test_the_url_a_response_reports_counts_as_visited(self, driver):
        """A client can spell a URL differently when it sends it; that spelling is not requested again either."""
        site = FakeSite(
            {
                "/list?q=café&page=1": html("One", ("/list?q=café&page=2", "Next")),
                "/list?q=café&page=2": make_page(
                    ORIGIN + "/list?q=caf%C3%A9&page=2", html("Two", ("/list?q=caf%C3%A9&page=2", "Next"))
                ),
            }
        )
        paginator = driver.paginate(site, ORIGIN + "/list?q=café&page=1", next_url=first_link)
        pages = driver.pages(paginator)
        assert [page.url for page in pages] == [ORIGIN + "/list?q=café&page=1", ORIGIN + "/list?q=caf%C3%A9&page=2"]
        assert site.paths == ["/list?q=café&page=1", "/list?q=café&page=2"]
        assert paginator.stop_reason == "loop"


class TestDuplicateContent:
    def site(self):
        """A listing that serves its last page again, whatever page number is asked for."""
        return FakeSite(
            {
                "/list?page=1": html("Page 1", ("/list?page=2", "Next")),
                "/list?page=2": html("Page 2", ("/list?page=3", "Next")),
            },
            fallback=lambda path: html("The last page"),
        )

    def test_a_page_with_the_content_of_an_earlier_page_ends_the_traversal(self, driver):
        site = self.site()
        results = iter(["/list?page=2", "/list?page=3", "/list?page=4", "/list?page=5"])
        paginator = driver.paginate(site, next_url=lambda page: next(results))
        pages = driver.pages(paginator)
        assert [page.url for page in pages] == [f"{ORIGIN}/list?page={n}" for n in (1, 2, 3)]
        assert site.paths == [f"/list?page={n}" for n in (1, 2, 3, 4)]
        assert paginator.stop_reason == "loop"
        assert paginator.last_response.url == ORIGIN + "/list?page=4"
        assert paginator.last_response.body == pages[-1].body

    def test_the_content_is_compared_with_every_earlier_page(self, driver):
        site = FakeSite(
            {
                "/list?page=1": html("First", ("/list?page=2", "Next")),
                "/list?page=2": html("Second", ("/list?page=3", "Next")),
                "/list?page=3": html("Third", ("/list?page=4", "Next")),
                "/list?page=4": html("First", ("/list?page=2", "Next")),
            }
        )
        paginator = driver.paginate(site)
        assert len(driver.pages(paginator)) == 3
        assert len(site.requests) == 4
        assert paginator.stop_reason == "loop"

    def test_the_check_can_be_switched_off(self, driver):
        site = self.site()
        results = iter([f"/list?page={n}" for n in range(2, 20)])
        paginator = driver.paginate(
            site, next_url=lambda page: next(results), detect_duplicate_content=False, page_limit=6
        )
        pages = driver.pages(paginator)
        assert len(pages) == 6
        assert len({page.body for page in pages}) == 3
        assert paginator.stop_reason == "page_limit"

    def test_content_that_differs_by_one_byte_is_another_page(self, driver):
        site = FakeSite(
            {
                "/list?page=1": html("Results.", ("/list?page=2", "Next")),
                "/list?page=2": html("Results!", ("/list?page=2", "Next")).replace("page=2", "page=3"),
                "/list?page=3": html("Results?"),
            }
        )
        paginator = driver.paginate(site)
        assert len(driver.pages(paginator)) == 3
        assert paginator.stop_reason == "no_next_page"

    def test_two_empty_pages_have_the_same_content(self, driver):
        site = FakeSite({"/list?page=1": "", "/list?page=2": ""})
        paginator = driver.paginate(site, next_url=lambda page: "/list?page=2")
        assert len(driver.pages(paginator)) == 1
        assert len(site.requests) == 2
        assert paginator.stop_reason == "loop"

    def test_only_a_short_digest_of_each_page_is_remembered(self, driver):
        site = FakeSite(fallback=lambda path: html("x" * 100_000 + path, ("/list?page=" + str(len(path)), "Next")))
        results = iter([f"/list?page={n}" for n in range(2, 20)])
        paginator = driver.paginate(site, next_url=lambda page: next(results), page_limit=8)
        assert len(driver.pages(paginator)) == 8
        digests = paginator._traversal._digests
        assert len(digests) == 8
        assert {type(digest) for digest in digests} == {bytes}
        assert {len(digest) for digest in digests} == {16}

    def test_nothing_is_remembered_when_the_check_is_off(self, driver):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, detect_duplicate_content=False)
        assert len(driver.pages(paginator)) == 3
        assert paginator._traversal._digests is None


class TestResponses:
    """A response is handed over only when it is a 2xx page from the origin of the listing."""

    @pytest.mark.parametrize("status", [199, 400, 401, 403, 404, 410, 418, 429, 451, 500, 502, 503, 504, 599])
    def test_an_error_page_is_not_handed_over_and_its_next_link_is_not_followed(self, driver, status):
        site = FakeSite(
            {
                "/list?page=1": html("One", ("/list?page=2", "Next")),
                "/list?page=2": (status, html("Something went wrong", ("/list?page=3", "Next"))),
                "/list?page=3": html("Three"),
            }
        )
        paginator = driver.paginate(site)
        pages = driver.pages(paginator)
        assert [page.url for page in pages] == [ORIGIN + "/list?page=1"]
        assert site.paths == ["/list?page=1", "/list?page=2"]
        assert paginator.stop_reason == "http_status"
        assert paginator.last_response.status == status
        assert paginator.last_response.next_page_url() == ORIGIN + "/list?page=3"

    @pytest.mark.parametrize("status", [403, 404, 500, 503])
    def test_an_error_on_the_first_page_ends_the_traversal_without_a_page(self, driver, status):
        site = FakeSite({"/list?page=1": (status, html("Not here", ("/list?page=2", "Next")))})
        paginator = driver.paginate(site)
        assert driver.pages(paginator) == []
        assert site.paths == ["/list?page=1"]
        assert paginator.stop_reason == "http_status"
        assert paginator.last_response.status == status

    @pytest.mark.parametrize("status", [200, 201, 202, 203, 206, 299])
    def test_every_2xx_page_is_handed_over(self, driver, status):
        site = FakeSite(
            {
                "/list?page=1": (status, html("One", ("/list?page=2", "Next"))),
                "/list?page=2": (status, html("Two")),
            }
        )
        paginator = driver.paginate(site)
        assert [page.status for page in driver.pages(paginator)] == [status, status]
        assert paginator.stop_reason == "no_next_page"

    def test_an_empty_2xx_page_is_handed_over(self, driver):
        site = FakeSite({"/list?page=1": (204, "")})
        paginator = driver.paginate(site)
        pages = driver.pages(paginator)
        assert [page.status for page in pages] == [204]
        assert paginator.stop_reason == "no_next_page"

    @pytest.mark.parametrize("status", [300, 301, 302, 303, 304, 305, 307, 308, 399])
    @pytest.mark.parametrize(
        "location", ["/list?page=3", "https://shop.example/list?page=3", "https://evil.example/collect", None]
    )
    def test_a_redirect_is_not_followed(self, driver, status, location):
        headers = {} if location is None else {"location": location}
        site = FakeSite(
            {
                "/list?page=1": html("One", ("/list?page=2", "Next")),
                "/list?page=2": (status, html("Moved", ("/list?page=3", "Next")), headers),
                "/list?page=3": html("Three"),
            }
        )
        paginator = driver.paginate(site)
        pages = driver.pages(paginator)
        assert [page.url for page in pages] == [ORIGIN + "/list?page=1"]
        assert site.paths == ["/list?page=1", "/list?page=2"]
        assert paginator.stop_reason == "redirect"
        assert paginator.last_response.status == status
        assert paginator.last_response.headers.get("location") == location

    def test_a_redirect_on_the_first_page_ends_the_traversal_without_a_page(self, driver):
        site = FakeSite({"/list?page=1": (301, "", {"location": "/list/?page=1"}), "/list/?page=1": html("One")})
        paginator = driver.paginate(site)
        assert driver.pages(paginator) == []
        assert site.paths == ["/list?page=1"]
        assert paginator.stop_reason == "redirect"
        assert paginator.last_response.headers["location"] == "/list/?page=1"

    def test_a_page_that_was_turned_down_is_not_searched_for_a_link(self, driver):
        asked = []

        def next_url(page):
            asked.append(page.status)
            return first_link(page)

        site = FakeSite(
            {
                "/list?page=1": html("One", ("/list?page=2", "Next")),
                "/list?page=2": (500, html("Broken", ("/list?page=3", "Next"))),
            }
        )
        paginator = driver.paginate(site, next_url=next_url)
        driver.pages(paginator)
        assert asked == [200]
        for _ in range(2):
            assert driver.next(paginator) is END
        assert asked == [200]
        assert len(site.requests) == 2

    @pytest.mark.parametrize(
        "url",
        [
            "https://evil.example/list?page=2",
            "http://shop.example/list?page=2",
            "https://shop.example:8443/list?page=2",
            "https://user:secret@shop.example/list?page=2",
            "about:blank",
            "",
            None,
        ],
    )
    def test_a_response_from_outside_the_origin_is_not_handed_over(self, driver, url):
        """Redirects are off, so this is not expected to happen; the origin of a response is checked anyway."""
        second = make_page(ORIGIN + "/list?page=2", html("Two", ("/list?page=3", "Next")))
        second.url = url  # What the response reports as the URL it came from
        site = FakeSite(
            {
                "/list?page=1": html("One", ("/list?page=2", "Next")),
                "/list?page=2": second,
                "/list?page=3": html("Three"),
            }
        )
        paginator = driver.paginate(site)
        pages = driver.pages(paginator)
        assert [page.url for page in pages] == [ORIGIN + "/list?page=1"]
        assert site.paths == ["/list?page=1", "/list?page=2"]
        assert paginator.stop_reason == "cross_origin"
        assert paginator.last_response is second

    def test_a_response_that_was_reached_through_a_redirect_is_not_handed_over(self, driver):
        """Redirects are off, so this is not expected to happen; a response with a history is turned down anyway."""
        redirect = make_page(ORIGIN + "/list?page=2", "", 302, {"location": "/list?page=20"})
        site = FakeSite(
            {
                "/list?page=1": html("One", ("/list?page=2", "Next")),
                "/list?page=2": make_page(
                    ORIGIN + "/list?page=20", html("Twenty", ("/list?page=21", "Next")), history=[redirect]
                ),
            }
        )
        paginator = driver.paginate(site)
        pages = driver.pages(paginator)
        assert [page.url for page in pages] == [ORIGIN + "/list?page=1"]
        assert site.paths == ["/list?page=1", "/list?page=2"]
        assert paginator.stop_reason == "redirect"
        assert paginator.last_response.url == ORIGIN + "/list?page=20"

    def test_the_origin_is_checked_before_the_status(self, driver):
        site = FakeSite({"/list?page=1": make_page("https://evil.example/list", html("Elsewhere"), 302)})
        paginator = driver.paginate(site)
        assert driver.pages(paginator) == []
        assert paginator.stop_reason == "cross_origin"

    @pytest.mark.parametrize(
        "reported",
        ["https://shop.example/list?page=2", "HTTPS://SHOP.EXAMPLE:443/list?page=2", "https://shop.example/x/y?page=2"],
    )
    def test_a_response_from_the_origin_is_handed_over_under_the_url_it_reports(self, driver, reported):
        site = FakeSite(
            {
                "/list?page=1": html("One", ("/list?page=2", "Next")),
                "/list?page=2": make_page(reported, html("Two")),
            }
        )
        paginator = driver.paginate(site)
        assert [page.url for page in driver.pages(paginator)] == [ORIGIN + "/list?page=1", reported]
        assert paginator.stop_reason == "no_next_page"


class TestErrors:
    """An exception ends the traversal for good and reaches the caller as it was raised."""

    @pytest.mark.parametrize("error", [ConnectionError("connection reset"), TimeoutError("timed out"), Abort()])
    def test_an_exception_of_the_session_is_raised_unchanged(self, driver, error):
        site = FakeSite(chain(3) | {"/list?page=2": error})
        paginator = driver.paginate(site)
        first = driver.next(paginator)
        with pytest.raises(type(error)) as caught:
            driver.next(paginator)

        assert caught.value is error
        assert paginator.stop_reason == "error"
        assert paginator.last_response is first
        assert site.paths == ["/list?page=1", "/list?page=2"]

    def test_an_exception_on_the_first_page_leaves_no_response(self, driver):
        error = ConnectionError("no route to host")
        site = FakeSite({"/list?page=1": error})
        paginator = driver.paginate(site)
        with pytest.raises(ConnectionError) as caught:
            driver.pages(paginator)
        assert caught.value is error
        assert paginator.stop_reason == "error"
        assert paginator.last_response is None

    @pytest.mark.parametrize("error", [ValueError("no pager on this page"), KeyError("href"), Abort()])
    def test_an_exception_of_the_next_url_function_is_raised_unchanged(self, driver, error):
        def next_url(page):
            raise error

        site = FakeSite(chain(3))
        paginator = driver.paginate(site, next_url=next_url)
        first = driver.next(paginator)
        with pytest.raises(type(error)) as caught:
            driver.next(paginator)

        assert caught.value is error
        assert paginator.stop_reason == "error"
        assert paginator.last_response is first
        assert site.paths == ["/list?page=1"]

    def test_an_exception_of_the_default_detection_is_raised_unchanged(self, driver, monkeypatch):
        error = RuntimeError("detector failure")

        def broken(page):
            raise error

        monkeypatch.setattr(Response, "next_page_url", broken)
        site = FakeSite(chain(3))
        paginator = driver.paginate(site)
        driver.next(paginator)
        with pytest.raises(RuntimeError) as caught:
            driver.next(paginator)
        assert caught.value is error
        assert paginator.stop_reason == "error"

    def test_a_stop_iteration_from_the_next_url_function_is_not_the_end_of_the_pages(self, driver):
        """An iterator that runs dry inside the function is a bug of the function, as it is in a generator."""
        results = iter(["/list?page=2"])
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, next_url=lambda page: next(results))
        assert driver.next(paginator).url == ORIGIN + "/list?page=1"
        assert driver.next(paginator).url == ORIGIN + "/list?page=2"
        with pytest.raises(RuntimeError, match="StopIteration") as caught:
            driver.next(paginator)

        assert isinstance(caught.value.__cause__, StopIteration)
        assert paginator.stop_reason == "error"
        assert driver.next(paginator) is END
        assert len(site.requests) == 2

    @pytest.mark.parametrize("error", [StopIteration("fetch"), StopAsyncIteration("fetch")])
    def test_a_stop_iteration_from_the_session_is_not_the_end_of_the_pages(self, driver, error):
        site = FakeSite({"/list?page=1": error})
        paginator = driver.paginate(site)
        if driver.mode == "sync" and isinstance(error, StopAsyncIteration):
            # It means nothing to a synchronous iterator, so it is raised like any other exception
            with pytest.raises(StopAsyncIteration) as caught:
                driver.next(paginator)
            assert caught.value is error
        else:
            with pytest.raises(RuntimeError) as caught:
                driver.next(paginator)
            assert caught.value.__cause__ is error

        assert paginator.stop_reason == "error"
        assert driver.next(paginator) is END
        assert len(site.requests) == 1

    def test_nothing_is_requested_after_an_exception(self, driver):
        site = FakeSite(chain(3) | {"/list?page=2": ConnectionError("connection reset")})
        paginator = driver.paginate(site)
        with pytest.raises(ConnectionError):
            driver.pages(paginator)

        site.pages["/list?page=2"] = html("Page 2 is back", ("/list?page=3", "Next"))
        for _ in range(3):
            assert driver.next(paginator) is END
        assert driver.pages(paginator) == []
        assert site.paths == ["/list?page=1", "/list?page=2"]
        assert paginator.stop_reason == "error"

    def test_a_reason_that_was_already_set_is_kept(self, driver):
        """An exception cannot follow a finished traversal, so `error` never replaces an earlier reason."""
        site = FakeSite(chain(1))
        paginator = driver.paginate(site)
        driver.pages(paginator)
        paginator._traversal.fail()
        assert paginator.stop_reason == "no_next_page"


class TestEarlyTermination:
    def test_leaving_the_loop_requests_nothing_more(self, driver):
        site = FakeSite(fallback=endless)
        paginator = driver.paginate(site, page_limit=50)
        for _ in range(3):
            driver.next(paginator)
        gc.collect()
        assert len(site.requests) == 3
        assert paginator.stop_reason is None
        assert driver.pending_tasks() == set()

    def test_a_break_inside_a_for_loop_stops_the_requests(self):
        site = FakeSite(fallback=endless)
        paginator = Paginator(site.fetch, START, page_limit=50)
        for page in paginator:
            if page.css("h1::text").get() == "Page 4":
                break
        assert site.paths == [f"/list?page={n}" for n in (1, 2, 3, 4)]
        assert paginator.stop_reason is None
        assert paginator.last_response is page

    @pytest.mark.asyncio
    async def test_a_break_inside_an_async_for_loop_stops_the_requests(self):
        site = FakeSite(fallback=endless)
        paginator = AsyncPaginator(site.fetch_async, START, page_limit=50)
        async for page in paginator:
            if page.css("h1::text").get() == "Page 4":
                break
        await asyncio.sleep(0)
        assert site.paths == [f"/list?page={n}" for n in (1, 2, 3, 4)]
        assert paginator.stop_reason is None
        assert paginator.last_response is page
        assert [task for task in asyncio.all_tasks() if task is not asyncio.current_task()] == []

    def test_a_paginator_that_is_never_iterated_requests_nothing(self, driver):
        site = FakeSite(fallback=endless)
        paginator = driver.paginate(site)
        del paginator
        gc.collect()
        assert site.requests == []

    def test_an_abandoned_traversal_can_be_taken_up_again(self, driver):
        site = FakeSite(chain(4))
        paginator = driver.paginate(site)
        assert driver.next(paginator).url == ORIGIN + "/list?page=1"
        assert paginator.stop_reason is None
        assert [page.url for page in driver.pages(paginator)] == [f"{ORIGIN}/list?page={n}" for n in (2, 3, 4)]
        assert paginator.stop_reason == "no_next_page"


class TestOverlappingSteps:
    """One step of a paginator runs at a time."""

    @pytest.mark.asyncio
    async def test_a_second_step_during_a_request_is_refused(self):
        requests = []
        entered = asyncio.Event()
        release = asyncio.Event()

        async def fetch(url, **options):
            requests.append(url)
            entered.set()
            await release.wait()
            return make_page(url, html(f"The page {url}", ("/list?page=" + str(len(requests) + 1), "Next")))

        paginator = AsyncPaginator(fetch, START)
        first = asyncio.ensure_future(paginator.__anext__())
        await within(entered.wait())
        for _ in range(3):
            with pytest.raises(RuntimeError, match="already fetching a page"):
                await within(paginator.__anext__())
        assert requests == [START]
        assert paginator.stop_reason is None

        release.set()
        page = await within(first)
        assert page.url == START
        assert (await within(paginator.__anext__())).url == ORIGIN + "/list?page=2"
        assert requests == [START, ORIGIN + "/list?page=2"]

    @pytest.mark.asyncio
    async def test_a_second_step_during_the_delay_is_refused(self, monkeypatch):
        sleeping = asyncio.Event()
        release = asyncio.Event()

        async def delay(seconds):
            sleeping.set()
            await release.wait()

        monkeypatch.setattr(pagination, "_async_sleep", delay)
        site = FakeSite(chain(3))
        paginator = AsyncPaginator(site.fetch_async, START)
        await within(paginator.__anext__())
        assert not sleeping.is_set()
        second = asyncio.ensure_future(paginator.__anext__())
        await within(sleeping.wait())
        with pytest.raises(RuntimeError, match="already fetching a page"):
            await within(paginator.__anext__())
        assert len(site.requests) == 1

        release.set()
        assert (await within(second)).url == ORIGIN + "/list?page=2"
        assert len(site.requests) == 2

    @pytest.mark.asyncio
    async def test_concurrent_consumers_never_request_two_pages_at_once(self):
        in_flight = 0
        most = 0
        requests = []

        async def fetch(url, **options):
            nonlocal in_flight, most
            requests.append(url)
            assert len(requests) <= 50, "The traversal does not end"
            in_flight += 1
            most = max(most, in_flight)
            await asyncio.sleep(0)
            in_flight -= 1
            return make_page(url, html(f"The page {url}", ("/list?page=" + str(len(requests) + 1), "Next")))

        paginator = AsyncPaginator(fetch, START, page_limit=5)

        async def consume():
            pages = []
            while True:
                try:
                    pages.append(await paginator.__anext__())
                except StopAsyncIteration:
                    return pages
                except RuntimeError:
                    await asyncio.sleep(0)

        results = await within(asyncio.gather(consume(), consume(), consume()))
        assert most == 1
        assert len(requests) == 5
        assert sorted(page.url for pages in results for page in pages) == sorted(requests)

    def test_a_second_thread_is_refused_while_a_page_is_being_fetched(self):
        entered, release = threading.Event(), threading.Event()
        requests, pages = [], []

        def fetch(url, **options):
            requests.append(url)
            entered.set()
            assert release.wait(10)
            return make_page(url, html(f"The page {url}", ("/list?page=" + str(len(requests) + 1), "Next")))

        paginator = Paginator(fetch, START)
        worker = threading.Thread(target=lambda: pages.append(next(paginator)), daemon=True)
        worker.start()
        try:
            assert entered.wait(10)
            for _ in range(3):
                with pytest.raises(RuntimeError, match="already fetching a page"):
                    next(paginator)
            assert requests == [START]
            assert paginator.stop_reason is None
        finally:
            release.set()
            worker.join(10)

        assert [page.url for page in pages] == [START]
        assert next(paginator).url == ORIGIN + "/list?page=2"
        assert requests == [START, ORIGIN + "/list?page=2"]

    def test_a_step_from_inside_the_next_url_function_is_refused(self):
        def next_url(page):
            return next(paginator).url

        site = FakeSite(chain(3))
        paginator = Paginator(site.fetch, START, next_url=next_url)
        next(paginator)
        with pytest.raises(RuntimeError, match="already fetching a page"):
            next(paginator)
        assert len(site.requests) == 1
        assert paginator.stop_reason == "error"
        assert next(paginator, END) is END


class TestPacing:
    """The delay is the least time between receiving a page and requesting the next one."""

    def test_the_first_page_is_requested_at_once(self, driver, clock):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, page_delay=30)
        driver.next(paginator)
        assert clock.sleeps == []

    def test_one_second_passes_between_two_pages_by_default(self, driver, clock):
        site = FakeSite(chain(3))
        driver.pages(driver.paginate(site))
        assert clock.sleeps == [1.0, 1.0]

    @pytest.mark.parametrize("page_delay", [0.25, 2, 7.5])
    def test_the_delay_is_waited_before_every_later_page(self, driver, clock, page_delay):
        site = FakeSite(chain(4))
        times = []
        site.on_request = lambda url: times.append(clock.now)
        driver.pages(driver.paginate(site, page_delay=page_delay))
        assert clock.sleeps == [page_delay] * 3
        assert [later - earlier for earlier, later in zip(times, times[1:])] == [page_delay] * 3

    def test_no_time_is_waited_without_a_delay(self, driver, clock):
        site = FakeSite(chain(4))
        driver.pages(driver.paginate(site, page_delay=0))
        assert clock.sleeps == []

    def test_the_time_the_caller_spends_on_a_page_counts(self, driver, clock):
        site = FakeSite(chain(4))
        paginator = driver.paginate(site, page_delay=2)
        driver.next(paginator)
        clock.now += 0.5  # The caller works on the first page for half a second
        driver.next(paginator)
        clock.now += 2  # ... and on the second page for the whole delay
        driver.next(paginator)
        clock.now += 60
        driver.next(paginator)
        assert clock.sleeps == [1.5]

    def test_the_delay_starts_when_a_page_is_received(self, driver, clock):
        """A slow request does not shorten the pause that follows it."""
        site = FakeSite(chain(3))

        def slow_request(url):
            clock.now += 4

        site.on_request = slow_request
        driver.pages(driver.paginate(site, page_delay=2))
        assert clock.sleeps == [2, 2]

    def test_nothing_is_waited_after_the_last_page(self, driver, clock):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, page_delay=5)
        driver.pages(paginator)
        assert paginator.stop_reason == "no_next_page"
        assert clock.sleeps == [5, 5]
        assert clock.now == 5010.0

    def test_nothing_is_waited_when_the_limit_is_reached(self, driver, clock):
        site = FakeSite(fallback=endless)
        paginator = driver.paginate(site, page_delay=5, page_limit=3)
        driver.pages(paginator)
        assert paginator.stop_reason == "page_limit"
        assert clock.sleeps == [5, 5]

    @pytest.mark.parametrize(
        "result,reason",
        [
            ("javascript:void(0)", "invalid_next_url"),
            ("https://evil.example/list?page=2", "cross_origin"),
            ("/list?page=1", "loop"),
        ],
    )
    def test_nothing_is_waited_for_a_url_that_is_not_requested(self, driver, clock, result, reason):
        site = FakeSite(chain(3))
        paginator = driver.paginate(site, page_delay=5, next_url=lambda page: result)
        driver.pages(paginator)
        assert paginator.stop_reason == reason
        assert clock.sleeps == []

    def test_only_the_time_that_is_left_is_computed_from_the_clock(self):
        step = pagination._Step("https://shop.example/", {}, 5003.5)
        assert step.wait(5000.0) == 3.5
        assert step.wait(5003.5) == 0.0
        assert step.wait(9000.0) == 0.0


class TestCancellation:
    """Cancelling the task that iterates ends the traversal and leaves nothing running."""

    @pytest.mark.asyncio
    async def test_a_cancellation_during_the_delay_ends_the_traversal(self, monkeypatch):
        sleeping = asyncio.Event()

        async def delay(seconds):
            sleeping.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(pagination, "_async_sleep", delay)
        site = FakeSite(chain(3))
        paginator = AsyncPaginator(site.fetch_async, START, page_delay=30)
        pages = []

        async def consume():
            async for page in paginator:
                pages.append(page)

        task = asyncio.ensure_future(consume())
        await within(sleeping.wait())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await within(task)

        assert [page.url for page in pages] == [START]
        assert site.paths == ["/list?page=1"]
        assert paginator.stop_reason == "error"
        assert paginator.last_response is pages[0]
        with pytest.raises(StopAsyncIteration):
            await paginator.__anext__()
        assert site.paths == ["/list?page=1"]
        assert [task for task in asyncio.all_tasks() if task is not asyncio.current_task()] == []

    @pytest.mark.asyncio
    async def test_a_cancellation_during_a_request_ends_the_traversal(self):
        requests = []
        in_flight = asyncio.Event()
        cancelled = []

        async def fetch(url, **options):
            requests.append(url)
            if len(requests) == 2:
                in_flight.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(url)
                    raise
            return make_page(url, html("Page 1", ("/list?page=2", "Next")))

        paginator = AsyncPaginator(fetch, START, page_delay=0)
        pages = []

        async def consume():
            async for page in paginator:
                pages.append(page)

        task = asyncio.ensure_future(consume())
        await within(in_flight.wait())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await within(task)

        assert [page.url for page in pages] == [START]
        assert requests == [START, ORIGIN + "/list?page=2"]
        assert cancelled == [ORIGIN + "/list?page=2"]
        assert paginator.stop_reason == "error"
        assert paginator.last_response is pages[0]
        with pytest.raises(StopAsyncIteration):
            await paginator.__anext__()
        assert len(requests) == 2

    @pytest.mark.asyncio
    async def test_a_timeout_around_a_step_ends_the_traversal(self):
        requests = []

        async def fetch(url, **options):
            requests.append(url)
            await asyncio.Event().wait()

        paginator = AsyncPaginator(fetch, START)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(paginator.__anext__(), timeout=0.01)

        assert paginator.stop_reason == "error"
        assert paginator.last_response is None
        with pytest.raises(StopAsyncIteration):
            await paginator.__anext__()
        assert requests == [START]


class TestRequestOptions:
    """The traversal passes the options it was given: one set for the first page, one for the later pages."""

    def test_the_first_page_and_the_later_pages_have_their_own_options(self, driver):
        site = FakeSite(chain(3))
        first = {"params": {"page": 1}, "headers": {"X-Token": "t"}, "follow_redirects": False}
        later = {"headers": {"X-Token": "t"}, "follow_redirects": False}
        driver.pages(driver.paginate(site, first_options=first, next_options=later))
        assert [options for _, options in site.requests] == [first, later, later]

    def test_no_options_are_sent_when_none_are_given(self, driver):
        site = FakeSite(chain(2))
        driver.pages(driver.paginate(site))
        assert [options for _, options in site.requests] == [{}, {}]

    def test_every_request_gets_its_own_copy_of_the_options(self, driver):
        site = FakeSite(chain(3))
        later = {"timeout": 5}
        paginator = driver.paginate(site, first_options={"timeout": 5}, next_options=later)
        driver.next(paginator)
        later["timeout"] = 99  # The caller's dictionary is not the traversal's
        driver.next(paginator)
        site.requests[1][1]["timeout"] = 77  # ... and neither is the one a request received
        driver.next(paginator)
        assert [options for _, options in site.requests] == [{"timeout": 5}, {"timeout": 77}, {"timeout": 5}]
        assert later == {"timeout": 99}
