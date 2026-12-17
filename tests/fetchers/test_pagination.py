"""Tests for automatic pagination: the rules of a traversal, and `paginate()` of the static sessions."""

import asyncio
import gc
import threading
import time
import warnings
import weakref
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest
from curl_cffi.curl import CurlError

from scrapling.engines.static import FetcherSession
from scrapling.engines.toolbelt import ProxyRotator, pagination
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


class ParamSite(FakeSite):
    """A `FakeSite` behind a client that adds `params` to the URL it requests, as `get()` of a session does.

    `defaults` are parameters such a client adds to every request, whatever the request brings along itself.
    A page is looked up, recorded and answered under the URL that is requested in the end.
    """

    def __init__(self, pages=None, defaults=None):
        super().__init__(pages)
        self.defaults = defaults

    def _answer(self, url, options):
        for params in (self.defaults, options.get("params")):
            pairs = params.items() if isinstance(params, dict) else params or ()
            for name, value in pairs:
                for item in value if isinstance(value, list) else [value]:
                    url += f"{'&' if '?' in url else '?'}{name}={item}"
        return super()._answer(url, options)


class TestFirstPageParams:
    """`params` are added to the URL of the first request, so the URL as it is written is not the URL requested.

    The first page counts as visited under the URL that was requested, which is the URL its response reports.
    The start URL as it is written, without the parameters, is the URL of another page.
    """

    def test_the_start_url_without_its_params_is_another_page(self, driver):
        site = ParamSite(
            {
                "/archive?year=2024": html("Archive of 2024", ("/archive", "Next")),
                "/archive": html("Archive of this year"),
            }
        )
        paginator = driver.paginate(site, ORIGIN + "/archive", first_options={"params": {"year": "2024"}})
        pages = driver.pages(paginator)
        assert site.paths == ["/archive?year=2024", "/archive"]
        assert [options for _, options in site.requests] == [{"params": {"year": "2024"}}, {}]
        assert [page.url for page in pages] == [ORIGIN + "/archive?year=2024", ORIGIN + "/archive"]
        assert paginator.stop_reason == "no_next_page"

    def test_the_start_url_without_its_params_is_requested_once(self, driver):
        """Once it was requested, the URL as it is written is a visited URL like any other."""
        site = ParamSite(
            {
                "/archive?year=2024": html("Archive of 2024", ("/archive", "Next")),
                "/archive": html("Archive of this year", ("/archive", "Next")),
            }
        )
        paginator = driver.paginate(
            site, ORIGIN + "/archive", first_options={"params": {"year": "2024"}}, next_url=first_link
        )
        assert len(driver.pages(paginator)) == 2
        assert site.paths == ["/archive?year=2024", "/archive"]
        assert paginator.stop_reason == "loop"

    def test_the_first_page_with_its_params_is_not_requested_again(self, driver):
        site = ParamSite({"/archive?year=2024": html("Archive of 2024", ("/archive?year=2024", "Next"))})
        paginator = driver.paginate(
            site, ORIGIN + "/archive", first_options={"params": {"year": "2024"}}, next_url=first_link
        )
        assert len(driver.pages(paginator)) == 1
        assert site.paths == ["/archive?year=2024"]
        assert paginator.stop_reason == "loop"

    @pytest.mark.parametrize(
        "start,first_options",
        [("/archive?year=2024", None), ("/archive", {"params": {"year": "2024"}})],
        ids=["written", "params"],
    )
    def test_a_query_gives_the_same_traversal_written_out_or_sent_as_params(self, driver, start, first_options):
        """Both ways of asking for the archive of 2024 visit the same two pages and end on the same loop."""
        site = ParamSite(
            {
                "/archive?year=2024": html("Archive of 2024", ("/archive", "Next")),
                "/archive": html("Archive of this year", ("/archive?year=2024", "Next")),
            }
        )
        paginator = driver.paginate(site, ORIGIN + start, first_options=first_options)
        assert len(driver.pages(paginator)) == 2
        assert site.paths == ["/archive?year=2024", "/archive"]
        assert paginator.stop_reason == "loop"

    def test_params_that_leave_the_url_as_written_keep_it_visited(self, driver):
        """Parameters can add nothing, an empty list of values for one: the URL as written is then requested."""
        site = ParamSite({"/archive": html("Archive", ("/archive", "Next"))})
        paginator = driver.paginate(
            site, ORIGIN + "/archive", first_options={"params": {"year": []}}, next_url=first_link
        )
        assert len(driver.pages(paginator)) == 1
        assert site.paths == ["/archive"]
        assert paginator.stop_reason == "loop"

    def test_params_that_every_request_carries_keep_the_start_url_visited(self, driver):
        """Requested again, the start URL would get the same parameters and be the first page once more."""
        site = ParamSite({"/archive?year=2024": html("Archive of 2024", ("/archive", "Next"))})
        options = {"params": {"year": "2024"}}
        paginator = driver.paginate(site, ORIGIN + "/archive", first_options=options, next_options=options)
        assert len(driver.pages(paginator)) == 1
        assert site.paths == ["/archive?year=2024"]
        assert paginator.stop_reason == "loop"

    @pytest.mark.parametrize(
        "first_options", [None, {"params": None}, {"params": {}}], ids=["no options", "params=None", "empty params"]
    )
    @pytest.mark.parametrize("again", ["/list?q=café", "/list?q=caf%C3%A9"], ids=["as written", "as reported"])
    def test_without_params_the_start_url_is_visited_before_any_response(self, driver, first_options, again):
        """Nothing is added to the URL, so it is the URL of the first page, however the client spells it."""
        first = make_page(ORIGIN + "/list?q=caf%C3%A9", html("Cafés", (again, "Next")))
        site = ParamSite({"/list?q=café": first})
        paginator = driver.paginate(site, ORIGIN + "/list?q=café", first_options=first_options, next_url=first_link)
        assert len(driver.pages(paginator)) == 1
        assert site.paths == ["/list?q=café"]
        assert paginator.stop_reason == "loop"

    def test_params_are_added_to_a_query_that_is_already_written(self, driver):
        site = ParamSite(
            {
                "/archive?sort=asc&year=2024": html("2024, oldest first", ("/archive?sort=asc", "Next")),
                "/archive?sort=asc": html("This year, oldest first", ("/archive?sort=asc&year=2024", "Next")),
            }
        )
        paginator = driver.paginate(site, ORIGIN + "/archive?sort=asc", first_options={"params": {"year": "2024"}})
        assert len(driver.pages(paginator)) == 2
        assert site.paths == ["/archive?sort=asc&year=2024", "/archive?sort=asc"]
        assert paginator.stop_reason == "loop"

    @pytest.mark.parametrize("params", [[("tag", "a"), ("tag", "b")], {"tag": ["a", "b"]}], ids=["pairs", "list"])
    def test_repeated_params_are_compared_in_the_order_they_were_sent(self, driver, params):
        """`tag=a&tag=b` was requested: `tag=b&tag=a` and the URL without parameters are two other pages."""
        site = ParamSite(
            {
                "/archive?tag=a&tag=b": html("A then B", ("/archive?tag=b&tag=a", "Next")),
                "/archive?tag=b&tag=a": html("B then A", ("/archive", "Next")),
                "/archive": html("Everything", ("/archive?tag=a&tag=b", "Next")),
            }
        )
        paginator = driver.paginate(site, ORIGIN + "/archive", first_options={"params": params})
        assert len(driver.pages(paginator)) == 3
        assert site.paths == ["/archive?tag=a&tag=b", "/archive?tag=b&tag=a", "/archive"]
        assert paginator.stop_reason == "loop"

    @pytest.mark.parametrize("again", ["/archive", "/archive?token=t"], ids=["as written", "as reported"])
    def test_parameters_the_client_adds_to_every_request_keep_the_start_url_visited(self, driver, again):
        """Default parameters are added whenever a URL is requested, so writing the start URL again is a loop."""
        site = ParamSite(
            {
                "/archive?token=t": html("Archive", ("/archive/2", "Next")),
                "/archive/2?token=t": html("Archive, page 2", (again, "Next")),
            },
            defaults={"token": "t"},
        )
        paginator = driver.paginate(site, ORIGIN + "/archive")
        assert len(driver.pages(paginator)) == 2
        assert site.paths == ["/archive?token=t", "/archive/2?token=t"]
        assert paginator.stop_reason == "loop"

    def test_params_on_top_of_parameters_the_client_adds_to_every_request(self, driver):
        site = ParamSite(
            {
                "/archive?token=t&year=2024": html("Archive of 2024", ("/archive", "Next")),
                "/archive?token=t": html("Archive of this year", ("/archive", "Next")),
            },
            defaults={"token": "t"},
        )
        paginator = driver.paginate(
            site, ORIGIN + "/archive", first_options={"params": {"year": "2024"}}, next_url=first_link
        )
        assert len(driver.pages(paginator)) == 2
        assert site.paths == ["/archive?token=t&year=2024", "/archive?token=t"]
        assert paginator.stop_reason == "loop"


# ---------------------------------------------------------------------------------------------------------
# `paginate()` of the static sessions, against websites on local ports
# ---------------------------------------------------------------------------------------------------------


class LocalSite:
    """A website on a local port. It answers from `routes` and records every request it receives.

    `routes` maps a path (with its query string) to the HTML of a page, or to a ``(status, html)`` or
    ``(status, html, headers)`` tuple; `fallback` answers the other paths, and what is left is a 404.
    HTML given as text is sent as UTF-8 and declared as such; HTML given as bytes is sent without a charset.
    """

    def __init__(self):
        site = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                site.requests.append((self.path, {name.lower(): value for name, value in self.headers.items()}))
                gate = site.gates.get(self.path)
                if gate is not None:
                    site.arrived.set()
                    gate.wait(20)

                answer = site.routes.get(self.path)
                if answer is None and site.fallback is not None:
                    answer = site.fallback(self.path)
                if answer is None:
                    answer = (404, "<html><body><h1>Not found</h1></body></html>")
                if isinstance(answer, (str, bytes)):
                    answer = (200, answer)
                status, body, *headers = answer
                declared = isinstance(body, str)
                payload = body.encode() if declared else body
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "text/html; charset=utf-8" if declared else "text/html")
                    self.send_header("Content-Length", str(len(payload)))
                    for name, value in (headers[0] if headers else {}).items():
                        self.send_header(name, value)
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass  # The client went away, as it does when a request is cancelled

            def log_message(self, *args):
                pass

        self.routes = {}
        self.fallback = None
        self.requests = []  # The (path, headers) of every request, in order. Header names are in lower case
        self.gates = {}  # A request for one of these paths is answered when its event is set
        self.arrived = threading.Event()  # Set when a request for one of those paths has come in
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.origin = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def paths(self):
        return [path for path, _ in self.requests]

    def wait_for_requests(self, count, seconds=10):
        """Wait until `count` requests have come in: the website can note a request after the client gave it up."""
        deadline = time.monotonic() + seconds
        while len(self.requests) < count and time.monotonic() < deadline:
            time.sleep(0.01)

    def hold(self, path):
        """Keep the answer to `path` back until the returned event is set."""
        self.gates[path] = threading.Event()
        return self.gates[path]

    def reset(self):
        for gate in self.gates.values():
            gate.set()
        self.routes, self.fallback, self.requests, self.gates = {}, None, [], {}
        self.arrived = threading.Event()

    def close(self):
        self.reset()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(scope="module")
def local_sites():
    sites = LocalSite(), LocalSite()
    yield sites
    for site in sites:
        site.close()


@pytest.fixture
def shop(local_sites):
    """The website that is paginated."""
    local_sites[0].reset()
    return local_sites[0]


@pytest.fixture
def elsewhere(local_sites):
    """Another website: the same host on another port, which makes it another origin."""
    local_sites[1].reset()
    return local_sites[1]


@contextmanager
def open_session(driver, **options):
    """A `FetcherSession` of the driver's flavour, open for the length of the block."""
    manager = FetcherSession(**options)
    if driver.loop is None:
        with manager as session:
            yield session
    else:
        session = driver.loop.run_until_complete(manager.__aenter__())
        try:
            yield session
        finally:
            driver.loop.run_until_complete(manager.__aexit__(None, None, None))


def listing(count, path="/list"):
    """The routes of a listing of `count` pages: `<path>?page=1` and so on, each with a "Next" link."""
    routes = {}
    for number in range(1, count + 1):
        links = [(f"{path}?page={number + 1}", "Next")] if number < count else []
        routes[f"{path}?page={number}"] = html(f"Page {number}", *links)
    return routes


def endless_listing(path):
    if not path.startswith("/list?page="):
        return None
    number = int(path.rpartition("=")[2])
    return html(f"Page {number}", (f"/list?page={number + 1}", "Next"))


SECRETS = {"Authorization": "Bearer secret-token", "X-Api-Key": "secret-key"}


class TestSessionPagination:
    """`paginate()` of a synchronous and of an asynchronous `FetcherSession`, with real requests."""

    def test_the_pages_of_a_listing_are_fetched_in_order(self, driver, shop):
        shop.routes.update(listing(3))
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/list?page=1")
            assert type(paginator) is (Paginator if driver.mode == "sync" else AsyncPaginator)
            pages = driver.pages(paginator)

        assert [page.url for page in pages] == [f"{shop.origin}/list?page={n}" for n in (1, 2, 3)]
        assert [page.status for page in pages] == [200, 200, 200]
        assert [page.css("h1::text").get() for page in pages] == ["Page 1", "Page 2", "Page 3"]
        assert shop.paths == ["/list?page=1", "/list?page=2", "/list?page=3"]
        assert paginator.stop_reason == "no_next_page"
        assert paginator.last_response is pages[-1]

    def test_nothing_is_requested_before_the_iteration_starts(self, driver, shop):
        shop.routes.update(listing(3))
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/list?page=1")
            assert shop.requests == []
            assert driver.next(paginator).url == shop.origin + "/list?page=1"
            assert shop.paths == ["/list?page=1"]
            assert driver.next(paginator).url == shop.origin + "/list?page=2"
            assert shop.paths == ["/list?page=1", "/list?page=2"]

    def test_ten_pages_are_requested_by_default(self, driver, shop):
        shop.fallback = endless_listing
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/list?page=1")
            pages = driver.pages(paginator)
        assert len(pages) == 10
        assert shop.paths == [f"/list?page={n}" for n in range(1, 11)]
        assert paginator.stop_reason == "page_limit"

    def test_a_custom_limit_bounds_the_requests(self, driver, shop):
        shop.fallback = endless_listing
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/list?page=1", page_limit=3)
            assert len(driver.pages(paginator)) == 3
        assert shop.paths == ["/list?page=1", "/list?page=2", "/list?page=3"]
        assert paginator.stop_reason == "page_limit"

    @pytest.mark.parametrize(
        "options,error",
        [
            ({"page_limit": 0}, ValueError),
            ({"page_limit": -3}, ValueError),
            ({"page_limit": 2.5}, TypeError),
            ({"page_limit": None}, TypeError),
            ({"page_limit": float("inf")}, TypeError),
            ({"page_delay": -1}, ValueError),
            ({"page_delay": float("nan")}, ValueError),
            ({"page_delay": float("inf")}, ValueError),
            ({"page_delay": None}, TypeError),
            ({"next_url": "a.next"}, TypeError),
            ({"next_url": async_next_url}, TypeError),
            ({"detect_duplicate_content": None}, TypeError),
            ({"follow_redirects": True}, ValueError),
            ({"follow_redirects": "safe"}, ValueError),
            ({"follow_redirects": "all"}, ValueError),
            ({"follow_redirects": "obeycode"}, ValueError),
            ({"follow_redirects": "firstonly"}, ValueError),
            ({"follow_redirects": 1}, ValueError),
            ({"follow_redirects": 0}, ValueError),
            ({"max_redirects": 5}, ValueError),
            ({"max_redirects": 0}, ValueError),
            ({"max_redirects": -1}, ValueError),
            ({"allow_redirects": True}, TypeError),
            ({"allow_redirects": False}, TypeError),
            ({"data": {"page": 2}}, TypeError),
            ({"json": {"page": 2}}, TypeError),
            ({"referer": "https://example.org/"}, TypeError),
            ({"quote": False}, TypeError),
            ({"stream": True}, TypeError),
            ({"proxy_rotator": ProxyRotator(["http://127.0.0.1:9"])}, TypeError),
            ({"selector_config": {"adaptive_domain": "example.org"}}, ValueError),
        ],
    )
    def test_a_configuration_that_cannot_be_used_is_refused_before_any_request(self, driver, shop, options, error):
        shop.routes.update(listing(3))
        with open_session(driver) as session:
            with pytest.raises(error):
                session.paginate(shop.origin + "/list?page=1", **options)
            assert shop.requests == []
            # The session is as usable as before
            assert driver.wait(session.get(shop.origin + "/list?page=1")).status == 200

    @pytest.mark.parametrize(
        "url", ["/list?page=1", "ftp://127.0.0.1/list", "http://user:secret@127.0.0.1/list", "http://127.0.0.1/a list"]
    )
    def test_a_start_url_that_cannot_be_used_is_refused_before_any_request(self, driver, shop, url):
        with open_session(driver) as session:
            with pytest.raises(ValueError, match="cannot start from this URL"):
                session.paginate(url)
        assert shop.requests == []

    def test_adaptive_domain_of_the_session_is_refused_before_any_request(self, driver, shop):
        """With `adaptive_domain`, a response does not report the URL it came from, so no page can be checked."""
        shop.routes.update(listing(3))
        with open_session(driver, selector_config={"adaptive_domain": "example.org"}) as session:
            with pytest.raises(ValueError, match="adaptive_domain"):
                session.paginate(shop.origin + "/list?page=1")
            with pytest.raises(ValueError, match="adaptive_domain"):
                session.paginate(shop.origin + "/list?page=1", selector_config={"adaptive_domain": "example.org"})
        assert shop.requests == []

    def test_a_selector_config_of_the_call_stands_in_for_the_one_of_the_session(self, driver, shop):
        """As with `get()`, the configuration of the call is used instead of the session's, not on top of it."""
        shop.routes.update(listing(2))
        with open_session(driver, selector_config={"adaptive_domain": "example.org"}) as session:
            paginator = session.paginate(shop.origin + "/list?page=1", selector_config={"keep_comments": True})
            pages = driver.pages(paginator)
        assert [page.url for page in pages] == [shop.origin + "/list?page=1", shop.origin + "/list?page=2"]
        assert paginator.stop_reason == "no_next_page"

    def test_the_fallback_encoding_is_used_for_every_page(self, driver, shop):
        """`default_encoding` is the one request option that `get()` documents without naming it in its signature."""
        for number, link in ((1, '<a href="/list?page=2">Next</a>'), (2, "")):
            page = f"<html><body><h1>\u30da\u30fc\u30b8 {number}</h1>{link}</body></html>"
            shop.routes[f"/list?page={number}"] = page.encode("shift_jis")

        with open_session(driver) as session:
            decoded = driver.pages(session.paginate(shop.origin + "/list?page=1", default_encoding="shift_jis"))
            garbled = driver.pages(session.paginate(shop.origin + "/list?page=1"))

        assert [page.css("h1::text").get() for page in decoded] == ["\u30da\u30fc\u30b8 1", "\u30da\u30fc\u30b8 2"]
        assert [page.encoding for page in decoded] == ["shift_jis", "shift_jis"]
        assert len(garbled) == 2
        assert "\u30da\u30fc\u30b8" not in garbled[0].css("h1::text").get()

    def test_the_other_selector_options_are_kept(self, driver, shop):
        shop.routes["/list?page=1"] = "<html><body><h1>Page 1</h1><!-- a comment --></body></html>"
        with open_session(driver, selector_config={"keep_comments": True}) as session:
            kept = driver.pages(session.paginate(shop.origin + "/list?page=1"))
            dropped = driver.pages(
                session.paginate(shop.origin + "/list?page=1", selector_config={"keep_comments": False})
            )
        assert "a comment" in kept[0].html_content
        assert "a comment" not in dropped[0].html_content

    def test_follow_redirects_false_and_none_are_accepted(self, driver, shop):
        shop.routes.update(listing(2))
        with open_session(driver) as session:
            for value in (False, None):
                shop.requests.clear()
                paginator = session.paginate(shop.origin + "/list?page=1", follow_redirects=value, max_redirects=None)
                assert len(driver.pages(paginator)) == 2
                assert paginator.stop_reason == "no_next_page"


class TestSessionRedirects:
    """No pagination request follows a redirect, whatever the session and the caller ask for."""

    SESSION_SETTINGS = [None, True, "safe", "all", "obeycode", "firstonly", "ALL"]

    def session_options(self, follow_redirects):
        return {} if follow_redirects is None else {"follow_redirects": follow_redirects}

    @pytest.mark.parametrize("follow_redirects", SESSION_SETTINGS)
    @pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
    def test_a_redirect_to_another_origin_is_not_followed(self, driver, shop, elsewhere, follow_redirects, status):
        """The other origin receives no request at all, so none of the headers or cookies of the session."""
        shop.routes["/list?page=1"] = (
            200,
            html("Page 1", ("/list?page=2", "Next")),
            {"Set-Cookie": "sid=s3cr3t; Path=/"},
        )
        shop.routes["/list?page=2"] = (status, "", {"Location": elsewhere.origin + "/collect"})
        elsewhere.routes["/collect"] = html("Collected", ("/collect?page=2", "Next"))

        with open_session(driver, **self.session_options(follow_redirects)) as session:
            paginator = session.paginate(shop.origin + "/list?page=1", headers=SECRETS, cookies={"token": "t0k3n"})
            pages = driver.pages(paginator)

        assert elsewhere.requests == []
        assert [page.url for page in pages] == [shop.origin + "/list?page=1"]
        assert paginator.stop_reason == "redirect"
        assert paginator.last_response.status == status
        assert paginator.last_response.url == shop.origin + "/list?page=2"
        assert paginator.last_response.headers["location"] == elsewhere.origin + "/collect"
        # The request that was answered with the redirect did carry what must not travel on
        assert shop.paths == ["/list?page=1", "/list?page=2"]
        sent = shop.requests[1][1]
        assert sent["authorization"] == "Bearer secret-token"
        assert sent["x-api-key"] == "secret-key"
        assert "sid=s3cr3t" in sent["cookie"] and "token=t0k3n" in sent["cookie"]

    @pytest.mark.parametrize("follow_redirects", SESSION_SETTINGS)
    def test_a_redirect_of_the_first_page_to_another_origin_is_not_followed(
        self, driver, shop, elsewhere, follow_redirects
    ):
        shop.routes["/list"] = (302, "", {"Location": elsewhere.origin + "/collect"})
        elsewhere.routes["/collect"] = html("Collected")

        with open_session(driver, **self.session_options(follow_redirects)) as session:
            paginator = session.paginate(shop.origin + "/list", headers=SECRETS, cookies={"token": "t0k3n"})
            pages = driver.pages(paginator)

        assert elsewhere.requests == []
        assert pages == []
        assert shop.paths == ["/list"]
        assert paginator.stop_reason == "redirect"
        assert paginator.last_response.status == 302
        assert paginator.last_response.headers["location"] == elsewhere.origin + "/collect"

    @pytest.mark.parametrize("follow_redirects", SESSION_SETTINGS)
    @pytest.mark.parametrize("location", ["/list?page=20", "list?page=20", "{origin}/list?page=20"])
    def test_a_redirect_within_the_origin_is_not_followed_either(self, driver, shop, follow_redirects, location):
        shop.routes.update(listing(3))
        shop.routes["/list?page=2"] = (302, "", {"Location": location.format(origin=shop.origin)})
        shop.routes["/list?page=20"] = html("Page 20", ("/list?page=21", "Next"))

        with open_session(driver, **self.session_options(follow_redirects)) as session:
            paginator = session.paginate(shop.origin + "/list?page=1")
            pages = driver.pages(paginator)

        assert shop.paths == ["/list?page=1", "/list?page=2"]
        assert [page.url for page in pages] == [shop.origin + "/list?page=1"]
        assert paginator.stop_reason == "redirect"
        assert paginator.last_response.status == 302
        assert paginator.last_response.history == []

    def test_a_redirect_within_the_origin_on_the_first_page_is_not_followed(self, driver, shop):
        shop.routes["/list"] = (301, "", {"Location": "/list/"})
        shop.routes["/list/"] = html("Page 1")
        with open_session(driver, follow_redirects=True) as session:
            paginator = session.paginate(shop.origin + "/list")
            assert driver.pages(paginator) == []
        assert shop.paths == ["/list"]
        assert paginator.stop_reason == "redirect"
        assert paginator.last_response.headers["location"] == "/list/"

    def test_the_other_requests_of_the_session_follow_redirects_as_before(self, driver, shop, elsewhere):
        """The restriction belongs to pagination: `get()` of the same session still follows these redirects."""
        shop.routes.update(listing(3))
        shop.routes["/list?page=2"] = (302, "", {"Location": "/list?page=20"})
        shop.routes["/list?page=20"] = html("Page 20")
        shop.routes["/away"] = (302, "", {"Location": elsewhere.origin + "/landing"})
        elsewhere.routes["/landing"] = html("Landing")

        with open_session(driver, follow_redirects=True) as session:
            paginator = session.paginate(shop.origin + "/list?page=1")
            assert len(driver.pages(paginator)) == 1
            assert paginator.stop_reason == "redirect"
            assert shop.paths == ["/list?page=1", "/list?page=2"]

            followed = driver.wait(session.get(shop.origin + "/list?page=2"))
            assert followed.status == 200
            assert followed.url == shop.origin + "/list?page=20"
            assert len(followed.history) == 1

            away = driver.wait(session.get(shop.origin + "/away"))
            assert away.url == elsewhere.origin + "/landing"
            assert elsewhere.paths == ["/landing"]

            # ... and so does a request that names its own setting
            shop.requests.clear()
            assert driver.wait(session.get(shop.origin + "/list?page=2", follow_redirects=False)).status == 302
            assert driver.wait(session.get(shop.origin + "/list?page=2", follow_redirects="all")).status == 200
            assert shop.paths == ["/list?page=2", "/list?page=2", "/list?page=20"]

    def test_a_link_to_another_origin_is_not_requested(self, driver, shop, elsewhere):
        shop.routes["/list?page=1"] = html("Page 1", (elsewhere.origin + "/list?page=2", "Next"))
        elsewhere.routes["/list?page=2"] = html("Page 2")

        with open_session(driver) as session:
            detected = session.paginate(shop.origin + "/list?page=1", headers=SECRETS)
            assert len(driver.pages(detected)) == 1
            explicit = session.paginate(shop.origin + "/list?page=1", headers=SECRETS, next_url=first_link)
            assert len(driver.pages(explicit)) == 1

        assert elsewhere.requests == []
        # `Response.next_page_url()` passes over a link to another origin; a function that returns one is stopped
        assert detected.stop_reason == "no_next_page"
        assert explicit.stop_reason == "cross_origin"


class TestSessionState:
    """The pages of a traversal are ordinary requests of the session."""

    def test_cookies_of_the_session_are_sent_and_kept(self, driver, shop):
        shop.routes["/list?page=1"] = (200, html("Page 1", ("/list?page=2", "Next")), {"Set-Cookie": "sid=one; Path=/"})
        shop.routes["/list?page=2"] = (
            200,
            html("Page 2", ("/list?page=3", "Next")),
            {"Set-Cookie": "seen=two; Path=/"},
        )
        shop.routes["/list?page=3"] = html("Page 3")
        shop.routes["/account"] = html("Account")

        with open_session(driver) as session:
            assert len(driver.pages(session.paginate(shop.origin + "/list?page=1"))) == 3
            driver.wait(session.get(shop.origin + "/account"))

        cookies = [headers.get("cookie", "") for _, headers in shop.requests]
        assert cookies[0] == ""
        assert cookies[1] == "sid=one"
        assert sorted(cookies[2].split("; ")) == ["seen=two", "sid=one"]
        assert sorted(cookies[3].split("; ")) == ["seen=two", "sid=one"]  # The session keeps them afterwards

    def test_cookies_the_session_already_holds_are_sent_with_the_first_page(self, driver, shop):
        shop.routes["/login"] = (200, html("Welcome"), {"Set-Cookie": "sid=one; Path=/"})
        shop.routes.update(listing(2))
        with open_session(driver) as session:
            driver.wait(session.get(shop.origin + "/login"))
            assert len(driver.pages(session.paginate(shop.origin + "/list?page=1"))) == 2
        assert [headers.get("cookie") for _, headers in shop.requests] == [None, "sid=one", "sid=one"]

    def test_headers_and_cookies_of_the_call_are_sent_with_every_page(self, driver, shop):
        shop.routes.update(listing(3))
        with open_session(driver, headers={"X-Session": "session", "X-Shared": "session"}) as session:
            paginator = session.paginate(
                shop.origin + "/list?page=1",
                headers={"X-Request": "request", "x-shared": "request"},
                cookies={"token": "t0k3n"},
            )
            assert len(driver.pages(paginator)) == 3
            driver.wait(session.get(shop.origin + "/list?page=1"))

        assert len(shop.requests) == 4
        for _, headers in shop.requests[:3]:
            assert headers["x-session"] == "session"
            assert headers["x-request"] == "request"
            assert headers["x-shared"] == "request"  # A header of the call replaces the session's, as with get()
            assert "token=t0k3n" in headers["cookie"]
        # What was given to paginate() is not left behind as a default of the session
        after = shop.requests[3][1]
        assert after["x-session"] == "session"
        assert after["x-shared"] == "session"
        assert "x-request" not in after

    def test_the_referer_is_the_one_get_sends(self, driver, shop):
        """Pagination does not rewrite the referer: every page gets what `get()` gives any request."""
        shop.routes.update(listing(3))
        with open_session(driver) as session:
            driver.pages(session.paginate(shop.origin + "/list?page=1"))
            stealthy = [headers.get("referer") for _, headers in shop.requests]
            shop.requests.clear()

            driver.pages(session.paginate(shop.origin + "/list?page=1", headers={"Referer": "https://example.org/"}))
            given = [headers.get("referer") for _, headers in shop.requests]
            shop.requests.clear()

            driver.pages(session.paginate(shop.origin + "/list?page=1", stealthy_headers=False))
            plain = [headers.get("referer") for _, headers in shop.requests]

        assert stealthy == ["https://www.google.com/"] * 3
        assert given == ["https://example.org/"] * 3
        assert plain == [None] * 3

    def test_params_are_sent_with_the_first_page_only(self, driver, shop):
        shop.routes["/list?q=homes&page=1"] = html("Page 1", ("/list?q=homes&page=2", "Next"))
        shop.routes["/list?q=homes&page=2"] = html("Page 2", ("?q=homes&page=3", "Next"))
        shop.routes["/list?q=homes&page=3"] = html("Page 3")

        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/list", params={"q": "homes", "page": "1"})
            pages = driver.pages(paginator)

        assert shop.paths == ["/list?q=homes&page=1", "/list?q=homes&page=2", "/list?q=homes&page=3"]
        assert [page.url for page in pages] == [shop.origin + path for path in shop.paths]
        assert paginator.stop_reason == "no_next_page"

    def test_the_first_page_with_its_params_is_not_requested_again(self, driver, shop):
        """The URL the first response reports, with the parameters in it, is the URL that counts as visited."""
        shop.routes["/list?page=1"] = html("Page 1", ("/list?page=2", "Next"))
        shop.routes["/list?page=2"] = html("Page 2", ("/list?page=1", "Next"))

        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/list", params={"page": "1"})
            assert len(driver.pages(paginator)) == 2

        assert shop.paths == ["/list?page=1", "/list?page=2"]
        assert paginator.stop_reason == "loop"

    def test_the_query_of_a_next_page_is_sent_as_written(self, driver, shop):
        second = "/list?tag=b&tag=a&sort=price&tag=b&page=2"
        shop.routes["/list?tag=b&tag=a&page=1"] = html("Page 1", (second, "Next"))
        shop.routes[second] = html("Page 2")
        with open_session(driver) as session:
            pages = driver.pages(session.paginate(shop.origin + "/list?tag=b&tag=a&page=1"))
        assert shop.paths == ["/list?tag=b&tag=a&page=1", second]
        assert pages[1].url == shop.origin + second

    def test_a_page_with_an_error_status_ends_the_traversal(self, driver, shop):
        shop.routes.update(listing(4))
        shop.routes["/list?page=2"] = (500, html("Something went wrong", ("/list?page=3", "Next")))

        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/list?page=1")
            pages = driver.pages(paginator)
            assert driver.wait(session.get(shop.origin + "/list?page=3")).status == 200

        assert [page.url for page in pages] == [shop.origin + "/list?page=1"]
        assert shop.paths == ["/list?page=1", "/list?page=2", "/list?page=3"]  # The last one is the get() above
        assert paginator.stop_reason == "http_status"
        assert paginator.last_response.status == 500
        assert paginator.last_response.next_page_url() == shop.origin + "/list?page=3"

    def test_a_missing_first_page_ends_the_traversal_without_a_page(self, driver, shop):
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/nowhere")
            assert driver.pages(paginator) == []
        assert shop.paths == ["/nowhere"]
        assert paginator.stop_reason == "http_status"
        assert paginator.last_response.status == 404

    def test_a_page_served_again_under_new_urls_ends_the_traversal(self, driver, shop):
        """A website that answers a page number past its last page with that last page."""
        shop.routes["/list?page=1"] = html("Page 1", ("/list?page=2", "Next"))
        shop.routes["/list?page=2"] = html("The last page")
        shop.routes["/list?page=3"] = html("The last page")
        results = iter(["/list?page=2", "/list?page=3", "/list?page=4"])

        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/list?page=1", next_url=lambda page: next(results))
            assert len(driver.pages(paginator)) == 2
            assert paginator.stop_reason == "loop"
            assert shop.paths == ["/list?page=1", "/list?page=2", "/list?page=3"]

            shop.requests.clear()
            results = iter(["/list?page=2", "/list?page=3", None])
            paginator = session.paginate(
                shop.origin + "/list?page=1", next_url=lambda page: next(results), detect_duplicate_content=False
            )
            assert len(driver.pages(paginator)) == 3
            assert paginator.stop_reason == "no_next_page"

    def test_the_delay_is_kept_between_the_pages(self, driver, shop, clock):
        shop.routes.update(listing(3))
        with open_session(driver) as session:
            driver.pages(session.paginate(shop.origin + "/list?page=1"))
            assert clock.sleeps == [1.0, 1.0]
            driver.pages(session.paginate(shop.origin + "/list?page=1", page_delay=2.5))
            assert clock.sleeps == [1.0, 1.0, 2.5, 2.5]
            driver.pages(session.paginate(shop.origin + "/list?page=1", page_delay=0))
            assert clock.sleeps == [1.0, 1.0, 2.5, 2.5]

    def test_leaving_the_loop_early_leaves_the_session_usable(self, driver, shop):
        shop.fallback = endless_listing
        with open_session(driver) as session:
            driver.wait(session.get(shop.origin + "/list?page=9"))
            housekeeping = driver.pending_tasks()  # What an asynchronous session runs for itself, if anything
            paginator = session.paginate(shop.origin + "/list?page=1")
            assert driver.next(paginator).url == shop.origin + "/list?page=1"
            assert driver.next(paginator).url == shop.origin + "/list?page=2"
            del paginator
            gc.collect()
            assert driver.pending_tasks() == housekeeping
            assert shop.paths == ["/list?page=9", "/list?page=1", "/list?page=2"]

            assert driver.wait(session.get(shop.origin + "/list?page=7")).status == 200
            again = session.paginate(shop.origin + "/list?page=1", page_limit=2)
            assert len(driver.pages(again)) == 2
            assert again.stop_reason == "page_limit"
        assert shop.paths[3:] == ["/list?page=7", "/list?page=1", "/list?page=2"]

    def test_two_traversals_of_one_session_do_not_share_their_state(self, driver, shop):
        shop.routes.update(listing(3))
        with open_session(driver) as session:
            first = session.paginate(shop.origin + "/list?page=1")
            second = session.paginate(shop.origin + "/list?page=1")
            assert driver.next(first).url == shop.origin + "/list?page=1"
            assert driver.next(second).url == shop.origin + "/list?page=1"
            assert [page.url for page in driver.pages(first)] == [f"{shop.origin}/list?page={n}" for n in (2, 3)]
            assert [page.url for page in driver.pages(second)] == [f"{shop.origin}/list?page={n}" for n in (2, 3)]
        assert first.stop_reason == second.stop_reason == "no_next_page"

    def test_an_exception_of_the_next_url_function_leaves_the_session_usable(self, driver, shop):
        shop.routes.update(listing(3))
        error = LookupError("no pager on this page")

        def next_url(page):
            raise error

        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/list?page=1", next_url=next_url)
            assert driver.next(paginator).url == shop.origin + "/list?page=1"
            with pytest.raises(LookupError) as caught:
                driver.next(paginator)
            assert caught.value is error
            assert paginator.stop_reason == "error"
            assert driver.next(paginator) is END
            assert driver.wait(session.get(shop.origin + "/list?page=2")).status == 200
        assert shop.paths == ["/list?page=1", "/list?page=2"]

    def test_a_timeout_is_retried_by_the_session_and_then_raised_unchanged(self, driver, shop):
        """The traversal adds no retries of its own: a page is asked for as often as `get()` asks for it."""
        shop.routes.update(listing(3))
        gate = shop.hold("/list?page=1")
        with open_session(driver, retries=2, retry_delay=0) as session:
            paginator = session.paginate(shop.origin + "/list?page=1", timeout=0.5)
            with pytest.raises(CurlError) as caught:
                driver.next(paginator)
            gate.set()

            assert type(caught.value).__name__ == "Timeout"
            assert paginator.stop_reason == "error"
            assert paginator.last_response is None
            assert driver.next(paginator) is END
            shop.wait_for_requests(2)
            assert shop.paths == ["/list?page=1", "/list?page=1"]  # One page, which the session tried twice
            assert driver.wait(session.get(shop.origin + "/list?page=2")).status == 200

    def test_a_closed_session_fails_like_get(self, driver, shop):
        shop.routes.update(listing(3))
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/list?page=1")
            assert driver.next(paginator).url == shop.origin + "/list?page=1"
        with pytest.raises(RuntimeError, match="No active session"):
            driver.next(paginator)
        assert paginator.stop_reason == "error"
        assert shop.paths == ["/list?page=1"]


class TestSessionFirstPageParams:
    """The first page of `paginate()` with `params`: the URL that was requested counts, not the URL as written."""

    @staticmethod
    def add_to_every_request(driver, session, params):
        """Default parameters for every request. `FetcherSession` has no option for them; curl's session has."""
        curl = session._curl_session if driver.mode == "sync" else session._async_curl_session
        curl.params = params

    def test_the_start_url_without_its_params_is_another_page(self, driver, shop):
        shop.routes["/archive?year=2024"] = html("Archive of 2024", ("/archive", "Next"))
        shop.routes["/archive"] = html("Archive of this year")
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/archive", params={"year": "2024"})
            pages = driver.pages(paginator)

        assert shop.paths == ["/archive?year=2024", "/archive"]
        assert [page.url for page in pages] == [shop.origin + "/archive?year=2024", shop.origin + "/archive"]
        assert paginator.stop_reason == "no_next_page"

    @pytest.mark.parametrize(
        "start,params", [("/archive?year=2024", None), ("/archive", {"year": "2024"})], ids=["written", "params"]
    )
    def test_a_query_gives_the_same_traversal_written_out_or_sent_as_params(self, driver, shop, start, params):
        shop.routes["/archive?year=2024"] = html("Archive of 2024", ("/archive", "Next"))
        shop.routes["/archive"] = html("Archive of this year", ("/archive?year=2024", "Next"))
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + start, params=params)
            pages = driver.pages(paginator)

        assert shop.paths == ["/archive?year=2024", "/archive"]
        assert len(pages) == 2
        assert paginator.stop_reason == "loop"

    def test_a_link_from_the_first_page_to_itself_is_a_loop(self, driver, shop):
        shop.routes["/archive?year=2024"] = html("Archive of 2024", ("/archive?year=2024", "Next"))
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/archive", params={"year": "2024"}, next_url=first_link)
            pages = driver.pages(paginator)

        assert shop.paths == ["/archive?year=2024"]
        assert len(pages) == 1
        assert paginator.stop_reason == "loop"

    def test_params_that_leave_the_url_as_written_keep_it_visited(self, driver, shop):
        """An empty list of values adds nothing to the URL, so the URL as written is the one that is requested."""
        shop.routes["/archive"] = html("Archive", ("/archive", "Next"))
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/archive", params={"tag": []}, next_url=first_link)
            pages = driver.pages(paginator)

        assert shop.paths == ["/archive"]
        assert len(pages) == 1
        assert paginator.stop_reason == "loop"

    def test_params_are_added_to_a_query_that_is_already_written(self, driver, shop):
        shop.routes["/archive?sort=asc&year=2024"] = html("2024, oldest first", ("/archive?sort=asc", "Next"))
        shop.routes["/archive?sort=asc"] = html("This year, oldest first", ("/archive?sort=asc&year=2024", "Next"))
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/archive?sort=asc", params={"year": "2024"})
            pages = driver.pages(paginator)

        assert shop.paths == ["/archive?sort=asc&year=2024", "/archive?sort=asc"]
        assert len(pages) == 2
        assert paginator.stop_reason == "loop"

    def test_params_that_replace_a_value_of_the_written_query(self, driver, shop):
        """How `params` and a written query are merged is the client's business: the URL it requested counts."""
        shop.routes["/archive?year=2023"] = html("Archive of 2023")
        shop.fallback = lambda path: html(f"The archive at {path}", ("/archive?year=2023", "Next"))
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/archive?year=2023", params={"year": "2024"})
            pages = driver.pages(paginator)

        assert len(shop.paths) == 2
        assert "year=2024" in shop.paths[0] and shop.paths[0] != "/archive?year=2023"
        assert shop.paths[1] == "/archive?year=2023"
        assert [page.url for page in pages] == [shop.origin + path for path in shop.paths]
        assert paginator.stop_reason == "no_next_page"

    @pytest.mark.parametrize("params", [[("tag", "a"), ("tag", "b")], {"tag": ["a", "b"]}], ids=["pairs", "list"])
    def test_repeated_params_are_compared_in_the_order_they_were_sent(self, driver, shop, params):
        shop.routes["/archive?tag=a&tag=b"] = html("A then B", ("/archive?tag=b&tag=a", "Next"))
        shop.routes["/archive?tag=b&tag=a"] = html("B then A", ("/archive", "Next"))
        shop.routes["/archive"] = html("Everything", ("/archive?tag=a&tag=b", "Next"))
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/archive", params=params)
            pages = driver.pages(paginator)

        assert shop.paths == ["/archive?tag=a&tag=b", "/archive?tag=b&tag=a", "/archive"]
        assert len(pages) == 3
        assert paginator.stop_reason == "loop"

    @pytest.mark.parametrize("again", ["/archive", "/archive?token=t"], ids=["as written", "as reported"])
    def test_default_params_of_the_curl_session_keep_the_start_url_visited(self, driver, shop, again):
        """Default parameters are added whenever a URL is requested, so writing the start URL again is a loop."""
        shop.routes["/archive?token=t"] = html("Archive", ("/archive/2", "Next"))
        shop.routes["/archive/2?token=t"] = html("Archive, page 2", (again, "Next"))
        with open_session(driver) as session:
            self.add_to_every_request(driver, session, {"token": "t"})
            paginator = session.paginate(shop.origin + "/archive")
            pages = driver.pages(paginator)

        assert shop.paths == ["/archive?token=t", "/archive/2?token=t"]
        assert len(pages) == 2
        assert paginator.stop_reason == "loop"

    def test_params_on_top_of_default_params_of_the_curl_session(self, driver, shop):
        shop.routes["/archive?token=t&year=2024"] = html("Archive of 2024", ("/archive", "Next"))
        shop.routes["/archive?token=t"] = html("Archive of this year", ("/archive", "Next"))
        with open_session(driver) as session:
            self.add_to_every_request(driver, session, {"token": "t"})
            paginator = session.paginate(shop.origin + "/archive", params={"year": "2024"}, next_url=first_link)
            pages = driver.pages(paginator)

        assert shop.paths == ["/archive?token=t&year=2024", "/archive?token=t"]
        assert len(pages) == 2
        assert paginator.stop_reason == "loop"


class TestSessionInterruptions:
    """A cancelled or overlapping step of an asynchronous session's paginator, with real requests."""

    @staticmethod
    async def arrival(site):
        """Wait until a request that is held back has reached the website."""
        assert await asyncio.get_running_loop().run_in_executor(None, site.arrived.wait, 10)

    @pytest.mark.asyncio
    async def test_a_cancellation_during_a_request_leaves_the_session_usable(self, shop):
        shop.routes.update(listing(3))
        gate = shop.hold("/list?page=2")
        async with FetcherSession() as session:
            paginator = session.paginate(shop.origin + "/list?page=1")
            pages = []

            async def consume():
                async for page in paginator:
                    pages.append(page)

            task = asyncio.ensure_future(consume())
            await self.arrival(shop)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await within(task)
            gate.set()

            assert [page.url for page in pages] == [shop.origin + "/list?page=1"]
            assert paginator.stop_reason == "error"
            assert paginator.last_response is pages[0]
            with pytest.raises(StopAsyncIteration):
                await paginator.__anext__()
            assert shop.paths == ["/list?page=1", "/list?page=2"]

            assert (await within(session.get(shop.origin + "/list?page=3"))).status == 200
            again = [page.url async for page in session.paginate(shop.origin + "/list?page=2")]
            assert again == [shop.origin + "/list?page=2", shop.origin + "/list?page=3"]

    @pytest.mark.asyncio
    async def test_a_cancellation_during_the_delay_leaves_the_session_usable(self, shop, monkeypatch):
        sleeping = asyncio.Event()

        async def delay(seconds):
            sleeping.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(pagination, "_async_sleep", delay)
        shop.routes.update(listing(3))
        async with FetcherSession() as session:
            paginator = session.paginate(shop.origin + "/list?page=1", page_delay=60)
            pages = []

            async def consume():
                async for page in paginator:
                    pages.append(page)

            task = asyncio.ensure_future(consume())
            await within(sleeping.wait())
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await within(task)

            assert [page.url for page in pages] == [shop.origin + "/list?page=1"]
            assert paginator.stop_reason == "error"
            with pytest.raises(StopAsyncIteration):
                await paginator.__anext__()
            assert shop.paths == ["/list?page=1"]
            assert (await within(session.get(shop.origin + "/list?page=2"))).status == 200

    @pytest.mark.asyncio
    async def test_a_second_step_during_a_request_is_refused(self, shop):
        shop.routes.update(listing(3))
        gate = shop.hold("/list?page=1")
        async with FetcherSession() as session:
            paginator = session.paginate(shop.origin + "/list?page=1")
            first = asyncio.ensure_future(paginator.__anext__())
            await self.arrival(shop)
            with pytest.raises(RuntimeError, match="already fetching a page"):
                await paginator.__anext__()
            assert shop.paths == ["/list?page=1"]
            assert paginator.stop_reason is None

            gate.set()
            assert (await within(first)).url == shop.origin + "/list?page=1"
            rest = [page.url async for page in paginator]
            assert rest == [shop.origin + "/list?page=2", shop.origin + "/list?page=3"]
        assert shop.paths == ["/list?page=1", "/list?page=2", "/list?page=3"]

    @pytest.mark.asyncio
    async def test_a_break_starts_no_request_and_no_task(self, shop):
        shop.fallback = endless_listing
        async with FetcherSession() as session:
            await session.get(shop.origin + "/list?page=9")
            housekeeping = asyncio.all_tasks()
            async for page in session.paginate(shop.origin + "/list?page=1"):
                if page.url.endswith("page=3"):
                    break
            await asyncio.sleep(0)
            assert asyncio.all_tasks() == housekeeping
            assert shop.paths == ["/list?page=9", "/list?page=1", "/list?page=2", "/list?page=3"]


def results_page(number, last, carousel=False):
    """A page of property search results, the way property websites lay them out.

    Each property is a card with ordinary links to the property. With `carousel`, a card also has a photo
    carousel whose control is labelled "Next", ahead of the pagination control of the page.
    """
    cards = []
    for index in (1, 2, 3):
        property_url = f"/property/{number}0{index}-main-street"
        photos = ""
        if carousel:
            photos = (
                '<div class="carousel">'
                f'<a class="carousel-control" href="{property_url}/photos/2" aria-label="Next">›</a></div>'
            )
        cards.append(
            f'<article class="property-card">{photos}'
            f'<a class="property-link" href="{property_url}">'
            f"<h2>{index} bedroom house, {number}0{index} Main Street</h2></a>"
            f'<a class="property-more" href="{property_url}#details">More details</a></article>'
        )
    numbers = "".join(
        f'<li><a href="/homes/for-sale?page={other}">{other}</a></li>'
        if other != number
        else f"<li><span>{other}</span></li>"
        for other in range(1, last + 1)
    )
    previous = (
        f'<a class="pagination-previous" href="/homes/for-sale?page={number - 1}">Previous</a>' if number > 1 else ""
    )
    following = (
        f'<a class="pagination-next" href="/homes/for-sale?page={number + 1}" aria-label="Next page">Next</a>'
        if number < last
        else '<span class="pagination-next disabled">Next</span>'
    )
    return (
        f"<html><head><title>Homes for sale, page {number}</title></head><body>"
        '<header><a href="/">Home</a><a href="/homes/for-rent">Rent</a><a href="/agents">Find an agent</a></header>'
        f'<main><h1>Homes for sale</h1><section class="results">{"".join(cards)}</section>'
        f'<nav class="pagination" aria-label="Pagination">{previous}<ul>{numbers}</ul>{following}</nav></main>'
        '<footer><a href="/about">About</a><a href="/next-steps-for-buyers">Next steps for buyers</a></footer>'
        "</body></html>"
    )


class TestPropertyListings:
    """Pages of property search results: many ordinary links to properties, and one way to the next page."""

    def site(self, shop, carousel=False):
        for number in (1, 2, 3):
            shop.routes[f"/homes/for-sale?page={number}"] = results_page(number, 3, carousel)
        shop.routes["/homes/for-sale"] = results_page(1, 3, carousel)

    def test_the_results_pages_are_followed_and_the_property_links_are_left_alone(self, driver, shop):
        self.site(shop)
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/homes/for-sale")
            pages = driver.pages(paginator)

        assert shop.paths == ["/homes/for-sale", "/homes/for-sale?page=2", "/homes/for-sale?page=3"]
        assert paginator.stop_reason == "no_next_page"
        properties = [page.css("a.property-link::attr(href)").getall() for page in pages]
        assert properties == [
            [f"/property/{number}0{index}-main-street" for index in (1, 2, 3)] for number in (1, 2, 3)
        ]

    def test_a_carousel_control_is_taken_for_the_next_page_without_a_next_url_function(self, driver, shop):
        """Detection goes by labels: a photo carousel labelled "Next" looks like a pagination control to it."""
        self.site(shop, carousel=True)
        with open_session(driver) as session:
            paginator = session.paginate(shop.origin + "/homes/for-sale")
            pages = driver.pages(paginator)

        assert pages[0].next_page_url() == shop.origin + "/property/101-main-street/photos/2"
        assert shop.paths == ["/homes/for-sale", "/property/101-main-street/photos/2"]
        assert len(pages) == 1
        assert paginator.stop_reason == "http_status"  # The traversal left the listing and ran into a 404

    def test_a_next_url_function_follows_the_pagination_control_past_the_carousels(self, driver, shop):
        self.site(shop, carousel=True)
        with open_session(driver) as session:
            paginator = session.paginate(
                shop.origin + "/homes/for-sale",
                next_url=lambda page: page.css("nav.pagination a.pagination-next::attr(href)").get(),
            )
            pages = driver.pages(paginator)

        assert shop.paths == ["/homes/for-sale", "/homes/for-sale?page=2", "/homes/for-sale?page=3"]
        assert [page.css("title::text").get() for page in pages] == [
            f"Homes for sale, page {number}" for number in (1, 2, 3)
        ]
        assert paginator.stop_reason == "no_next_page"
