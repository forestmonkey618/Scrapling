"""
Bounded, same-origin traversal of the pages of a listing, used by the sessions' ``paginate()`` methods.

Every decision of a traversal (which URL is requested next, when the traversal ends and why) is taken by
``_Traversal``, which sends no request and never waits. ``Paginator`` and ``AsyncPaginator`` only wait and send
the one request a traversal asks for, so synchronous and asynchronous sessions behave the same way.
"""

import re
from math import isfinite
from threading import Lock
from hashlib import blake2b
from ipaddress import IPv6Address
from asyncio import sleep as _async_sleep
from typing import AsyncIterator, NamedTuple
from inspect import iscoroutine, iscoroutinefunction
from urllib.parse import urljoin, urlsplit, urlunsplit
from time import monotonic as _monotonic, sleep as _sleep

from scrapling.core.utils import log
from scrapling.core._types import (
    Any,
    Set,
    cast,
    Tuple,
    Literal,
    Mapping,
    Callable,
    Iterator,
    Optional,
    Awaitable,
)
from scrapling.engines.toolbelt.custom import Response, _origin_key

__all__ = ["Paginator", "AsyncPaginator", "StopReason", "NextUrl"]

StopReason = Literal[
    "no_next_page",
    "page_limit",
    "loop",
    "invalid_next_url",
    "cross_origin",
    "redirect",
    "http_status",
    "error",
]
NextUrl = Callable[[Response], Optional[str]]


class _BlockedNavigation(Exception):
    """Internal: a transport intentionally blocked a navigation before it was transmitted.

    Browser guards raise this to end the traversal with a deterministic terminal stop reason instead of an
    error, without fabricating a `Response`. Static sessions never raise it.
    """

    def __init__(self, reason: StopReason, detail: str) -> None:
        super().__init__(detail)
        self.reason: StopReason = reason
        self.detail: str = detail


# URL parsers disagree about ASCII whitespace, control characters and backslashes: one drops them, another
# encodes them, a third reads a backslash as a slash. A URL holding any of them is never requested, so the URL
# that was checked is the URL that is sent.
_UNSAFE_URL_CHARACTERS = re.compile(r"[\x00-\x20\x7f\\]")
# The whole authority of a URL: a bracketed IPv6 address or a host name / IPv4 address, then an optional port.
# It leaves no room for credentials (``user:password@``) or for a percent-encoded host.
_AUTHORITY = re.compile(r"(?:\[(?P<ipv6>[0-9A-Fa-f:.]+)\]|(?P<name>(?:[A-Za-z0-9._-]|[^\x00-\x7f])+))(?::[0-9]*)?")
# What HTML allows around the URL of a link
_URL_PADDING = " \t\n\r\f"


class _Target(NamedTuple):
    """A URL the traversal may request."""

    url: str  # The URL to request: without its fragment, which is never sent to a server
    origin: Tuple  # (scheme, host, port)
    key: Tuple  # (path, query): what makes two URLs of one origin the same page for loop detection


class _Step(NamedTuple):
    """The one request of an iteration step."""

    url: str
    options: Mapping[str, Any]
    not_before: float  # Reading of the monotonic clock the request has to wait for

    def wait(self, now: float) -> float:
        """Seconds left to wait at the clock reading `now`."""
        return max(0.0, self.not_before - now)


def _target(url: str, *, idna_hosts: bool = False) -> _Target:
    """Check that `url` is an absolute http(s) URL the traversal may request and split it.

    Two URLs have the same origin when they agree on scheme, host and port, compared the way
    `Response.next_page_url()` compares them: IPv6 addresses are compressed, IPv4 addresses are expanded
    to the dotted quad and ASCII names are lowercased, so the same host spelled in different notations
    compares equal; a host name with non-ASCII characters is compared exactly as it is written, unless
    ``idna_hosts`` is set, in which case it is compared after IDNA encoding (the browser sessions set
    it, because the browser itself reports the A-label spelling). A host that cannot be normalized with
    certainty is rejected, including a host with a code point that NFKC-normalizes to a label separator the
    WHATWG parser does not share — such names are refused, never requested.

    Two URLs of one origin are the same page when they have the same path (an empty path is ``/``) and the
    same query string. The path and the query are compared as they are written: the order of the query
    parameters, repeated parameters, letter case and percent-encoding are all kept, so different pages are
    never taken for one.

    :raises ValueError: With the reason, when the URL must not be requested.
    """
    if _UNSAFE_URL_CHARACTERS.search(url):
        raise ValueError("it contains whitespace, a control character or a backslash")
    try:
        parts = urlsplit(url)
    except ValueError:
        raise ValueError("it cannot be parsed") from None
    if parts.scheme not in ("http", "https"):
        raise ValueError("it is not an absolute http or https URL")

    authority = _AUTHORITY.fullmatch(parts.netloc)
    if authority is None:
        raise ValueError("it carries credentials" if "@" in parts.netloc else "its host or port is malformed")
    try:
        if authority["ipv6"]:
            IPv6Address(authority["ipv6"])  # Older patch releases of Python do not check a bracketed host
        scheme, host, port = _origin_key(url, idna_hosts=idna_hosts)
    except ValueError:
        raise ValueError("its host or port is malformed") from None

    request_url = url.partition("#")[0]
    if not parts.path:
        # Written out, the path leaves no doubt about where the host ends: "https://host?next=@other" is
        # requested as "https://host/?next=@other"
        request_url = urlunsplit((parts.scheme, parts.netloc, "/", parts.query, ""))

    return _Target(request_url, (scheme, host, port), (parts.path or "/", parts.query))


class _Traversal:
    """The state and the decisions of one traversal. It sends no request, never waits and reads no clock."""

    __slots__ = (
        "_start",
        "_visited",
        "_digests",
        "_page_limit",
        "_page_delay",
        "_next_url",
        "_first_options",
        "_next_options",
        "_requested",
        "_requested_key",
        "_yielded",
        "_not_before",
        "_step",
        "stop_reason",
        "last_response",
        "_idna_hosts",
    )

    def __init__(
        self,
        url: str,
        page_limit: int,
        page_delay: float,
        next_url: Optional[NextUrl],
        detect_duplicate_content: bool,
        first_options: Optional[Mapping[str, Any]],
        next_options: Optional[Mapping[str, Any]],
        idna_hosts: bool = False,
    ) -> None:
        if not isinstance(url, str):
            raise TypeError(f"The URL to paginate must be a string, got {type(url).__name__}")
        try:
            start = _target(url, idna_hosts=idna_hosts)
        except ValueError as error:
            raise ValueError(f"Pagination cannot start from this URL: {error}") from None

        if isinstance(page_limit, bool) or not isinstance(page_limit, int):
            raise TypeError(f"page_limit must be an integer, got {type(page_limit).__name__}")
        if page_limit < 1:
            raise ValueError("page_limit must be at least 1")

        if isinstance(page_delay, bool) or not isinstance(page_delay, (int, float)):
            raise TypeError(f"page_delay must be a number of seconds, got {type(page_delay).__name__}")
        try:
            delay = float(page_delay)
        except OverflowError:
            delay = float("inf")
        if not isfinite(delay) or delay < 0:
            raise ValueError(f"page_delay must be a finite number of seconds that is not negative, got {delay}")

        if next_url is not None:
            if not callable(next_url):
                raise TypeError(f"next_url must be a function or None, got {type(next_url).__name__}")
            if iscoroutinefunction(next_url) or iscoroutinefunction(getattr(next_url, "__call__", None)):
                raise TypeError("next_url must be a regular function: asynchronous callbacks are not supported")

        if not isinstance(detect_duplicate_content, bool):
            raise TypeError(
                f"detect_duplicate_content must be True or False, got {type(detect_duplicate_content).__name__}"
            )

        self._start = start
        self._digests: Optional[Set[bytes]] = set() if detect_duplicate_content else None
        self._page_limit = page_limit
        self._page_delay = delay
        self._next_url = next_url
        self._first_options = dict(first_options or {})
        self._next_options = dict(next_options or {})
        # The URLs that count as visited: the URLs the traversal requested, as they are written, and the URLs
        # the responses reported. `params` that only the first request carries are added to its URL alone:
        # the start URL as it is written is then not the URL that is requested, and a link to it leads to
        # another page. It counts as visited only once the first response reports it (see `accept()`) or
        # once it is requested for itself.
        params = self._first_options.get("params")
        self._visited: Set[Tuple] = set() if params and params != self._next_options.get("params") else {start.key}
        self._requested = 0  # Pages requested so far. Retries inside one request are the session's business
        self._requested_key: Tuple = start.key
        self._yielded = 0
        self._not_before = float("-inf")
        self._step = Lock()  # Held for the length of an iteration step
        self.stop_reason: Optional[StopReason] = None
        self.last_response: Optional[Response] = None
        self._idna_hosts = idna_hosts

    def begin(self) -> None:
        """Enter an iteration step. Steps of one traversal never overlap, in tasks or in threads."""
        if not self._step.acquire(blocking=False):
            raise RuntimeError("This paginator is already fetching a page; wait for that page before the next one")

    def end(self) -> None:
        """Leave the iteration step entered with `begin()`."""
        self._step.release()

    def fail(self) -> None:
        """End the traversal because an exception, or a cancellation, interrupted a step."""
        if self.stop_reason is None:
            self.stop_reason = "error"

    def next_step(self) -> Optional[_Step]:
        """Decide the next request, or return ``None`` when the traversal is over (`stop_reason` tells why)."""
        if self.stop_reason is not None:
            return None

        if self._requested == 0:
            target, options = self._start, self._first_options
        else:
            if self._requested >= self._page_limit:
                # The limit ends the traversal before the page is searched for a next link: whether more
                # pages exist is neither known nor looked up.
                self._stop("page_limit", f"the limit of {self._page_limit} page(s) was reached")
                return None
            following = self._following_target(cast(Response, self.last_response))
            if following is None:
                return None
            target, options = following, self._next_options

        self._requested += 1
        self._requested_key = target.key
        return _Step(target.url, options, self._not_before)

    def accept(self, response: Response, now: float) -> bool:
        """Record the response of the step's request, received at the clock reading `now`.

        :return: True when the response is a page for the caller. False ends the traversal: the response is
            kept in `last_response` and `stop_reason` tells why it was turned down.
        """
        self.last_response = response
        self._not_before = now + self._page_delay
        status = response.status

        # The session sends these requests with redirects switched off, so a response comes from the URL that
        # was requested. Should one ever come from somewhere else, or after a redirect, it is not trusted.
        try:
            final = _target(response.url, idna_hosts=self._idna_hosts)
        except (TypeError, ValueError):
            final = None
        if final is None or final.origin != self._start.origin:
            self._stop("cross_origin", f"a response ({status}) came from outside the origin of the listing")
            return False
        if response.history:
            self._stop("redirect", f"{final.url} was reached through a redirect, and redirects are not followed")
            return False

        if 300 <= status < 400:
            self._stop("redirect", f"{final.url} answered with a redirect ({status}), which is not followed")
            return False
        if not 200 <= status < 300:
            self._stop("http_status", f"{final.url} answered with the status {status}")
            return False

        if final.key != self._requested_key and final.key in self._visited:
            # The client can spell a URL differently when it sends it (percent-encoding, dot segments)
            self._stop("loop", f"{final.url} was already visited")
            return False
        # The URL a response reports is the URL the client requested. For a first page with `params`, it is
        # the only record of that URL
        self._visited.add(final.key)

        if self._digests is not None:
            digest = blake2b(response.body, digest_size=16).digest()
            if digest in self._digests:
                self._stop("loop", f"{final.url} has exactly the content of a page that was already visited")
                return False
            self._digests.add(digest)

        self._yielded += 1
        return True

    def _following_target(self, page: Response) -> Optional[_Target]:
        """Find and check the URL that follows `page`. ``None`` means the traversal is over."""
        if self._next_url is None:
            # The traversal knows whether the browser engine reported A-label hosts; tell the default
            # detection by setting the internal flag on the response (kept out of the signature so
            # the call stays compatible with one-argument ``next_page_url`` implementations).
            try:
                setattr(page, "_next_page_url_idna_hosts", self._idna_hosts)
            except AttributeError:
                pass
            found = page.next_page_url()
        else:
            found = self._next_url(page)
        if found is None:
            self._stop("no_next_page", "the last page has no next-page link")
            return None
        if not isinstance(found, str):
            if iscoroutine(found):
                found.close()  # It is not awaited; closing it keeps Python from warning about that later
            self._stop("invalid_next_url", f"next_url returned {type(found).__name__}, not a string or None")
            return None

        # `str()` turns a subclass, such as the `TextHandler` a selector returns, into a plain string
        candidate = str(found).strip(_URL_PADDING)
        if not candidate:
            self._stop("no_next_page", "the last page has no next-page link")
            return None

        try:
            # Checked here as well, because joining URLs drops some of these characters without a word
            if _UNSAFE_URL_CHARACTERS.search(candidate):
                raise ValueError("it contains whitespace, a control character or a backslash")
            target = _target(urljoin(page.url, candidate), idna_hosts=self._idna_hosts)
        except ValueError as error:
            self._stop("invalid_next_url", f"the next-page URL cannot be used: {error}")
            return None

        if target.origin != self._start.origin:
            self._stop("cross_origin", f"the next-page URL {target.url} is outside the origin of the listing")
            return None
        if target.key in self._visited:
            self._stop("loop", f"{target.url} was already visited")
            return None

        self._visited.add(target.key)
        return target

    def _stop(self, reason: StopReason, detail: str) -> None:
        self.stop_reason = reason
        report = log.info if reason in ("no_next_page", "page_limit") else log.warning
        report(f"Pagination stopped after {self._yielded} page(s) ({reason}): {detail}")


class _PaginatorBase:
    __slots__ = ("_fetch", "_traversal")

    def __init__(
        self,
        fetch: Callable[..., Any],
        url: str,
        *,
        page_limit: int = 10,
        page_delay: float = 1.0,
        next_url: Optional[NextUrl] = None,
        detect_duplicate_content: bool = True,
        first_options: Optional[Mapping[str, Any]] = None,
        next_options: Optional[Mapping[str, Any]] = None,
        idna_hosts: bool = False,
    ) -> None:
        """
        :param fetch: The session's GET method. It is called as ``fetch(url, **options)``, once per page.
        :param url: The URL of the first page. Its origin is the only origin the traversal requests.
        :param page_limit: The highest number of pages to request. A positive integer.
        :param page_delay: The least number of seconds between receiving a page and requesting the next one.
        :param next_url: A function that takes a page and returns the URL of the next one, or ``None`` when
            there is none. Without it, `Response.next_page_url()` decides.
        :param detect_duplicate_content: End the traversal when a page has exactly the content of an earlier one.
        :param first_options: The request options of the first page. With `params` among them, the first page
            counts as visited under the URL its response reports, not under `url` as it is written.
        :param next_options: The request options of every later page.
        :raises TypeError: If an argument has the wrong type.
        :raises ValueError: If the URL, the limit or the delay cannot be used.
        """
        self._fetch = fetch
        self._traversal = _Traversal(
            url,
            page_limit,
            page_delay,
            next_url,
            detect_duplicate_content,
            first_options,
            next_options,
            idna_hosts,
        )

    @property
    def stop_reason(self) -> Optional[StopReason]:
        """Why the traversal ended. ``None`` while it has not ended, which includes a caller who stopped iterating.

        - ``"no_next_page"``: the last page has no next-page link.
        - ``"page_limit"``: `page_limit` pages were requested. Whether more pages exist was not looked up.
        - ``"loop"``: the next URL was already visited, or a page had exactly the content of an earlier page.
        - ``"invalid_next_url"``: the next-page URL cannot be requested (not http(s), malformed, with credentials).
        - ``"cross_origin"``: the next-page URL, or a response, is outside the origin of the first URL.
        - ``"redirect"``: a page answered with a redirect (a 3xx status). Redirects are not followed.
        - ``"http_status"``: a page answered with another status outside 200-299.
        - ``"error"``: an exception or a cancellation interrupted the traversal. It was raised to the caller.
        """
        return self._traversal.stop_reason

    @property
    def last_response(self) -> Optional[Response]:
        """The last response that was received, including one that was turned down and not handed over."""
        return self._traversal.last_response


class Paginator(_PaginatorBase, Iterator[Response]):
    """A lazy iterator over the pages of a listing, returned by ``paginate()`` of a synchronous session.

    Each step of the iteration sends at most one request through the session, so nothing is requested before
    the iteration starts or after it is abandoned. The iterator owns no resources and keeps no page but the
    last one, and the session stays usable whatever way the traversal ends.
    One step runs at a time: asking for the next page while a page is being fetched raises ``RuntimeError``.
    """

    __slots__ = ()

    def __iter__(self) -> "Paginator":
        return self

    def __next__(self) -> Response:
        traversal = self._traversal
        traversal.begin()
        try:
            step = traversal.next_step()
            if step is not None:
                wait = step.wait(_monotonic())
                if wait > 0:
                    _sleep(wait)
                response = self._fetch(step.url, **step.options)
                if traversal.accept(response, _monotonic()):
                    return response
        except _BlockedNavigation as error:
            # A browser guard blocked the navigation on purpose: a terminal stop, not an exception to the caller
            traversal._stop(error.reason, error.detail)
            raise StopIteration from None
        except StopIteration as error:
            # Raised from here, it would pass for the end of the pages. Generators rule the same way
            traversal.fail()
            raise RuntimeError("StopIteration was raised while a page was being fetched") from error
        except BaseException:
            traversal.fail()
            raise
        finally:
            traversal.end()
        raise StopIteration


class AsyncPaginator(_PaginatorBase, AsyncIterator[Response]):
    """A lazy asynchronous iterator over the pages of a listing, returned by ``paginate()`` of an asynchronous session.

    Use it with ``async for``. Each step of the iteration sends at most one request through the session and
    starts no background work, so leaving the loop early or cancelling the task leaves nothing to clean up.
    One step runs at a time: asking for the next page while a page is being fetched raises ``RuntimeError``.
    """

    __slots__ = ()

    def __aiter__(self) -> "AsyncPaginator":
        return self

    async def __anext__(self) -> Response:
        traversal = self._traversal
        traversal.begin()
        try:
            step = traversal.next_step()
            if step is not None:
                wait = step.wait(_monotonic())
                if wait > 0:
                    await _async_sleep(wait)
                response = await cast(Awaitable[Response], self._fetch(step.url, **step.options))
                if traversal.accept(response, _monotonic()):
                    return response
        except _BlockedNavigation as error:
            # A browser guard blocked the navigation on purpose: a terminal stop, not an exception to the caller
            traversal._stop(error.reason, error.detail)
            raise StopAsyncIteration from None
        except StopAsyncIteration as error:
            # Raised from here, it would pass for the end of the pages. Asynchronous generators rule the same way
            traversal.fail()
            raise RuntimeError("StopAsyncIteration was raised while a page was being fetched") from error
        except BaseException:
            traversal.fail()
            raise
        finally:
            traversal.end()
        raise StopAsyncIteration
