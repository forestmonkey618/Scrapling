import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from unittest.mock import patch, MagicMock
from curl_cffi.curl import CurlError
from curl_cffi.const import CurlFollow

from scrapling.engines.static import _SyncSessionLogic as FetcherSession, FetcherClient
from scrapling.engines.toolbelt import ProxyRotator
from scrapling.engines.toolbelt.pagination import Paginator
from scrapling.fetchers import Fetcher


class TestFetcherSession:
    """Test FetcherSession functionality"""

    def test_fetcher_session_creation(self):
        """Test FetcherSession creation"""
        session = FetcherSession(timeout=30, retries=3, stealthy_headers=True)

        assert session._default_timeout == 30
        assert session._default_retries == 3

    def test_fetcher_session_context_manager(self):
        """Test FetcherSession as a context manager"""
        session = FetcherSession()

        with session as s:
            assert s == session
            assert session._curl_session is not None

        # Session should be cleaned up

    def test_fetcher_session_double_enter(self):
        """Test error on double entering"""
        session = FetcherSession()

        with session:
            with pytest.raises(RuntimeError):
                session.__enter__()

    def test_fetcher_client_creation(self):
        """Test FetcherClient creation"""
        client = FetcherClient()

        # Should not have context manager methods
        assert client.__enter__ is None
        assert client.__exit__ is None

    def test_session_level_proxy_is_applied(self):
        """Session-level proxy must reach the request, not be silently dropped (#295)"""
        proxy = "http://10.255.255.1:9999"

        with FetcherSession(proxy=proxy) as session:
            with (
                patch.object(session._curl_session, "request") as mocked_request,
                patch("scrapling.engines.static.ResponseFactory.from_http_request", return_value=MagicMock()),
            ):
                session.get("http://example.com")

            assert mocked_request.call_args.kwargs["proxy"] == proxy

    def test_per_request_proxy_overrides_session_proxy(self):
        """A per-request proxy must take precedence over the session-level proxy"""
        request_proxy = "http://10.255.255.2:9999"

        with FetcherSession(proxy="http://10.255.255.1:9999") as session:
            with (
                patch.object(session._curl_session, "request") as mocked_request,
                patch("scrapling.engines.static.ResponseFactory.from_http_request", return_value=MagicMock()),
            ):
                session.get("http://example.com", proxy=request_proxy)

            assert mocked_request.call_args.kwargs["proxy"] == request_proxy

    def test_proxy_rotates_per_retry_attempt(self):
        """With a rotator, every retry attempt must pull a fresh proxy"""
        rotator = ProxyRotator(["http://p1:8080", "http://p2:8080"])

        with FetcherSession(proxy_rotator=rotator, retries=2, retry_delay=0) as session:
            with (
                patch.object(session._curl_session, "request") as mocked_request,
                patch("scrapling.engines.static.ResponseFactory.from_http_request", return_value=MagicMock()),
            ):
                mocked_request.side_effect = [CurlError("transient"), MagicMock()]
                session.get("http://example.com")

            proxies_used = [call.kwargs["proxy"] for call in mocked_request.call_args_list]
            assert proxies_used == ["http://p1:8080", "http://p2:8080"]

    @pytest.mark.parametrize("retries", [0, -1, None])
    def test_retries_below_one_still_sends_the_request(self, retries):
        """A session-level retries below 1 must still send the request once instead of skipping it"""
        with FetcherSession(retries=retries, retry_delay=0) as session:
            with (
                patch.object(session._curl_session, "request") as mocked_request,
                patch("scrapling.engines.static.ResponseFactory.from_http_request", return_value=MagicMock()),
            ):
                session.get("http://example.com")

            assert mocked_request.call_count == 1

    def test_per_request_retries_below_one_still_sends_the_request(self):
        """A per-request retries of 0 must override the session default without skipping the request"""
        with FetcherSession(retries=3, retry_delay=0) as session:
            with (
                patch.object(session._curl_session, "request") as mocked_request,
                patch("scrapling.engines.static.ResponseFactory.from_http_request", return_value=MagicMock()),
            ):
                session.get("http://example.com", retries=0)

            assert mocked_request.call_count == 1

    def test_request_headers_replace_session_headers_regardless_of_case(self):
        """The server must receive one value per header, the per-request one, whatever the case"""

        class EchoHeaders(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(
                    {
                        "user_agent": self.headers.get_all("User-Agent") or [],
                        "authorization": self.headers.get_all("Authorization") or [],
                        "accept": self.headers.get_all("Accept") or [],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), EchoHeaders)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        session_headers = {"User-Agent": "SessionUA/1.0", "Authorization": "Bearer SESSION", "Accept": "text/plain"}
        try:
            with FetcherSession(headers=session_headers) as session:
                lowercase = session.get(url, headers={"user-agent": "RequestUA/2.0", "authorization": "Bearer REQUEST"})
                same_case = session.get(url, headers={"User-Agent": "RequestUA/2.0"})
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

        assert lowercase.json() == {
            "user_agent": ["RequestUA/2.0"],
            "authorization": ["Bearer REQUEST"],
            "accept": ["text/plain"],
        }
        assert same_case.json() == {
            "user_agent": ["RequestUA/2.0"],
            "authorization": ["Bearer SESSION"],
            "accept": ["text/plain"],
        }


class TestFollowRedirects:
    """Test follow_redirects string normalization to curl_cffi CurlFollow enum."""

    def _capture_allow_redirects(self, session, follow_redirects=None, **kwargs):
        """Helper: capture the allow_redirects kwarg passed to curl_cffi session.request."""
        with (
            patch.object(session._curl_session, "request") as mocked_request,
            patch("scrapling.engines.static.ResponseFactory.from_http_request", return_value=MagicMock()),
        ):
            mocked_request.return_value = MagicMock()
            get_kwargs = dict(kwargs)
            if follow_redirects is not None:
                get_kwargs["follow_redirects"] = follow_redirects
            session.get("http://example.com", **get_kwargs)
            return mocked_request.call_args.kwargs.get("allow_redirects")

    @pytest.mark.parametrize(
        "follow_redirects,expected",
        [
            ("all", CurlFollow.ALL),
            ("obeycode", CurlFollow.OBEYCODE),
            ("firstonly", CurlFollow.FIRSTONLY),
            ("safe", CurlFollow.SAFE),
        ],
    )
    def test_string_follow_redirects_normalized_to_enum(self, follow_redirects, expected):
        """String follow_redirects values must be converted to CurlFollow enum members."""
        with FetcherSession(retries=1, retry_delay=0) as session:
            allow_redirects = self._capture_allow_redirects(session, follow_redirects)
            assert allow_redirects == expected, (
                f"follow_redirects={follow_redirects!r} should normalize to {expected}, got {allow_redirects!r}"
            )

    @pytest.mark.parametrize("follow_redirects", [True, False])
    def test_boolean_follow_redirects_preserved(self, follow_redirects):
        """Boolean follow_redirects values must pass through unchanged."""
        with FetcherSession(retries=1, retry_delay=0) as session:
            allow_redirects = self._capture_allow_redirects(session, follow_redirects)
            assert allow_redirects == follow_redirects, (
                f"follow_redirects={follow_redirects!r} should be preserved, got {allow_redirects!r}"
            )

    def test_session_default_follow_redirects_applied(self):
        """Session-level follow_redirects default must be normalized and applied."""
        with FetcherSession(follow_redirects="all", retries=1, retry_delay=0) as session:
            allow_redirects = self._capture_allow_redirects(session, None)
            assert allow_redirects == CurlFollow.ALL

    def test_per_request_follow_redirects_overrides_session_default(self):
        """Per-request follow_redirects must override the session-level default."""
        with FetcherSession(follow_redirects="safe", retries=1, retry_delay=0) as session:
            allow_redirects = self._capture_allow_redirects(session, "all")
            assert allow_redirects == CurlFollow.ALL

    def test_invalid_string_follow_redirects_raises_valueerror(self):
        """Unsupported string values must still raise ValueError (not silently accepted)."""
        with FetcherSession(retries=1, retry_delay=0) as session:
            with pytest.raises(ValueError, match="Invalid follow_redirects value"):
                session.get("http://example.com", follow_redirects="invalid")

    def test_default_follow_redirects_is_safe(self):
        """The default follow_redirects must be CurlFollow.SAFE after normalization."""
        with FetcherSession(retries=1, retry_delay=0) as session:
            allow_redirects = self._capture_allow_redirects(session)
            assert allow_redirects == CurlFollow.SAFE

    def test_actual_redirect_follows_with_string_all(self, redirect_server):
        """follow_redirects='all' must actually follow an HTTP redirect (real curl_cffi handling)."""
        BASE = redirect_server

        with FetcherSession(retries=1, retry_delay=0) as session:
            resp = session.get(f"{BASE}/redirect-relative", follow_redirects="all")
        assert resp.url == f"{BASE}/final"
        assert resp.status == 200

    def test_actual_redirect_follows_with_string_obeycode(self, redirect_server):
        """follow_redirects='obeycode' must actually follow an HTTP redirect."""
        BASE = redirect_server

        with FetcherSession(retries=1, retry_delay=0) as session:
            resp = session.get(f"{BASE}/redirect-relative", follow_redirects="obeycode")
        assert resp.url == f"{BASE}/final"
        assert resp.status == 200

    def test_actual_redirect_follows_with_string_firstonly(self, redirect_server):
        """follow_redirects='firstonly' must actually follow an HTTP redirect."""
        BASE = redirect_server

        with FetcherSession(retries=1, retry_delay=0) as session:
            resp = session.get(f"{BASE}/redirect-relative", follow_redirects="firstonly")
        assert resp.url == f"{BASE}/final"
        assert resp.status == 200

    def test_actual_redirect_follows_with_bool_true(self, redirect_server):
        """follow_redirects=True must actually follow an HTTP redirect."""
        BASE = redirect_server

        with FetcherSession(retries=1, retry_delay=0) as session:
            resp = session.get(f"{BASE}/redirect-relative", follow_redirects=True)
        assert resp.url == f"{BASE}/final"
        assert resp.status == 200

    def test_actual_redirect_disabled_with_bool_false(self, redirect_server):
        """follow_redirects=False must NOT follow redirects."""
        BASE = redirect_server

        with FetcherSession(retries=1, retry_delay=0) as session:
            resp = session.get(f"{BASE}/redirect-relative", follow_redirects=False)
        assert resp.url == f"{BASE}/redirect-relative"
        assert resp.status == 302
        assert len(resp.history) == 0

    def test_actual_redirect_chain_with_string_all(self, redirect_server):
        """follow_redirects='all' must follow a multi-hop redirect chain."""
        BASE = redirect_server

        with FetcherSession(retries=1, retry_delay=0) as session:
            resp = session.get(f"{BASE}/redirect-chain-1", follow_redirects="all")
        assert resp.url == f"{BASE}/final"
        assert resp.status == 200
        assert len(resp.history) == 2
        assert resp.history[0].url == f"{BASE}/redirect-chain-1"
        assert resp.history[1].url == f"{BASE}/redirect-chain-2"

    def test_actual_redirect_firstonly_follows_single_redirect(self, redirect_server):
        """follow_redirects='firstonly' must follow a single redirect (works like ALL for one hop)."""
        BASE = redirect_server

        with FetcherSession(retries=1, retry_delay=0) as session:
            resp = session.get(f"{BASE}/redirect-relative", follow_redirects="firstonly")
        assert resp.url == f"{BASE}/final"
        assert resp.status == 200

    def test_actual_redirect_obeycode_follows_standard_redirect(self, redirect_server):
        """follow_redirects='obeycode' must follow a standard 302 redirect (same as ALL)."""
        BASE = redirect_server

        with FetcherSession(retries=1, retry_delay=0) as session:
            resp = session.get(f"{BASE}/redirect-relative", follow_redirects="obeycode")
        assert resp.url == f"{BASE}/final"
        assert resp.status == 200

    @pytest.mark.parametrize("follow_redirects", ["ALL", "OBEYCODE", "FirstOnly"])
    def test_case_insensitive_follow_redirects(self, redirect_server, follow_redirects):
        """follow_redirects string values must be case-insensitive.

        Note: "Safe" is excluded because it triggers SSRF protection for localhost redirects.
        """
        BASE = redirect_server

        with FetcherSession(retries=1, retry_delay=0) as session:
            resp = session.get(f"{BASE}/redirect-relative", follow_redirects=follow_redirects)
        assert resp.url == f"{BASE}/final"
        assert resp.status == 200


def curl_response(url, body, status=200):
    """What curl_cffi returns for a request, as far as a `Response` is made of it."""
    return SimpleNamespace(
        url=url,
        content=body.encode(),
        status_code=status,
        reason="OK",
        encoding="utf-8",
        cookies={},
        headers={},
        request=None,
        history=[],
    )


class Listing:
    """Stands in for `request()` of the curl session: a listing of three pages on http://example.com.

    `failures` maps a page number to the errors its requests raise, one per attempt, before the page is served.
    Every attempt is recorded with the arguments curl received.
    """

    def __init__(self, failures=None):
        self.failures = {number: list(errors) for number, errors in (failures or {}).items()}
        self.attempts = []

    def __call__(self, method, **arguments):
        self.attempts.append(arguments)
        url = arguments["url"]
        number = int(url.rpartition("=")[2]) if "page=" in url else 1
        if self.failures.get(number):
            raise self.failures[number].pop(0)
        link = f'<a href="/list?page={number + 1}">Next</a>' if number < 3 else ""
        return curl_response(url, f"<html><body><h1>Page {number}</h1>{link}</body></html>")

    @property
    def urls(self):
        return [arguments["url"] for arguments in self.attempts]


class TestPaginate:
    """What `paginate()` hands to `get()`, and through it to curl, for every page."""

    START = "http://example.com/list?page=1"
    PAGES = [f"http://example.com/list?page={number}" for number in (1, 2, 3)]

    def test_paginate_returns_a_lazy_paginator(self):
        listing = Listing()
        with FetcherSession() as session:
            with patch.object(session._curl_session, "request", side_effect=listing):
                paginator = session.paginate(self.START, page_delay=0)
                assert type(paginator) is Paginator
                assert listing.attempts == []
                assert [page.url for page in paginator] == self.PAGES
        assert paginator.stop_reason == "no_next_page"

    @pytest.mark.parametrize(
        "session_options,ordinary",
        [
            ({}, CurlFollow.SAFE),
            ({"follow_redirects": "safe"}, CurlFollow.SAFE),
            ({"follow_redirects": True}, True),
            ({"follow_redirects": "all"}, CurlFollow.ALL),
            ({"follow_redirects": "obeycode"}, CurlFollow.OBEYCODE),
            ({"follow_redirects": "firstonly"}, CurlFollow.FIRSTONLY),
            ({"follow_redirects": True, "max_redirects": -1}, True),
        ],
    )
    def test_every_page_is_requested_with_redirects_switched_off(self, session_options, ordinary):
        """Whatever the session follows on its own, curl is told not to follow anything for a page."""
        listing = Listing()
        with FetcherSession(**session_options) as session:
            with patch.object(session._curl_session, "request", side_effect=listing):
                assert len(list(session.paginate(self.START, page_delay=0))) == 3
                assert len(list(session.paginate(self.START, page_delay=0, follow_redirects=False))) == 3
                session.get("http://example.com/other")

        assert [arguments["allow_redirects"] for arguments in listing.attempts[:6]] == [False] * 6
        # The request that is not a page is sent the way the session is set up
        assert listing.attempts[6]["allow_redirects"] == ordinary
        assert listing.attempts[6]["allow_redirects"] is not False

    @pytest.mark.parametrize(
        "options,error",
        [
            ({"follow_redirects": True}, ValueError),
            ({"follow_redirects": "safe"}, ValueError),
            ({"follow_redirects": "all"}, ValueError),
            ({"max_redirects": 3}, ValueError),
            ({"allow_redirects": True}, TypeError),
            ({"stream": True}, TypeError),
            ({"proxy_rotator": ProxyRotator(["http://127.0.0.1:9"])}, TypeError),
            ({"selector_config": {"adaptive_domain": "example.org"}}, ValueError),
        ],
    )
    def test_options_that_would_undo_the_protection_never_reach_curl(self, options, error):
        listing = Listing()
        with FetcherSession() as session:
            with patch.object(session._curl_session, "request", side_effect=listing):
                with pytest.raises(error):
                    session.paginate(self.START, page_delay=0, **options)
        assert listing.attempts == []

    def test_params_reach_curl_with_the_first_page_only(self):
        listing = Listing()
        with FetcherSession() as session:
            with patch.object(session._curl_session, "request", side_effect=listing):
                pages = list(session.paginate("http://example.com/list", page_delay=0, params={"page": "1"}))

        assert len(pages) == 3
        assert [arguments.get("params") for arguments in listing.attempts] == [{"page": "1"}, None, None]
        assert listing.urls == ["http://example.com/list", self.PAGES[1], self.PAGES[2]]

    def test_the_other_request_options_reach_curl_with_every_page(self):
        listing = Listing()
        options = {
            "headers": {"X-Token": "token"},
            "cookies": {"sid": "one"},
            "timeout": 7,
            "proxy": "http://10.255.255.1:9999",
            "auth": ("user", "password"),
            "verify": False,
            "default_encoding": "shift_jis",
        }
        with FetcherSession(timeout=11, headers={"X-Session": "session"}) as session:
            with patch.object(session._curl_session, "request", side_effect=listing):
                assert len(list(session.paginate(self.START, page_delay=0, **options))) == 3
                assert len(list(session.paginate(self.START, page_delay=0))) == 3

        for arguments in listing.attempts[:3]:
            assert arguments["headers"]["X-Token"] == "token"
            assert arguments["headers"]["X-Session"] == "session"
            assert arguments["cookies"] == {"sid": "one"}
            assert arguments["timeout"] == 7
            assert arguments["proxy"] == "http://10.255.255.1:9999"
            assert arguments["auth"] == ("user", "password")
            assert arguments["verify"] is False
            assert arguments["default_encoding"] == "shift_jis"
        for arguments in listing.attempts[3:]:
            assert "default_encoding" not in arguments
            assert "X-Token" not in arguments["headers"]
            assert arguments["headers"]["X-Session"] == "session"
            assert "cookies" not in arguments
            assert arguments["timeout"] == 11
            assert arguments["verify"] is True

    def test_a_page_is_one_get_however_often_the_session_retries_it(self):
        """The page limit counts pages: the attempts the session spends on a page do not use it up."""
        listing = Listing({2: [CurlError("reset"), CurlError("reset")]})
        real_get = FetcherSession.get
        with FetcherSession(retries=3, retry_delay=0) as session:
            with (
                patch.object(session._curl_session, "request", side_effect=listing),
                patch.object(FetcherSession, "get", autospec=True, side_effect=real_get) as get,
            ):
                paginator = session.paginate(self.START, page_delay=0, page_limit=3)
                pages = list(paginator)

        assert [page.url for page in pages] == self.PAGES
        assert get.call_count == 3
        assert [call.args[1] for call in get.call_args_list] == self.PAGES
        assert listing.urls == [self.PAGES[0], self.PAGES[1], self.PAGES[1], self.PAGES[1], self.PAGES[2]]
        assert paginator.stop_reason == "page_limit"

    def test_a_page_that_keeps_failing_ends_the_traversal_with_the_error_of_the_session(self):
        errors = [CurlError("first"), CurlError("second"), CurlError("third")]
        listing = Listing({2: errors})
        with FetcherSession(retries=3, retry_delay=0) as session:
            with patch.object(session._curl_session, "request", side_effect=listing):
                paginator = session.paginate(self.START, page_delay=0)
                first = next(paginator)
                with pytest.raises(CurlError) as caught:
                    next(paginator)

                assert caught.value is errors[2]
                assert paginator.stop_reason == "error"
                assert paginator.last_response is first
                assert listing.urls == [self.PAGES[0]] + [self.PAGES[1]] * 3
                # The traversal is over: it does not try the page again, and the session is as usable as before
                assert list(paginator) == []
                assert len(listing.attempts) == 4
                assert session.get(self.PAGES[1]).status == 200

    def test_retries_given_to_paginate_are_the_retries_of_every_page(self):
        listing = Listing({1: [CurlError("reset")], 2: [CurlError("reset"), CurlError("reset")]})
        with FetcherSession(retries=5, retry_delay=0) as session:
            with patch.object(session._curl_session, "request", side_effect=listing):
                paginator = session.paginate(self.START, page_delay=0, retries=2, retry_delay=0)
                assert next(paginator).url == self.PAGES[0]
                with pytest.raises(CurlError):
                    next(paginator)
        assert listing.urls == [self.PAGES[0]] * 2 + [self.PAGES[1]] * 2

    def test_the_proxy_rotator_of_the_session_chooses_the_proxy_of_every_attempt(self):
        """A page is requested like any other request of the session, so the proxies rotate from page to page."""
        listing = Listing({2: [CurlError("reset")]})
        rotator = ProxyRotator(["http://p1:8080", "http://p2:8080", "http://p3:8080"])
        with FetcherSession(proxy_rotator=rotator, retries=2, retry_delay=0) as session:
            with patch.object(session._curl_session, "request", side_effect=listing):
                assert len(list(session.paginate(self.START, page_delay=0))) == 3

        assert listing.urls == [self.PAGES[0], self.PAGES[1], self.PAGES[1], self.PAGES[2]]
        assert [arguments["proxy"] for arguments in listing.attempts] == [
            "http://p1:8080",
            "http://p2:8080",
            "http://p3:8080",
            "http://p1:8080",
        ]

    def test_a_one_shot_client_does_not_paginate(self):
        """Pagination belongs to sessions: a client that keeps nothing between two requests refuses it."""
        with pytest.raises(NotImplementedError, match="FetcherSession"):
            FetcherClient().paginate(self.START)
        assert not hasattr(Fetcher, "paginate")
