"""Origin normalization for browser pagination.

Chromium serializes accepted host names differently from Python's ``urlsplit``: Unicode names become
IDNA A-labels, IPv6 addresses are compressed, and abbreviated IPv4 notations (short dotted form, octal,
hexadecimal, the 32-bit integer form) are expanded. These tests pin that the navigation guard and the
shared pagination traversal normalize both sides the same way, in both synchronous and asynchronous
sessions, so a listing page spelled in any accepted notation is the listing page, wherever it is
written: the start URL, a next-page URL, a request the browser intercepts, or the effective response URL.

They also pin the refusal side: ambiguous hosts (a trailing numeric label that is not a valid IPv4
address, more than four IPv4 parts, a percent-encoded or credentialed authority, a port out of range)
are rejected before any request, and genuinely different schemes, hosts and ports are still cross-origin.

These tests spin up a real browser and local HTTP origins (IPv4 and IPv6), so they are marked
``pytest.mark.browser``. No external site is involved; the IDNA tests map the test domains onto the
loopback with ``--host-resolver-rules``.
"""

import socket
import threading
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scrapling.fetchers import AsyncStealthySession, StealthySession
from scrapling.engines.toolbelt.custom import _origin_key
from scrapling.engines.toolbelt.pagination import _target
from scrapling.engines._browsers._navigation_guard import origin_of


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        path = self.path
        with server.lock:
            server.requests.append(path)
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
    """One HTTP origin bound to 127.0.0.1 with programmable routes and a request log."""

    def __init__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.daemon_threads = True
        self.server.routes = {}
        self.server.requests = []
        self.server.lock = threading.Lock()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def port(self):
        return self.server.server_address[1]

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def reset(self):
        with self.server.lock:
            self.server.routes.clear()
            self.server.requests.clear()

    def serve(self, path, body, status=200, headers=None):
        with self.server.lock:
            self.server.routes[path] = (status, body, dict(headers or {}))

    def paths(self):
        with self.server.lock:
            return list(self.server.requests)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class _IPv6Origin(_Origin):
    """One HTTP origin bound to [::1]."""

    class _Server6(ThreadingHTTPServer):
        address_family = socket.AF_INET6

    def __init__(self):
        self.server = _IPv6Origin._Server6(("::1", 0), _Handler)
        self.server.daemon_threads = True
        self.server.routes = {}
        self.server.requests = []
        self.server.lock = threading.Lock()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://[::1]:{self.port}"

    @property
    def expanded_url(self):
        return f"http://[0:0:0:0:0:0:0:1]:{self.port}"


@pytest.fixture(scope="module")
def origins():
    origin, origin6 = _Origin(), _IPv6Origin()
    try:
        yield origin, origin6
    finally:
        origin.close()
        origin6.close()


@pytest.fixture()
def clean_origins(origins):
    ipv4, ipv6 = origins
    ipv4.reset()
    ipv6.reset()
    return ipv4, ipv6


def _session_kwargs(**extra):
    # ``service_workers`` must be blocked for pagination; the fingerprint flags of the default
    # configuration are what the rest of the browser test suite uses
    return dict(
        headless=True,
        google_search=False,
        timeout=8000,
        additional_args={"service_workers": "block"},
        **extra,
    )


def _listing(count):
    """Serve ``count`` list pages, each linking to the next one (server-relative)."""
    routes = {}
    for n in range(1, count + 1):
        following = f"<a href='/list?page={n + 1}'>Next</a>" if n < count else ""
        routes[f"/list?page={n}"] = (200, f"<html><body><h1>Page {n}</h1>{following}</body></html>", {})
    return routes


def _absolute_listing(base, count):
    """Serve ``count`` list pages linking to the next one with absolute URLs rooted at ``base``."""
    routes = {}
    for n in range(1, count + 1):
        following = f"<a href='{base}/list?page={n + 1}'>Next</a>" if n < count else ""
        routes[f"/list?page={n}"] = (200, f"<html><body><h1>Page {n}</h1>{following}</body></html>", {})
    return routes


class TestOriginNormalizationUnits:
    @pytest.mark.parametrize(
        "a,b",
        [
            ("http://[0:0:0:0:0:0:0:1]/list", "http://[::1]/list"),
            ("http://[0:0:0:0:0::1]/list", "http://[::1]/list"),
            ("http://[::ffff:127.0.0.1]/list", "http://[::ffff:7f00:1]/list"),
            ("http://2130706433/list", "http://127.0.0.1/list"),
            ("http://127.1/list", "http://127.0.0.1/list"),
            ("http://127.0.1/list", "http://127.0.0.1/list"),
            ("http://0x7f.1/list", "http://127.0.0.1/list"),
            ("http://0x7f000001/list", "http://127.0.0.1/list"),
            ("http://017700000001/list", "http://127.0.0.1/list"),
            ("http://XN--BCHER-KVA.de/list", "http://xn--bcher-kva.de/list"),  # all-ASCII A-label, ASCII-cased
            ("http://example.com:80/", "http://example.com/"),
            ("https://example.com:443/", "https://example.com/"),
            ("HTTP://EXAMPLE.COM/", "http://example.com/"),
            ("http://example.com:/list", "http://example.com/list"),  # empty port means the default port
        ],
    )
    def test_equivalent_spellings_share_an_origin(self, a, b):
        assert origin_of(a) is not None
        assert origin_of(a) == origin_of(b)
        assert _origin_key(a) == _origin_key(b)
        assert _target(a).origin == _target(b).origin

    @pytest.mark.parametrize(
        "a,b",
        [
            ("http://bücher.de/list", "http://xn--bcher-kva.de/list"),
            ("http://BÜCHER.DE/list", "http://xn--bcher-kva.de/list"),
            ("http://münchen.de/list", "http://xn--mnchen-3ya.de/list"),
            ("http://中文.中国/list", "http://xn--fiq228c.xn--fiqs8s/list"),
        ],
    )
    def test_idna_spellings_share_an_origin_only_for_browser_sessions(self, a, b):
        # The browser reports non-ASCII host names in A-label form, so the browser sessions and the
        # navigation guard compare after IDNA encoding. The plain HTTP comparison keeps non-ASCII
        # host names exactly as they are written: beyond ASCII no other spelling is guessed.
        assert origin_of(a) is not None
        assert origin_of(a) == origin_of(b)
        assert _origin_key(a, idna_hosts=True) == _origin_key(b, idna_hosts=True)
        assert _target(a, idna_hosts=True).origin == _target(b, idna_hosts=True).origin
        assert _origin_key(a) != _origin_key(b)
        assert _target(a).origin != _target(b).origin

    def test_browser_idna_rejects_the_deviation_characters(self):
        # Python's IDNA codec maps ß -> ss and ς -> σ; the browser's WHATWG (UTS#46 non-transitional)
        # conversion keeps them, so 'straße.de' and 'strasse.de' would compare equal to the traversal
        # while being different destinations in the browser. The browser comparison refuses them, so
        # no page linked with those spellings is ever taken for one of them.
        for bad in ("http://straße.de/", "http://ẞtraße.de/", "http://οδός.gr/"):
            with pytest.raises(ValueError):
                _origin_key(bad, idna_hosts=True)
            with pytest.raises(ValueError):
                _target(bad, idna_hosts=True)
            assert origin_of(bad) is None
            # The HTTP comparison keeps the documented as-written rule: distinct spellings never
            # collapse, so it cannot confuse two destinations either.
            assert _origin_key(bad) is not None

    @pytest.mark.parametrize(
        "a,b",
        [
            ("http://[::1]:8080/list", "https://[::1]:8080/list"),
            ("http://[::1]:8080/list", "http://[::1]:8081/list"),
            ("http://[::1]/list", "http://[::2]/list"),
            ("http://127.0.0.1/list", "http://127.0.0.2/list"),
            ("http://example.com/list", "http://example.com./list".replace("example.com.", "example.com.evil")),
            ("http://example.com/list", "https://example.com:443/list"),
            ("http://example.com:80/list", "http://example.com:81/list"),
        ],
    )
    def test_genuinely_different_origins_differ(self, a, b):
        assert origin_of(a) != origin_of(b)
        assert _origin_key(a) != _origin_key(b)

    @pytest.mark.parametrize(
        "bad",
        [
            "http://example.123/",  # ends in a number but is not a valid IPv4 address
            "http://1.2.3.4.5/",  # too many parts
            "http://256.1.1.1/",  # an octet above 255
            "http://1.2.3.256/",  # final part out of range
            "http://4294967296/",  # above the 32-bit integer form
            "http://1_0.0.0.1/",  # underscores are not digit separators in an IPv4 address
            "http://%65xample.com/",  # percent-encoded host
            "http://user:pass@example.com/",  # credentials
            "http://example.com:65536/",  # port out of range
            "http://[192.168.0.1]/",  # not an IPv6 address
            "http://[1.2.3.4]:8080/list",  # a bracketed IPv4 address, even with a port
            "http://[example.com]/",  # a name in brackets is never an IP literal
            "http://[0x7f.0.0.1]/",  # a bracketed IPv4 address in the hexadecimal notation
            "http://[::1/",  # unterminated bracket
            "ftp://example.com/list",  # not http(s)
            "http:///list",  # empty authority
        ],
    )
    def test_ambiguous_or_invalid_urls_are_rejected(self, bad):
        assert origin_of(bad) is None
        with pytest.raises(ValueError):
            _target(bad)

    def test_target_rejects_a_credentials_url(self):
        with pytest.raises(ValueError):
            _target("http://user:pass@[0:0:0:0:0:0:0:1]:8080/list")

    def test_loop_keys_ignore_the_notation_of_the_host(self):
        expanded = _target("http://[0:0:0:0:0:0:0:1]:8080/list?page=2")
        compressed = _target("http://[::1]:8080/list?page=2")
        assert expanded.origin == compressed.origin
        assert expanded.key == compressed.key

    def test_malformed_next_url_raises_valueerror(self):
        with pytest.raises(ValueError):
            _target("http://example.123/list?page=3")

    def test_next_page_url_accepts_a_unicode_link_on_an_ace_page(self):
        from scrapling.engines.toolbelt.custom import Response

        page = Response(
            url="http://xn--bcher-kva.de:8080/list?page=2",
            content="<html><body><a href='http://bücher.de:8080/list?page=3'>Next</a></body></html>",
            status=200,
            reason="OK",
            cookies={},
            headers={},
            request_headers={},
        )
        # Without the browser-session comparison, the A-label page and the Unicode link differ
        assert page.next_page_url() is None
        page._next_page_url_idna_hosts = True  # what the browser traversal sets on the response
        assert page.next_page_url() == "http://bücher.de:8080/list?page=3"

    def test_nfkc_dot_code_points_are_rejected(self):
        # CPython's IDNA codec applies NFKC before encoding, so any code point whose NFKC form
        # contains a separating dot splits the host into labels for Python, while the WHATWG host
        # parser splits only on U+002E, U+3002, U+FF0E and U+FF61. Those extra code points name a
        # different destination in the browser than in Python, so they are refused, never guessed,
        # by both comparisons and by the navigation guard.
        samples = (
            "\u2024",  # ONE DOT LEADER
            "\u2025",  # TWO DOT LEADER
            "\u2026",  # HORIZONTAL ELLIPSIS
            "\u2488",  # DIGIT ONE FULL STOP
            "\u2498",  # NUMBER SEVENTEEN FULL STOP
            "\u248a",  # DIGIT THREE FULL STOP
            "\U0001F100",  # DIGIT ZERO FULL STOP (astral plane)
            "\u33c2",  # SQUARE AM
            "\u33c7",  # SQUARE CO
            "\u33d8",  # SQUARE PM
            "\ufe12",  # PRESENTATION FORM FOR VERTICAL IDEOGRAPHIC FULL STOP
            "\ufe19",  # PRESENTATION FORM FOR VERTICAL HORIZONTAL ELLIPSIS
            "\ufe30",  # PRESENTATION FORM FOR VERTICAL TWO DOT LEADER
            "\ufe52",  # SMALL FULL STOP
        )
        for char in samples:
            bad = f"http://ex{char}ample.com/list"
            with pytest.raises(ValueError):
                _origin_key(bad, idna_hosts=True)
            with pytest.raises(ValueError):
                _origin_key(bad)  # the HTTP as-written comparison refuses too
            with pytest.raises(ValueError):
                _target(bad, idna_hosts=True)
            with pytest.raises(ValueError):
                _target(bad)
            assert origin_of(bad) is None

    def test_every_nfkc_separator_is_refused(self):
        # The refusal is a runtime predicate over the code point's NFKC form, not a literal list;
        # pin that every code point satisfying the predicate is refused, so the class cannot rot.
        dots = ".\u3002\uff0e\uff61"
        whatwg = {"\u3002", "\uff0e", "\uff61"}
        refused = []
        for i in range(0x80, 0x110000):
            char = chr(i)
            if char in whatwg:
                continue
            if any(dot in unicodedata.normalize("NFKC", char) for dot in dots):
                refused.append(char)
        assert len(refused) >= 20  # 31 on current Python; the class is non-trivial
        for char in refused:
            with pytest.raises(ValueError):
                _origin_key(f"http://ex{char}ample.com/list", idna_hosts=True)
            with pytest.raises(ValueError):
                _origin_key(f"http://ex{char}ample.com/list")
            with pytest.raises(ValueError):
                _target(f"http://ex{char}ample.com/list", idna_hosts=True)
            assert origin_of(f"http://ex{char}ample.com/list") is None

    def test_canonical_unicode_dots_split_consistently(self):
        # U+3002, U+FF0E and U+FF61 are domain dots in the WHATWG parser as well, so both engines
        # agree where the labels end; they are accepted and normalize the same way.
        for dot in ("\u3002", "\uff0e", "\uff61"):
            url = f"http://ex{dot}ample.com/list"
            # Both engines split the name at the domain dot, so the labels are ex + ample.com
            assert origin_of(url) == ("http", "ex.ample.com", 80)
            assert _origin_key(url, idna_hosts=True) == ("http", "ex.ample.com", 80)
            assert _target(url, idna_hosts=True).origin == ("http", "ex.ample.com", 80)
            # The HTTP as-written comparison keeps the written spelling as the host name
            assert _origin_key(url)[1] == f"ex{dot}ample.com"

    def test_nfc_and_nfd_spellings_share_an_origin(self):
        # NFC and NFD spellings of the same name identify one host in the browser comparison.
        assert _origin_key("http://bu\u0308cher.de/list", idna_hosts=True) == _origin_key(
            "http://bücher.de/list", idna_hosts=True
        )

    def test_next_page_url_refuses_a_separator_like_link(self):
        from scrapling.engines.toolbelt.custom import Response

        page = Response(
            url="http://xn--bcher-kva.de:8080/list?page=2",
            content="<html><body><a href='http://ex\u2024ample.de:8080/list?page=3'>Next</a></body></html>",
            status=200,
            reason="OK",
            cookies={},
            headers={},
            request_headers={},
        )
        page._next_page_url_idna_hosts = True
        assert page.next_page_url() is None

    def test_next_page_url_rejects_a_cross_origin_link(self):
        from scrapling.engines.toolbelt.custom import Response

        page = Response(
            url="http://xn--bcher-kva.de:8080/list?page=2",
            content="<html><body><a href='http://other.example.com/list?page=3'>Next</a></body></html>",
            status=200,
            reason="OK",
            cookies={},
            headers={},
            request_headers={},
        )
        assert page.next_page_url() is None


@pytest.mark.browser
class TestSyncOriginEquivalence:
    def test_paginate_starts_from_an_expanded_ipv6_url(self, clean_origins):
        _, origin6 = clean_origins
        for path, (status, body, _) in _listing(3).items():
            origin6.serve(path, body, status)
        with StealthySession(**_session_kwargs()) as session:
            response_urls = [
                response.url
                for response in session.paginate(origin6.expanded_url + "/list?page=1", page_limit=10, page_delay=0)
            ]
        assert response_urls == [origin6.url + f"/list?page={n}" for n in range(1, 4)]
        assert origin6.paths() == ["/list?page=1", "/list?page=2", "/list?page=3"]

    def test_chromium_serializes_a_unicode_host_as_an_a_label(self, clean_origins):
        # pagination is not allowed to launch with host-resolver-rules, so this test pins the
        # browser-side fact the normalization has to bridge: bücher.de is reported as xn--bcher-kva.de
        ipv4, _ = clean_origins
        ipv4.serve("/list?page=1", "<html><body><h1>Page 1</h1></body></html>")
        with StealthySession(
            **_session_kwargs(extra_flags=["--host-resolver-rules=MAP xn--bcher-kva.de 127.0.0.1"])
        ) as session:
            response = session.fetch(f"http://bücher.de:{ipv4.port}/list?page=1")
        assert response.url.startswith("http://xn--bcher-kva.de:")
        assert ipv4.paths() == ["/list?page=1"]

    @pytest.mark.parametrize("spelling", ["2130706433", "127.1", "0x7f.1", "017700000001", "0x7f000001"])
    def test_paginate_accepts_alternate_ipv4_start_urls(self, clean_origins, spelling):
        ipv4, _ = clean_origins
        for path, (status, body, _) in _listing(2).items():
            ipv4.serve(path, body, status)
        with StealthySession(**_session_kwargs()) as session:
            responses = list(
                session.paginate(f"http://{spelling}:{ipv4.port}/list?page=1", page_limit=5, page_delay=0)
            )
        assert [response.status for response in responses] == [200, 200]
        assert ipv4.paths() == ["/list?page=1", "/list?page=2"]

    def test_redirect_to_the_same_host_in_another_ipv6_notation_is_redirect(self, clean_origins):
        _, origin6 = clean_origins
        origin6.serve("/list?page=1", "<html><body><a href='/list?page=2'>Next</a></body></html>")
        origin6.serve(
            "/list?page=2",
            "",
            status=302,
            headers={"Location": f"{origin6.url}/elsewhere"},
        )
        origin6.serve("/elsewhere", "<html><body><h1>Never</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            paginator = session.paginate(origin6.expanded_url + "/list?page=1", page_limit=5, page_delay=0)
            responses = list(paginator)
        assert len(responses) == 1
        assert paginator.stop_reason == "redirect"
        assert "/elsewhere" not in origin6.paths()

    def test_cross_origin_redirect_to_another_port_stays_cross_origin(self, clean_origins):
        ipv4, origin6 = clean_origins
        for path, (status, body, _) in _listing(2).items():
            ipv4.serve(path, body, status)
        ipv4.serve("/list?page=2", "", status=302, headers={"Location": f"{origin6.url}/collect"})
        origin6.serve("/collect", "<html><body><h1>Never</h1></body></html>")
        with StealthySession(**_session_kwargs()) as session:
            paginator = session.paginate(ipv4.url + "/list?page=1", page_limit=5, page_delay=0)
            responses = list(paginator)
        assert [response.url for response in responses] == [ipv4.url + "/list?page=1"]
        assert paginator.stop_reason == "cross_origin"
        assert "/collect" not in origin6.paths()

    def test_loop_detection_with_equivalent_spellings(self, clean_origins):
        _, origin6 = clean_origins
        origin6.serve(
            "/list?page=1",
            f"<html><body><h1>Page 1</h1><a href='{origin6.expanded_url}/list?page=2'>Next</a></body></html>",
        )
        origin6.serve(
            "/list?page=2",
            f"<html><body><h1>Page 2</h1><a href='{origin6.url}/list?page=1'>Next</a></body></html>",
        )
        with StealthySession(**_session_kwargs()) as session:
            paginator = session.paginate(origin6.url + "/list?page=1", page_limit=10, page_delay=0)
            responses = list(paginator)
        assert len(responses) == 2
        assert paginator.stop_reason == "loop"

    @pytest.mark.parametrize("bad", ["http://example.123/list?page=1", "http://1.2.3.4.5/list?page=1"])
    def test_ambiguous_start_url_is_refused_before_network(self, clean_origins, bad):
        ipv4, _ = clean_origins
        with StealthySession(**_session_kwargs()) as session:
            with pytest.raises(ValueError):
                session.paginate(bad, page_limit=1, page_delay=0)
        assert ipv4.paths() == []


@pytest.mark.browser
@pytest.mark.asyncio
class TestAsyncOriginEquivalence:
    async def test_paginate_starts_from_an_expanded_ipv6_url(self, clean_origins):
        _, origin6 = clean_origins
        for path, (status, body, _) in _listing(3).items():
            origin6.serve(path, body, status)
        async with AsyncStealthySession(**_session_kwargs()) as session:
            response_urls = [
                response.url
                async for response in session.paginate(
                    origin6.expanded_url + "/list?page=1", page_limit=10, page_delay=0
                )
            ]
        assert response_urls == [origin6.url + f"/list?page={n}" for n in range(1, 4)]
        assert origin6.paths() == ["/list?page=1", "/list?page=2", "/list?page=3"]

    async def test_chromium_serializes_a_unicode_host_as_an_a_label(self, clean_origins):
        # pagination is not allowed to launch with host-resolver-rules, so this test pins the
        # browser-side fact the normalization has to bridge: bücher.de is reported as xn--bcher-kva.de
        ipv4, _ = clean_origins
        ipv4.serve("/list?page=1", "<html><body><h1>Page 1</h1></body></html>")
        async with AsyncStealthySession(
            **_session_kwargs(extra_flags=["--host-resolver-rules=MAP xn--bcher-kva.de 127.0.0.1"])
        ) as session:
            response = await session.fetch(f"http://bücher.de:{ipv4.port}/list?page=1")
        assert response.url.startswith("http://xn--bcher-kva.de:")
        assert ipv4.paths() == ["/list?page=1"]

    @pytest.mark.parametrize("spelling", ["2130706433", "127.1", "0x7f.1", "017700000001", "0x7f000001"])
    async def test_paginate_accepts_alternate_ipv4_start_urls(self, clean_origins, spelling):
        ipv4, _ = clean_origins
        for path, (status, body, _) in _listing(2).items():
            ipv4.serve(path, body, status)
        async with AsyncStealthySession(**_session_kwargs()) as session:
            responses = [
                response
                async for response in session.paginate(
                    f"http://{spelling}:{ipv4.port}/list?page=1", page_limit=5, page_delay=0
                )
            ]
        assert [response.status for response in responses] == [200, 200]
        assert ipv4.paths() == ["/list?page=1", "/list?page=2"]

    async def test_redirect_to_the_same_host_in_another_ipv6_notation_is_redirect(self, clean_origins):
        _, origin6 = clean_origins
        origin6.serve("/list?page=1", "<html><body><a href='/list?page=2'>Next</a></body></html>")
        origin6.serve(
            "/list?page=2",
            "",
            status=302,
            headers={"Location": f"{origin6.url}/elsewhere"},
        )
        origin6.serve("/elsewhere", "<html><body><h1>Never</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            paginator = session.paginate(origin6.expanded_url + "/list?page=1", page_limit=5, page_delay=0)
            responses = [response async for response in paginator]
        assert len(responses) == 1
        assert paginator.stop_reason == "redirect"
        assert "/elsewhere" not in origin6.paths()

    async def test_cross_origin_redirect_to_another_port_stays_cross_origin(self, clean_origins):
        ipv4, origin6 = clean_origins
        for path, (status, body, _) in _listing(2).items():
            ipv4.serve(path, body, status)
        ipv4.serve("/list?page=2", "", status=302, headers={"Location": f"{origin6.url}/collect"})
        origin6.serve("/collect", "<html><body><h1>Never</h1></body></html>")
        async with AsyncStealthySession(**_session_kwargs()) as session:
            paginator = session.paginate(ipv4.url + "/list?page=1", page_limit=5, page_delay=0)
            responses = [response async for response in paginator]
        assert [response.url for response in responses] == [ipv4.url + "/list?page=1"]
        assert paginator.stop_reason == "cross_origin"
        assert "/collect" not in origin6.paths()

    async def test_loop_detection_with_equivalent_spellings(self, clean_origins):
        _, origin6 = clean_origins
        origin6.serve(
            "/list?page=1",
            f"<html><body><h1>Page 1</h1><a href='{origin6.expanded_url}/list?page=2'>Next</a></body></html>",
        )
        origin6.serve(
            "/list?page=2",
            f"<html><body><h1>Page 2</h1><a href='{origin6.url}/list?page=1'>Next</a></body></html>",
        )
        async with AsyncStealthySession(**_session_kwargs()) as session:
            paginator = session.paginate(origin6.url + "/list?page=1", page_limit=10, page_delay=0)
            responses = [response async for response in paginator]
        assert len(responses) == 2
        assert paginator.stop_reason == "loop"

    async def test_ambiguous_start_url_is_refused_before_network(self, clean_origins):
        ipv4, _ = clean_origins
        async with AsyncStealthySession(**_session_kwargs()) as session:
            with pytest.raises(ValueError):
                session.paginate("http://example.123/list", page_limit=1, page_delay=0)
        assert ipv4.paths() == []
