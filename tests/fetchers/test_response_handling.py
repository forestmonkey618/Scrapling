import sys
import itertools
from html import escape
from unittest.mock import AsyncMock, Mock

import pytest
from lxml import etree

from scrapling.parser import Selector
from scrapling.engines.toolbelt import custom
from scrapling.engines._browsers._base import AsyncSession, SyncSession
from scrapling.engines.toolbelt.convertor import ResponseFactory, Response


HTML_WITH_ACCENTED_TEXT = "<html><body>Bürger</body></html>"
LATIN9_CONTENT_TYPE = "text/html; charset=iso-8859-15"


def make_sync_playwright_response():
    response = Mock()
    response.url = "https://example.com"
    response.status = 200
    response.status_text = "OK"
    response.headers = {"content-type": LATIN9_CONTENT_TYPE}
    response.all_headers = Mock(return_value={"content-type": LATIN9_CONTENT_TYPE})
    response.body = Mock(return_value=HTML_WITH_ACCENTED_TEXT.encode("iso-8859-15"))
    response.request.method = "GET"
    response.request.headers = {}
    response.request.all_headers = Mock(return_value={})
    response.request.redirected_from = None
    return response


def make_sync_page():
    page = Mock()
    page.url = "https://example.com"
    page.content = Mock(return_value=HTML_WITH_ACCENTED_TEXT)
    page.context.cookies = Mock(return_value=[])
    return page


def make_async_playwright_response():
    response = Mock()
    response.url = "https://example.com"
    response.status = 200
    response.status_text = "OK"
    response.headers = {"content-type": LATIN9_CONTENT_TYPE}
    response.all_headers = AsyncMock(return_value={"content-type": LATIN9_CONTENT_TYPE})
    response.body = AsyncMock(return_value=HTML_WITH_ACCENTED_TEXT.encode("iso-8859-15"))
    response.request.method = "GET"
    response.request.headers = {}
    response.request.all_headers = AsyncMock(return_value={})
    response.request.redirected_from = None
    return response


def make_async_page():
    page = Mock()
    page.url = "https://example.com"
    page.content = AsyncMock(return_value=HTML_WITH_ACCENTED_TEXT)
    page.context.cookies = AsyncMock(return_value=[])
    return page


class TestResponseFactory:
    """Test ResponseFactory functionality"""

    @pytest.mark.parametrize("arguments,expected", [({}, "GET"), ({"method": "POST"}, "POST")])
    def test_response_keeps_request_method(self, arguments, expected):
        response = Response(
            url="https://example.com",
            content=b"saved",
            status=200,
            reason="OK",
            cookies={},
            headers={},
            request_headers={},
            **arguments,
        )

        assert response.method == expected
        assert not hasattr(response, "captured_xhr")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_response_handler_keeps_only_main_frame_navigation(self, asynchronous):
        main_frame = Mock()
        page_info = Mock(page=Mock(main_frame=main_frame))
        responses = [None]
        latest = None
        handler = (
            AsyncSession._create_response_handler(page_info, responses)
            if asynchronous
            else SyncSession._create_response_handler(page_info, responses)
        )
        for resource_type, navigation, main, captured in (
            ("document", True, True, True),
            ("xhr", False, True, False),
            ("fetch", False, True, False),
            ("image", False, True, False),
            ("document", False, True, False),
            ("document", True, False, False),
            ("document", True, True, True),
        ):
            response = Mock()
            response.request.resource_type = resource_type
            response.request.is_navigation_request.return_value = navigation
            response.request.frame = main_frame if main else Mock()
            result = handler(response)
            if result is not None:
                await result
            if captured:
                latest = response
            assert responses[0] is latest

    def test_response_from_curl(self):
        """Test creating response from curl_cffi response"""
        # Mock curl response
        mock_curl_response = Mock()
        mock_curl_response.url = "https://example.com"
        mock_curl_response.content = b"<html><body>Test</body></html>"
        mock_curl_response.status_code = 200
        mock_curl_response.reason = "OK"
        mock_curl_response.encoding = "utf-8"
        mock_curl_response.cookies = {"session": "abc"}
        mock_curl_response.headers = {"Content-Type": "text/html"}
        mock_curl_response.request.headers = {"User-Agent": "Test"}
        mock_curl_response.request.method = "GET"
        mock_curl_response.history = []

        response = ResponseFactory.from_http_request(mock_curl_response, {"adaptive": False})

        assert response.status == 200
        assert response.url == "https://example.com"
        assert isinstance(response, Response)

    def test_playwright_page_content_uses_utf8_encoding(self):
        """page.content() returns Unicode, so its encoded bytes are UTF-8."""
        mock_response = make_sync_playwright_response()
        mock_page = make_sync_page()

        response = ResponseFactory.from_playwright_response(
            mock_page,
            mock_response,
            mock_response,
            {"adaptive": False},
            collect_history=False,
        )

        assert response.encoding == "utf-8"
        assert "Bürger" in response.html_content
        assert "BÃ" not in response.html_content

    @pytest.mark.parametrize(
        "content_type",
        [LATIN9_CONTENT_TYPE, 'text/html; CHARSET = "iso-8859-15"', "text/html; charset = 'iso-8859-15'"],
    )
    def test_playwright_raw_response_keeps_header_encoding(self, content_type):
        """Raw response bytes should still use the charset from Content-Type."""
        mock_response = make_sync_playwright_response()
        mock_response.headers = {"content-type": content_type}
        mock_response.all_headers.return_value = mock_response.headers

        response = ResponseFactory.from_playwright_response(
            None,
            mock_response,
            mock_response,
            {"adaptive": False},
            collect_history=False,
        )

        assert response.encoding == "iso-8859-15"
        assert "Bürger" in response.html_content

    @pytest.mark.asyncio
    async def test_async_playwright_page_content_uses_utf8_encoding(self):
        """Async page.content() returns Unicode, so its encoded bytes are UTF-8."""
        mock_response = make_async_playwright_response()
        mock_page = make_async_page()

        response = await ResponseFactory.from_async_playwright_response(
            mock_page,
            mock_response,
            mock_response,
            {"adaptive": False},
            collect_history=False,
        )

        assert response.encoding == "utf-8"
        assert "Bürger" in response.html_content
        assert "BÃ" not in response.html_content

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content_type",
        [LATIN9_CONTENT_TYPE, 'text/html; CHARSET = "iso-8859-15"', "text/html; charset = 'iso-8859-15'"],
    )
    async def test_async_playwright_raw_response_keeps_header_encoding(self, content_type):
        """Raw response bytes should still use the charset from Content-Type."""
        mock_response = make_async_playwright_response()
        mock_response.headers = {"content-type": content_type}
        mock_response.all_headers.return_value = mock_response.headers

        response = await ResponseFactory.from_async_playwright_response(
            None,
            mock_response,
            mock_response,
            {"adaptive": False},
            collect_history=False,
        )

        assert response.encoding == "iso-8859-15"
        assert "Bürger" in response.html_content

    @pytest.mark.asyncio
    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_response_history_processing(self, asynchronous):
        make = make_async_playwright_response if asynchronous else make_sync_playwright_response
        make_method = AsyncMock if asynchronous else Mock
        first, middle, final = make(), make(), make()
        for native, path, status in ((first, "start", 301), (middle, "middle", 302), (final, "final", 200)):
            native.url = native.request.url = f"https://example.com/{path}"
            native.status = status
            native.status_text = ""
            native.request.response = make_method(return_value=native)
            native.request.all_headers.return_value = {"x-redirect": path}
        final.request.redirected_from = middle.request
        middle.request.redirected_from = first.request
        if asynchronous:
            response = await ResponseFactory.from_async_playwright_response(None, final, None, {})
        else:
            response = ResponseFactory.from_playwright_response(None, final, None, {})
        assert response.status == 200 and response.url == "https://example.com/final"
        assert [(item.url, item.status, item.reason) for item in response.history] == [
            ("https://example.com/start", 301, "Moved Permanently"),
            ("https://example.com/middle", 302, "Found"),
        ]
        assert [item.request_headers for item in response.history] == [
            {"x-redirect": "start"},
            {"x-redirect": "middle"},
        ]
        assert all(item.body == b"" and item.encoding == "iso-8859-15" for item in response.history)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
class TestRecordedResponseFactory:
    @staticmethod
    async def convert(native, asynchronous, **kwargs):
        if asynchronous:
            return await ResponseFactory.from_async_playwright_response(
                None, native, None, {}, collect_history=False, **kwargs
            )
        return ResponseFactory.from_playwright_response(None, native, None, {}, collect_history=False, **kwargs)

    @staticmethod
    def native(asynchronous, body=b"data", headers=None):
        native = make_async_playwright_response() if asynchronous else make_sync_playwright_response()
        native.headers = {"content-type": "text/plain"} if headers is None else headers
        native.all_headers.return_value = native.headers
        native.body.return_value = body
        return native

    async def test_saved_response_keeps_bytes_and_full_headers(self, asynchronous):
        native = self.native(asynchronous, b'\x00{"data": "saved"}\x00')
        native.all_headers.return_value = {**native.headers, "set-cookie": "session=value"}
        native.request.all_headers.return_value = {"cookie": "session=value"}
        metadata = {"proxy": "http://proxy"}

        response = await self.convert(native, asynchronous, max_body_bytes=100, meta=metadata)

        assert isinstance(response, Response)
        assert response.body == b'\x00{"data": "saved"}\x00'
        assert response.headers["set-cookie"] == "session=value"
        assert response.request_headers["cookie"] == "session=value"
        assert response.meta == {"proxy": "http://proxy"}
        assert metadata == {"proxy": "http://proxy"}

    @pytest.mark.parametrize("method,status", [("HEAD", 200), ("GET", 204), ("GET", 205), ("GET", 304)])
    @pytest.mark.parametrize("declared_length", [None, "1000000"])
    async def test_absent_bodies_are_not_read(self, asynchronous, method, status, declared_length):
        native = self.native(asynchronous, headers={})
        native.request.method, native.status = method, status
        if declared_length is not None:
            native.headers.update({"content-type": "application/octet-stream", "content-length": declared_length})

        response = await self.convert(native, asynchronous, max_body_bytes=100)

        assert response.body == b""
        assert response.meta == {}
        native.body.assert_not_called()

    async def test_content_length_skips_large_body(self, asynchronous):
        native = self.native(asynchronous, headers={"content-type": "text/plain", "content-length": "101"})

        response = await self.convert(native, asynchronous, max_body_bytes=100)

        assert response.body == b""
        assert response.meta == {"body_note": "too large; not saved."}
        native.body.assert_not_called()

    @pytest.mark.parametrize("content_type", ["application/octet-stream", "image/png", "application/x-custom", None])
    async def test_non_text_bodies_are_not_read_but_metadata_is_saved(self, asynchronous, content_type):
        headers = {} if content_type is None else {"content-type": content_type}
        native = self.native(asynchronous, b"\x00\xffbinary", headers)
        native.status, native.status_text, native.request.method = 206, "Partial Content", "POST"
        native.all_headers.return_value = {**headers, "x-saved": "response"}
        native.request.all_headers.return_value = {"x-saved": "request"}
        native.body.side_effect = AssertionError("Non-text body must not be read")

        response = await self.convert(native, asynchronous, max_body_bytes=100)

        assert response.body == b""
        assert response.meta == {"body_note": "Non-text body; not saved."}
        assert response.url == native.url and response.status == 206 and response.reason == "Partial Content"
        assert response.headers == {**headers, "x-saved": "response"}
        assert response.request_headers == {"x-saved": "request"}
        native.body.assert_not_called()

    @pytest.mark.parametrize(
        "content_type,body",
        [
            (' Text/Plain ; charset="utf-8"', "café".encode()),
            ("application/json", b'{"saved": true}'),
            ("application/xml", b"<saved>true</saved>"),
            ("application/javascript", b"const saved = true;"),
            ("application/x-javascript", b"var saved = true;"),
            ("application/graphql", b"{ saved }"),
            ("application/x-www-form-urlencoded", b"saved=true"),
            ("application/problem+json", b'{"saved": true}'),
            ("image/svg+xml", b"<svg></svg>"),
        ],
    )
    async def test_text_content_types_keep_the_complete_body(self, asynchronous, content_type, body):
        native = self.native(asynchronous, body, {"content-type": content_type})

        response = await self.convert(native, asynchronous, max_body_bytes=len(body))

        assert response.body == body
        assert response.headers == {"content-type": content_type}
        assert response.meta == {}
        native.body.assert_called_once_with()

    @pytest.mark.parametrize("declared_length", [None, "1", "invalid"])
    async def test_actual_size_rejects_whole_body(self, asynchronous, declared_length):
        native = self.native(asynchronous, b"12345")
        if declared_length is not None:
            native.headers["content-length"] = declared_length

        response = await self.convert(native, asynchronous, max_body_bytes=4)

        assert response.body == b""
        assert response.meta == {"body_note": "too large; not saved."}
        native.body.assert_called_once()

    @pytest.mark.parametrize("body,limit", [(b"1234", 4), (b"", 0)])
    @pytest.mark.parametrize("declared", [False, True])
    async def test_available_body_at_limit(self, asynchronous, body, limit, declared):
        native = self.native(asynchronous, body)
        if declared:
            native.headers["content-length"] = str(len(body))

        response = await self.convert(native, asynchronous, max_body_bytes=limit)

        assert response.body == body
        assert "body_note" not in response.meta

    @pytest.mark.parametrize("message", ["Response body is unavailable", ""])
    async def test_read_failure_is_not_an_empty_available_body(self, asynchronous, monkeypatch, message):
        native = self.native(asynchronous)
        native.body.side_effect = RuntimeError(message)
        logger = Mock()
        monkeypatch.setattr("scrapling.engines.toolbelt.convertor.log", logger)

        response = await self.convert(native, asynchronous, max_body_bytes=100)

        assert response.body == b""
        assert response.meta == {"body_note": message or "could not be saved."}
        logger.error.assert_not_called()

    async def test_header_failures_keep_partial_headers(self, asynchronous):
        native = self.native(asynchronous)
        native.all_headers.side_effect = RuntimeError("closed")
        native.request.all_headers.side_effect = RuntimeError("closed")
        native.request.headers = {"accept": "text/plain"}

        response = await self.convert(native, asynchronous, max_body_bytes=100)

        assert response.body == b"data"
        assert response.headers == {"content-type": "text/plain"}
        assert response.request_headers == {"accept": "text/plain"}
        assert response.meta == {"headers_partial": True, "request_headers_partial": True}

    @pytest.mark.parametrize(
        "body,content_type",
        [(b"\xff\x00\xfe", "text/plain"), (b"\xff\x00\xfe", "text/plain; charset=bogus")],
    )
    async def test_parser_errors_do_not_drop_saved_bytes(self, asynchronous, body, content_type):
        native = self.native(asynchronous, body, {"content-type": content_type})

        response = await self.convert(native, asynchronous, max_body_bytes=100)

        assert response.body == body
        assert "body_note" not in response.meta
        assert response.headers["content-type"] == content_type
        assert isinstance(response.html_content, str)
        if content_type.endswith("charset=bogus"):
            assert response.encoding == "utf-8" and response.get_all_text() == ""

    @pytest.mark.parametrize(
        "body,expected,encoding",
        [
            ("café €".encode(), "café €", "utf-8"),
            (b"caf\xe9 \xa4", "café €", "iso-8859-15"),
            (b"\xc3\xa9", "é", "utf-8"),
        ],
    )
    @pytest.mark.parametrize("recorded", [False, True])
    async def test_native_bytes_and_selected_text_encoding(self, asynchronous, body, expected, encoding, recorded):
        content_type = "text/plain; charset=iso-8859-15"
        native = self.native(asynchronous, body, {"content-type": content_type})

        response = await self.convert(native, asynchronous, max_body_bytes=100 if recorded else None)

        assert response.body == body
        assert response.headers["content-type"] == content_type
        assert response.encoding == (encoding if recorded else "iso-8859-15")
        assert response.get_all_text().strip() == (expected if recorded else body.decode("iso-8859-15"))
        assert response.meta == {}
        native.body.assert_called_once_with()

    async def test_recorded_utf8_text_ignores_unknown_declared_charset(self, asynchronous):
        body = '{"saved": "café €"}'.encode()
        content_type = "application/json; charset=bogus"
        native = self.native(asynchronous, body, {"content-type": content_type})

        response = await self.convert(native, asynchronous, max_body_bytes=100)

        assert response.body == body and response.headers["content-type"] == content_type
        assert response.encoding == "utf-8"
        assert response.get_all_text().strip() == '{"saved": "café €"}'
        assert response.json() == {"saved": "café €"}
        assert response.meta == {}

    async def test_unlimited_mode_does_not_add_recording_metadata(self, asynchronous):
        native = self.native(asynchronous, b"data", {"content-length": "10000000"})

        response = await self.convert(native, asynchronous)

        assert response.body == b"data"
        assert response.meta == {}
        native.body.assert_called_once()

    async def test_unlimited_mode_keeps_binary_bodies(self, asynchronous):
        body = b"\x89PNG\r\n\x1a\n\x00binary"
        native = self.native(asynchronous, body, {"content-type": "image/png"})

        response = await self.convert(native, asynchronous)

        assert response.body == body
        assert response.headers == {"content-type": "image/png"}
        assert response.meta == {}
        native.body.assert_called_once_with()

    @pytest.mark.parametrize("source", ["response", "request"])
    async def test_unlimited_mode_keeps_header_errors(self, asynchronous, source):
        native = self.native(asynchronous)
        target = native if source == "response" else native.request
        target.all_headers.side_effect = RuntimeError("closed")

        with pytest.raises(RuntimeError, match="closed"):
            await self.convert(native, asynchronous)

    async def test_unlimited_mode_keeps_body_error_behavior(self, asynchronous, monkeypatch):
        native = self.native(asynchronous)
        native.body.side_effect = RuntimeError("closed")
        logger = Mock()
        monkeypatch.setattr("scrapling.engines.toolbelt.convertor.log", logger)

        response = await self.convert(native, asynchronous)

        assert response.body == b""
        assert response.meta == {}
        logger.error.assert_called_once()

    async def test_unlimited_mode_keeps_encoding_errors(self, asynchronous):
        native = self.native(asynchronous, headers={"content-type": "text/plain; charset=bogus"})

        with pytest.raises(LookupError):
            await self.convert(native, asynchronous)

    @pytest.mark.parametrize("source", ["response", "request", "both"])
    async def test_body_error_stays_unavailable_when_headers_also_fail(self, asynchronous, source):
        native = self.native(asynchronous)
        native.body.side_effect = RuntimeError("Body is gone")
        if source in {"response", "both"}:
            native.all_headers.side_effect = RuntimeError("Response headers are gone")
        if source in {"request", "both"}:
            native.request.all_headers.side_effect = RuntimeError("Request headers are gone")
        response = await self.convert(native, asynchronous, max_body_bytes=100)
        assert response.body == b""
        assert response.meta["body_note"] == "Body is gone"
        assert response.meta.get("headers_partial", False) == (source in {"response", "both"})
        assert response.meta.get("request_headers_partial", False) == (source in {"request", "both"})
        assert response.headers == native.headers and response.request_headers == native.request.headers

    async def test_missing_response_raises_instead_of_returning_empty_data(self, asynchronous):
        with pytest.raises(ValueError, match="Failed to get a response"):
            await self.convert(None, asynchronous, max_body_bytes=100)

    async def test_factory_rejects_removed_xhr_capture_argument(self, asynchronous):
        native = self.native(asynchronous)
        with pytest.raises(TypeError, match="unexpected keyword argument 'xhr_captured'"):
            await self.convert(native, asynchronous, xhr_captured=[native])
        native.body.assert_not_called()


class TestErrorScenarios:
    """Test various error scenarios"""

    def test_invalid_html_handling(self):
        """Test handling of malformed HTML"""
        malformed_html = """
        <html>
            <body>
                <div>Unclosed div
                <p>Paragraph without closing tag
                <span>Nested unclosed
            </body>
        """

        # Should handle gracefully
        page = Selector(malformed_html)
        assert page is not None

        # Should still be able to select elements
        divs = page.css("div")
        assert len(divs) > 0

    def test_empty_responses(self):
        """Test handling of empty responses"""
        # Empty HTML
        page = Selector("")
        assert page is not None

        # Whitespace only
        page = Selector("   \n\t   ")
        assert page is not None

        # Null bytes
        page = Selector("Hello\x00World")
        assert "Hello" in page.get_all_text()


class TestNextPageUrl:
    """Deterministic tests for Response.next_page_url()."""

    @staticmethod
    def _make_response(html: str, url: str = "https://example.com/page") -> Response:
        return Response(
            url=url,
            content=html,
            status=200,
            reason="OK",
            cookies={},
            headers={},
            request_headers={},
        )

    # --- Priority 1: rel="next" ---

    def test_head_link_rel_next(self):
        html = '<html><head><link rel="next" href="/page/2"></head><body></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_anchor_rel_next(self):
        html = '<html><body><a rel="next" href="/page/2">Next</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_area_rel_next(self):
        html = '<html><body><map><area rel="next" href="/page/2"></map></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_rel_next_case_insensitive(self):
        html = '<html><body><a rel="NEXT" href="/page/2">Next</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_rel_next_multi_token(self):
        html = '<html><body><a rel="next archive" href="/page/2">Next</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_rel_next_multi_token_reversed(self):
        html = '<html><body><a rel="archive next" href="/page/2">Next</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_rel_not_next_is_ignored(self):
        html = '<html><body><a rel="prev" href="/page/0">Prev</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    # --- Relative URL resolution ---

    def test_relative_url_resolved(self):
        html = '<html><body><a rel="next" href="page/2">Next</a></body></html>'
        assert (
            self._make_response(html, url="https://example.com/sub/").next_page_url()
            == "https://example.com/sub/page/2"
        )

    def test_relative_url_with_dots(self):
        html = '<html><body><a rel="next" href="../page/2">Next</a></body></html>'
        assert (
            self._make_response(html, url="https://example.com/sub/deep/").next_page_url()
            == "https://example.com/sub/page/2"
        )

    # --- Priority 2: accessibility labels ---

    def test_aria_label_next(self):
        html = '<html><body><a aria-label="Next page" href="/page/2">Next</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_aria_label_next_case_insensitive(self):
        html = '<html><body><a aria-label="NEXT" href="/page/2">Next</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_aria_label_with_extra_text(self):
        html = '<html><body><a aria-label="Go to next page" href="/page/2">Next</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_aria_label_no_href_is_skipped(self):
        html = '<html><body><a aria-label="Next">No href</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    # --- Priority 3: link text ---

    def test_link_text_next(self):
        html = '<html><body><a href="/page/2">Next</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_link_text_gt(self):
        html = '<html><body><a href="/page/2">&gt;</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_link_text_double_gt(self):
        html = '<html><body><a href="/page/2">&raquo;</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_link_text_older(self):
        html = '<html><body><a href="/page/2">Older posts</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_link_text_next_page(self):
        html = '<html><body><a href="/page/2">Next page</a></body></html>'
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_generic_more_link_is_not_pagination(self):
        html = '<html><body><a href="/more">More</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    # --- Priority 4: numbered pagination ---

    def test_numbered_pagination_query_page(self):
        html = '<html><body><a href="?page=2">Page 2</a></body></html>'
        assert (
            self._make_response(html, url="https://example.com/?page=1").next_page_url()
            == "https://example.com/?page=2"
        )

    def test_numbered_pagination_path_page(self):
        html = '<html><body><a href="/page/2/">Page 2</a></body></html>'
        assert (
            self._make_response(html, url="https://example.com/page/1/").next_page_url()
            == "https://example.com/page/2/"
        )

    def test_numbered_pagination_lower_page_is_ignored(self):
        html = '<html><body><a href="?page=0">Page 0</a></body></html>'
        assert (
            self._make_response(html, url="https://example.com/?page=1").next_page_url()
            is None
        )

    def test_numbered_pagination_same_page_is_ignored(self):
        html = '<html><body><a href="?page=1">Page 1</a></body></html>'
        assert (
            self._make_response(html, url="https://example.com/?page=1").next_page_url()
            is None
        )

    def test_numbered_pagination_no_current_page(self):
        html = '<html><body><a href="?page=2">Page 2</a></body></html>'
        assert self._make_response(html, url="https://example.com/").next_page_url() is None

    # --- Precedence ---

    def test_rel_next_wins_over_text(self):
        html = (
            '<html><body>'
            '<a rel="next" href="/page/2">Next</a>'
            '<a href="/page/3">Next</a>'
            "</body></html>"
        )
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_aria_label_wins_over_text(self):
        html = (
            '<html><body>'
            '<a aria-label="Next" href="/page/2">Click</a>'
            '<a href="/page/3">Next</a>'
            "</body></html>"
        )
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    # --- Duplicates ---

    def test_duplicate_rel_next_candidates(self):
        html = (
            '<html><body>'
            '<a rel="next" href="/page/2">Next</a>'
            '<a rel="next" href="/page/2">Next</a>'
            "</body></html>"
        )
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    # --- URL validation ---

    def test_self_link_is_rejected(self):
        html = '<html><body><a rel="next" href="?">Next</a></body></html>'
        assert (
            self._make_response(html, url="https://example.com/?").next_page_url()
            is None
        )

    def test_self_link_with_trailing_slash_is_rejected(self):
        html = '<html><body><a rel="next" href="/page/">Next</a></body></html>'
        assert (
            self._make_response(html, url="https://example.com/page/").next_page_url()
            is None
        )

    def test_fragment_only_is_rejected(self):
        html = '<html><body><a rel="next" href="#top">Next</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    def test_fragment_in_url_is_rejected(self):
        html = '<html><body><a rel="next" href="/page/2#section">Next</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    def test_invalid_scheme_javascript(self):
        html = '<html><body><a rel="next" href="javascript:alert(1)">Next</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    def test_invalid_scheme_mailto(self):
        html = '<html><body><a rel="next" href="mailto:x@example.com">Next</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    def test_invalid_scheme_ftp(self):
        html = '<html><body><a rel="next" href="ftp://files.example.com/">Next</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    def test_empty_href_is_skipped(self):
        html = '<html><body><a rel="next" href="">Next</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    def test_missing_href_is_skipped(self):
        html = '<html><body><a rel="next">Next</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    # --- External origins (same-origin restriction) ---

    def test_external_origin_is_rejected(self):
        html = '<html><body><a rel="next" href="https://other.com/page/2">Next</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    def test_cross_origin_rel_next_is_rejected(self):
        html = '<html><body><a rel="next" href="//other.com/page/2">Next</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    def test_https_explicit_port_443_is_same_origin(self):
        html = '<html><body><a rel="next" href="https://example.com:443/page/2">Next</a></body></html>'
        # urljoin preserves the explicit port; same-origin check normalizes 443 for https.
        assert (
            self._make_response(html, url="https://example.com/page/1").next_page_url()
            == "https://example.com:443/page/2"
        )

    def test_https_port_8443_is_different_origin(self):
        html = '<html><body><a rel="next" href="https://example.com:8443/page/2">Next</a></body></html>'
        assert self._make_response(html, url="https://example.com/page/1").next_page_url() is None

    def test_http_vs_https_is_different_origin(self):
        html = '<html><body><a rel="next" href="http://example.com/page/2">Next</a></body></html>'
        assert self._make_response(html, url="https://example.com/page/1").next_page_url() is None

    # --- aria-labelledby resolution ---

    def test_aria_labelledby_resolves_referenced_element_text(self):
        html = (
            '<html><body>'
            '<span id="next-label">Next page</span>'
            '<a aria-labelledby="next-label" href="/page/2">Next</a>'
            "</body></html>"
        )
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_aria_labelledby_case_insensitive_signal(self):
        html = (
            '<html><body>'
            '<span id="lbl">NEXT</span>'
            '<a aria-labelledby="lbl" href="/page/2">Next</a>'
            "</body></html>"
        )
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    def test_aria_labelledby_unresolved_id_is_skipped(self):
        html = '<html><body><a aria-labelledby="nonexistent-id" href="/page/2">Click here</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    def test_aria_label_takes_precedence_over_labelledby(self):
        html = (
            '<html><body>'
            '<span id="lbl">Prev</span>'
            '<a aria-label="Next" aria-labelledby="lbl" href="/page/2">Next</a>'
            "</body></html>"
        )
        assert self._make_response(html).next_page_url() == "https://example.com/page/2"

    # --- False positives / missing ---

    def test_no_pagination_returns_none(self):
        html = '<html><body><a href="/about">About</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    def test_empty_html_returns_none(self):
        assert self._make_response("<html><body></body></html>").next_page_url() is None

    def test_text_only_next_without_href_is_skipped(self):
        html = '<html><body><a>Next</a></body></html>'
        assert self._make_response(html).next_page_url() is None

    # --- Existing API compatibility ---

    def test_next_page_url_does_not_break_css(self):
        html = '<html><body><a rel="next" href="/page/2">Next</a></body></html>'
        response = self._make_response(html)
        assert response.next_page_url() == "https://example.com/page/2"
        assert response.css("a::attr(href)").get() == "/page/2"

    def test_next_page_url_does_not_break_follow(self):
        html = '<html><body><a rel="next" href="/page/2">Next</a></body></html>'
        response = self._make_response(html)
        url = response.next_page_url()
        assert url is not None
        # follow() still works on the response
        assert response.url == "https://example.com/page"


# Candidate links that urllib refuses to parse: an unbalanced IPv6 bracket makes ``urljoin()``
# raise ``ValueError``, and an invalid port makes reading ``.port`` raise it. Each href also
# carries a page number, so it qualifies for the numbered-pagination signal as well.
MALFORMED_NEXT_HREFS = [
    pytest.param("http://[::1/list?page=2", id="ipv6-bracket-not-closed"),
    pytest.param("https://example.com]/list?page=2", id="ipv6-bracket-not-opened"),
    pytest.param("//[example.com/list?page=2", id="scheme-relative-bracket-not-closed"),
    pytest.param("https://example.com:abc/list?page=2", id="port-not-numeric"),
    pytest.param("https://example.com:99999/list?page=2", id="port-out-of-range"),
]

_BODY_PAGE = "<html><head></head><body>{links}</body></html>"
_HEAD_PAGE = "<html><head>{links}</head><body></body></html>"
# The page holds one label, "Next page", for the links that refer to it by ID.
_LABELLED_PAGE = '<html><head></head><body><span id="next-label">Next page</span>{links}</body></html>'

_REL_NEXT_LINK = '<a rel="next" href="{href}">go</a>'
_ARIA_LABEL_LINK = '<a aria-label="Next page" href="{href}">go</a>'
_ARIA_LABELLEDBY_LINK = '<a aria-labelledby="next-label" href="{href}">go</a>'
_TEXT_LINK = '<a href="{href}">Next</a>'

_PLAIN_URL = "https://example.com/list"  # No page number: the numbered-pagination signal stays out of the way
_NUMBERED_URL = "https://example.com/list?page=1"

# One entry per supported way of marking a next-page link: (page template, link template, response URL).
# Except for the link-text entry, the link text is never a next-page keyword, so only the named signal can match.
NEXT_PAGE_SIGNALS = [
    pytest.param(_HEAD_PAGE, '<link rel="next" href="{href}">', _PLAIN_URL, id="rel-next-on-link"),
    pytest.param(_BODY_PAGE, _REL_NEXT_LINK, _PLAIN_URL, id="rel-next-on-a"),
    pytest.param(_BODY_PAGE, '<map><area rel="next" href="{href}"></map>', _PLAIN_URL, id="rel-next-on-area"),
    pytest.param(_BODY_PAGE, _ARIA_LABEL_LINK, _PLAIN_URL, id="aria-label"),
    pytest.param(_LABELLED_PAGE, _ARIA_LABELLEDBY_LINK, _PLAIN_URL, id="aria-labelledby"),
    pytest.param(_BODY_PAGE, _TEXT_LINK, _PLAIN_URL, id="link-text"),
    pytest.param(_BODY_PAGE, '<a href="{href}">2</a>', _NUMBERED_URL, id="page-number"),
]


class TestNextPageUrlMalformedCandidates:
    """Response.next_page_url() skips candidate links whose URL cannot be parsed instead of raising."""

    _make_response = staticmethod(TestNextPageUrl._make_response)

    @classmethod
    def _detect(cls, page: str, link: str, url: str, *hrefs: str):
        html = page.format(links="".join(link.format(href=href) for href in hrefs))
        return cls._make_response(html, url=url).next_page_url()

    # --- Every signal: the malformed candidate is skipped ---

    @pytest.mark.parametrize("page,link,url", NEXT_PAGE_SIGNALS)
    def test_signal_detects_a_well_formed_link(self, page, link, url):
        # Guards the tests below against passing only because the signal never fired
        assert self._detect(page, link, url, "/list?page=3") == "https://example.com/list?page=3"

    @pytest.mark.parametrize("href", MALFORMED_NEXT_HREFS)
    @pytest.mark.parametrize("page,link,url", NEXT_PAGE_SIGNALS)
    def test_malformed_candidate_is_skipped(self, page, link, url, href):
        assert self._detect(page, link, url, href) is None

    @pytest.mark.parametrize("href", MALFORMED_NEXT_HREFS)
    @pytest.mark.parametrize("page,link,url", NEXT_PAGE_SIGNALS)
    def test_valid_candidate_after_malformed_one_is_returned(self, page, link, url, href):
        result = self._detect(page, link, url, href, "/list?page=3")
        assert result == "https://example.com/list?page=3"
        assert type(result) is str

    # --- Detection precedence ---

    @pytest.mark.parametrize("href", MALFORMED_NEXT_HREFS)
    @pytest.mark.parametrize(
        "malformed_link,valid_link,url",
        [
            pytest.param(_REL_NEXT_LINK, _ARIA_LABEL_LINK, _PLAIN_URL, id="rel-next-to-aria-label"),
            pytest.param(_ARIA_LABEL_LINK, _TEXT_LINK, _PLAIN_URL, id="aria-label-to-link-text"),
            pytest.param(_TEXT_LINK, '<a href="{href}">3</a>', _NUMBERED_URL, id="link-text-to-page-number"),
        ],
    )
    def test_malformed_candidate_falls_through_to_the_next_signal(self, malformed_link, valid_link, url, href):
        html = _BODY_PAGE.format(links=malformed_link.format(href=href) + valid_link.format(href="/list?page=3"))
        assert self._make_response(html, url=url).next_page_url() == "https://example.com/list?page=3"

    @pytest.mark.parametrize("href", MALFORMED_NEXT_HREFS)
    def test_higher_priority_signal_still_wins_over_malformed_lower_ones(self, href):
        html = _BODY_PAGE.format(
            links=(
                f'<a href="{href}">2</a>'
                + _TEXT_LINK.format(href=href)
                + _ARIA_LABEL_LINK.format(href=href)
                + _REL_NEXT_LINK.format(href="/list?page=3")
            )
        )
        assert self._make_response(html, url=_NUMBERED_URL).next_page_url() == "https://example.com/list?page=3"

    @pytest.mark.parametrize("href", MALFORMED_NEXT_HREFS)
    def test_first_valid_candidate_in_document_order_wins_around_malformed_ones(self, href):
        hrefs = (href, "/list?page=3", href, "/list?page=4")
        assert self._detect(_BODY_PAGE, _TEXT_LINK, _PLAIN_URL, *hrefs) == "https://example.com/list?page=3"

    # --- The other rejections still apply ---

    @pytest.mark.parametrize("href", MALFORMED_NEXT_HREFS)
    def test_other_rejections_still_apply_after_a_malformed_candidate(self, href):
        rejected = (
            href,
            "https://other.example/list?page=2",  # cross-origin
            "http://example.com/list?page=2",  # other scheme, so another origin
            "https://example.com:8443/list?page=2",  # other port, so another origin
            "https://example.com/list",  # self-link
            "/list/",  # self-link with a trailing slash
            "#next",  # fragment only
            "/list?page=2#top",  # URL with a fragment
            "javascript:void(0)",
            "mailto:someone@example.com",
            "ftp://example.com/list?page=2",
        )
        assert self._detect(_BODY_PAGE, _TEXT_LINK, _PLAIN_URL, *rejected) is None
        detected = self._detect(_BODY_PAGE, _TEXT_LINK, _PLAIN_URL, *rejected, "/list?page=3")
        assert detected == "https://example.com/list?page=3"

    @pytest.mark.parametrize(
        "url",
        [
            pytest.param("https://example.com:abc/list?page=1", id="port-not-numeric"),
            pytest.param("http://[::1/list?page=1", id="ipv6-bracket-not-closed"),
        ],
    )
    def test_response_url_that_cannot_be_parsed_yields_none(self, url):
        # Without a usable origin for the page itself, no candidate can be shown to be same-origin
        links = (
            _REL_NEXT_LINK.format(href="/list?page=2")
            + _REL_NEXT_LINK.format(href="https://example.com/list?page=2")
            + '<a href="?page=3">3</a>'
        )
        assert self._make_response(_BODY_PAGE.format(links=links), url=url).next_page_url() is None

    def test_well_formed_ipv6_and_port_links_are_still_detected(self):
        url = "http://[::1]:8080/list?page=1"
        for href in ("/list?page=2", "http://[::1]:8080/list?page=2"):
            assert self._detect(_BODY_PAGE, _REL_NEXT_LINK, url, href) == "http://[::1]:8080/list?page=2"
        assert self._detect(_BODY_PAGE, _REL_NEXT_LINK, url, "http://[::1]:9090/list?page=2") is None


# int() refuses decimal strings longer than the interpreter's integer string conversion limit
# (4300 digits by default), so a page number this long cannot be converted to an integer.
OVERSIZED_PAGE_NUMBER = "9" * 5000

# One URL template per shape that numbered pagination recognises ("page {n} of the listing").
NUMBERED_PAGE_URLS = [
    pytest.param("https://example.com/list?page={n}", id="page-query"),
    pytest.param("https://example.com/list?p={n}", id="p-query"),
    pytest.param("https://example.com/list/page/{n}/", id="page-path"),
]


class TestNextPageUrlOversizedPageNumbers:
    """Response.next_page_url() ignores page numbers that are too long for int() instead of raising."""

    _make_response = staticmethod(TestNextPageUrl._make_response)

    @classmethod
    def _detect(cls, url: str, *hrefs: str):
        # The link text is not a next-page keyword, so only numbered pagination can match
        links = "".join(f'<a href="{href}">more</a>' for href in hrefs)
        return cls._make_response(_BODY_PAGE.format(links=links), url=url).next_page_url()

    def test_int_refuses_the_oversized_number(self):
        # Precondition of the tests below: the number really is longer than int() accepts
        with pytest.raises(ValueError):
            int(OVERSIZED_PAGE_NUMBER)

    # --- Ordinary numbered pagination is unchanged ---

    @pytest.mark.parametrize("page_url", NUMBERED_PAGE_URLS)
    def test_ordinary_page_numbers_are_still_detected(self, page_url):
        page = page_url.format
        assert self._detect(page(n=2), page(n=1), page(n=2), page(n=3), page(n=4)) == page(n=3)
        assert self._detect(page(n=2), page(n=1), page(n=2)) is None

    @pytest.mark.parametrize("page_url", NUMBERED_PAGE_URLS)
    def test_page_numbers_are_still_compared_as_numbers(self, page_url):
        page = page_url.format
        # 10 follows 9 as a number, although "10" sorts before "9" as text
        assert self._detect(page(n=9), page(n=8), page(n=10)) == page(n=10)
        assert self._detect(page(n=10), page(n=9)) is None
        # Leading zeros do not change the number
        assert self._detect(page(n="07"), page(n="007"), page(n="08")) == page(n="08")

    @pytest.mark.parametrize("page_url", NUMBERED_PAGE_URLS)
    def test_long_page_numbers_that_int_accepts_are_still_detected(self, page_url):
        page = page_url.format
        # 600 digits: far beyond any real page number, but int() never refuses a number this short
        current, following = "1" + "0" * 599, "1" + "0" * 598 + "1"
        assert self._detect(page(n=current), page(n=following)) == page(n=following)
        assert self._detect(page(n=following), page(n=current)) is None

    # --- Oversized number in the response URL ---

    @pytest.mark.parametrize("page_url", NUMBERED_PAGE_URLS)
    def test_oversized_number_in_response_url_yields_none(self, page_url):
        page = page_url.format
        # The current page number is unknown, so numbered links cannot be ranked against it
        assert self._detect(page(n=OVERSIZED_PAGE_NUMBER), page(n=2), page(n=3)) is None
        assert self._detect(page(n=OVERSIZED_PAGE_NUMBER), page(n=OVERSIZED_PAGE_NUMBER + "9"), page(n=3)) is None

    @pytest.mark.parametrize("page_url", NUMBERED_PAGE_URLS)
    def test_explicit_signals_still_work_when_the_response_url_number_is_oversized(self, page_url):
        url = page_url.format(n=OVERSIZED_PAGE_NUMBER)
        for link in (_REL_NEXT_LINK, _ARIA_LABEL_LINK, _TEXT_LINK):
            html = _BODY_PAGE.format(links=link.format(href="/list?page=3"))
            assert self._make_response(html, url=url).next_page_url() == "https://example.com/list?page=3"

    # --- Oversized number in a candidate link ---

    @pytest.mark.parametrize("page_url", NUMBERED_PAGE_URLS)
    def test_oversized_candidate_is_skipped(self, page_url):
        page = page_url.format
        assert self._detect(page(n=1), page(n=OVERSIZED_PAGE_NUMBER)) is None

    @pytest.mark.parametrize("page_url", NUMBERED_PAGE_URLS)
    def test_valid_candidate_after_oversized_one_is_returned(self, page_url):
        page = page_url.format
        result = self._detect(page(n=1), page(n=OVERSIZED_PAGE_NUMBER), page(n=2))
        assert result == page(n=2)
        assert type(result) is str

    @pytest.mark.parametrize("page_url", NUMBERED_PAGE_URLS)
    def test_first_valid_candidate_in_document_order_wins_around_oversized_ones(self, page_url):
        page = page_url.format
        hrefs = (page(n=OVERSIZED_PAGE_NUMBER), page(n=3), page(n=OVERSIZED_PAGE_NUMBER + "9"), page(n=4))
        assert self._detect(page(n=2), *hrefs) == page(n=3)

    @pytest.mark.parametrize("page_url", NUMBERED_PAGE_URLS)
    def test_other_rules_still_apply_after_an_oversized_candidate(self, page_url):
        page = page_url.format
        rejected = (
            page(n=OVERSIZED_PAGE_NUMBER),
            page(n=1),  # lower page number
            page(n=2),  # the current page
            page(n=3).replace("https://example.com", "https://other.example"),  # cross-origin
            page(n=3).replace("https://", "http://"),  # other scheme, so another origin
            page(n=3).replace("example.com", "example.com:8443"),  # other port, so another origin
            page(n=3) + "#top",  # URL with a fragment
        )
        assert self._detect(page(n=2), *rejected) is None
        assert self._detect(page(n=2), *rejected, page(n=3)) == page(n=3)

    def test_oversized_number_is_not_replaced_by_a_lower_priority_pattern(self):
        # ``page=`` outranks ``/page/N/``: when its number is unusable, the URL has no usable page number
        oversized_query = f"?page={OVERSIZED_PAGE_NUMBER}"
        assert self._detect(f"https://example.com/list/page/2/{oversized_query}", "/list/page/3/") is None
        assert self._detect("https://example.com/list/page/2/", f"/list/page/3/{oversized_query}") is None

    # --- Explicit signals never interpret the page number ---

    @pytest.mark.parametrize("page_url", NUMBERED_PAGE_URLS)
    def test_explicit_signal_link_with_an_oversized_number_is_returned_unchanged(self, page_url):
        href = page_url.format(n=OVERSIZED_PAGE_NUMBER)
        for link in (_REL_NEXT_LINK, _ARIA_LABEL_LINK, _TEXT_LINK):
            html = _BODY_PAGE.format(links=link.format(href=href))
            assert self._make_response(html, url=page_url.format(n=1)).next_page_url() == href


# ``aria-labelledby`` IDs that are not XML compatible: they hold a control character (other than tab, LF and CR),
# U+FFFE or U+FFFF. lxml raises ``ValueError`` for such a string in XPath, where the IDs used to be looked up.
# Each entry is the ID as written in the markup, raw or as a character reference, and the ID the HTML parser makes
# of it. Every ID is the label ID used by the tests below (``next-label``) plus one such character, so it would
# resolve if the character were merely dropped.
INVALID_LABEL_IDS = [
    pytest.param(("next-label\x01", "next-label\x01"), id="control-char-raw"),
    pytest.param(("next-label&#1;", "next-label\x01"), id="control-char-reference"),
    pytest.param(("next-label\x1b", "next-label\x1b"), id="esc-raw"),
    pytest.param(("next-label&#x1B;", "next-label\x1b"), id="esc-reference"),
    pytest.param(("next-label\ufffe", "next-label\ufffe"), id="U+FFFE-raw"),
    pytest.param(("next-label&#xFFFE;", "next-label\ufffe"), id="U+FFFE-reference"),
    pytest.param(("next-label\uffff", "next-label\uffff"), id="U+FFFF-raw"),
    pytest.param(("next-label&#xFFFF;", "next-label\uffff"), id="U+FFFF-reference"),
]

# Every character that XML does not allow and that can be part of an ID: the control characters that are not
# whitespace, which separates the IDs of an ``aria-labelledby`` attribute, and U+FFFE and U+FFFF. U+0000 is left
# out, as the HTML parser never keeps it.
XML_INCOMPATIBLE_ID_CHARACTERS = [chr(code) for code in (*range(0x01, 0x09), *range(0x0E, 0x1C), 0xFFFE, 0xFFFF)]
# Characters next to those, which XML allows
XML_COMPATIBLE_ID_CHARACTERS = ["\x7f", "\x80", "\x9f", "\ufdd0", "\ufffd", "\U00010000", "\U0001fffe", "\U0010ffff"]


def _code_point(character: str) -> str:
    return f"U+{ord(character):04X}"


class TestNextPageUrlInvalidAriaLabelledby:
    """Response.next_page_url() ignores aria-labelledby IDs that are not XML compatible.

    lxml cannot look such an ID up. That made next_page_url() raise while IDs were looked up with XPath, and it is
    why such an ID is ignored. The IDs are now found in an index of the document, and are ignored all the same.
    """

    _make_response = staticmethod(TestNextPageUrl._make_response)

    @pytest.fixture(params=INVALID_LABEL_IDS)
    def invalid_id(self, request):
        """An ID that is not XML compatible, as written in the markup.

        The test is skipped where the HTML parser does not keep the character, as the ID is then another ID.
        """
        markup, parsed = request.param
        response = self._make_response(_BODY_PAGE.format(links=f'<a aria-labelledby="{markup}">go</a>'))
        if response.css("a")[0].attrib["aria-labelledby"] != parsed:
            pytest.skip("this HTML parser does not keep the character")
        return markup

    @staticmethod
    def _labelled_link(ids: str, href: str = "/list?page=2") -> str:
        # The link text is not a next-page keyword, so the link can only be found through its label
        return f'<a aria-labelledby="{ids}" href="{href}">go</a>'

    @classmethod
    def _detect(cls, *links: str, url: str = _PLAIN_URL):
        # <span id="next-label">Next page</span> is the only label on the page
        return cls._make_response(_LABELLED_PAGE.format(links="".join(links)), url=url).next_page_url()

    def test_lxml_refuses_to_look_up_the_invalid_id(self, invalid_id):
        # What makes the ID invalid: lxml raises for it in XPath, where IDs used to be looked up ...
        response = self._make_response(_LABELLED_PAGE.format(links=self._labelled_link(invalid_id)))
        parsed_id = str(response.css("a")[0].attrib["aria-labelledby"])
        with pytest.raises(ValueError):
            response.xpath("//*[@id=$ref_id]", ref_id=parsed_id)
        # ... and the rule that replaced the lookup rejects it
        assert custom._XML_INCOMPATIBLE_CHARACTER.search(parsed_id)

    # --- The IDs that are ignored are the IDs that lxml refuses ---

    def test_ignored_ids_are_the_ids_that_lxml_refuses(self):
        # An ID used to be ignored when lxml refused it as the value of an XPath variable. The rule that replaced
        # the lookup has to draw the same line for every character
        document, as_variable = etree.fromstring("<a/>"), etree.XPath("$value")

        def refused_by_lxml(value: str) -> bool:
            try:
                as_variable(document, value=value)
            except ValueError:
                return True
            return False

        assert refused_by_lxml("next-label\x01") and not refused_by_lxml("next-label")
        # Every code point up to U+FFFF, and the first and the last ones of some planes above
        code_points = itertools.chain(range(0x10000), (0x10000, 0x1FFFE, 0x1FFFF, 0x20000, 0x10FFFE, 0x10FFFF))
        disagreements = [
            f"U+{code_point:04X}"
            for code_point in code_points
            if refused_by_lxml(f"id{chr(code_point)}")
            != bool(custom._XML_INCOMPATIBLE_CHARACTER.search(f"id{chr(code_point)}"))
        ]
        assert disagreements == []

    @classmethod
    def _response_with_label_id(cls, label_id: str) -> Response:
        """A page whose "Next page" label carries the given ID, and whose link refers to that ID.

        The test is skipped where the HTML parser does not keep the ID as it is.
        """
        label = f'<span id="{label_id}">Next page</span>'
        response = cls._make_response(_BODY_PAGE.format(links=label + cls._labelled_link(label_id)), url=_PLAIN_URL)
        if not response.css("a")[0].attrib["aria-labelledby"] == response.css("span")[0].attrib["id"] == label_id:
            pytest.skip("this HTML parser does not keep the character")
        return response

    @pytest.mark.parametrize("character", XML_INCOMPATIBLE_ID_CHARACTERS, ids=_code_point)
    def test_id_with_a_character_that_xml_does_not_allow_is_ignored(self, character):
        # ... wherever the character is in the ID
        for label_id in (f"next-label{character}", f"{character}next-label", f"next{character}label", character):
            # An element carries the very ID that the link refers to, and the ID still resolves to nothing
            response = self._response_with_label_id(label_id)
            assert response._resolve_aria_labelledby(label_id) == ""
            assert response.next_page_url() is None

    @pytest.mark.parametrize("character", XML_COMPATIBLE_ID_CHARACTERS, ids=_code_point)
    def test_id_with_an_unusual_character_that_xml_allows_still_resolves(self, character):
        for label_id in (f"next-label{character}", f"{character}next-label", f"next{character}label", character):
            response = self._response_with_label_id(label_id)
            assert response._resolve_aria_labelledby(label_id) == "Next page"
            assert response.next_page_url() == "https://example.com/list?page=2"

    # --- Valid references are unchanged ---

    def test_valid_references_still_resolve(self):
        assert self._detect(self._labelled_link("next-label", "/list?page=3")) == "https://example.com/list?page=3"
        assert self._detect('<map><area aria-labelledby="next-label" href="/list?page=3"></map>') == (
            "https://example.com/list?page=3"
        )
        # Several IDs: the ones that match no element are ignored
        several = self._labelled_link("missing next-label other", "/list?page=3")
        assert self._detect(several) == "https://example.com/list?page=3"
        assert self._detect(self._labelled_link("missing")) is None

    # --- The invalid reference is ignored ---

    def test_link_with_an_invalid_reference_is_not_a_candidate(self, invalid_id):
        assert self._detect(self._labelled_link(invalid_id)) is None
        assert self._detect(self._labelled_link(f"{invalid_id} {invalid_id}")) is None
        assert self._detect(f'<map><area aria-labelledby="{invalid_id}" href="/list?page=2"></map>') is None

    def test_invalid_reference_on_a_link_without_href_is_ignored(self, invalid_id):
        without_href = f'<a aria-labelledby="{invalid_id}">go</a>'
        assert self._detect(without_href) is None
        valid = self._labelled_link("next-label", "/list?page=3")
        assert self._detect(without_href, valid) == "https://example.com/list?page=3"

    def test_valid_reference_beside_an_invalid_one_still_resolves(self, invalid_id):
        # An ID that cannot be looked up is ignored, like an ID that matches no element
        for ids in (f"{invalid_id} next-label", f"next-label {invalid_id}"):
            assert self._detect(self._labelled_link(ids, "/list?page=3")) == "https://example.com/list?page=3"

    # --- Later candidates are still considered ---

    def test_valid_candidate_after_an_invalid_one_is_returned(self, invalid_id):
        invalid = self._labelled_link(invalid_id, "/a")
        result = self._detect(invalid, self._labelled_link("next-label", "/list?page=3"))
        assert result == "https://example.com/list?page=3"
        assert type(result) is str
        assert self._detect(invalid, _ARIA_LABEL_LINK.format(href="/list?page=4")) == "https://example.com/list?page=4"

    def test_first_valid_candidate_in_document_order_wins_around_invalid_ones(self, invalid_id):
        invalid = self._labelled_link(invalid_id, "/a")
        first = self._labelled_link("next-label", "/list?page=3")
        second = self._labelled_link("next-label", "/list?page=4")
        assert self._detect(invalid, first, invalid, second) == "https://example.com/list?page=3"

    def test_lower_priority_signals_still_work_after_an_invalid_reference(self, invalid_id):
        invalid = self._labelled_link(invalid_id, "/a")
        # Link text
        assert self._detect(invalid, _TEXT_LINK.format(href="/list?page=3")) == "https://example.com/list?page=3"
        # Numbered pagination
        numbered = '<a href="/list?page=2">more</a>'
        assert self._detect(invalid, numbered, url=_NUMBERED_URL) == "https://example.com/list?page=2"

    def test_link_with_an_invalid_reference_still_matches_lower_priority_signals(self, invalid_id):
        # Only the label is unusable: the link's own text and URL are still considered
        by_text = f'<a aria-labelledby="{invalid_id}" href="/list?page=3">Next</a>'
        assert self._detect(by_text) == "https://example.com/list?page=3"
        by_number = self._labelled_link(invalid_id, "/list?page=2")
        assert self._detect(by_number, url=_NUMBERED_URL) == "https://example.com/list?page=2"

    # --- Precedence and URL rules are unchanged ---

    def test_precedence_is_unchanged_around_an_invalid_reference(self, invalid_id):
        invalid = self._labelled_link(invalid_id, "/a")
        labelled = self._labelled_link("next-label", "/list?page=3")
        # A label outranks link text, wherever the two links are in the document
        text = _TEXT_LINK.format(href="/list?page=4")
        assert self._detect(invalid, text, labelled) == "https://example.com/list?page=3"
        # rel="next" outranks a label
        rel_next = _REL_NEXT_LINK.format(href="/list?page=5")
        assert self._detect(invalid, labelled, rel_next) == "https://example.com/list?page=5"

    def test_aria_label_still_takes_precedence_over_an_invalid_reference(self, invalid_id):
        # aria-label is used when present, so the reference is not looked up at all
        def link(label: str) -> str:
            return f'<a aria-label="{label}" aria-labelledby="{invalid_id}" href="/list?page=4">go</a>'

        assert self._detect(link("Next page")) == "https://example.com/list?page=4"
        assert self._detect(link("Menu")) is None

    def test_url_rules_still_apply_after_an_invalid_reference(self, invalid_id):
        rejected_hrefs = (
            "https://other.example/list?page=2",  # cross-origin
            "http://example.com/list?page=2",  # other scheme, so another origin
            "https://example.com:8443/list?page=2",  # other port, so another origin
            "/list",  # the page itself
            "/list?page=2#top",  # URL with a fragment
            "javascript:void(0)",  # not HTTP(S)
            "http://[::1/list?page=2",  # URL that cannot be parsed
        )
        links = [self._labelled_link(invalid_id, "/a")]
        links += [self._labelled_link("next-label", href) for href in rejected_hrefs]
        assert self._detect(*links) is None
        assert self._detect(*links, self._labelled_link("next-label", "/list?page=2")) == (
            "https://example.com/list?page=2"
        )


class TestNextPageUrlNestedAriaLabelledby:
    """Response.next_page_url() resolves aria-labelledby IDs to elements anywhere in the document.

    The IDs used to resolve only to <head> and <body>, the direct children of the root element.
    """

    _make_response = staticmethod(TestNextPageUrl._make_response)
    # An ID that lxml refuses to look up: the fixture of TestNextPageUrlInvalidAriaLabelledby
    invalid_id = TestNextPageUrlInvalidAriaLabelledby.invalid_id

    _NEXT_LABEL = '<span id="next-label">Next page</span>'

    @staticmethod
    def _link(ids: str = "next-label", href: str = "/list?page=2") -> str:
        # The link text is not a next-page keyword, so the link can only be found through its label
        return f'<a aria-labelledby="{ids}" href="{href}">go</a>'

    @classmethod
    def _detect(cls, *body: str, url: str = _PLAIN_URL):
        return cls._make_response(_BODY_PAGE.format(links="".join(body)), url=url).next_page_url()

    @classmethod
    def _label_text(cls, ids: str, *body: str) -> str:
        """The text that an ``aria-labelledby`` value resolves to on a page with the given body."""
        return cls._make_response(_BODY_PAGE.format(links="".join(body)))._resolve_aria_labelledby(ids)

    @pytest.fixture
    def searches(self, monkeypatch):
        """The searches that are made in a document, as (XPath expression, variables) pairs.

        Every search is recorded: Selector.css() translates its selector and calls Selector.xpath().
        """
        made = []
        xpath = Selector.xpath

        def recording_xpath(selector, expression, *args, **variables):
            made.append((expression, variables))
            return xpath(selector, expression, *args, **variables)

        monkeypatch.setattr(Selector, "xpath", recording_xpath)
        return made

    @classmethod
    def _searches_of(cls, searches, *body: str) -> list:
        """The searches that one next_page_url() call makes on a page with the given body."""
        response = cls._make_response(_BODY_PAGE.format(links="".join(body)), url=_PLAIN_URL)
        del searches[:]
        response.next_page_url()
        return list(searches)

    @pytest.fixture
    def extracted(self, monkeypatch):
        """The IDs of the elements whose text is read, in the order of reading."""
        ids = []
        read = custom._LabelTexts._read

        def recording_read(label_texts, element):
            ids.append(element.get("id"))
            return read(label_texts, element)

        monkeypatch.setattr(custom._LabelTexts, "_read", recording_read)
        return ids

    @staticmethod
    def _links_with_labels_of_their_own(count: int) -> str:
        """As many links, each referring to a label of its own and to an ID of its own that no element carries."""
        labels = "".join(f'<span id="label-{number}">Label {number}</span>' for number in range(count))
        links = "".join(
            f'<a aria-labelledby="label-{number} missing-{number}" href="/item/{number}">go</a>'
            for number in range(count)
        )
        return labels + links

    # --- Labels anywhere in the document ---

    def test_label_in_a_nested_span_resolves(self):
        result = self._detect(self._NEXT_LABEL, self._link())
        assert result == "https://example.com/list?page=2"
        assert type(result) is str
        # <area> elements are handled like <a> elements
        area = '<map><area aria-labelledby="next-label" href="/list?page=3"></map>'
        assert self._detect(self._NEXT_LABEL, area) == "https://example.com/list?page=3"
        # The label is the text of the whole element, child elements included
        assert self._detect('<p id="next-label"><b>Next</b> <i>page</i></p>', self._link()) == (
            "https://example.com/list?page=2"
        )
        # A response body without <html> and <body> tags
        fragment = self._make_response(self._NEXT_LABEL + self._link(), url=_PLAIN_URL)
        assert fragment.next_page_url() == "https://example.com/list?page=2"

    @pytest.mark.parametrize("depth", [1, 2, 5, 25])
    def test_label_nested_several_levels_deep_resolves(self, depth):
        label = "<div>" * depth + self._NEXT_LABEL + "</div>" * depth
        link = "<nav><ul><li>" + self._link() + "</li></ul></nav>"
        assert self._detect(label, link) == "https://example.com/list?page=2"

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param('<span id="next-label">Next page</span>{link}', id="before-the-link"),
            pytest.param('{link}<p><span id="next-label">Next page</span></p>', id="after-the-link"),
            pytest.param(
                '<header><h2 id="next-label">Next page</h2></header><main><nav>{link}</nav></main>',
                id="in-another-branch",
            ),
        ],
    )
    def test_label_outside_the_link_resolves(self, body):
        assert self._detect(body.format(link=self._link())) == "https://example.com/list?page=2"

    def test_label_inside_the_link_resolves(self):
        # The text of this link is no next-page text as a whole, so only the label can match
        label = '<span id="next-label">next page</span>'
        link = f'<a aria-labelledby="next-label" href="/list?page=2">More results: {label}</a>'
        assert self._detect(link) == "https://example.com/list?page=2"
        # A link can also name itself. Its label is then its own text, which marks it for the link-text signal too.
        # A link marked by its text alone comes first, so the second link is returned only if its label is used
        text_link = _TEXT_LINK.format(href="/list?page=9")
        itself = '<a id="next-label" aria-labelledby="next-label" href="/list?page=3">Go to the next page</a>'
        assert self._detect(text_link, itself) == "https://example.com/list?page=3"

    def test_label_outside_the_body_resolves(self):
        link = self._link()
        in_the_head = f'<html><head><title id="next-label">Next page</title></head><body>{link}</body></html>'
        assert self._make_response(in_the_head, url=_PLAIN_URL).next_page_url() == "https://example.com/list?page=2"
        # The root element is part of the document too. Its label is the text of the whole page, which has to be a
        # next-page label as a whole, so the link holds no text of its own.
        textless = '<a aria-labelledby="next-label" href="/list?page=2"></a>'
        on_the_root = f'<html id="next-label"><head><title>Next page</title></head><body>{textless}</body></html>'
        assert self._make_response(on_the_root, url=_PLAIN_URL).next_page_url() == "https://example.com/list?page=2"
        # With the text of the link in it ("Next page go"), the text of the page is not a next-page label
        with_link_text = on_the_root.replace(textless, link)
        assert self._make_response(with_link_text, url=_PLAIN_URL).next_page_url() is None

    # --- Several IDs ---

    def test_multiple_ids_resolve_in_attribute_order(self):
        labels = '<p><span id="first">one</span> <span id="second">two</span> <span id="third">three</span></p>'
        # The texts are joined in the order of the IDs in the attribute, not in document order
        assert self._label_text("third first second", labels) == "three one two"
        # An ID that is listed twice is used twice, as before
        assert self._label_text("second first second", labels) == "two one two"
        go_to = '<span id="go-label">Go to the</span>'
        # The order decides what the label says: "Go to the Next page" names a next-page control ...
        in_order = self._link("go-label next-label")
        assert self._detect(go_to, self._NEXT_LABEL, in_order) == "https://example.com/list?page=2"
        # ... and "Next page Go to the" does not
        assert self._detect(go_to, self._NEXT_LABEL, self._link("next-label go-label")) is None

    def test_missing_ids_beside_a_valid_nested_id_are_ignored(self):
        for ids in ("missing next-label", "next-label missing", "missing next-label other"):
            assert self._detect(self._NEXT_LABEL, self._link(ids)) == "https://example.com/list?page=2"
        assert self._label_text("missing next-label other", self._NEXT_LABEL) == "Next page"
        assert self._detect(self._NEXT_LABEL, self._link("missing other")) is None
        # IDs are compared exactly
        assert self._detect(self._NEXT_LABEL, self._link("NEXT-LABEL")) is None

    def test_invalid_ids_beside_a_valid_nested_id_are_ignored(self, invalid_id):
        for ids in (f"{invalid_id} next-label", f"next-label {invalid_id}"):
            assert self._detect(self._NEXT_LABEL, self._link(ids)) == "https://example.com/list?page=2"

    def test_invalid_id_is_still_ignored_beside_nested_labels(self, invalid_id):
        # The ID is not looked up without the character that makes it invalid
        assert self._detect(self._NEXT_LABEL, self._link(invalid_id)) is None
        # It cannot be looked up at all, so it does not even find an element that carries the same ID
        assert self._detect(f'<span id="{invalid_id}">Next page</span>', self._link(invalid_id)) is None

    @pytest.mark.parametrize(
        "label_id",
        [
            pytest.param("next'label", id="apostrophe"),
            pytest.param("']|//*|//*['", id="union-with-every-element"),
            pytest.param("x'or'1'='1", id="always-true-condition"),
            pytest.param("$ref_id", id="variable-reference"),
            pytest.param("*", id="wildcard"),
            pytest.param("next-label]", id="closing-bracket"),
        ],
    )
    def test_id_made_of_xpath_syntax_is_looked_up_as_plain_text(self, label_id):
        # The ID finds the element that carries it ...
        assert self._detect(f'<span id="{label_id}">Next page</span>', self._link(label_id)) == (
            "https://example.com/list?page=2"
        )
        # ... and no other element
        assert self._detect(self._NEXT_LABEL, '<p id="other">Next page</p>', self._link(label_id)) is None

    # --- Behaviour that is unchanged ---

    def test_labels_on_head_and_body_still_resolve(self):
        # The label of <body> is the text of the whole body, so the link holds no text of its own
        textless = '<a aria-labelledby="next-label" href="/list?page=2"></a>'
        on_body = f'<html><head></head><body id="next-label">Next page {textless}</body></html>'
        assert self._make_response(on_body, url=_PLAIN_URL).next_page_url() == "https://example.com/list?page=2"
        on_head = '<html><head id="next-label"><title>Next page</title></head><body>' + self._link() + "</body></html>"
        assert self._make_response(on_head, url=_PLAIN_URL).next_page_url() == "https://example.com/list?page=2"

    def test_aria_label_still_takes_precedence_over_a_nested_label(self):
        # aria-label is used when present, whatever the element named by aria-labelledby says
        def link(label: str, ids: str) -> str:
            return f'<a aria-label="{label}" aria-labelledby="{ids}" href="/list?page=4">go</a>'

        labels = self._NEXT_LABEL + '<span id="menu-label">Menu</span>'
        assert self._detect(labels, link("Menu", "next-label")) is None
        assert self._detect(labels, link("Next page", "menu-label")) == "https://example.com/list?page=4"
        # An empty aria-label is no label, so aria-labelledby is used, as before
        assert self._detect(labels, link("", "next-label")) == "https://example.com/list?page=4"
        assert self._detect(labels, link("", "menu-label")) is None

    def test_signal_precedence_is_unchanged_for_a_nested_label(self):
        labelled = self._NEXT_LABEL + self._link(href="/list?page=3")
        # rel="next" outranks a label
        assert self._detect(labelled, _REL_NEXT_LINK.format(href="/list?page=5")) == "https://example.com/list?page=5"
        # A label outranks link text, wherever the two links are in the document
        text = _TEXT_LINK.format(href="/list?page=4")
        assert self._detect(text, labelled) == "https://example.com/list?page=3"
        assert self._detect(labelled, text) == "https://example.com/list?page=3"
        # A label outranks numbered pagination
        numbered = '<a href="/list?page=7">more</a>'
        assert self._detect(numbered, labelled, url=_NUMBERED_URL) == "https://example.com/list?page=3"

    def test_first_labelled_link_in_document_order_wins(self):
        links = (self._link(href="/list?page=3"), self._link(href="/list?page=4"))
        assert self._detect(self._NEXT_LABEL, *links) == "https://example.com/list?page=3"
        # ... wherever the label is
        assert self._detect(*links, self._NEXT_LABEL) == "https://example.com/list?page=3"
        # aria-label and aria-labelledby are one signal: neither outranks the other
        aria_label = _ARIA_LABEL_LINK.format(href="/list?page=5")
        assert self._detect(self._NEXT_LABEL, links[0], aria_label) == "https://example.com/list?page=3"
        assert self._detect(self._NEXT_LABEL, aria_label, links[0]) == "https://example.com/list?page=5"

    def test_url_rules_still_apply_to_a_link_with_a_nested_label(self):
        rejected_hrefs = (
            "https://other.example/list?page=2",  # cross-origin
            "http://example.com/list?page=2",  # other scheme, so another origin
            "https://example.com:8443/list?page=2",  # other port, so another origin
            "/list",  # the page itself
            "/list?page=2#top",  # URL with a fragment
            "javascript:void(0)",  # not HTTP(S)
        )
        links = [self._link(href=href) for href in rejected_hrefs]
        assert self._detect(self._NEXT_LABEL, *links) is None
        assert self._detect(self._NEXT_LABEL, *links, self._link()) == "https://example.com/list?page=2"

    @pytest.mark.parametrize("href", MALFORMED_NEXT_HREFS)
    def test_malformed_url_on_a_link_with_a_nested_label_is_skipped(self, href):
        malformed = self._link(href=href)
        assert self._detect(self._NEXT_LABEL, malformed) is None
        following = self._link(href="/list?page=3")
        assert self._detect(self._NEXT_LABEL, malformed, following) == "https://example.com/list?page=3"

    # --- Duplicate IDs: the first element in document order that has text is used ---

    def test_duplicate_id_resolves_to_the_first_element_in_document_order(self):
        previous, following = '<span id="dup">Previous page</span>', '<span id="dup">Next page</span>'
        assert self._label_text("dup", previous, following) == "Previous page"
        assert self._label_text("dup", following, previous) == "Next page"
        assert self._detect(previous, following, self._link("dup")) is None
        assert self._detect(following, previous, self._link("dup")) == "https://example.com/list?page=2"
        # Only the position in the document counts, not how deeply an element is nested
        deep = "<div><div><div>" + following + "</div></div></div>"
        assert self._label_text("dup", deep, previous) == "Next page"
        assert self._label_text("dup", previous, deep) == "Previous page"

    def test_duplicate_id_without_text_is_passed_over(self):
        for empty in ('<span id="dup"></span>', '<span id="dup"> </span>'):
            body = (empty, '<span id="dup">Next page</span>', '<span id="dup">Previous page</span>')
            assert self._label_text("dup", *body) == "Next page"
            assert self._detect(*body, self._link("dup")) == "https://example.com/list?page=2"

    def test_duplicate_id_rule_is_the_one_already_used_for_head_and_body(self):
        # <head> and <body> were the only elements that could share an ID that resolved
        # The label of <body> is the text of the whole body, so the link holds no text of its own
        link = '<a aria-labelledby="dup" href="/list?page=2"></a>'
        page = '<html><head id="dup">{title}</head><body id="dup">Next page {link}</body></html>'
        with_title = page.format(title="<title>Previous page</title>", link=link)
        assert self._make_response(with_title, url=_PLAIN_URL).next_page_url() is None
        without_title = page.format(title="", link=link)
        assert self._make_response(without_title, url=_PLAIN_URL).next_page_url() == "https://example.com/list?page=2"

    # --- A label is read once, however many links refer to it ---

    def test_label_shared_by_several_links_resolves_for_each_of_them(self):
        rejected = self._link(href="https://other.example/list?page=2")
        assert self._detect(self._NEXT_LABEL, rejected, self._link()) == "https://example.com/list?page=2"
        # ... also when the links combine the ID with other IDs
        first = self._link("missing next-label", "https://other.example/list?page=2")
        second = self._link("next-label missing", "/list?page=3")
        assert self._detect(self._NEXT_LABEL, first, second) == "https://example.com/list?page=3"
        # An ID that resolves to no text does so for every link
        assert self._detect('<span id="empty"></span>', self._link("empty", "/a"), self._link("empty", "/b")) is None
        assert self._detect(self._link("missing", "/a"), self._link("missing", "/b")) is None

    def test_label_is_read_once_for_all_the_links_that_refer_to_it(self, extracted):
        labels = self._NEXT_LABEL + '<span id="menu-label">Menu</span><span id="unused-label">Unused</span>'
        links = [self._link(href=f"https://other.example/list?page={number}") for number in (2, 3, 4)]
        links += [self._link("menu-label", "/menu"), self._link("menu-label", "/menu/2")]
        links += [self._link("missing next-label")]
        response = self._make_response(_BODY_PAGE.format(links=labels + "".join(links)), url=_PLAIN_URL)
        assert response.next_page_url() == "https://example.com/list?page=2"
        # Each label was read once, for the first link that refers to it. The label that no link refers to was not
        # read at all
        assert extracted == ["next-label", "menu-label"]
        # Nothing is kept on the response: the next call reads the labels again
        assert response.next_page_url() == "https://example.com/list?page=2"
        assert extracted == ["next-label", "menu-label"] * 2

    def test_elements_sharing_an_id_are_read_up_to_the_first_one_with_text(self, extracted):
        labels = '<span id="dup"></span><span id="dup">Next page</span><span id="dup">Previous page</span>'
        links = self._link("dup", "https://other.example/list?page=2") + self._link("dup")
        assert self._detect(labels, links) == "https://example.com/list?page=2"
        assert extracted == ["dup", "dup"]

    # --- The document is searched for its IDs once, however many IDs the links refer to ---

    @pytest.mark.parametrize("count", [2, 25, 400])
    def test_number_of_searches_does_not_depend_on_the_number_of_ids(self, searches, count):
        for_one_link = self._searches_of(searches, self._links_with_labels_of_their_own(1))
        assert self._searches_of(searches, self._links_with_labels_of_their_own(count)) == for_one_link
        # Resolving IDs takes one search more than a page without them: the pass that collects the IDs
        without_ids = self._searches_of(searches, '<a aria-label="Label" href="/item/0">go</a>')
        assert len(for_one_link) == len(without_ids) + 1
        assert [search for search in for_one_link if search in without_ids] == without_ids

    def test_ids_are_not_part_of_any_search(self, searches):
        # No ID is written into an expression or bound to one as a variable
        links = self._links_with_labels_of_their_own(3) + self._link("$ref_id ']|//*|//*[' x'or'1'='1")
        made = self._searches_of(searches, links)
        assert made and all(variables == {} for _, variables in made)
        for part_of_an_id in ("label-", "missing-", "ref_id", "1'='1"):
            assert not any(part_of_an_id in expression for expression, _ in made)

    def test_document_is_not_searched_for_ids_when_none_has_to_be_resolved(self, searches, invalid_id):
        label = '<span id="label">Label</span>'
        without_ids = self._searches_of(searches, label, '<a aria-label="Label" href="/item/0">go</a>')
        # The pass that collects the IDs is the one search more that a link referring to an ID takes
        assert len(self._searches_of(searches, label, self._link("label", "/item/0"))) == len(without_ids) + 1
        for link in (
            # aria-label is used when present
            '<a aria-label="Label" aria-labelledby="label" href="/item/0">go</a>',
            # No ID in the attribute
            '<a aria-labelledby="" href="/item/0">go</a>',
            '<a aria-labelledby="  " href="/item/0">go</a>',
            # Only an ID that is not XML compatible, and which is therefore ignored
            f'<a aria-labelledby="{invalid_id}" href="/item/0">go</a>',
            # Only <a> and <area> elements are candidates
            '<div aria-labelledby="label">go</div>',
        ):
            assert self._searches_of(searches, label, link) == without_ids
        # A rel="next" link is returned before any label is looked at
        rel_next = _REL_NEXT_LINK.format(href="/list?page=2")
        assert len(self._searches_of(searches, label, self._link("label"), rel_next)) == 1

    def test_ids_are_collected_again_for_each_call(self, searches):
        response = self._make_response(_BODY_PAGE.format(links=self._NEXT_LABEL + self._link()), url=_PLAIN_URL)
        del searches[:]
        assert response.next_page_url() == "https://example.com/list?page=2"
        first_call = list(searches)
        # Nothing is kept on the response: the next call makes the same searches
        assert response.next_page_url() == "https://example.com/list?page=2"
        assert searches == first_call + first_call

    def test_labels_are_resolved_separately_for_each_response(self):
        def response(label: str) -> Response:
            body = f'<span id="next-label">{label}</span>' + self._link()
            return self._make_response(_BODY_PAGE.format(links=body), url=_PLAIN_URL)

        next_page, previous_page = response("Next page"), response("Previous page")
        assert next_page.next_page_url() == "https://example.com/list?page=2"
        assert previous_page.next_page_url() is None
        # Asking again gives the same answers
        assert next_page.next_page_url() == "https://example.com/list?page=2"
        assert previous_page.next_page_url() is None


# Titles of products, property listings and articles. Each holds a next-page keyword or arrow, except for
# "Shoulder Bag" (there is a "u" before the "l"), and none is the name of a pagination control.
CONTENT_TITLES = [
    pytest.param("Bamboo Toothbrush Holder", id="older-in-holder"),
    pytest.param("Shoulder Bag", id="no-keyword-in-shoulder"),
    pytest.param("Document Folder", id="older-in-folder"),
    pytest.param("Next Generation Toothbrush", id="starts-with-next"),
    pytest.param("Newer Model Smartphone", id="starts-with-newer"),
    pytest.param("Older Model Replacement Parts", id="starts-with-older"),
    pytest.param("Kids > Shoes", id="greater-than-in-the-middle"),
    pytest.param("Sofa › Bed", id="arrow-in-the-middle"),
    pytest.param("» Garden Furniture Set", id="arrow-first"),
    pytest.param("Garden Furniture Set »", id="arrow-last"),
    pytest.param("> 100 Piece Puzzle", id="greater-than-first"),
    pytest.param("Next to the park: 2 bed flat", id="listing-starts-with-next"),
    pytest.param("Older farmhouse with newer kitchen", id="listing-with-older-and-newer"),
    pytest.param("3 bed house next to the station", id="listing-with-next-in-the-middle"),
    pytest.param("What comes next for Python packaging", id="article-with-next-in-the-middle"),
]

# The labels that are the name of a next-page control.
NEXT_PAGE_LABELS = [
    # The accepted names
    pytest.param("Next", id="next"),
    pytest.param("Next page", id="next-page"),
    pytest.param("Go to next page", id="go-to-next-page"),
    pytest.param("Go to the next page", id="go-to-the-next-page"),
    pytest.param("Older", id="older"),
    pytest.param("Older posts", id="older-posts"),
    pytest.param("Older entries", id="older-entries"),
    pytest.param("Newer", id="newer"),
    pytest.param("Newer posts", id="newer-posts"),
    pytest.param("Newer entries", id="newer-entries"),
    # An arrow on its own
    pytest.param("›", id="arrow"),
    pytest.param("»", id="double-arrow"),
    pytest.param(">", id="greater-than"),
    # Letter case is ignored
    pytest.param("NEXT", id="upper-case"),
    pytest.param("next page", id="lower-case"),
    pytest.param("nExT pAgE", id="mixed-case"),
    pytest.param("GO TO THE NEXT PAGE", id="upper-case-phrase"),
    # Whitespace around the label is ignored, and any amount of it may separate the words
    pytest.param("  Next page  ", id="spaces-around"),
    pytest.param("Next    page", id="several-spaces"),
    pytest.param("Next\tpage", id="tab"),
    pytest.param("Next\npage", id="line-break"),
    pytest.param("Next\u00a0page", id="no-break-space"),
    pytest.param("\n    Go to\n    next page\n", id="label-on-several-lines"),
    pytest.param(" › ", id="spaces-around-an-arrow"),
    # Punctuation and symbols around the label are ignored
    pytest.param("Next »", id="double-arrow-after"),
    pytest.param("Next ›", id="arrow-after"),
    pytest.param("Next >", id="greater-than-after"),
    pytest.param("Next →", id="other-arrow-after"),
    pytest.param("Next page »", id="arrow-after-a-phrase"),
    pytest.param("» Next", id="arrow-before"),
    pytest.param("← Older posts", id="other-arrow-before"),
    pytest.param("[Next]", id="brackets"),
    pytest.param("Next…", id="ellipsis"),
    pytest.param("Next\u00a0»", id="no-break-space-and-arrow"),
]

# Labels that are not the name of a next-page control. All but the last group hold a next-page keyword or arrow,
# and were accepted when a label only had to contain one.
OTHER_LABELS = [
    # A next-page phrase with other words around it
    pytest.param("Next page of results", id="next-page-of-results"),
    pytest.param("Go to next page, page 2", id="go-to-next-page-page-2"),
    pytest.param("Next chapter", id="next-chapter"),
    pytest.param("Next 10", id="next-10"),
    pytest.param("Older comments", id="older-comments"),
    pytest.param("Pagination: next", id="pagination-next"),
    pytest.param("Previous / Next", id="previous-and-next"),
    pytest.param("Next page Next page", id="phrase-twice"),
    # A keyword written together with something else
    pytest.param("Nextpage", id="no-space"),
    pytest.param("Next-page", id="hyphen"),
    pytest.param("next_page", id="underscore"),
    pytest.param("Next2", id="digit-after"),
    # Arrows that are not one arrow on its own
    pytest.param(">>", id="two-greater-than"),
    pytest.param("»»", id="two-double-arrows"),
    pytest.param("› ›", id="two-arrows-apart"),
    pytest.param("Next > Page", id="arrow-inside-a-phrase"),
    # No keyword and no next-page arrow
    pytest.param("→", id="other-arrow-alone"),
    pytest.param("Previous page", id="previous-page"),
    pytest.param("Page 2", id="page-2"),
    pytest.param("Menu", id="menu"),
    pytest.param("…", id="punctuation-only"),
]

# In a product grid, the title of a product is the text of the product link as well as its label.
GRID_TITLES = [
    pytest.param("Bamboo Toothbrush Holder", id="holder"),
    pytest.param("Shoulder Bag", id="shoulder"),
    pytest.param("Document Folder", id="folder"),
    pytest.param("Kids > Shoes", id="greater-than-in-the-middle"),
    pytest.param("Sofa › Bed", id="arrow-in-the-middle"),
]
# These titles start with a keyword or an arrow, which made the product link match as link text.
GRID_TITLES_STARTING_WITH_A_KEYWORD = [
    pytest.param("Next Generation Toothbrush", id="next-generation"),
    pytest.param("Newer Model Smartphone", id="newer-model"),
    pytest.param("Older Model Replacement Parts", id="older-model"),
    pytest.param("» Garden Furniture Set", id="arrow-first"),
    pytest.param("> 100 Piece Puzzle", id="greater-than-first"),
    pytest.param("Next to the park: 2 bed flat", id="listing-next-to"),
    pytest.param("Older farmhouse with newer kitchen", id="listing-older-and-newer"),
]

_GRID_URL = "https://shop.example/collections/all"
_GRID_NEXT_PAGE = "https://shop.example/collections/all?page=2"
# The link to the next page of a product grid, marked by a higher-priority signal than link text:
# the pagination of Shopify's Dawn theme (an ``aria-label`` on a link that holds an icon), or ``rel="next"``.
GRID_PAGINATION_BY_LABEL_OR_REL = [
    pytest.param(
        '<nav aria-label="Pagination"><a aria-current="page" aria-label="Page 1">1</a>'
        '<a aria-label="Page 2" href="/collections/all?page=2">2</a>'
        '<a aria-label="Next page" href="/collections/all?page=2"><svg></svg></a></nav>',
        id="aria-label-on-the-next-link",
    ),
    pytest.param('<nav><a rel="next" href="/collections/all?page=2"><svg></svg></a></nav>', id="rel-next"),
]
# ... and marked by link text or by its page number only: (pagination markup, URL of the page).
GRID_PAGINATION_BY_TEXT_OR_NUMBER = [
    pytest.param('<nav><a href="/collections/all?page=2">Next</a></nav>', _GRID_URL, id="link-text"),
    pytest.param(
        '<nav><a href="/collections/all?page=1">1</a><a href="/collections/all?page=2">2</a></nav>',
        _GRID_URL + "?page=1",
        id="page-number",
    ),
]

LABEL_ATTRIBUTES = ["aria-label", "aria-labelledby"]


class TestNextPageUrlLabelAccuracy:
    """Response.next_page_url() accepts an accessibility label only when the whole label names a next-page control.

    A label used to be accepted when it contained a next-page keyword anywhere, so a product link labelled
    "Bamboo Toothbrush Holder" ("older") was returned as the next page. ``aria-label`` and ``aria-labelledby``
    follow the same rule, so the tests run for both.
    """

    _make_response = staticmethod(TestNextPageUrl._make_response)
    _IMAGE = '<img src="/image.png" alt="">'
    _label_ids = itertools.count(1)

    @classmethod
    def _link(cls, attribute: str, label: str, href: str = "/list?page=2", text: str = "") -> str:
        """A link that carries the label through the given attribute.

        Without ``text`` the link holds an image only, so that it can be found through its label alone.
        """
        content = escape(text) or cls._IMAGE
        if attribute == "aria-label":
            return f'<a aria-label="{escape(label)}" href="{href}">{content}</a>'
        label_id = f"label-{next(cls._label_ids)}"
        link = f'<a aria-labelledby="{label_id}" href="{href}">{content}</a>'
        return f'{link}<span id="{label_id}">{escape(label)}</span>'

    @classmethod
    def _detect(cls, *body: str, url: str = _PLAIN_URL):
        return cls._make_response(_BODY_PAGE.format(links="".join(body)), url=url).next_page_url()

    # --- Labels that name a next-page control ---

    @pytest.mark.parametrize("attribute", LABEL_ATTRIBUTES)
    @pytest.mark.parametrize("label", NEXT_PAGE_LABELS)
    def test_next_page_label_is_detected(self, attribute, label):
        result = self._detect(self._link(attribute, label))
        assert result == "https://example.com/list?page=2"
        assert type(result) is str

    # --- Labels that do not ---

    @pytest.mark.parametrize("attribute", LABEL_ATTRIBUTES)
    @pytest.mark.parametrize("label", OTHER_LABELS)
    def test_other_label_is_not_detected(self, attribute, label):
        assert self._detect(self._link(attribute, label)) is None

    @pytest.mark.parametrize("attribute", LABEL_ATTRIBUTES)
    @pytest.mark.parametrize("title", CONTENT_TITLES)
    def test_content_title_is_not_a_next_page_label(self, attribute, title):
        assert self._detect(self._link(attribute, title, "/products/1")) is None

    @pytest.mark.parametrize("attribute", LABEL_ATTRIBUTES)
    @pytest.mark.parametrize("title", CONTENT_TITLES)
    def test_next_page_link_after_a_content_title_is_returned(self, attribute, title):
        product = self._link(attribute, title, "/products/1")
        # ... whichever signal marks the link to the next page
        by_label = self._link(attribute, "Next page")
        assert self._detect(product, by_label) == "https://example.com/list?page=2"
        assert self._detect(product, _REL_NEXT_LINK.format(href="/list?page=2")) == "https://example.com/list?page=2"
        assert self._detect(product, _TEXT_LINK.format(href="/list?page=2")) == "https://example.com/list?page=2"
        numbered = '<a href="/list?page=2">2</a>'
        assert self._detect(product, numbered, url=_NUMBERED_URL) == "https://example.com/list?page=2"

    # --- Several referenced IDs make one label ---

    @pytest.mark.parametrize(
        "ids,names_next_page",
        [
            pytest.param("next", True, id="one-id"),
            pytest.param("next page", True, id="two-ids"),
            pytest.param("go next page", True, id="three-ids"),
            pytest.param("missing next page", True, id="missing-id-first"),
            pytest.param("next missing page", True, id="missing-id-in-the-middle"),
            pytest.param("page next", False, id="two-ids-in-the-other-order"),
            pytest.param("next page go", False, id="three-ids-in-another-order"),
            pytest.param("next next", False, id="same-id-twice"),
            pytest.param("page", False, id="word-that-is-no-label"),
            pytest.param("title", False, id="title"),
            pytest.param("title sale", False, id="title-and-badge"),
            pytest.param("next sale", False, id="label-and-badge"),
            pytest.param("next title", False, id="label-and-title"),
        ],
    )
    def test_several_ids_are_judged_as_one_label(self, ids, names_next_page):
        words = (
            '<span id="go">Go to the</span><span id="next">Next</span><span id="page">page</span>'
            '<span id="title">Next Generation Toothbrush</span><span id="sale">Sale</span>'
        )
        link = f'<a aria-labelledby="{ids}" href="/list?page=2">{self._IMAGE}</a>'
        assert self._detect(words, link) == ("https://example.com/list?page=2" if names_next_page else None)

    def test_aria_label_is_judged_instead_of_aria_labelledby(self):
        labels = '<span id="next">Next page</span><span id="title">Next Generation Toothbrush</span>'

        def link(label: str, ids: str) -> str:
            return f'<a aria-label="{label}" aria-labelledby="{ids}" href="/list?page=2">{self._IMAGE}</a>'

        # aria-label is the label when present, whatever the element named by aria-labelledby says
        assert self._detect(labels, link("Next Generation Toothbrush", "next")) is None
        assert self._detect(labels, link("Next page", "title")) == "https://example.com/list?page=2"
        # An empty aria-label is no label, so aria-labelledby is used
        assert self._detect(labels, link("", "next")) == "https://example.com/list?page=2"
        assert self._detect(labels, link("", "title")) is None

    # --- Signal precedence and URL rules are unchanged ---

    @pytest.mark.parametrize("attribute", LABEL_ATTRIBUTES)
    def test_signal_precedence_is_unchanged(self, attribute):
        product = self._link(attribute, "Next Generation Toothbrush", "/products/1")
        labelled = self._link(attribute, "Next page", "/list?page=3")
        # rel="next" outranks a label
        rel_next = _REL_NEXT_LINK.format(href="/list?page=5")
        assert self._detect(product, labelled, rel_next) == "https://example.com/list?page=5"
        # A label outranks link text, wherever the two links are in the document
        text = _TEXT_LINK.format(href="/list?page=4")
        assert self._detect(text, product, labelled) == "https://example.com/list?page=3"
        assert self._detect(product, labelled, text) == "https://example.com/list?page=3"
        # A label outranks numbered pagination
        numbered = '<a href="/list?page=7">7</a>'
        assert self._detect(numbered, product, labelled, url=_NUMBERED_URL) == "https://example.com/list?page=3"
        # The first next-page label in document order wins
        later = self._link(attribute, "Next", "/list?page=4")
        assert self._detect(product, labelled, later) == "https://example.com/list?page=3"

    @pytest.mark.parametrize("attribute", LABEL_ATTRIBUTES)
    def test_link_with_another_label_still_matches_lower_priority_signals(self, attribute):
        # Only the label is not a next-page label: the text and the URL of the link are still considered
        by_text = self._link(attribute, "Results navigation", "/list?page=3", text="Next")
        assert self._detect(by_text) == "https://example.com/list?page=3"
        by_number = self._link(attribute, "Page 2", "/list?page=2")
        assert self._detect(by_number) is None
        assert self._detect(by_number, url=_NUMBERED_URL) == "https://example.com/list?page=2"

    @pytest.mark.parametrize("attribute", LABEL_ATTRIBUTES)
    def test_url_rules_still_apply_to_a_link_with_a_next_page_label(self, attribute):
        rejected_hrefs = (
            "https://other.example/list?page=2",  # cross-origin
            "http://example.com/list?page=2",  # other scheme, so another origin
            "https://example.com:8443/list?page=2",  # other port, so another origin
            "/list",  # the page itself
            "#next",  # fragment only
            "/list?page=2#top",  # URL with a fragment
            "javascript:void(0)",  # not HTTP(S)
            "http://[::1/list?page=2",  # URL that cannot be parsed
        )
        links = [self._link(attribute, "Next page", href) for href in rejected_hrefs]
        assert self._detect(*links) is None
        assert self._detect(*links, self._link(attribute, "Next page")) == "https://example.com/list?page=2"
        # A next-page label on a link without href is not a candidate
        without_href = self._link(attribute, "Next page").replace(' href="/list?page=2"', "")
        assert self._detect(without_href) is None

    # --- Product grids ---

    @classmethod
    def _grid(cls, attribute: str, title: str) -> str:
        """A grid of 24 products. The seventh and the eighth product have the given title.

        With ``aria-labelledby`` the cards follow the product card of Shopify's Dawn theme: the product link names
        itself and the badge of the product, so its label is its own text, followed by "Sale" where the product
        has a badge (every third product, the seventh among them). With ``aria-label`` a card has an image link
        labelled with the title, and a link with the title as text.
        """
        cards = []
        for number in range(1, 25):
            name = escape(title if number in (7, 8) else f"Cotton T-Shirt No. {number}")
            href = f"/products/item-{number}"
            if attribute == "aria-labelledby":
                link_id, badge_id = f"CardLink-{number}", f"Badge-{number}"
                link = f'<a id="{link_id}" aria-labelledby="{link_id} {badge_id}" href="{href}">{name}</a>'
                badge = f'<span id="{badge_id}">Sale</span>' if number % 3 == 1 else ""
                card = f"<h3>{link}</h3>{badge}"
            else:
                card = f'<a aria-label="{name}" href="{href}">{cls._IMAGE}</a><h3><a href="{href}">{name}</a></h3>'
            cards.append(f"<li>{card}</li>")
        return '<ul class="product-grid">' + "".join(cards) + "</ul>"

    @pytest.mark.parametrize("attribute", LABEL_ATTRIBUTES)
    @pytest.mark.parametrize("pagination", GRID_PAGINATION_BY_LABEL_OR_REL)
    @pytest.mark.parametrize("title", GRID_TITLES + GRID_TITLES_STARTING_WITH_A_KEYWORD)
    def test_next_page_link_after_a_product_grid_is_returned(self, attribute, pagination, title):
        # With aria-labelledby, the Bamboo Toothbrush Holder and the aria-label on the next link, this is the
        # page for which the seventh product was returned instead of the second page
        result = self._detect(self._grid(attribute, title), pagination, url=_GRID_URL)
        assert result == _GRID_NEXT_PAGE
        assert type(result) is str

    @pytest.mark.parametrize("attribute", LABEL_ATTRIBUTES)
    @pytest.mark.parametrize("pagination,url", GRID_PAGINATION_BY_TEXT_OR_NUMBER)
    @pytest.mark.parametrize("title", GRID_TITLES + GRID_TITLES_STARTING_WITH_A_KEYWORD)
    def test_lower_priority_next_page_link_after_a_product_grid_is_returned(self, attribute, pagination, url, title):
        assert self._detect(self._grid(attribute, title), pagination, url=url) == _GRID_NEXT_PAGE

    @pytest.mark.parametrize("attribute", LABEL_ATTRIBUTES)
    @pytest.mark.parametrize("title", GRID_TITLES + GRID_TITLES_STARTING_WITH_A_KEYWORD)
    def test_product_grid_without_a_next_page_link_has_no_next_page(self, attribute, title):
        assert self._detect(self._grid(attribute, title), url=_GRID_URL) is None
        # ... on any page of the collection
        assert self._detect(self._grid(attribute, title), url=_GRID_URL + "?page=3") is None
        earlier_pages = '<nav><a href="/collections/all?page=1">1</a><a href="/collections/all?page=2">2</a></nav>'
        assert self._detect(self._grid(attribute, title), earlier_pages, url=_GRID_URL + "?page=3") is None


# Link texts that start with a next-page keyword or arrow and go on with other words. They used to match, as link
# text only had to start with a keyword.
LINK_TEXTS_STARTING_WITH_A_KEYWORD = [
    "Next chapter",
    "Next article",
    "Next post",
    "Next 10",
    "Next 25 results",
    "Next results",
    "Next page of results",
    "Older stories",
    "Older comments",
    "Newer comments",
    "› Read more",
    "» Garden Furniture Set",
]
# Other link texts that are not the name of a next-page control
OTHER_LINK_TEXTS = ["Next: Installation", "More", "Load more", "Page 2", "2", "Previous"]

# Next-page texts with markup in them. The text nodes of a link are joined with line breaks, which the rule takes
# for whitespace between the words, so the text may be spread over several elements.
LINK_TEXTS_WITH_MARKUP = [
    pytest.param('Next<span class="visually-hidden"> page</span>', id="hidden-second-word"),
    pytest.param('<span class="visually-hidden">Go to the</span> next page', id="hidden-first-words"),
    pytest.param("<span>Next</span> <span>page</span>", id="one-element-per-word"),
    pytest.param('Next <span aria-hidden="true">»</span>', id="arrow-in-an-element"),
    pytest.param('<span aria-hidden="true">←</span> Older posts', id="arrow-in-an-element-first"),
    pytest.param("<b>Older</b> <i>entries</i> →", id="words-and-arrow-apart"),
    pytest.param("<span><b>Next</b></span>", id="nested-elements"),
    pytest.param('Next page<svg viewBox="0 0 8 8"><path d="M0 0l4 4-4 4"/></svg>', id="icon"),
    pytest.param("Next<script>track()</script><style>a{}</style>", id="script-and-style"),
]


class TestNextPageUrlLinkTextAccuracy:
    """Response.next_page_url() holds the text of a link to the rule for accessibility labels.

    Link text used to match when it was a next-page keyword or started with one, so a product link with the text
    "Next Generation Toothbrush" was returned as the next page, with or without accessibility labels on the page.
    """

    _make_response = staticmethod(TestNextPageUrl._make_response)

    @staticmethod
    def _link(content: str, href: str = "/list?page=2") -> str:
        return f'<a href="{href}">{content}</a>'

    @classmethod
    def _detect(cls, *body: str, url: str = _PLAIN_URL):
        return cls._make_response(_BODY_PAGE.format(links="".join(body)), url=url).next_page_url()

    # --- A text matches when it would match as a label ---

    @pytest.mark.parametrize("text", NEXT_PAGE_LABELS)
    def test_next_page_text_is_detected(self, text):
        result = self._detect(self._link(escape(text)))
        assert result == "https://example.com/list?page=2"
        assert type(result) is str

    @pytest.mark.parametrize("text", OTHER_LABELS)
    def test_other_text_is_not_detected(self, text):
        assert self._detect(self._link(escape(text))) is None

    @pytest.mark.parametrize("text", LINK_TEXTS_STARTING_WITH_A_KEYWORD)
    def test_text_that_starts_with_a_keyword_is_not_detected(self, text):
        assert self._detect(self._link(escape(text))) is None

    @pytest.mark.parametrize("text", OTHER_LINK_TEXTS)
    def test_unrelated_text_is_not_detected(self, text):
        assert self._detect(self._link(escape(text))) is None

    @pytest.mark.parametrize("content", LINK_TEXTS_WITH_MARKUP)
    def test_next_page_text_with_markup_is_detected(self, content):
        assert self._detect(self._link(content)) == "https://example.com/list?page=2"

    # --- Content titles ---

    @pytest.mark.parametrize("title", CONTENT_TITLES)
    def test_content_title_is_not_next_page_text(self, title):
        assert self._detect(self._link(escape(title), "/products/1")) is None

    @pytest.mark.parametrize("title", CONTENT_TITLES)
    def test_next_page_link_after_a_content_title_is_returned(self, title):
        product = self._link(escape(title), "/products/1")
        # ... whichever signal marks the link to the next page
        assert self._detect(product, self._link("Next")) == "https://example.com/list?page=2"
        assert self._detect(product, _REL_NEXT_LINK.format(href="/list?page=2")) == "https://example.com/list?page=2"
        assert self._detect(product, _ARIA_LABEL_LINK.format(href="/list?page=2")) == "https://example.com/list?page=2"
        numbered = self._link("2")
        assert self._detect(product, numbered, url=_NUMBERED_URL) == "https://example.com/list?page=2"

    # --- Signal precedence and URL rules are unchanged ---

    def test_signal_precedence_is_unchanged(self):
        product = self._link("Next Generation Toothbrush", "/products/1")
        text = self._link("Next", "/list?page=3")
        # rel="next" and a label outrank link text, wherever the links are in the document
        rel_next = _REL_NEXT_LINK.format(href="/list?page=5")
        assert self._detect(product, text, rel_next) == "https://example.com/list?page=5"
        labelled = _ARIA_LABEL_LINK.format(href="/list?page=4")
        assert self._detect(product, text, labelled) == "https://example.com/list?page=4"
        # Link text outranks numbered pagination
        numbered = self._link("7", "/list?page=7")
        assert self._detect(numbered, product, text, url=_NUMBERED_URL) == "https://example.com/list?page=3"
        # The first next-page text in document order wins
        assert self._detect(product, text, self._link("Next page", "/list?page=4")) == "https://example.com/list?page=3"

    def test_link_with_other_text_still_matches_lower_priority_signals(self):
        # Only the text is no next-page text: the URL of the link is still considered
        product = self._link("Next Generation Toothbrush", "/list?page=2")
        assert self._detect(product) is None
        assert self._detect(product, url=_NUMBERED_URL) == "https://example.com/list?page=2"

    def test_url_rules_still_apply_to_a_link_with_next_page_text(self):
        rejected_hrefs = (
            "https://other.example/list?page=2",  # cross-origin
            "http://example.com/list?page=2",  # other scheme, so another origin
            "https://example.com:8443/list?page=2",  # other port, so another origin
            "/list",  # the page itself
            "#next",  # fragment only
            "/list?page=2#top",  # URL with a fragment
            "javascript:void(0)",  # not HTTP(S)
            "http://[::1/list?page=2",  # URL that cannot be parsed
        )
        links = [self._link("Next page", href) for href in rejected_hrefs]
        assert self._detect(*links) is None
        assert self._detect(*links, self._link("Next page")) == "https://example.com/list?page=2"
        # Next-page text on a link without href is not a candidate
        assert self._detect("<a>Next page</a>") is None

    # --- Product grids without accessibility labels ---

    @staticmethod
    def _grid(title: str) -> str:
        """A grid of 24 products whose links carry no label. The seventh product has the given title."""
        cards = []
        for number in range(1, 25):
            name = escape(title if number == 7 else f"Cotton T-Shirt No. {number}")
            cards.append(f'<li><h3><a href="/products/item-{number}">{name}</a></h3></li>')
        return '<ul class="product-grid">' + "".join(cards) + "</ul>"

    @pytest.mark.parametrize("pagination", GRID_PAGINATION_BY_LABEL_OR_REL)
    @pytest.mark.parametrize("title", GRID_TITLES + GRID_TITLES_STARTING_WITH_A_KEYWORD)
    def test_next_page_link_after_a_product_grid_is_returned(self, pagination, title):
        assert self._detect(self._grid(title), pagination, url=_GRID_URL) == _GRID_NEXT_PAGE

    @pytest.mark.parametrize("pagination,url", GRID_PAGINATION_BY_TEXT_OR_NUMBER)
    @pytest.mark.parametrize("title", GRID_TITLES + GRID_TITLES_STARTING_WITH_A_KEYWORD)
    def test_lower_priority_next_page_link_after_a_product_grid_is_returned(self, pagination, url, title):
        # With a title that starts with a keyword, this is the page for which the product was returned
        assert self._detect(self._grid(title), pagination, url=url) == _GRID_NEXT_PAGE

    @pytest.mark.parametrize("title", GRID_TITLES + GRID_TITLES_STARTING_WITH_A_KEYWORD)
    def test_product_grid_without_a_next_page_link_has_no_next_page(self, title):
        assert self._detect(self._grid(title), url=_GRID_URL) is None
        # ... on any page of the collection
        assert self._detect(self._grid(title), url=_GRID_URL + "?page=3") is None
        earlier_pages = '<nav><a href="/collections/all?page=1">1</a><a href="/collections/all?page=2">2</a></nav>'
        assert self._detect(self._grid(title), earlier_pages, url=_GRID_URL + "?page=3") is None


_PARAGRAPHS = "".join(f"<p>Paragraph {number} of the article.</p>" for number in range(1, 41))
_ARROWS = "<i>»</i>" * 40


def _label(content: str) -> str:
    return f'<div id="label">{content}</div>'


def _labels(before: str, inside: str, after: str = "") -> str:
    """A label with the ID "inner" inside a label with the ID "outer"."""
    return f'<div id="outer">{before}<span id="inner">{inside}</span>{after}</div>'


# Labels as markup: the IDs that a link refers to, the markup that carries the IDs, and whether the label that the
# IDs resolve to is the name of a next-page control. A label is long, short, nested or made of several elements.
LABELS_IN_MARKUP = [
    pytest.param(ids, markup, is_next_page, id=name)
    for name, ids, markup, is_next_page in [
        # --- The text of one element ---
        ("a name", "label", _label("Next page"), True),
        ("a name in two elements", "label", _label("<b>Next</b> <i>page</i>"), True),
        ("a name in depth", "label", _label("<b><i><u>Next</u></i></b><p>page</p>"), True),
        ("the longest name", "label", _label("<b>Go</b><b>to</b><b>the</b><b>next</b><b>page</b>"), True),
        ("one letter more", "label", _label("<b>Go</b><b>to</b><b>the</b><b>next</b><b>pages</b>"), False),
        ("one digit more", "label", _label("Go to the next page<b>2</b>"), False),
        ("a name and a half", "label", _label("<b>Next</b><b>page</b><b>next</b>"), False),
        ("the start of a name", "label", _label("<b>Go to</b><b>the next</b>"), False),
        ("the end of a name", "label", _label("<b>the next</b><b>page</b>"), False),
        # --- Decoration: it does not count around a name, in any amount, and it does between the words ---
        ("decoration around a name", "label", _label("<i>«</i><b>Next</b><i>»</i>"), True),
        ("much decoration before a name", "label", _label(f"{_ARROWS}<b>Next page</b>"), True),
        ("much decoration after a name", "label", _label(f"<b>Next page</b>{_ARROWS}"), True),
        ("much decoration around a name", "label", _label(f"{_ARROWS}<b>Next</b>{_ARROWS}"), True),
        ("decoration between the words", "label", _label("<b>Next</b><i>»</i><b>page</b>"), False),
        ("much decoration between the words", "label", _label(f"<b>Next</b>{_ARROWS}<b>page</b>"), False),
        # A label is not accepted for its start: what comes after much decoration still counts
        ("a letter at the far end", "label", _label(f"<b>Next page</b>{_ARROWS}<b>x</b>"), False),
        ("a digit at the far end", "label", _label(f"<b>Next page</b>{_ARROWS}7"), False),
        ("a letter at the start", "label", _label(f"<b>x</b>{_ARROWS}<b>Next page</b>"), False),
        # --- Arrows: one arrow on its own ---
        ("an arrow", "label", _label("»"), True),
        ("an arrow in depth", "label", _label("<b></b><i><u> » </u></i><b> </b>"), True),
        ("two arrows", "label", _label("<i>»</i><i>»</i>"), False),
        ("many arrows", "label", _label(_ARROWS), False),
        ("two arrows in one text", "label", _label("»»"), False),
        ("an arrow and a dash", "label", _label("<i>»</i><i>–</i>"), False),
        ("a dash", "label", _label("<i>–</i>"), False),
        ("a letter after many arrows", "label", _label(f"{_ARROWS}<b>x</b>"), False),
        # --- No text, and text that is not text of the page ---
        ("no text", "label", _label(""), False),
        ("whitespace", "label", _label("<b> </b><i>\n</i>"), False),
        ("a script", "label", '<script id="label">Next page</script>', False),
        ("a style sheet", "label", '<style id="label">Next page</style>', False),
        ("only a script", "label", _label("<script>Next page</script>"), False),
        ("a script inside", "label", _label('Next<script>var more = "words";</script> page'), True),
        ("text after a style sheet", "label", _label("<style>b { color: red }</style>Next page"), True),
        ("text after a script", "label", _label("Next page<script>next()</script>s"), False),
        # --- Much text ---
        ("an article", "label", _label(_PARAGRAPHS), False),
        ("a name, then an article", "label", _label(f"<h2>Next page</h2>{_PARAGRAPHS}"), False),
        ("an article, then a name", "label", _label(f"{_PARAGRAPHS}<b>Next page</b>"), False),
        # --- Labels inside each other ---
        ("around a name", "outer", _labels("", "Next page"), True),
        ("a name inside", "inner", _labels("", "Next page"), True),
        ("a longer name around", "outer", _labels("Go to the ", "next page"), True),
        ("a shorter name inside", "inner", _labels("Go to the ", "next page"), True),
        ("a name around a word", "outer", _labels("Next ", "page"), True),
        ("a word inside a name", "inner", _labels("Next ", "page"), False),
        ("more text around a name", "outer", _labels("Previous or ", "next page"), False),
        ("a name inside more text", "inner", _labels("Previous or ", "next page"), True),
        ("an article around a name", "outer", _labels("", "Next page", _PARAGRAPHS), False),
        ("a name inside an article", "inner", _labels(_PARAGRAPHS, "Next page"), True),
        ("an article inside an article", "inner", _labels(_PARAGRAPHS, _PARAGRAPHS), False),
        ("decoration around a name inside", "outer", _labels("» ", "Next page", " «"), True),
        ("an arrow around nothing", "outer", _labels("<i>»</i>", ""), True),
        ("an arrow around an arrow", "outer", _labels("<i>»</i>", "»"), False),
        ("decoration at the start of the label inside", "outer", _labels("Next ", "<i>»</i><b>page</b>"), False),
        ("decoration at the end of the label inside", "outer", _labels("", "<b>Next</b><i>»</i>", " page"), False),
        ("decoration at the ends of a name inside", "outer", _labels("", "<i>«</i><b>Next</b><i>»</i>"), True),
        # --- Several IDs: their texts make one label ---
        ("a name from two IDs", "first second", '<b id="first">Next</b><b id="second">page</b>', True),
        ("the IDs in the other order", "second first", '<b id="first">Next</b><b id="second">page</b>', False),
        ("an ID twice", "first first", '<b id="first">Next</b>', False),
        ("an ID of no element", "first missing", '<b id="first">Next</b>', True),
        ("an arrow after a name", "first second", '<b id="first">Next</b><b id="second">»</b>', True),
        ("an arrow before a name", "second first", '<b id="first">Next</b><b id="second">»</b>', True),
        ("an arrow twice", "second second", '<b id="second">»</b>', False),
        ("an arrow and no element", "second missing", '<b id="second">»</b>', True),
        (
            "an arrow between two words",
            "first second third",
            '<b id="first">Next</b><i id="second">»</i><b id="third">page</b>',
            False,
        ),
        ("a name and an article", "first label", '<b id="first">Next page</b>' + _label(_PARAGRAPHS), False),
        ("an article and a name", "label first", '<b id="first">Next page</b>' + _label(_PARAGRAPHS), False),
        ("inside, then around", "inner outer", _labels("Next ", "page"), False),
        (
            "a name with a label inside another",
            "first inner",
            '<b id="first">Go to the</b>' + _labels("or ", "next page"),
            True,
        ),
        # --- Several elements with one ID: the first one that has text ---
        ("an article first", "label", _label("") + _label(_PARAGRAPHS) + _label("Next page"), False),
        ("a name first", "label", _label(" ") + _label("Next page") + _label(_PARAGRAPHS), True),
        ("a dash first", "label", _label("<script>x</script>") + _label("–") + _label("Next page"), False),
        ("the outer one first", "label", _label("Next " + _label("page")), True),
    ]
]


class TestNextPageUrlLabelReading:
    """Response.next_page_url() reads the text of the page once for its aria-labelledby labels.

    The text of a label used to be built whole for every ID, so the text of a label was read again for every label
    around it: a page of labels nested in each other took time by the square of their number, and more. A label is
    now read only as far as the label rule needs it, and no text node is read twice. The answers are the ones that
    the rule gives for the whole text of each label.
    """

    _make_response = staticmethod(TestNextPageUrl._make_response)

    @staticmethod
    def _link(ids: str, href: str = "/list?page=2") -> str:
        # The link text is not a next-page keyword, so the link can only be found through its label
        return f'<a aria-labelledby="{ids}" href="{href}">go</a>'

    @classmethod
    def _response(cls, *body: str) -> Response:
        return cls._make_response(_BODY_PAGE.format(links="".join(body)), url=_PLAIN_URL)

    @classmethod
    def _labels_in_each_other(cls, count: int, text: str = "w{number} ", innermost: str = "") -> str:
        """As many labels, each around the next one and each with a text of its own before it."""
        opened = "".join(f'<div id="label-{number}">' + text.format(number=number) for number in range(count))
        return opened + innermost + "</div>" * count

    @classmethod
    def _links_to_labels(cls, count: int, innermost_first: bool = False, href: str = "/item/{number}") -> str:
        """A link to each of the labels, from the outermost one to the innermost one or the other way."""
        numbers = reversed(range(count)) if innermost_first else range(count)
        return "".join(cls._link(f"label-{number}", href.format(number=number)) for number in numbers)

    @pytest.fixture
    def text_nodes_read(self, monkeypatch):
        """The text nodes that are read for the labels, in the order of reading."""
        read = []
        digest_text_node = custom._digest_text_node

        def recording_digest_text_node(text):
            if text and text.strip():
                read.append(text.strip())
            return digest_text_node(text)

        monkeypatch.setattr(custom, "_digest_text_node", recording_digest_text_node)
        return read

    @pytest.fixture
    def elements_read(self, monkeypatch):
        """The IDs of the elements that a reading starts at, in the order of reading."""
        ids = []
        read = custom._LabelTexts._read

        def recording_read(label_texts, element):
            ids.append(element.get("id"))
            return read(label_texts, element)

        monkeypatch.setattr(custom._LabelTexts, "_read", recording_read)
        return ids

    @staticmethod
    def _calls_made_by(function) -> int:
        """The number of calls of functions, Python and C ones, that are made while the function runs."""
        calls = 0

        def count(frame, event, argument):
            nonlocal calls
            if event in ("call", "c_call"):
                calls += 1

        profile = sys.getprofile()
        sys.setprofile(count)
        try:
            function()
        finally:
            sys.setprofile(profile)
        return calls

    # --- The answers are the ones that the label rule gives for the whole text of a label ---

    @pytest.mark.parametrize("ids,markup,is_next_page", LABELS_IN_MARKUP)
    def test_label_is_judged_as_its_whole_text_is(self, ids, markup, is_next_page):
        response = self._response(markup, self._link(ids))
        assert custom._is_next_page_label(response._resolve_aria_labelledby(ids)) is is_next_page
        assert response.next_page_url() == ("https://example.com/list?page=2" if is_next_page else None)

    @pytest.mark.parametrize("ids,markup,is_next_page", LABELS_IN_MARKUP)
    def test_label_is_judged_the_same_after_the_other_labels_of_the_page(self, ids, markup, is_next_page):
        # Every ID of the page is asked for before, one by one, in document order and against it: a label is then
        # made of what was read before
        response = self._response(markup, self._link(ids))
        other_ids = [str(element_id) for element_id in response.xpath("//@id")]
        for earlier in (other_ids, other_ids[::-1]):
            label_texts = custom._LabelTexts(response)
            for element_id in earlier:
                label_texts.is_next_page_label(element_id)
            assert label_texts.is_next_page_label(ids) is is_next_page

    @pytest.mark.parametrize("keep_comments", [False, True])
    def test_text_around_a_comment_is_read_as_the_parser_keeps_it(self, keep_comments):
        # Without the comments, the parser makes one text node of the text around a comment
        body = (
            '<span id="first">Go to the<!-- very -->next page</span>'
            '<span id="second">Go to the <!-- very --> next page</span>'
        )
        links = self._link("first", "/first") + self._link("second", "/second")
        response = Response(
            url=_PLAIN_URL,
            content=_BODY_PAGE.format(links=body + links),
            status=200,
            reason="OK",
            cookies={},
            headers={},
            request_headers={},
            keep_comments=keep_comments,
        )
        whole_texts = [response._resolve_aria_labelledby(element_id) for element_id in ("first", "second")]
        if keep_comments:
            assert whole_texts == ["Go to the\nnext page", "Go to the\nnext page"]
        else:
            assert whole_texts == ["Go to thenext page", "Go to the  next page"]
        assert response.next_page_url() == f"https://example.com/{'first' if keep_comments else 'second'}"

    def test_labels_made_of_any_three_texts_are_judged_as_their_whole_texts_are(self):
        # Names, parts of names, arrows, other decoration and other text, in every combination: before, inside and
        # after a label that is nested in another one
        texts = ["", "Next", "page", "next page", "Go to the", "»", ">", "–", "x"]
        references = ["outer", "inner", "other", "inner outer", "other inner", "other outer", "outer other inner"]
        disagreements = []
        for before, inside, after in itertools.product(texts, repeat=3):
            response = self._response(
                f'<div id="outer"><b>{escape(before)}</b><span id="inner"><i>{escape(inside)}</i></span>'
                f'<b>{escape(after)}</b></div><p id="other">{escape(after)}</p>'
            )
            by_whole_text = [custom._is_next_page_label(response._resolve_aria_labelledby(ids)) for ids in references]
            # ... in whichever order the labels are asked for
            for order in (references, references[::-1]):
                label_texts = custom._LabelTexts(response)
                answers = {ids: label_texts.is_next_page_label(ids) for ids in order}
                if [answers[ids] for ids in references] != by_whole_text:
                    disagreements.append((before, inside, after, order[0]))
        assert disagreements == []

    def test_no_label_is_longer_than_the_longest_phrase(self):
        # The reading of a label stops at more letters and digits than this: no label that is accepted has more
        assert custom._NEXT_PAGE_LABEL_LETTERS == len("gotothenextpage")
        for (label,) in (accepted.values for accepted in NEXT_PAGE_LABELS):
            assert custom._is_next_page_label(label)
            assert len(custom._LETTER_OR_DIGIT.findall(label)) <= custom._NEXT_PAGE_LABEL_LETTERS
        # ... and a label without letters or digits is not longer than an arrow
        assert custom._NEXT_PAGE_LABEL_ARROW_LENGTH == 1
        assert all(len(arrow) == 1 for arrow in custom._NEXT_PAGE_LABEL_ARROWS)

    def test_text_of_a_label_is_still_resolved_whole(self):
        # Response._resolve_aria_labelledby() gives the text that the rule is about, however long it is
        words = '<p id="words"><b>Go</b><b>to</b><b>the</b><b>next</b><b>pages</b></p>'
        nested = '<div id="outer">Previous or <span id="inner">next page</span><script>next()</script> »</div>'
        response = self._response(
            words, nested, f'<div id="article">{_PARAGRAPHS}</div>', f"<p id='arrows'>{_ARROWS}</p>"
        )
        assert response._resolve_aria_labelledby("words") == "Go\nto\nthe\nnext\npages"
        assert response._resolve_aria_labelledby("outer inner") == "Previous or\nnext page\n» next page"
        article = "\n".join(f"Paragraph {number} of the article." for number in range(1, 41))
        assert response._resolve_aria_labelledby("article") == article
        assert (
            response._resolve_aria_labelledby("arrows inner article") == "\n".join("»" * 40) + " next page " + article
        )

    # --- Labels inside each other: no text node is read twice ---

    @pytest.mark.parametrize("innermost_first", [False, True])
    @pytest.mark.parametrize("count", [1, 12, 300])
    def test_text_of_labels_inside_each_other_is_read_once(self, text_nodes_read, count, innermost_first):
        labels = self._labels_in_each_other(count)
        response = self._response(labels, self._links_to_labels(count, innermost_first))
        assert response.next_page_url() is None
        # Each label holds the texts of the labels inside it, and each text was read one time
        texts = [f"w{number}" for number in range(count)]
        assert text_nodes_read == (texts[::-1] if innermost_first else texts)

    @pytest.mark.parametrize("innermost_first", [False, True])
    def test_decoration_of_labels_inside_each_other_is_read_once(self, text_nodes_read, innermost_first):
        # Such labels have to be read to their end: a letter may follow
        labels = self._labels_in_each_other(300, text="<i>»</i>", innermost="<b>Next page</b>")
        response = self._response(labels, self._links_to_labels(300, innermost_first))
        assert response.next_page_url() == f"https://example.com/item/{299 if innermost_first else 0}"
        del text_nodes_read[:]
        # Every label is a next-page label, so with links to another site every one of them is judged
        elsewhere = self._links_to_labels(300, innermost_first, "https://other.example/item/{number}")
        assert self._response(labels, elsewhere).next_page_url() is None
        assert sorted(text_nodes_read) == ["Next page"] + ["»"] * 300

    def test_label_inside_a_label_that_was_read_is_not_read_again(self, elements_read, text_nodes_read):
        labels = '<div id="outer">Go to the <span id="inner">next page</span></div>'
        links = self._link("outer", "https://other.example/list") + self._link("inner")
        assert self._response(labels, links).next_page_url() == "https://example.com/list?page=2"
        # The inner label was read as a part of the outer one
        assert elements_read == ["outer"]
        assert text_nodes_read == ["Go to the", "next page"]

    def test_label_that_was_read_is_not_read_again_inside_another_label(self, elements_read, text_nodes_read):
        labels = '<div id="outer">Go to the <span id="inner">next page</span></div>'
        links = self._link("inner", "https://other.example/list") + self._link("outer")
        assert self._response(labels, links).next_page_url() == "https://example.com/list?page=2"
        assert elements_read == ["inner", "outer"]
        # The outer label was made of its own text and of what was read of the inner one
        assert text_nodes_read == ["next page", "Go to the"]

    def test_element_without_an_id_of_its_own_is_read_with_the_label_around_it(self, elements_read, text_nodes_read):
        labels = '<div id="outer"><p><b>Go</b> to <i>the</i></p><p><span id="inner"><u>next</u> page</span></p></div>'
        assert self._response(labels, self._link("outer"), self._link("inner")).next_page_url() == (
            "https://example.com/list?page=2"
        )
        assert elements_read == ["outer"]
        assert text_nodes_read == ["Go", "to", "the", "next", "page"]

    # --- A label is read as far as the label rule needs it ---

    def test_reading_stops_at_the_text_node_that_rules_the_label_out(self, text_nodes_read):
        items = "".join(f"<li>No. {number}</li>" for number in range(10, 510))
        assert self._response(f'<ul id="label">{items}</ul>', self._link("label")).next_page_url() is None
        # With "No. 13" the label holds one letter or digit more than the longest name
        assert text_nodes_read == ["No. 10", "No. 11", "No. 12", "No. 13"]

    def test_reading_stops_at_a_text_node_that_is_longer_than_a_name(self, text_nodes_read):
        # By one letter
        label = f'<div id="label"><b>Go to the next pages</b>{_PARAGRAPHS}</div>'
        assert self._response(label, self._link("label")).next_page_url() is None
        assert text_nodes_read == ["Go to the next pages"]
        del text_nodes_read[:]
        # ... and the longest name is read, with what follows it
        label = f'<div id="label"><b>Go to the next page</b>{_PARAGRAPHS}</div>'
        assert self._response(label, self._link("label")).next_page_url() is None
        assert text_nodes_read == ["Go to the next page", "Paragraph 1 of the article."]

    def test_reading_stops_at_decoration_between_words(self, text_nodes_read):
        label = f'<p id="label"><b>Next</b><i>»</i><b>page</b>{_PARAGRAPHS}</p>'
        assert self._response(label, self._link("label")).next_page_url() is None
        assert text_nodes_read == ["Next", "»", "page"]

    @pytest.mark.parametrize("last,is_next_page", [("", True), ("<i>«</i>", True), ("<b>x</b>", False), ("7", False)])
    def test_label_that_may_be_a_name_is_read_to_its_end(self, text_nodes_read, last, is_next_page):
        # Decoration does not rule a label out, and a label is not accepted before all of it was read
        label = f'<p id="label"><b>Next page</b>{_ARROWS * 10}{last}</p>'
        expected = "https://example.com/list?page=2" if is_next_page else None
        assert self._response(label, self._link("label")).next_page_url() == expected
        assert len(text_nodes_read) == 1 + 400 + bool(last)

    def test_label_after_the_place_where_a_reading_stopped_is_read_when_it_is_asked_for(
        self, elements_read, text_nodes_read
    ):
        labels = f'<div id="outer">{_PARAGRAPHS}<span id="inner">Next page</span></div>'
        assert self._response(labels, self._link("outer", "/outer"), self._link("inner")).next_page_url() == (
            "https://example.com/list?page=2"
        )
        assert elements_read == ["outer", "inner"]
        assert text_nodes_read == ["Paragraph 1 of the article.", "Next page"]

    def test_text_of_scripts_and_style_sheets_is_not_read(self, text_nodes_read):
        label = '<span id="label">Next<script>var more = "words";</script><style>b { color: red }</style> page</span>'
        assert self._response(label, self._link("label")).next_page_url() == "https://example.com/list?page=2"
        assert text_nodes_read == ["Next", "page"]
        del text_nodes_read[:]
        assert self._response('<script id="label">Next page</script>', self._link("label")).next_page_url() is None
        assert text_nodes_read == []

    def test_label_that_no_link_refers_to_is_not_read(self, elements_read, text_nodes_read):
        labels = '<span id="unused">Unused</span><div id="outer">Menu <span id="inner">Next page</span></div>'
        assert self._response(labels, self._link("inner")).next_page_url() == "https://example.com/list?page=2"
        assert elements_read == ["inner"]
        assert text_nodes_read == ["Next page"]

    # --- What is kept of a label does not grow with the label ---

    def test_no_more_is_kept_of_a_label_than_its_words(self):
        decorated = self._labels_in_each_other(200, text="<i>»</i><i>«</i>", innermost="<b>Next</b> <b>page</b>")
        others = {"article": _PARAGRAPHS, "arrows": _ARROWS, "line": "–" * 500}
        response = self._response(decorated, *(f'<div id="{name}">{text}</div>' for name, text in others.items()))
        label_texts = custom._LabelTexts(response)
        ids = [f"label-{number}" for number in range(200)]
        assert all(label_texts.is_next_page_label(element_id) for element_id in ids)
        assert not any(label_texts.is_next_page_label(element_id) for element_id in others)
        # The outermost label holds 402 text nodes. Of each label, the two that make a name of it are kept ...
        kept = label_texts._element_digests
        assert len(kept) == 203
        assert {digest and digest.words for digest in kept.values()} == {"Next\npage", None, ""}
        # ... once for all the labels
        words = [digest.words for digest in kept.values() if digest and digest.letters]
        assert len(words) == 200 and all(text is words[0] for text in words)

    def test_nothing_is_kept_of_the_labels_between_calls(self, text_nodes_read):
        response = self._response(self._labels_in_each_other(12), self._links_to_labels(12))
        assert response.next_page_url() is None
        assert response.next_page_url() is None
        assert text_nodes_read == [f"w{number}" for number in range(12)] * 2

    # --- The work grows with the number of labels, not with its square ---

    @pytest.mark.parametrize(
        "text,innermost",
        [("w{number} ", ""), ("<i>»</i>", "<b>x</b>"), ("<br><br><br>", ""), ("<br><br><br>", "Next page")],
        ids=["words", "decoration", "no text", "one name"],
    )
    @pytest.mark.parametrize("innermost_first", [False, True])
    def test_work_grows_in_step_with_the_number_of_labels_inside_each_other(self, text, innermost, innermost_first):
        def calls(count: int) -> int:
            labels = self._labels_in_each_other(count, text, innermost)
            # Every label is judged: no link leads to a page
            response = self._response(labels, self._links_to_labels(count, innermost_first, "#item-{number}"))
            # The first call fills the caches of the selectors
            assert response.next_page_url() is None
            return self._calls_made_by(response.next_page_url)

        # Eight times the labels take eight times the calls. By the square of their number, it is sixty-four times
        assert calls(400) < 12 * calls(50)

    def test_elements_that_share_an_id_are_gone_through_once_for_all_the_links(self, monkeypatch):
        looked_up = []
        attributes_of = custom._LabelTexts._attributes_of

        def recording_attributes_of(label_texts, element_id):
            looked_up.append(element_id)
            return attributes_of(label_texts, element_id)

        monkeypatch.setattr(custom._LabelTexts, "_attributes_of", recording_attributes_of)
        # None of the elements has text, so the last one of them is reached
        elements = '<span id="label"></span>' * 50 + '<span id="other">Menu</span>'
        links = self._link("label") * 50 + self._link("other label") * 50
        assert self._response(elements, links).next_page_url() is None
        assert looked_up == ["label", "other"]
