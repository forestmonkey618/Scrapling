"""
Functions related to custom types or type checking
"""

import re
import unicodedata
from typing import NamedTuple
from urllib.parse import urlparse
from ipaddress import IPv4Address, IPv6Address
from functools import lru_cache

from scrapling.core.utils import log
from scrapling.core._types import (
    Any,
    Dict,
    cast,
    List,
    Tuple,
    Union,
    Optional,
    Callable,
    Sequence,
    TYPE_CHECKING,
    AsyncGenerator,
)
from scrapling.core.custom_types import MappingProxyType
from scrapling.parser import Selector, SQLiteStorageSystem

if TYPE_CHECKING:
    from scrapling.spiders import Request


_NON_INHERITABLE_KWARGS = frozenset({"method", "data", "json", "params", "files", "multipart"})

# Signals used by Response.next_page_url(), checked in strict precedence order.
# Priority 1 (rel="next") is handled by attribute inspection; priorities 2 (accessibility
# labels) and 3 (link text) use the label rule below.

# The names of a next-page control that Response.next_page_url() accepts as an accessibility label or as the text
# of a link. A label has to be one of them as a whole (see ``_is_next_page_label``): a label that merely contains
# one of the words, like the product title "Next Generation Toothbrush", is not the name of a pagination control.
_NEXT_PAGE_LABEL_PHRASES = frozenset(
    {
        "next",
        "next page",
        "go to next page",
        "go to the next page",
        "older",
        "older posts",
        "older entries",
        "newer",
        "newer posts",
        "newer entries",
    }
)
# An arrow is a next-page label only on its own.
_NEXT_PAGE_LABEL_ARROWS = frozenset({"›", "»", ">"})

# The phrases as one pattern: the words of a phrase may be separated by any whitespace, and a longer phrase is
# tried before the phrases it starts with ("next page" before "next").
_NEXT_PAGE_LABEL_PHRASE = re.compile(
    "|".join(
        r"\s+".join(phrase.split())
        for phrase in sorted(_NEXT_PAGE_LABEL_PHRASES, key=lambda phrase: (-len(phrase), phrase))
    )
)
_LETTER_OR_DIGIT = re.compile(r"[^\W_]")


def _is_next_page_label(label: str) -> bool:
    """Tell whether a label is, as a whole, the name of a next-page control.

    The label is an accessibility label or the text of a link. Letter case and the amount of whitespace are
    ignored, and so are the characters around the label that are neither letters nor digits, like the arrow in
    "Next »". What remains has to be exactly one of ``_NEXT_PAGE_LABEL_PHRASES``. A label without any letter or
    digit has to be one of ``_NEXT_PAGE_LABEL_ARROWS``.
    """
    label = label.lower()
    first = _LETTER_OR_DIGIT.search(label)
    if first is None:
        return label.strip() in _NEXT_PAGE_LABEL_ARROWS
    phrase = _NEXT_PAGE_LABEL_PHRASE.match(label, first.start())
    # Only decoration may follow the phrase: a letter or a digit after it makes this another label.
    return phrase is not None and _LETTER_OR_DIGIT.search(label, phrase.end()) is None


# The most letters and digits that a next-page label holds (those of the longest phrase), and the most characters
# that one without letters or digits holds (those of the longest arrow).
_NEXT_PAGE_LABEL_LETTERS = max(len(_LETTER_OR_DIGIT.findall(phrase)) for phrase in _NEXT_PAGE_LABEL_PHRASES)
_NEXT_PAGE_LABEL_ARROW_LENGTH = max(len(arrow) for arrow in _NEXT_PAGE_LABEL_ARROWS)


class _LabelDigest(NamedTuple):
    """What ``_is_next_page_label`` needs of a label, so that the label itself does not have to be kept.

    A label is taken in one text node at a time, each without the whitespace around it. The rule looks at the
    letters and digits of a label and ignores the decoration around them, so a digest keeps the text nodes that
    hold a letter or a digit, of which a next-page label has few, and of the other text nodes only where they are.
    ``_is_next_page_label(digest.words)`` is what the rule answers for the whole label.

    ``None`` takes the place of the digest of a label that the rule turns down whatever else the label holds.
    """

    # The number of letters and digits in the label
    letters: int
    # The text nodes that hold them, joined as they are in the label. For a label without letters or digits: the
    # label itself as long as it may be an arrow, and nothing once it is longer than the longest one
    words: str
    # Whether a text node of mere decoration comes before the words. For a label without letters or digits: whether
    # the label has text
    leading: bool
    # Whether a text node of mere decoration comes after the words
    trailing: bool


_NO_LABEL_TEXT = _LabelDigest(0, "", False, False)


def _digest_text_node(text: Optional[str]) -> Optional[_LabelDigest]:
    """Return the digest of one text node of a label.

    The text node is taken the way ``Selector.get_all_text(strip=True)`` takes it: without the whitespace around
    it, and not at all when nothing else is in it.
    """
    text = text.strip() if text else ""
    if not text:
        return _NO_LABEL_TEXT
    letters = 0
    for _ in _LETTER_OR_DIGIT.finditer(text):
        letters += 1
        if letters > _NEXT_PAGE_LABEL_LETTERS:
            return None
    if letters:
        return _LabelDigest(letters, text, False, False)
    return _LabelDigest(0, text if len(text) <= _NEXT_PAGE_LABEL_ARROW_LENGTH else "", True, False)


def _join_digests(
    first: Optional[_LabelDigest], second: Optional[_LabelDigest], separator: str
) -> Optional[_LabelDigest]:
    """Return the digest of two parts of a label, the second one following the first one after the separator.

    ``None`` is returned for a label that is no next-page label whatever follows it: one with more letters and
    digits than the longest phrase, or one with a text node of mere decoration between its words. The rule ignores
    decoration around the phrase only.
    """
    if first is None or second is None:
        return None
    if first == _NO_LABEL_TEXT:
        return second
    if second == _NO_LABEL_TEXT:
        return first
    letters = first.letters + second.letters
    if letters > _NEXT_PAGE_LABEL_LETTERS:
        return None
    if first.letters and second.letters:
        if first.trailing or second.leading:
            return None
        return _LabelDigest(letters, first.words + separator + second.words, first.leading, second.trailing)
    if first.letters:
        return first._replace(trailing=True)
    if second.letters:
        return second._replace(leading=True)
    # Decoration twice. It is kept only while both parts are, and while the whole is no longer than an arrow
    symbols = first.words + separator + second.words if first.words and second.words else ""
    return _LabelDigest(0, symbols if len(symbols) <= _NEXT_PAGE_LABEL_ARROW_LENGTH else "", True, False)


# The characters that XML does not allow: everything outside the ``Char`` production of XML 1.0. lxml refuses the
# value of an XPath variable that holds one of them, so when ``aria-labelledby`` IDs were looked up as XPath variables
# such an ID could not be looked up and was ignored. The index that replaced the lookups ignores the same IDs.
_XML_INCOMPATIBLE_CHARACTER = re.compile(r"[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")

# The elements whose text is not text of the page: ``Selector.get_all_text`` leaves it out
_TAGS_WITHOUT_TEXT = ("script", "style")


class _LabelTexts:
    """The labels that ``aria-labelledby`` IDs resolve to in one document.

    Looking up each ID with a query of its own walks the whole document once per ID. Instead, the ``id`` attributes
    of the document are collected in a single pass, which is made when the first ID has to be resolved, and each ID
    is then found in that index.

    The text of a label is the whole text of the element that carries the ID. Labels can be nested in each other,
    and building the text of each of them reads the text of the inner ones again for every label around them.
    ``is_next_page_label()`` therefore does not build texts. It reads a label one text node at a time into a
    ``_LabelDigest``, stops at the text node that rules the label out, and keeps the digest of every element with an
    ID that it has read, so that such an element is not read again as a part of the elements around it. No text
    node of the document is read twice, in whatever order the labels are asked for, and no more is kept of an
    element than the few text nodes that can make a next-page label of it.

    An instance serves one ``Response.next_page_url()`` call: nothing is kept on the response.
    """

    __slots__ = ("_document", "_id_attributes", "_id_digests", "_element_digests")

    def __init__(self, document: Selector) -> None:
        self._document = document
        # ID -> the ``id`` attributes with that value, in document order. Collected on first use.
        self._id_attributes: Optional[dict[str, list[Selector]]] = None
        # ID -> the digest of its label, for the IDs asked for so far
        self._id_digests: dict[str, Optional[_LabelDigest]] = {}
        # Element -> the digest of its text, for the elements read so far
        self._element_digests: dict[Any, Optional[_LabelDigest]] = {}

    def is_next_page_label(self, label_id_ref: str) -> bool:
        """Tell whether the IDs of an ``aria-labelledby`` attribute resolve to the name of a next-page control.

        The answer is the one that ``_is_next_page_label`` gives for the text that
        ``Response._resolve_aria_labelledby`` resolves the IDs to.
        """
        label: Optional[_LabelDigest] = _NO_LABEL_TEXT
        for element_id in label_id_ref.split():
            if label is not None:
                label = _join_digests(label, self._digest_of(element_id), " ")
        return label is not None and _is_next_page_label(label.words)

    def text_of(self, element_id: str) -> str:
        """Return the text content of the element with the given ID, or an empty string if there is none.

        When several elements carry the ID, the first one in document order that has text is used. An ID that is
        not XML compatible is ignored, like an ID that no element carries.
        """
        for attribute in self._attributes_of(element_id):
            # The parent of an attribute is the element that carries it
            text = str(cast(Selector, attribute.parent).get_all_text(strip=True))
            if text:
                return text
        return ""

    def _attributes_of(self, element_id: str) -> Sequence[Selector]:
        """Return the ``id`` attributes with the given value, in document order."""
        if _XML_INCOMPATIBLE_CHARACTER.search(element_id):
            return ()
        if self._id_attributes is None:
            self._id_attributes = {}
            # The one pass over the document. No ID is part of the expression, or passed to it.
            for attribute in self._document.xpath("//@id"):
                self._id_attributes.setdefault(str(attribute), []).append(attribute)
        return self._id_attributes.get(element_id, ())

    def _digest_of(self, element_id: str) -> Optional[_LabelDigest]:
        """Return the digest of the text that ``text_of`` returns for the ID."""
        if element_id in self._id_digests:
            return self._id_digests[element_id]
        digest: Optional[_LabelDigest] = _NO_LABEL_TEXT
        for attribute in self._attributes_of(element_id):
            # The parent of an attribute is the element that carries it
            element = attribute._root.getparent()
            if element not in self._element_digests:
                self._read(element)
            digest = self._element_digests[element]
            # The first element that has text is the one that counts
            if digest != _NO_LABEL_TEXT:
                break
        self._id_digests[element_id] = digest
        return digest

    def _read(self, element: Any) -> None:
        """Read the text of an element into ``_element_digests``.

        The text is the one that ``Selector.get_all_text(strip=True)`` makes of the element: its text nodes in
        document order, without those of ``<script>`` and ``<style>`` elements.

        The elements with an ID that the reading goes through get a digest of their own on the way, and an element
        that has one already is not read again: its digest is a part of what is read. The reading ends where the
        innermost of the elements that are being read can no longer be a next-page label.
        """
        digests = self._element_digests
        if element.tag in _TAGS_WITHOUT_TEXT:
            digests[element] = _NO_LABEL_TEXT
            return
        # The elements that are being read (the innermost one last), and what has been read of each
        reading, parts = [element], [_NO_LABEL_TEXT]
        # The way down to the place of the reading, and the children that are still to visit of each element on it
        path, children = [element], [iter(element)]
        # What comes next in the text: an element that is read already, then a text node
        part: Optional[_LabelDigest] = _NO_LABEL_TEXT
        text = element.text
        while True:
            if text or part is not _NO_LABEL_TEXT:
                label = _join_digests(_join_digests(parts[-1], part, "\n"), _digest_text_node(text), "\n")
                if label is None:
                    break
                parts[-1] = label
                part = _NO_LABEL_TEXT
            node = next(children[-1], None)
            if node is None:
                # The element at the end of the way down has been read to its end
                node = path.pop()
                children.pop()
                if node is reading[-1]:
                    reading.pop()
                    part = digests[node] = parts.pop()
                    if not reading:
                        return
            elif node in digests:
                part = digests[node]
            elif isinstance(node.tag, str) and node.tag not in _TAGS_WITHOUT_TEXT:
                path.append(node)
                children.append(iter(node))
                if node.get("id") is not None:
                    reading.append(node)
                    parts.append(_NO_LABEL_TEXT)
                text = node.text
                continue
            # What follows a node is text of the element around it, also after a comment and after an element whose
            # own text is left out
            text = node.tail
        # The innermost element is no next-page label, and neither are the elements around it that hold its text
        for node in reading:
            digests[node] = None


# Common URL query/path patterns that indicate a numbered page.
_PAGE_NUMBER_URL_PATTERNS = (
    re.compile(r"[?&]page=(\d+)(?:&|$)", re.IGNORECASE),
    re.compile(r"[?&]p=(\d+)(?:&|$)", re.IGNORECASE),
    re.compile(r"/page/(\d+)/", re.IGNORECASE),
)


def _extract_page_number(url: str) -> Optional[int]:
    """Extract a page number from a URL, or ``None`` if no usable page number is found."""
    for pattern in _PAGE_NUMBER_URL_PATTERNS:
        match = pattern.search(url)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                # ``int()`` refuses digit strings longer than Python's integer string conversion
                # limit (4300 digits by default); a number that long is not a usable page number.
                return None
    return None


def _ipv4_number(label: str) -> int:
    """Parse one label of an IPv4 address the way the URL standard does (decimal, ``0x`` hex or leading-zero octal).

    Only ASCII digits are read, like the URL standard requires: Python's ``int()`` would also convert
    non-ASCII digits (fullwidth, Arabic-Indic, ...) and treats underscores as digit separators, which would
    make the same host name a different destination in the browser than in the traversal.

    :raises ValueError: If the label is not a valid number in its detected base, or is negative.
    """
    if not label:
        raise ValueError("empty IPv4 label")
    if not label.isascii():
        # The URL standard reads only ASCII; int() would happily convert e.g. U+FF10 or U+0661 to a digit
        raise ValueError("an IPv4 label is not ASCII")
    radix = 10
    if len(label) > 2 and label[:2].lower() == "0x":
        radix, label = 16, label[2:]
    elif len(label) > 1 and label[0] == "0":
        radix, label = 8, label[1:]
    digits = "0123456789abcdefABCDEF" if radix == 16 else ("01234567" if radix == 8 else "0123456789")
    if not label or any(char not in digits for char in label):
        # int() would accept underscores as digit separators ("1_0" == 10); the URL standard does not
        raise ValueError("IPv4 label is not a valid number")
    number = int(label, radix)
    if number < 0:
        raise ValueError("IPv4 label is negative")
    return number


def _parse_ipv4_address(core: str):
    """Parse an IPv4 address in any of the notations browsers accept, or decide it is not one.

    Chromium (following the URL standard) reads a host whose final label is a number as an IPv4 address:
    one to four parts, each decimal, octal or hexadecimal, the last part filling the remaining bytes.

    :return: The dotted-quad spelling of the address, or ``None`` when the host does not end in a number,
        which makes it a domain name.
    :raises ValueError: When the host ends in a number but is not a valid IPv4 address. Ambiguous forms are
        rejected rather than guessed.
    """
    labels = core.split(".")
    try:
        _ipv4_number(labels[-1])
    except ValueError:
        return None
    if len(labels) > 4:
        raise ValueError("an IPv4 address has at most four parts")
    numbers = [_ipv4_number(label) for label in labels]
    for part in numbers[:-1]:
        if part > 255:
            raise ValueError("an IPv4 octet is at most 255")
    remaining = 5 - len(numbers)  # bytes the final part fills
    if numbers[-1] >= 256**remaining:
        raise ValueError("the final IPv4 part is out of range")
    value = 0
    for part in numbers[:-1]:
        value = value * 256 + part
    value = value * 256**remaining + numbers[-1]
    return str(IPv4Address(value))


# Characters whose IDNA mapping differs between CPython's IDNA 2003 codec (which maps them: ß -> ss,
# ẞ -> ss, ς -> σ) and the browser's WHATWG / UTS#46 non-transitional conversion (which keeps them as
# they are). If they were accepted, two distinct destinations would compare equal to the traversal
# while the browser visited only one of them.
_IDNA_AMBIGUOUS_CHARACTERS = "\u00df\u1e9e\u03c2"

# The non-ASCII code points the WHATWG URL standard splits a host on, and therefore both engines agree
# on. U+002E is the ordinary ASCII dot and needs no entry; everything whose NFKC normalization contains
# one of the separating dots but is not itself one of these three splits the host for Python while the
# browser keeps it inside the label (U+2024, U+FE52, U+2025, U+2026, the "DIGIT n FULL STOP" family
# U+2488-U+249B, U+1F100, the "SQUARE" forms U+33C2/U+33C7/U+33D8, the presentation forms U+FE12/U+FE19/
# U+FE30, ...). They are not given another spelling: they are refused, so the two engines can never
# disagree about where the labels of a name end. This is a refusal list driven by NFKC at runtime, not
# a hand-maintained mapping of Unicode characters, and it does not claim complete WHATWG/UTS#46 parity.
_WHATWG_DOMAIN_DOTS = frozenset("\u3002\uff0e\uff61")
_SEPARATOR_DOTS = ("\u002e", "\u3002", "\uff0e", "\uff61")


def _reject_ambiguous_separator(core: str) -> None:
    """Refuse host code points that Python's IDNA codec splits on but the WHATWG parser does not.

    CPython's IDNA codec applies NFKC before encoding, so any code point whose NFKC form contains one
    of the four separating dots becomes a label separator for Python. The WHATWG host parser splits
    only on U+002E, U+3002, U+FF0E and U+FF61, so e.g. U+2024 (ONE DOT LEADER) reads as one label to
    the browser and as a dot to Python — two spellings of a name would normalize to one origin here
    while naming different destinations. Such code points are refused, never guessed. Both the HTTP
    and the browser comparisons go through this check, so the two clients refuse the same hosts.

    :raises ValueError: When a non-ASCII code point NFKC-normalizes to a separating dot.
    """
    for char in core:
        if ord(char) < 0x80 or char in _WHATWG_DOMAIN_DOTS:
            continue
        decomposed = unicodedata.normalize("NFKC", char)
        if any(dot in decomposed for dot in _SEPARATOR_DOTS):
            raise ValueError(
                f"ambiguous separator in the hostname: U+{ord(char):04X}; "
                "it would split the labels for Python's IDNA encoding, not for the browser"
            )


def _normalized_host(host: str, *, idna_hosts: bool = False) -> str:
    """Normalize a hostname for origin comparison, so equal hosts spell the same.

    - IPv6 addresses are compressed (``[0:0:0:0:0:0:0:1]`` and ``[::1]`` both become ``::1``).
    - IPv4 addresses, including the notations with fewer than four parts, octal and hexadecimal labels,
        and the 32-bit integer form, are expanded to the dotted quad (``127.1`` and ``2130706433``
        both become ``127.0.0.1``).
    - ASCII host names are lowercased. A trailing dot is kept.
    - A host name with non-ASCII characters is compared exactly as it is written — no other spelling
        of it is taken for the same host — unless ``idna_hosts`` is set, in which case it is
        IDNA-encoded to its A-label form (``bücher.de`` becomes ``xn--bcher-kva.de``), after NFC
        normalization. ``idna_hosts`` is used by the browser sessions, where the engine itself
        reports the IDNA spelling of the destination, so the spelling the user wrote and the
        spelling the browser reports must compare equal. The A-label is computed with Python's
        IDNA codec, whose mapping of the characters ß (U+00DF), ẞ (U+1E9E) and ς (U+03C2) does not
        match the browser's WHATWG (UTS#46 non-transitional) mapping; a host that contains one of them
        is refused, so the two engines can never disagree about the destination. Any code point whose
        NFKC form contains a label separator the WHATWG parser does not share is refused for the same
        reason, before any network activity, for both the HTTP and the browser comparisons. The HTTP sessions
        keep the strict as-written comparison: whether two spellings name the same host is decided by
        the strict rule, never guessed.

    :raises ValueError: When the host cannot be normalized with certainty (a malformed IPv6 address, an
        ambiguous IPv4-like host, or a percent sign or control character in the name).
        Ambiguous hosts are rejected, never guessed.
    """
    if not host:
        raise ValueError("hostname is empty")
    for char in host:
        if ord(char) < 33 or ord(char) == 127:
            raise ValueError("hostname contains a control character or space")
    if "%" in host:
        raise ValueError("percent-encoded host names are not supported")
    _reject_ambiguous_separator(host)
    if ":" in host:
        # A bracketed IPv6 address (urlsplit strips the brackets), in any notation Chromium prints
        return str(IPv6Address(host))
    trailing_dot = host.endswith(".")
    core = host[:-1] if trailing_dot else host
    if not core:
        raise ValueError("hostname is empty")
    ipv4 = _parse_ipv4_address(core)
    if ipv4 is not None:
        return ipv4
    if core.isascii():
        # IDNA never changes an ASCII name; lowercasing is all there is to do with it
        name = core.lower()
    elif idna_hosts:
        if any(char in _IDNA_AMBIGUOUS_CHARACTERS for char in core):
            raise ValueError(
                "a host with ß (U+00DF), ẞ (U+1E9E) or ς (U+03C2) is not supported in the browser comparison: "
                "Python's IDNA codec and the browser's WHATWG mapping disagree about the destination"
            )
        name = unicodedata.normalize("NFC", core).encode("idna").decode("ascii").lower()
    else:
        name = core  # exactly as it is written: no other non-ASCII spelling is the same host
    return name + "." if trailing_dot else name


def _strict_port(text: str) -> Optional[int]:
    """Parse a port string strictly: ASCII digits only (or empty for the default port).

    :raises ValueError: If the port is not a plain ASCII number.
    """
    if not text:
        return None
    if not (text.isascii() and text.isdigit()):
        raise ValueError("port is not a number")
    port = int(text)
    if port > 65535:
        raise ValueError("port out of range")
    return port


def _netloc_spelling(url: str) -> tuple[str, str, Optional[int]]:
    """Split ``url`` into (scheme, host-as-written, explicit port), without lowercasing the host.

    ``urlsplit().hostname`` lowercases the host name, which would make two differently written
    non-ASCII host names compare equal; this splitter keeps the spelling so the comparison can be
    decided by the normalization rules instead. The explicit port is ``None`` when it is absent or
    empty (an empty port means the scheme's default port).

    Older patch releases of Python do not validate the content of a bracketed host in ``urlsplit()``,
    so the brackets are checked here as well: they wrap an IPv6 address and nothing else, the way
    RFC 3986 and the WHATWG URL standard require, so a bracketed IPv4 address or a name in brackets
    is rejected before it can reach the normalization rules.

    :raises ValueError: If the brackets do not wrap an IPv6 address, if the port is out of range or not a number.
    """
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc
    authority = netloc.rsplit("@", 1)[-1]  # userinfo carries nothing the origin cares about
    if authority.startswith("["):
        end = authority.find("]")
        if end == -1:
            raise ValueError("unterminated bracketed IPv6 address")
        host = authority[1:end]
        try:
            # Check it here instead of relying on ``urlsplit()``, which only recent patch releases of
            # Python do for a bracketed host: IPv4 addresses and names are never valid in brackets.
            IPv6Address(host)
        except ValueError:
            raise ValueError("the bracketed host is not an IPv6 address") from None
        rest = authority[end + 1 :]
        if not rest:
            port: Optional[int] = None
        elif rest.startswith(":"):
            text = rest[1:]
            port = _strict_port(text)
        else:
            raise ValueError("unexpected characters after the bracketed host")
    else:
        host, colon, text = authority.rpartition(":")
        if colon:
            port = _strict_port(text)  # empty port == default port
        else:
            host, port = authority, None
    return scheme, host, port


def _origin_key(url: str, *, idna_hosts: bool = False) -> tuple:
    """Return a comparable (scheme, hostname, port) tuple for origin comparison.

    Default ports (80 for http, 443 for https) are normalized so that
    ``http://example.com/`` and ``http://example.com:80/`` compare equal. The hostname is normalized:
    IPv6 addresses are compressed, IPv4 addresses are expanded to the dotted quad and ASCII names are
    lowercased, so the same host spelled in different notations compares equal. A host name with
    non-ASCII characters is compared exactly as it is written, unless ``idna_hosts`` is set, in which
    case it is compared after IDNA encoding; ``idna_hosts`` is used by the browser sessions, in which
    the engine reports the IDNA spelling itself.

    :raises ValueError: If the URL's host or port cannot be parsed or normalized.
    """
    scheme, host, port = _netloc_spelling(url)
    if port is None:
        port = 443 if scheme == "https" else 80
    host = _normalized_host(host, idna_hosts=idna_hosts) if host else ""
    return (scheme, host, port)


class Response(Selector):
    """This class is returned by all engines as a way to unify the response type between different libraries.

    :param status: HTTP status code.
    :param reason: HTTP status message.
    :param cookies: Response cookies.
    :param headers: Response headers.
    :param request_headers: Request headers sent with the request.
    :param history: List of redirect responses, if any.
    :param meta: Metadata dictionary (e.g., proxy used).
    :param request: Associated spider Request object (set by crawler, in the spiders framework).
    """

    def __init__(
        self,
        url: str,
        content: str | bytes,
        status: int,
        reason: str,
        cookies: Tuple[Dict[str, str], ...] | Dict[str, str],
        headers: Dict,
        request_headers: Dict,
        encoding: str = "utf-8",
        method: str = "GET",
        history: List | None = None,
        meta: Dict[str, Any] | None = None,
        *,
        _log: bool = True,
        **selector_config: Any,
    ):
        if isinstance(content, str):
            content = content.encode("utf-8")

        adaptive_domain: str = cast(str, selector_config.pop("adaptive_domain", ""))
        self.status = status
        self.method = method
        self.reason = reason
        self.cookies = cookies
        self.headers = headers
        self.request_headers = request_headers
        self.history = history or []
        super().__init__(
            content=content,
            url=adaptive_domain or url,
            encoding=encoding,
            **selector_config,
        )
        if _log:
            log.info(f"Fetched ({status}) <{method} {url}> (referer: {request_headers.get('referer')})")

        if meta and not isinstance(meta, dict):
            raise TypeError(f"Response meta should be dictionary but got {type(meta).__name__} instead!")

        self.meta: Dict[str, Any] = meta or {}
        self.request: Optional["Request"] = None  # Will be set by crawler

    @property
    def body(self) -> bytes:
        """Return the raw body of the response as bytes."""
        return cast(bytes, cast(Sequence, self._raw_body))

    def markdown(self, css_selector: Optional[str] = None, main_content_only: bool = False) -> str:
        """Convert the response content to clean Markdown.

        Scripts, styles, and hidden/prompt-injection content are always removed before conversion, which is
        the same cleaning the MCP server does. Requires the "markdownify" package (`pip install "scrapling[rag]"`).

        :param css_selector: CSS selector to convert only the matching elements. All matches are concatenated.
        :param main_content_only: Convert only the content inside the `<body>` tag.
        """
        from scrapling.core.shell import Convertor

        page = (cast(Selector, self.css("body").first) or self) if main_content_only else self
        page = Convertor._sanitize_for_ai(Convertor._strip_noise_tags(page))
        pages = [page] if not css_selector else page.css(css_selector)
        return "\n\n".join(Convertor._convert_to_markdown(element.html_content) for element in pages)

    def follow(
        self,
        url: str,
        sid: str = "",
        callback: Callable[["Response"], AsyncGenerator[Union[Dict[str, Any], "Request", None], None]] | None = None,
        priority: int | None = None,
        dont_filter: bool = False,
        meta: dict[str, Any] | None = None,
        referer_flow: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Create a Request to follow a URL.

        This is a helper method for spiders to easily follow links found in pages.

        **IMPORTANT**: The below arguments if left empty, the corresponding value from the previous request will be used. The only exception is `dont_filter`.

        The session kwargs of the previous request are inherited as well, except `method`, `params`, `data`, `json`, `files`, and `multipart`, so a followed link is a plain GET unless you pass them again.

        :param url: The URL to follow (can be relative, will be joined with current URL)
        :param sid: The session id to use
        :param callback: Spider callback method to use
        :param priority: The priority number to use, the higher the number, the higher priority to be processed first.
        :param dont_filter: If this request has been done before, disable the filter to allow it again.
        :param meta: Additional meta data to included in the request
        :param referer_flow: Enabled by default, set the current response url as referer for the new request url.
        :param kwargs: Additional Request arguments
        :return: Request object ready to be yielded
        """
        from scrapling.spiders import Request

        if not self.request or not isinstance(self.request, Request):
            raise TypeError("This response has no request set yet.")

        # Merge original session kwargs with new kwargs (new takes precedence)
        inherited = {k: v for k, v in self.request._session_kwargs.items() if k not in _NON_INHERITABLE_KWARGS}
        for key in ("headers", "extra_headers"):
            if inherited.get(key):
                inherited[key] = {k: v for k, v in inherited[key].items() if k.lower() != "content-length"}
        session_kwargs = {**inherited, **kwargs}

        if referer_flow:
            # For requests
            headers = session_kwargs.get("headers", {})
            headers["referer"] = self.url
            session_kwargs["headers"] = headers

            # For browsers
            extra_headers = session_kwargs.get("extra_headers", {})
            extra_headers["referer"] = self.url
            session_kwargs["extra_headers"] = extra_headers

            session_kwargs["google_search"] = False

        return Request(
            url=self.urljoin(url),
            sid=sid or self.request.sid,
            callback=callback or self.request.callback,
            priority=priority if priority is not None else self.request.priority,
            dont_filter=dont_filter,
            meta={**(self.meta or {}), **(meta or {})},
            **session_kwargs,
        )

    def next_page_url(self) -> Optional[str]:
        """Return the absolute URL of the next page, or ``None`` if none is detected.

        Detection uses deterministic signals in precedence order (first match wins):

        Browser sessions set the internal ``_next_page_url_idna_hosts`` attribute on the response
        before calling this, so candidate links and the current response URL are compared after
        IDNA encoding; with the default, non-ASCII host names are compared exactly as they are
        written.

        1. ``rel="next"`` on ``<link>``, ``<a>``, or ``<area>`` elements — multi-token
           and case-insensitive (e.g. ``rel="NEXT"``, ``rel="next archive"``).
        2. Accessibility labels (``aria-label`` / ``aria-labelledby``) that are the name
           of a next-page control (see below).
        3. Link text that is the name of a next-page control.
        4. Numbered pagination URLs whose page number exceeds the current page's number.

        Within each priority level, the first candidate in document order wins.
        Candidates whose URL cannot be parsed are skipped.

        An accessibility label or a link text is the name of a next-page control when
        the whole of it is "next", "next page", "go to next page", "go to the next
        page", "older" or "newer" (each of the last two optionally followed by "posts"
        or "entries"), or one of the arrows "›", "»" and ">" on its own. Letter case,
        extra whitespace, and punctuation or symbols around it (as in "Next »") are
        ignored. A label or text that only contains one of these words, such as the
        product title "Next Generation Toothbrush", is not a match.

        The method only *detects* — it does not navigate, issue network requests, or
        modify crawler state. Use :meth:`follow` to navigate to the returned URL.

        :return: Absolute next-page URL, or ``None`` if no next page is detected.
        """
        seen: set[str] = set()

        idna_hosts = getattr(self, "_next_page_url_idna_hosts", False)
        for url in self._iter_rel_next_candidates():
            resolved = self._validate_next_url(url, seen, idna_hosts)
            if resolved:
                return resolved

        for url in self._iter_aria_label_candidates():
            resolved = self._validate_next_url(url, seen, idna_hosts)
            if resolved:
                return resolved

        for url in self._iter_text_candidates():
            resolved = self._validate_next_url(url, seen, idna_hosts)
            if resolved:
                return resolved

        for url in self._iter_page_number_candidates():
            resolved = self._validate_next_url(url, seen, idna_hosts)
            if resolved:
                return resolved

        return None

    def _iter_rel_next_candidates(self):
        """Yield href URLs from elements with rel containing 'next' (case-insensitive,
        multi-token). Priority 1 signal."""
        for element in self.css("a[rel], area[rel], link[rel]"):
            rel = element.attrib.get("rel")
            if not rel:
                continue
            tokens = str(rel).lower().split()
            if "next" in tokens:
                href = element.attrib.get("href")
                if href:
                    yield str(href)

    def _iter_aria_label_candidates(self):
        """Yield href URLs from elements whose aria-label/aria-labelledby is a next-page label.
        Priority 2 signal.

        ``aria-label`` is used directly as the label text. ``aria-labelledby`` is an
        ID reference whose referenced element's text content is the label (per the
        ARIA spec). Both kinds of label are held to the same rule,
        ``_is_next_page_label``.
        """
        # The IDs of the document are indexed at most once, and no text of the document is read twice, however
        # many links refer to a label and however the labels are nested. What is kept lasts for this call only.
        label_texts = _LabelTexts(self)
        for element in self.css("a[aria-label], a[aria-labelledby], area[aria-label], area[aria-labelledby]"):
            aria_label = element.attrib.get("aria-label")
            if aria_label:
                is_next_page = _is_next_page_label(str(aria_label))
            else:
                labelledby = element.attrib.get("aria-labelledby")
                if not labelledby:
                    continue
                is_next_page = label_texts.is_next_page_label(str(labelledby))
            if is_next_page:
                href = element.attrib.get("href")
                if href:
                    yield str(href)

    def _resolve_aria_labelledby(self, label_id_ref: str) -> str:
        """Resolve aria-labelledby ID reference(s) to concatenated element text.

        ``aria-labelledby`` contains space-separated element IDs. Each referenced
        element is found anywhere in the document, and the text content of the
        elements is joined with spaces in the order of the IDs. When several elements
        carry the same ID, the first one in document order that has text is used. An ID
        that is not XML compatible is ignored, like an ID that matches no element.

        ``next_page_url()`` judges this text without building it: see
        ``_LabelTexts.is_next_page_label``.

        :param label_id_ref: The value of the ``aria-labelledby`` attribute.
        """
        label_texts = _LabelTexts(self)
        texts = (label_texts.text_of(ref_id) for ref_id in str(label_id_ref).split())
        return " ".join(text for text in texts if text)

    def _iter_text_candidates(self):
        """Yield href URLs from <a> elements whose text is a next-page label.
        Priority 3 signal.

        The text of the link is held to the same rule as an accessibility label,
        ``_is_next_page_label``.
        """
        for element in self.css("a"):
            if _is_next_page_label(str(element.get_all_text(strip=True))):
                href = element.attrib.get("href")
                if href:
                    yield str(href)

    def _iter_page_number_candidates(self):
        """Yield href URLs whose page number exceeds the current page's number.
        Priority 4 (conservative) signal."""
        current_page = _extract_page_number(self.url)
        if current_page is None:
            return
        for element in self.css("a[href]"):
            href = str(element.attrib.get("href"))
            page_num = _extract_page_number(href)
            if page_num is not None and page_num > current_page:
                yield href

    def _validate_next_url(self, href: str, seen: set[str], idna_hosts: bool = False) -> Optional[str]:
        """Resolve and validate a candidate next-page URL.

        Returns the absolute URL if valid, or ``None`` if it should be skipped.
        A candidate that cannot be parsed as a URL is skipped too, rather than raising ``ValueError``.
        """
        current_url = self.url

        if not href or not href.strip():
            return None

        href = href.strip()

        # Reject fragment-only navigation.
        if href == "#" or href.startswith("#"):
            return None

        # Resolve relative URLs against the response URL. ``urljoin()`` raises ``ValueError`` for a
        # URL it cannot parse (e.g. an unbalanced IPv6 bracket); such a candidate is skipped.
        try:
            absolute = str(self.urljoin(href))
        except ValueError:
            return None

        # Reject empty or fragment-containing results.
        if not absolute or "#" in absolute:
            return None

        # Accept HTTP/HTTPS only.
        lower = absolute.lower()
        if not (lower.startswith("http://") or lower.startswith("https://")):
            return None

        # Reject cross-origin URLs (same-origin restriction). A URL whose origin cannot be determined
        # (e.g. an invalid port makes ``_origin_key()`` raise ``ValueError``) is never same-origin.
        try:
            if _origin_key(absolute, idna_hosts=idna_hosts) != _origin_key(current_url, idna_hosts=idna_hosts):
                return None
        except ValueError:
            return None

        # Reject self-links (ignore trailing slash and bare query differences).
        if absolute.rstrip("/?") == current_url.rstrip("/?"):
            return None

        # Reject duplicates.
        if absolute in seen:
            return None
        seen.add(absolute)

        return absolute

    def __str__(self) -> str:
        return f"<{self.status} {self.url}>"


class BaseFetcher:
    __slots__ = ()
    huge_tree: bool = True
    adaptive: Optional[bool] = False
    storage: Any = SQLiteStorageSystem
    storage_args: Optional[Dict] = None
    keep_comments: Optional[bool] = False
    adaptive_domain: str = ""
    parser_keywords: Tuple = (
        "huge_tree",
        "adaptive",
        "storage",
        "storage_args",
        "keep_comments",
        "adaptive_domain",
    )  # Left open for the user

    def __init__(self, *args, **kwargs):
        # For backward-compatibility before 0.2.99
        args_str = ", ".join(args) or ""
        kwargs_str = ", ".join(f"{k}={v}" for k, v in kwargs.items()) or ""
        if args_str:
            args_str += ", "

        log.warning(
            f"This logic is deprecated now, and have no effect; It will be removed with v0.3. Use `{self.__class__.__name__}.configure({args_str}{kwargs_str})` instead before fetching"
        )
        pass

    @classmethod
    def display_config(cls):
        return dict(
            huge_tree=cls.huge_tree,
            keep_comments=cls.keep_comments,
            adaptive=cls.adaptive,
            storage=cls.storage,
            storage_args=cls.storage_args,
            adaptive_domain=cls.adaptive_domain,
        )

    @classmethod
    def configure(cls, **kwargs):
        """Set multiple arguments for the parser at once globally

        :param kwargs: The keywords can be any arguments of the following: huge_tree, keep_comments, adaptive, storage, storage_args, adaptive_domain
        """
        for key, value in kwargs.items():
            key = key.strip().lower()
            if hasattr(cls, key):
                if key in cls.parser_keywords:
                    setattr(cls, key, value)
                else:
                    # Yup, no fun allowed LOL
                    raise AttributeError(f'Unknown parser argument: "{key}"; maybe you meant {cls.parser_keywords}?')
            else:
                raise ValueError(f'Unknown parser argument: "{key}"; maybe you meant {cls.parser_keywords}?')

        if not kwargs:
            raise AttributeError(f"You must pass a keyword to configure, current keywords: {cls.parser_keywords}?")

    @classmethod
    def _generate_parser_arguments(cls) -> Dict:
        # Selector class parameters
        # I won't validate Selector's class parameters here again, I will leave it to be validated later
        parser_arguments = dict(
            huge_tree=cls.huge_tree,
            keep_comments=cls.keep_comments,
            adaptive=cls.adaptive,
            storage=cls.storage,
            storage_args=cls.storage_args,
            adaptive_domain=cls.adaptive_domain,
        )

        return parser_arguments


class StatusText:
    """A class that gets the status text of the response status code.

    Reference: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status
    """

    _phrases = MappingProxyType(
        {
            100: "Continue",
            101: "Switching Protocols",
            102: "Processing",
            103: "Early Hints",
            200: "OK",
            201: "Created",
            202: "Accepted",
            203: "Non-Authoritative Information",
            204: "No Content",
            205: "Reset Content",
            206: "Partial Content",
            207: "Multi-Status",
            208: "Already Reported",
            226: "IM Used",
            300: "Multiple Choices",
            301: "Moved Permanently",
            302: "Found",
            303: "See Other",
            304: "Not Modified",
            305: "Use Proxy",
            307: "Temporary Redirect",
            308: "Permanent Redirect",
            400: "Bad Request",
            401: "Unauthorized",
            402: "Payment Required",
            403: "Forbidden",
            404: "Not Found",
            405: "Method Not Allowed",
            406: "Not Acceptable",
            407: "Proxy Authentication Required",
            408: "Request Timeout",
            409: "Conflict",
            410: "Gone",
            411: "Length Required",
            412: "Precondition Failed",
            413: "Payload Too Large",
            414: "URI Too Long",
            415: "Unsupported Media Type",
            416: "Range Not Satisfiable",
            417: "Expectation Failed",
            418: "I'm a teapot",
            421: "Misdirected Request",
            422: "Unprocessable Entity",
            423: "Locked",
            424: "Failed Dependency",
            425: "Too Early",
            426: "Upgrade Required",
            428: "Precondition Required",
            429: "Too Many Requests",
            431: "Request Header Fields Too Large",
            451: "Unavailable For Legal Reasons",
            500: "Internal Server Error",
            501: "Not Implemented",
            502: "Bad Gateway",
            503: "Service Unavailable",
            504: "Gateway Timeout",
            505: "HTTP Version Not Supported",
            506: "Variant Also Negotiates",
            507: "Insufficient Storage",
            508: "Loop Detected",
            510: "Not Extended",
            511: "Network Authentication Required",
        }
    )

    @classmethod
    @lru_cache(maxsize=128)
    def get(cls, status_code: int) -> str:
        """Get the phrase for a given HTTP status code."""
        return cls._phrases.get(status_code, "Unknown Status Code")
