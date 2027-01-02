"""Narrow, request-stage navigation guard for URL-based browser pagination steps.

``paginate()`` of a browser session requests the pages of a listing one after another. Every step runs
through this guard, which confines the navigation of a step to the origin of the listing and blocks the rest
*before a request reaches the network*:

- The main-frame navigation of a step may request only the URL the traversal asked for. A redirect (1xx,
  2xx is not a redirect), a script-initiated navigation, or a meta refresh to anywhere is blocked before
  transmission. A redirect to another origin ends the traversal as ``cross_origin``, a redirect to the same
  origin and any other blocked main-frame navigation ends it as ``redirect``.
- A cross-origin main-frame navigation is never transmitted, whatever initiated it.
- Subframes and subresources of the page are allowed, including on other origins. Cookies are not part of
  a subresource's headers we may strip; they follow the browser's usual domain rules. Configured headers
  (which ``paginate()`` does not let you set in this increment) would be stripped from cross-origin requests.
- Popups and new-tab targets of a step are treated as popups: their document requests are refused before a
  single byte leaves the machine, the windows are closed when the step ends. A popup is never a pagination
  destination, and producing no request is what stops it.
- Same-document URL changes (``history.pushState`` and the like) send no request and are not interfered with.

Classification happens at the browser's network service: every request of the browser is paused by CDP
``Fetch`` on the browser-level session, armed before the step navigates, and is continued, continued with
stripped headers, or failed there. A request is refused before transmission even for a target that came into
existence a millisecond earlier, which is why no window remains in which a popup could reach the network.
Attributing a paused document to the step's frame tree uses ``Page.frameAttached``/``Page.frameDetached``
events of the step page's own session; a document whose frame belongs to no tracked page is refused.

The guard is not a security sandbox. It pauses every request the browser makes while it is armed and
refuses the ones the step may not transmit; it does not hide the browser from the network, and it makes no
claim about other browsers, WebRTC, DNS, or what a compromised or hostile browser process could do on its
own. What it guarantees is that no HTTP request is transmitted to a destination the step does not allow,
and that pages which served their purpose are not handed back for reuse.

Each guarded step owns its page and its popups. They are closed when the step ends, whatever the outcome,
and removed from the page pool so a later request never reuses them. The context (and with it the cookies)
is kept, so a listing that needs a login keeps its session between pages. Tab-local state, such as
``sessionStorage`` and variables of the page, is lost between pages.

If this module cannot classify a request, or cannot install, run or remove a part of the guard, it fails
closed: the navigation is stopped rather than continued. This is also why ``paginate()`` refuses to start
while the session holds pages that are not in the session's page pool.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from scrapling.core.utils import log
from scrapling.core._types import Mapping
from scrapling.engines.toolbelt.pagination import StopReason
from scrapling.engines.toolbelt.custom import _netloc_spelling, _normalized_host

GUARD_ERROR_REASON = "BlockedByClient"

# Options of a browser fetch that ``paginate()`` accepts. Everything else (``proxy``, ``page_setup``,
# ``page_action``, ``solve_cloudflare``, ``retries``, ``google_search``, ``extra_headers`` and any unknown
# key) is rejected before pagination starts.
_ALLOWED_OPTIONS = frozenset(
    (
        "load_dom",
        "pierce_shadow",
        "wait",
        "network_idle",
        "timeout",
        "disable_resources",
        "wait_selector",
        "wait_selector_state",
        "selector_config",
        "blocked_domains",
    )
)

# Keys allowed in ``additional_args`` when paginating. Everything else is rejected. ``service_workers`` must be
# ``block``; the settings here carry no credentials and cannot change where requests go.
_ALLOWED_CONTEXT_ARGS = frozenset(
    (
        "service_workers",
        "color_scheme",
        "device_scale_factor",
        "viewport",
        "screen",
        "is_mobile",
        "has_touch",
        "permissions",
        "locale",
        "timezone_id",
        "ignore_https_errors",
    )
)


def origin_of(url: str) -> Optional[Tuple[str, str, int]]:
    """Return the (scheme, host, port) origin of ``url``, or ``None`` when it cannot be determined.

    The host is normalized the way Chromium serializes it (compressed IPv6, dotted-quad IPv4,
    IDNA A-labels), so a URL spelled the way Python prints it and the same URL spelled
    the way the browser reports it compare equal; non-ASCII names are compared after IDNA encoding,
    because the browser itself always reports the A-label spelling. A host that cannot be normalized
    with certainty is rejected, which ends the step rather than allowing a destination that is not
    fully known.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if "@" in parts.netloc:
        # Credentials in a URL are never produced by a guarded step; reject them here as well
        return None
    try:
        scheme, host, port = _netloc_spelling(url)
    except ValueError:
        return None
    if scheme not in ("http", "https"):
        return None
    if not host:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    try:
        host = _normalized_host(host, idna_hosts=True)
    except ValueError:
        return None
    return (scheme, host, port)


def _header_list(headers: Mapping[str, str]) -> List[Dict[str, str]]:
    """Convert a header mapping to the list-of-objects form the CDP Fetch domain expects."""
    return [{"name": name, "value": value} for name, value in headers.items()]


def _drop_headers(headers: Mapping[str, str], names) -> Dict[str, str]:
    """Return ``headers`` without the headers whose lowercased name is in ``names``."""
    return {name: value for name, value in headers.items() if name.lower() not in names}


def prepare_pagination(session: Any, options: Mapping[str, Any]) -> Dict[str, Any]:
    """Check that ``session`` and ``options`` may be used for pagination, or raise.

    Runs before any network activity of the pagination. Raises ``TypeError`` for options ``paginate()`` does
    not accept, and ``ValueError`` for session configurations that are not supported. The returned mapping is
    a fresh copy of the accepted options, with the two deviations every guarded step applies (``retries`` of
    one attempt and no Google referer) already in place.
    """
    config = session._config
    context_options = session._context_options

    unknown = sorted(key for key in options if key not in _ALLOWED_OPTIONS)
    if unknown:
        raise TypeError(
            "paginate() does not support the option(s) "
            + ", ".join(repr(key) for key in unknown)
            + ". Supported options: "
            + ", ".join(sorted(_ALLOWED_OPTIONS))
        )

    selector_config = options.get("selector_config")
    if selector_config is not None and not isinstance(selector_config, dict):
        raise TypeError(f"paginate() requires 'selector_config' to be a dict, got {type(selector_config).__name__}")
    if "adaptive_domain" in (selector_config or {}):
        raise ValueError("paginate() does not accept the 'adaptive_domain' option of 'selector_config'")

    if getattr(config, "cdp_url", None):
        raise ValueError(
            "paginate() requires a locally launched browser; 'cdp_url' is not supported "
            "because the endpoint, its policies and its profile are not under this session's control"
        )
    if getattr(config, "proxy_rotator", None) is not None:
        raise ValueError("paginate() does not support 'proxy_rotator'; a single static proxy is supported instead")
    if getattr(config, "solve_cloudflare", False):
        raise ValueError("paginate() does not support 'solve_cloudflare'")
    if getattr(config, "page_setup", None) is not None or getattr(config, "page_action", None) is not None:
        raise ValueError("paginate() does not support 'page_setup' or 'page_action'")
    if getattr(config, "init_script", None):
        raise ValueError("paginate() does not support 'init_script'")
    if getattr(config, "executable_path", None):
        raise ValueError("paginate() does not support 'executable_path'; the bundled Chromium must be used")
    if getattr(config, "extra_flags", None):
        raise ValueError("paginate() does not support 'extra_flags' because the flags are not verified")
    if getattr(config, "extra_headers", None):
        raise ValueError(
            "paginate() does not support custom headers; 'extra_headers' of the session would be sent to "
            "every origin the page contacts"
        )

    session_selector = getattr(config, "selector_config", None) or {}
    if "adaptive_domain" in session_selector:
        raise ValueError("paginate() does not accept 'selector_config' with 'adaptive_domain' in the session")

    additional_args = dict(getattr(config, "additional_args", None) or {})
    unsupported_args = sorted(key for key in additional_args if key not in _ALLOWED_CONTEXT_ARGS)
    if unsupported_args:
        raise ValueError(
            "paginate() does not support the 'additional_args' key(s) "
            + ", ".join(repr(key) for key in unsupported_args)
            + ". Allowed keys: "
            + ", ".join(sorted(_ALLOWED_CONTEXT_ARGS))
        )

    if dict(context_options).get("extra_http_headers"):
        # Covers session `extra_headers` and a future or unusual path that put headers on the context
        raise ValueError("paginate() does not support effective custom headers on the browser context")

    effective_service_workers = dict(context_options).get("service_workers")
    if effective_service_workers != "block":
        raise ValueError(
            "paginate() requires 'service_workers' to be \"block\" on the browser context, "
            f"either by default of a future version or with additional_args={{'service_workers': 'block'}}; "
            f"the effective value is {effective_service_workers!r}. A service worker could serve or replace "
            "the pages of the listing without the guard seeing them"
        )

    user_data_dir = getattr(config, "user_data_dir", None) or ""
    if user_data_dir:
        path = Path(user_data_dir)
        try:
            external = path.exists() and any(path.iterdir())
        except OSError:
            external = True
        if external:
            raise ValueError(
                f"paginate() does not support the existing profile at {user_data_dir!r}; "
                "it may contain extensions and other unverified state"
            )

    merged = dict(options)
    # A blocked navigation is on purpose, so it is one attempt, not a retry loop; and no fixed Google referer
    # is sent to the origins a page contacts. Ordinary session.fetch() behavior is unchanged.
    merged["retries"] = 1
    merged["google_search"] = False
    return merged


def _page_closed(page: Any) -> bool:
    """Best-effort check whether a page is closed; a page that cannot be inspected is treated as closed."""
    try:
        return bool(page.is_closed())
    except Exception:
        return True


class GuardStepAborted(RuntimeError):
    """Internal control-flow exception: a guarded page setup refused the step before navigation.

    ``_fetch_impl`` re-raises this untouched instead of logging it and navigating anyway, so a guard that
    fails closed actually fails closed. Callers see the guard's failure reason, not this class's message.
    """


def _same_target(a: Any, b: Any) -> bool:
    """Whether two page objects are wrappers of the same protocol target.

    The browser may hand out different wrappers for one target (the ``page`` event and ``context.pages``
    can disagree with what ``_get_page`` returned), so identity alone is not enough; the underlying
    implementation channel is compared as well when both sides expose it.
    """
    if a is b:
        return True
    impl_a = getattr(a, "_impl_obj", None)
    impl_b = getattr(b, "_impl_obj", None)
    return impl_a is not None and impl_a is impl_b


class _TargetState:
    """Per tracked page: the CDP session attached to it, its frame IDs and how far its navigation is."""

    __slots__ = ("page", "cdp", "main_frame_id", "document_seen", "known_frame_ids")

    def __init__(self, page: Any, cdp: Any, main_frame_id: Optional[str]) -> None:
        self.page = page
        self.cdp = cdp
        self.main_frame_id = main_frame_id
        self.document_seen = False
        self.known_frame_ids = {main_frame_id} if main_frame_id else set()


def _same_origin(url: str, origin: Tuple[str, str, int]) -> bool:
    request_origin = origin_of(url)
    return request_origin is not None and request_origin == origin


def _block_reason(url: str, origin: Tuple[str, str, int]) -> StopReason:
    return "redirect" if _same_origin(url, origin) else "cross_origin"


class _BaseNavigationGuard:
    """Bookkeeping and classification shared between the synchronous and asynchronous guards.

    Never raises out of an event listener. Any internal failure is recorded on ``failure`` and, for a
    request that had to be stopped, the request is failed rather than continued.
    """

    def __init__(self, session: Any, step_url: str, protected_headers: Tuple[str, ...] = ()) -> None:
        self.session = session
        origin = origin_of(step_url)
        if origin is None:
            raise ValueError(f"paginate() cannot guard the origin of {step_url!r}")
        self.origin: Tuple[str, str, int] = origin
        self.protected_headers = frozenset(name.lower() for name in protected_headers)
        self.step_page: Any = None
        self.states: List[_TargetState] = []
        self.popups: List[Any] = []
        self.pending: List[Any] = []
        self.blocked: List[Tuple[StopReason, str, bool]] = []
        # Blocks recorded against a step's own main frame, a subset of `blocked`. Only these are terminal
        # for the traversal; a blocked popup or new tab never ends it.
        self.main_frame_blocks: List[Tuple[StopReason, str, bool]] = []
        self.failure: Optional[BaseException] = None
        self._on_page: Any = None
        self._route_handler: Any = None
        self._route_installed = False
        self._listener_installed = False
        self._preexisting: List[Any] = []
        self._browser_cdp: Any = None
        self._browser_handler: Any = None
        self._browser_fetch_installed = False

    # ------------------------------------------------------------------ bookkeeping

    def _state_for(self, page: Any) -> Optional[_TargetState]:
        for state in self.states:
            if _same_target(state.page, page):
                return state
        return None

    def _pool_pages(self) -> List[Any]:
        return [page_info.page for page_info in list(self.session.page_pool.pages)]

    def _record_block(
        self, reason: StopReason, url: str, redirected: bool, *, terminal_main_frame: bool = False
    ) -> None:
        self.blocked.append((reason, url, redirected))
        if terminal_main_frame:
            self.main_frame_blocks.append((reason, url, redirected))
        log.warning(f"Pagination: blocked {url} before it was transmitted ({reason})")

    def terminal_block(self) -> Optional[Tuple[StopReason, str, bool]]:
        """The last block recorded against the step's own main frame, if any.

        Only a blocked main-frame navigation of the step page ends the traversal; a blocked popup or new
        tab never does.
        """
        return self.main_frame_blocks[-1] if self.main_frame_blocks else None

    def record_failure(self, error: BaseException) -> None:
        if self.failure is None:
            self.failure = error
        log.error(f"Pagination: guard failure: {error!r}")

    def log_secondary_blocks(self) -> None:
        """Report navigation attempts by the page itself that were blocked after the page was fetched."""
        if len(self.blocked) > 1:
            log.warning(f"Pagination: {len(self.blocked) - 1} blocked navigation(s) initiated by the page itself")

    # ------------------------------------------------------------------ classification

    def _decision(
        self,
        state: _TargetState,
        url: str,
        resource_type: Optional[str],
        frame_id: Optional[str],
        redirected: bool,
    ) -> Optional[Tuple[StopReason, str]]:
        """Decide the fate of a request seen at the request stage.

        Returns ``None`` to continue it, or ``(reason, detail)`` to block it before transmission.
        """
        if resource_type != "Document":
            return None
        if frame_id is None:
            # A document request whose frame could not be determined is never continued
            reason = _block_reason(url, self.origin)
            return reason, f"navigation to {url} blocked before transmission: its frame could not be determined"
        if frame_id != state.main_frame_id:
            return None
        if not _same_origin(url, self.origin):
            return "cross_origin", f"navigation to {url} blocked before transmission: outside the origin of the listing"
        if redirected:
            state.document_seen = True
            return "redirect", f"redirect to {url} blocked before transmission: redirects are not followed"
        if state.document_seen:
            return (
                "redirect",
                f"navigation to {url} blocked before transmission: the page tried to navigate away on its own",
            )
        state.document_seen = True
        return None

    # ------------------------------------------------------------------ untracked targets

    def _untracked_decision(self, url: str, resource_type: Optional[str]) -> Optional[Tuple[StopReason, str]]:
        """Decide the fate of a request from a target the frame tree does not cover; its documents are refused."""
        if (resource_type or "").lower() == "document":
            reason = _block_reason(url, self.origin)
            return reason, f"document navigation in an untracked target blocked before transmission ({url})"
        return None

    def _untracked_headers(self, url: str, headers: Mapping[str, str]):
        if not self.protected_headers:
            return None
        if _same_origin(url, self.origin):
            return None
        return _drop_headers(dict(headers), self.protected_headers)

    def _frame_attached_handler(self, state: "_TargetState"):
        def handler(params):
            frame_id = params.get("frameId")
            frame = params.get("frame") or {}
            frame_id = frame_id or frame.get("id")
            if frame_id:
                state.known_frame_ids.add(frame_id)

        return handler

    def _frame_detached_handler(self, state: "_TargetState"):
        def handler(params):
            frame_id = params.get("frameId")
            frame = params.get("frame") or {}
            frame_id = frame_id or frame.get("id")
            if frame_id:
                state.known_frame_ids.discard(frame_id)

        return handler

    def _document_role(self, frame_id: Optional[str]) -> Tuple[Optional[str], Optional["_TargetState"]]:
        """Attribute a paused document to a tracked page: ``("main" | "sub", state)``, or ``(None, None)``."""
        if frame_id is not None:
            for state in self.states:
                if frame_id == state.main_frame_id:
                    return "main", state
            for state in self.states:
                if frame_id in state.known_frame_ids:
                    return "sub", state
        return None, None

    def _browser_fetch_decision(
        self, url: str, frame_id: Optional[str], redirected: bool
    ) -> Tuple[Optional[Tuple[StopReason, str]], bool]:
        """Decide the fate of a paused document; also report whether a block belongs to the step's main frame.

        Returns ``(decision, terminal)``: ``decision`` is ``None`` to continue the request, or the
        ``(reason, detail)`` to block it before transmission; ``terminal`` is True exactly when a block
        was decided for the step page's main frame, which ends the traversal. A block in an untracked
        target (a popup or new tab) is not terminal.
        """
        role, state = self._document_role(frame_id)
        if role == "main" and state is not None:
            decision = self._decision(state, url, "Document", frame_id, redirected)
            return decision, decision is not None
        if role == "sub":
            # A subframe navigation is none of the pagination's business
            return None, False
        reason = _block_reason(url, self.origin)
        return (
            reason,
            f"document navigation in an untracked target blocked before transmission ({url})",
        ), False

    def _browser_headers(self, url: str, headers: Mapping[str, str]):
        if not self.protected_headers:
            return None
        if _same_origin(url, self.origin):
            return None
        return _drop_headers(dict(headers), self.protected_headers)

    def _browser_pause_outcome(
        self, params
    ) -> Tuple[Optional[str], str, bool, Optional[Tuple[StopReason, str]], Optional[Dict[str, str]], bool]:
        """Decide the fate of one request paused at the browser's network service.

        The last element reports whether the decision blocks the step page's own main frame, which ends
        the traversal; a decision about an untracked target (a popup or new tab) is not terminal.
        """
        request = params.get("request") or {}
        request_id = params.get("requestId")
        url = request.get("url") or ""
        headers = request.get("headers") or {}
        redirected = bool(params.get("redirectedRequestId"))
        decision = None
        terminal = False
        if (params.get("resourceType") or "").lower() == "document":
            decision, terminal = self._browser_fetch_decision(url, params.get("frameId"), redirected)
        stripped = self._browser_headers(url, headers)
        return request_id, url, redirected, decision, stripped, terminal

    def _new_page(self, page: Any) -> bool:
        """Note a target the context opened. Returns True when the caller should track it as a popup.

        Targets observed before the step page has claimed its ownership are remembered in ``pending``;
        ``install_on_page`` then claims them for the step or refuses it. Targets observed afterwards are
        popups of the step, except the step's own page, which is always tracked with ``install_on_page``.
        """
        if self.step_page is not None:
            if _same_target(page, self.step_page):
                return False
            if self._state_for(page) is not None:
                return False
            if not any(_same_target(page, popup) for popup in self.popups):
                self.popups.append(page)
            return True
        if self._state_for(page) is not None:
            return False
        if not any(_same_target(page, candidate) for candidate in self.pending):
            self.pending.append(page)
        return False

    def _preflight_step_page(self, page: Any) -> None:
        """Refuse the step (fail closed, before any network) if the context holds pages we do not own.

        The browser opens an initial ``about:blank`` page with a persistent context; it is part of the
        browser, not work of the user, so it is tolerated. Every other page that is not the page about to be
        used, is not tracked by the guard and is not in the page pool fails the step before any request.
        """
        pool_pages = self._pool_pages()

        def tolerated(candidate: Any) -> bool:
            try:
                url = candidate.url
            except Exception:
                return False
            return url in ("about:blank", "")

        unrelated = [
            candidate
            for candidate in self.session.context.pages
            if not _same_target(candidate, page)
            and self._state_for(candidate) is None
            and not any(_same_target(candidate, popup) for popup in self.popups)
            and not any(_same_target(candidate, pooled) for pooled in pool_pages)
            and not tolerated(candidate)
        ]
        if unrelated:
            raise RuntimeError(
                f"paginate() found {len(unrelated)} page(s) in the browser context that do not belong to this "
                "session's page pool; close or leave them before paginating (nothing was requested)"
            )

    # ------------------------------------------------------------------ owned pages

    def _check_unexpected_targets(self, page: Any) -> None:
        """Fail closed if a target appeared that is not the page about to be used.

        The only target that may exist before the step navigates is the step's own page, so anything else
        that was observed is refused before any network activity.
        """
        observed = [candidate for candidate in (*self.pending, *self.popups) if not _same_target(candidate, page)]
        self.pending = []
        self.popups = []
        if observed:
            raise RuntimeError(
                f"paginate() found {len(observed)} page(s) opened in the browser context that do not belong to "
                "this session's page pool; close them before paginating (nothing was requested)"
            )

    def _owned_pages(self) -> List[Any]:
        """The pages this step owns: the step page, its popups, and anything that appeared during the step.

        Pages that existed in the context before the hooks were installed are never closed by the guard —
        they are not ours to close. A page that appeared during the step and is not in the page pool is
        treated as a popup of the step and is closed.
        """
        pages: List[Any] = []

        def already(candidate):
            return any(_same_target(candidate, known) for known in pages)

        def note(candidate):
            if candidate is None or already(candidate):
                return
            pages.append(candidate)

        note(self.step_page)
        for popup in self.popups:
            note(popup)
        for state in self.states:
            note(state.page)
        try:
            preexisting = list(self._preexisting)
            pool = self._pool_pages()
            tracked = [state.page for state in self.states]
            for candidate in self.session.context.pages:
                if any(_same_target(candidate, other) for other in (*tracked, *pool, *preexisting)):
                    continue
                note(candidate)
        except Exception as error:
            self.record_failure(error)
        return pages


def _cleanup_error(errors: List[BaseException]) -> Optional[BaseException]:
    if not errors:
        return None
    details = "; ".join(repr(item) for item in errors[:5])
    if len(errors) > 5:
        details += f"; ... and {len(errors) - 5} more"
    return RuntimeError(f"the guarded pagination step could not be cleaned up ({len(errors)} failure(s)): {details}")


class SyncNavigationGuard(_BaseNavigationGuard):
    """The guard for one synchronous guarded pagination step."""

    def install_context_hooks(self) -> None:
        context = self.session.context
        if context is None:
            raise RuntimeError("paginate() requires a started browser session")

        def on_page(page):
            try:
                self._new_page(page)
            except Exception as error:  # event listeners must never raise
                self.record_failure(error)

        def route_handler(route):
            try:
                self._handle_route(route)
            except Exception as error:  # event listeners must never raise
                self.record_failure(error)
                try:
                    route.abort()
                except Exception:
                    pass

        self._on_page = on_page
        self._route_handler = route_handler
        self._preexisting = list(context.pages)
        context.on("page", on_page)
        self._listener_installed = True
        context.route("**/*", route_handler)
        self._route_installed = True
        self._install_browser_fetch()

    def _install_browser_fetch(self) -> None:
        context = self.session.context
        browser = getattr(context, "browser", None)
        if browser is None:
            raise RuntimeError(
                "paginate() requires the browser that launched the session to arm the navigation guard; "
                "a closed or disconnected browser cannot be guarded"
            )
        bcdp = browser.new_browser_cdp_session()
        self._browser_cdp = bcdp

        def handler(params):
            try:
                self._on_browser_paused(params)
            except Exception as error:  # event listeners must never raise
                self.record_failure(error)
                request_id = params.get("requestId")
                if request_id:
                    try:
                        bcdp.send("Fetch.failRequest", {"requestId": request_id, "errorReason": GUARD_ERROR_REASON})
                    except Exception:
                        pass

        self._browser_handler = handler
        bcdp.on("Fetch.requestPaused", handler)
        bcdp.send("Fetch.enable", {"patterns": [{"urlPattern": "*", "requestStage": "Request"}]})
        self._browser_fetch_installed = True

    def _on_browser_paused(self, params) -> None:
        request_id, url, redirected, decision, stripped, terminal = self._browser_pause_outcome(params)
        if decision is not None:
            reason, detail = decision
            self._record_block(reason, url, redirected, terminal_main_frame=terminal)
            log.warning(f"Pagination: {detail}")
            if request_id:
                self._browser_cdp.send(
                    "Fetch.failRequest", {"requestId": request_id, "errorReason": GUARD_ERROR_REASON}
                )
            return
        if stripped is not None:
            self._browser_cdp.send(
                "Fetch.continueRequest", {"requestId": request_id, "headers": _header_list(stripped)}
            )
            return
        self._browser_cdp.send("Fetch.continueRequest", {"requestId": request_id})

    def _attach_cdp(self, page) -> _TargetState:
        state = self._state_for(page)
        if state is not None:
            return state
        cdp = self.session.context.new_cdp_session(page)
        state = _TargetState(page, cdp, None)
        try:
            tree = cdp.send("Page.getFrameTree")
            main_frame_id = tree["frameTree"]["frame"]["id"]
            state.main_frame_id = main_frame_id
            state.known_frame_ids.add(main_frame_id)
            cdp.on("Page.frameAttached", self._frame_attached_handler(state))
            cdp.on("Page.frameDetached", self._frame_detached_handler(state))
            cdp.send("Page.enable")
        except Exception:
            try:
                cdp.detach()
            except Exception:
                pass
            raise
        self.states.append(state)
        return state

    def install_on_page(self, page) -> None:
        """The step's ``page_setup``: attach the guard to the page before navigation.

        Never raises before ``GuardStepAborted``. A failure is recorded and the page is left untracked, so the
        guards armed by ``install_context_hooks`` refuse its document navigation instead of letting it through.
        """
        self.step_page = page
        try:
            self._check_unexpected_targets(page)
            state = self._state_for(page)
            if state is not None:
                # The page was claimed before the fetch machinery started it; this is ours
                return
            self._preflight_step_page(page)
            self._attach_cdp(page)
        except GuardStepAborted:
            raise
        except Exception as error:
            self.record_failure(error)
            raise GuardStepAborted(str(error)) from error

    def _handle_route(self, route) -> None:
        request = route.request
        url = request.url or ""
        try:
            frame = request.frame
            frame_page = frame.page if frame is not None else None
        except Exception:
            frame_page = None
        if frame_page is not None:
            state = self._state_for(frame_page)
            is_step = self.step_page is not None and _same_target(frame_page, self.step_page)
            if is_step or state is not None:
                # Pages the CDP guard tracks; it makes every decision for them
                route.continue_()
                return
        decision = self._untracked_decision(url, request.resource_type)
        if decision is not None:
            reason, detail = decision
            self._record_block(reason, url, False)
            log.warning(f"Pagination: {detail}")
            route.abort()
            return
        stripped = self._untracked_headers(url, request.headers or {})
        if stripped is not None:
            route.continue_(headers=stripped)
        else:
            route.continue_()

    def cleanup(self) -> None:
        """Stop intercepting, close every owned page and retire it from the pool.

        Raises ``RuntimeError`` if any part of the cleanup failed; callers must treat that as the step failing.
        """
        errors: List[BaseException] = []
        for state in list(self.states):
            closed = _page_closed(state.page)
            try:
                state.cdp.detach()
            except Exception as error:
                if not closed:
                    errors.append(error)
        # Close the owned pages (the step's popups included) while the request guards are still
        # armed: a popup whose document navigation is pending is intercepted and refused, or
        # cancelled by the close itself. Disarming first would let a not-yet-issued navigation
        # reach the network unguarded. The "page" listener stays installed for the whole loop:
        # events are delivered when a play call pumps the browser's event loop, so a popup created
        # early in the step may only be reported by the close calls below — collect and close in
        # bounded rounds until nothing new turns up.
        for _ in range(4):
            pages = self._owned_pages()
            closing = [page for page in pages if not _page_closed(page)]
            if not closing:
                break
            for page in closing:
                try:
                    page.close()
                except Exception as error:
                    if not _page_closed(page):
                        errors.append(error)
            for page in pages:
                try:
                    self.session.page_pool.remove_page_object(page)
                except Exception as error:
                    errors.append(error)
        # Events for popups created early in the step may still be queued; pump the browser's
        # event loop on any surviving page so they are delivered, then close what they track.
        for _ in range(3):
            pump_page = next(
                (candidate for candidate in self.session.context.pages if not _page_closed(candidate)), None
            )
            if pump_page is None:
                break
            try:
                pump_page.wait_for_timeout(150)
            except Exception:
                break
            pages = self._owned_pages()
            closing = [page for page in pages if not _page_closed(page)]
            if not closing:
                break
            for page in closing:
                try:
                    page.close()
                except Exception as error:
                    if not _page_closed(page):
                        errors.append(error)
            for page in pages:
                try:
                    self.session.page_pool.remove_page_object(page)
                except Exception as error:
                    errors.append(error)
        leftover = [page for page in self._owned_pages() if not _page_closed(page)]
        if leftover:
            errors.append(
                RuntimeError(
                    f"paginate() could not close {len(leftover)} popup(s) this step opened; "
                    "the browser context is not clean"
                )
            )
        if self._listener_installed:
            try:
                self.session.context.remove_listener("page", self._on_page)
            except Exception as error:
                errors.append(error)
        if self._browser_fetch_installed:
            try:
                self._browser_cdp.send("Fetch.disable")
            except Exception as error:
                errors.append(error)
        if self._browser_cdp is not None:
            try:
                self._browser_cdp.detach()
            except Exception as error:
                errors.append(error)
            self._browser_cdp = None
            self._browser_handler = None
            self._browser_fetch_installed = False
        if self._route_installed:
            try:
                self.session.context.unroute("**/*", self._route_handler)
            except Exception as error:
                errors.append(error)
        self.states = []
        self.popups = []
        self.step_page = None
        cleanup_error = _cleanup_error(errors)
        if cleanup_error is not None:
            raise cleanup_error


class AsyncNavigationGuard(_BaseNavigationGuard):
    """The guard for one asynchronous guarded pagination step."""

    async def install_context_hooks(self) -> None:
        context = self.session.context
        if context is None:
            raise RuntimeError("paginate() requires a started browser session")

        async def on_page(page):
            try:
                self._new_page(page)
            except Exception as error:  # event listeners must never raise
                self.record_failure(error)

        async def route_handler(route):
            try:
                await self._handle_route(route)
            except Exception as error:  # event listeners must never raise
                self.record_failure(error)
                try:
                    await route.abort()
                except Exception:
                    pass

        self._on_page = on_page
        self._route_handler = route_handler
        self._preexisting = list(context.pages)
        context.on("page", on_page)
        self._listener_installed = True
        await context.route("**/*", route_handler)
        self._route_installed = True
        await self._install_browser_fetch()

    async def _install_browser_fetch(self) -> None:
        context = self.session.context
        browser = getattr(context, "browser", None)
        if browser is None:
            raise RuntimeError(
                "paginate() requires the browser that launched the session to arm the navigation guard; "
                "a closed or disconnected browser cannot be guarded"
            )
        bcdp = await browser.new_browser_cdp_session()
        self._browser_cdp = bcdp

        async def handler(params):
            try:
                await self._on_browser_paused(params)
            except Exception as error:  # event listeners must never raise
                self.record_failure(error)
                request_id = params.get("requestId")
                if request_id:
                    try:
                        await bcdp.send(
                            "Fetch.failRequest", {"requestId": request_id, "errorReason": GUARD_ERROR_REASON}
                        )
                    except Exception:
                        pass

        self._browser_handler = handler
        bcdp.on("Fetch.requestPaused", handler)
        await bcdp.send("Fetch.enable", {"patterns": [{"urlPattern": "*", "requestStage": "Request"}]})
        self._browser_fetch_installed = True

    async def _on_browser_paused(self, params) -> None:
        request_id, url, redirected, decision, stripped, terminal = self._browser_pause_outcome(params)
        if decision is not None:
            reason, detail = decision
            self._record_block(reason, url, redirected, terminal_main_frame=terminal)
            log.warning(f"Pagination: {detail}")
            if request_id:
                await self._browser_cdp.send(
                    "Fetch.failRequest", {"requestId": request_id, "errorReason": GUARD_ERROR_REASON}
                )
            return
        if stripped is not None:
            await self._browser_cdp.send(
                "Fetch.continueRequest", {"requestId": request_id, "headers": _header_list(stripped)}
            )
            return
        await self._browser_cdp.send("Fetch.continueRequest", {"requestId": request_id})

    async def _attach_cdp(self, page) -> _TargetState:
        state = self._state_for(page)
        if state is not None:
            return state
        cdp = await self.session.context.new_cdp_session(page)
        state = _TargetState(page, cdp, None)
        try:
            tree = await cdp.send("Page.getFrameTree")
            main_frame_id = tree["frameTree"]["frame"]["id"]
            state.main_frame_id = main_frame_id
            state.known_frame_ids.add(main_frame_id)
            cdp.on("Page.frameAttached", self._frame_attached_handler(state))
            cdp.on("Page.frameDetached", self._frame_detached_handler(state))
            await cdp.send("Page.enable")
        except Exception:
            try:
                await cdp.detach()
            except Exception:
                pass
            raise
        self.states.append(state)
        return state

    async def install_on_page(self, page) -> None:
        """The step's ``page_setup``: attach the guard to the page before navigation.

        Never raises before ``GuardStepAborted``. A failure is recorded and the page is left untracked, so the
        guards armed by ``install_context_hooks`` refuse its document navigation instead of letting it through.
        """
        self.step_page = page
        try:
            self._check_unexpected_targets(page)
            state = self._state_for(page)
            if state is not None:
                # The page was claimed before the fetch machinery started it; this is ours
                return
            self._preflight_step_page(page)
            await self._attach_cdp(page)
        except GuardStepAborted:
            raise
        except Exception as error:
            self.record_failure(error)
            raise GuardStepAborted(str(error)) from error

    async def _handle_route(self, route) -> None:
        request = route.request
        url = request.url or ""
        try:
            frame = request.frame
            frame_page = frame.page if frame is not None else None
        except Exception:
            frame_page = None
        if frame_page is not None:
            state = self._state_for(frame_page)
            is_step = self.step_page is not None and _same_target(frame_page, self.step_page)
            if is_step or state is not None:
                await route.continue_()
                return
        decision = self._untracked_decision(url, request.resource_type)
        if decision is not None:
            reason, detail = decision
            self._record_block(reason, url, False)
            log.warning(f"Pagination: {detail}")
            await route.abort()
            return
        stripped = self._untracked_headers(url, request.headers or {})
        if stripped is not None:
            await route.continue_(headers=stripped)
        else:
            await route.continue_()

    async def cleanup(self) -> None:
        """Stop intercepting, close every owned page and retire it from the pool.

        Raises ``RuntimeError`` if any part of the cleanup failed; callers must treat that as the step failing.
        """
        errors: List[BaseException] = []
        for state in list(self.states):
            closed = _page_closed(state.page)
            try:
                await state.cdp.detach()
            except Exception as error:
                if not closed:
                    errors.append(error)
        # See the synchronous cleanup: owned pages are closed while the request guards and the
        # "page" listener are still armed, in bounded rounds, because events are delivered when a
        # play call pumps the browser's event loop and a popup may only be reported by the close
        # calls themselves. The guards are disarmed only after no page can still navigate.
        for _ in range(4):
            pages = self._owned_pages()
            closing = [page for page in pages if not _page_closed(page)]
            if not closing:
                break
            for page in closing:
                try:
                    await page.close()
                except Exception as error:
                    if not _page_closed(page):
                        errors.append(error)
            for page in pages:
                try:
                    self.session.page_pool.remove_page_object(page)
                except Exception as error:
                    errors.append(error)
        # See the synchronous cleanup: pump the browser's event loop briefly so events queued
        # for early popups are delivered, then close what they track.
        for _ in range(3):
            pump_page = next(
                (candidate for candidate in self.session.context.pages if not _page_closed(candidate)), None
            )
            if pump_page is None:
                break
            try:
                await pump_page.wait_for_timeout(150)
            except Exception:
                break
            pages = self._owned_pages()
            closing = [page for page in pages if not _page_closed(page)]
            if not closing:
                break
            for page in closing:
                try:
                    await page.close()
                except Exception as error:
                    if not _page_closed(page):
                        errors.append(error)
            for page in pages:
                try:
                    self.session.page_pool.remove_page_object(page)
                except Exception as error:
                    errors.append(error)
        leftover = [page for page in self._owned_pages() if not _page_closed(page)]
        if leftover:
            errors.append(
                RuntimeError(
                    f"paginate() could not close {len(leftover)} popup(s) this step opened; "
                    "the browser context is not clean"
                )
            )
        if self._listener_installed:
            try:
                self.session.context.remove_listener("page", self._on_page)
            except Exception as error:
                errors.append(error)
        if self._browser_fetch_installed:
            try:
                await self._browser_cdp.send("Fetch.disable")
            except Exception as error:
                errors.append(error)
        if self._browser_cdp is not None:
            try:
                await self._browser_cdp.detach()
            except Exception as error:
                errors.append(error)
            self._browser_cdp = None
            self._browser_handler = None
            self._browser_fetch_installed = False
        if self._route_installed:
            try:
                await self.session.context.unroute("**/*", self._route_handler)
            except Exception as error:
                errors.append(error)
        self.states = []
        self.popups = []
        self.step_page = None
        cleanup_error = _cleanup_error(errors)
        if cleanup_error is not None:
            raise cleanup_error


PAGINATION_FAILED_MESSAGE = (
    "Browser session is unusable after a guarded pagination step failed to clean up; close it and use a new session"
)


def mark_session_pagination_failed(session: Any, error: BaseException) -> None:
    """Mark ``session`` unusable after a cleanup failure, so it is never reused with uncertain state."""
    session._pagination_failed = True
    log.error(f"Pagination: the session is marked unusable after a cleanup failure: {error!r}")
