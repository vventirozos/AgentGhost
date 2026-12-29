"""Who is calling, and which routes each caller may use (§5AO).

One rule for the whole API, applied before a request's body is read:

* a STRANGER (no key) gets the routes marked ``public`` and nothing else;
* the OWNER (the key) gets every route;
* a MEMBER (the key plus ``X-Ghost-Requester``: a client that serves people
  other than the owner sends it) gets only the routes marked ``member``;
* a PROBE (the key plus ``X-Ghost-Origin: probe`` or a ``probe-`` request id:
  test traffic) gets every route except those marked ``probe=False``.

A route with no row in ``POLICY`` is the owner's alone. ``tests/test_5ao_caller_gate.py``
walks the app and fails when a route has no row.
"""

import json
import re
import secrets
from typing import NamedTuple, Optional

from starlette.routing import Match

from ..utils.logging import (
    Icons, pretty_log, ORIGIN_PROBE, REQUESTER_MEMBER, is_probe_request_id, parse_requester_role,
)

OWNER = "owner"
MEMBER = "member"
PROBE = "probe"

#: User-Agent the agent's own functional suite sends on its auth-rejection checks; from
#: loopback only it lowers the log level of the rejection (the line is still written).
SELF_TEST_UA = "ghost-functional-test"

#: §5AS (F3): the mark of a memory row the functional suite made for itself. A probe's
#: POST /api/memory/delete must carry it in ``match``, and a row is found by text that contains
#: ``match``: so a probe reaches rows that hold the mark and no row of the owner's.
PROBE_ROW_MARK = "__functest_"

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def log_safe(value, limit: int = 160) -> str:
    """Request text as it may be written to the log: control bytes (a terminal's escape
    codes among them) become ``?``."""
    return _CONTROL_RE.sub("?", str(value or ""))[:limit]


def requester_role(raw) -> str:
    """``X-Ghost-Requester`` → "owner" | "member" | "" (not sent): the one parser, shared
    with the turn's own context (`utils.logging.parse_requester_role`)."""
    return parse_requester_role(raw)


def caller_kind(headers) -> str:
    """The kind of caller a keyed request declares. Member before probe, as the turn
    registers; the marks only ever lower what the sender may do."""
    if requester_role(headers.get("x-ghost-requester")) == REQUESTER_MEMBER:
        return MEMBER
    if (headers.get("x-ghost-origin") or "").strip().lower() == ORIGIN_PROBE:
        return PROBE
    if is_probe_request_id((headers.get("x-request-id") or "").strip()):
        return PROBE
    return OWNER


class Rule(NamedTuple):
    public: bool = False     # answered without the key
    member: bool = False     # a member-marked request may call it
    probe: bool = True       # a probe-marked request may call it
    game: bool = False       # a live service token also opens it


_PUBLIC = Rule(public=True, member=True)
_OWNER_AND_PROBE = Rule()
_OWNER_ONLY = Rule(probe=False)
_MEMBER_TOO = Rule(member=True)
_GAME = Rule(game=True)

#: (method, route path) → rule. Member rows: the chat routes and the routes that scope a
#: member themselves (their own uploads and pictures; the queue routes never match a
#: member to a turn). Probe-refused rows: writes that would replace or hide the owner's
#: own data (the sandbox, the owner's notices).
POLICY = {
    ("GET", "/"): _PUBLIC,
    ("HEAD", "/"): _PUBLIC,
    ("GET", "/api/version"): _PUBLIC,
    ("GET", "/api/tags"): _PUBLIC,
    ("POST", "/api/show"): _PUBLIC,
    ("POST", "/api/pull"): _PUBLIC,

    ("POST", "/api/chat"): _MEMBER_TOO,
    ("POST", "/v1/chat/completions"): _MEMBER_TOO,
    ("POST", "/chat"): _MEMBER_TOO,
    ("POST", "/api/upload"): _MEMBER_TOO,
    ("GET", "/api/download/{filename:path}"): _MEMBER_TOO,
    ("POST", "/api/turn/inbox"): _MEMBER_TOO,
    ("POST", "/api/turn/interrupt"): _MEMBER_TOO,

    ("GET", "/api/game/games"): _GAME,
    ("POST", "/api/game/move"): _GAME,

    ("GET", "/api/upload"): _OWNER_AND_PROBE,                  # names files of the owner's project: no member
    ("POST", "/api/workspace/load"): _OWNER_ONLY,
    ("POST", "/api/notifications/ack"): _OWNER_ONLY,
    ("POST", "/api/memory/correct"): _OWNER_ONLY,
    ("PUT", "/api/operator/labs/{lab_id}/secrets"): _OWNER_AND_PROBE,   # the route passes the probe origin on

    ("GET", "/openapi.json"): _OWNER_AND_PROBE,
    ("GET", "/docs"): _OWNER_AND_PROBE,
    ("GET", "/redoc"): _OWNER_AND_PROBE,
    ("GET", "/v1/models"): _OWNER_AND_PROBE,
    ("GET", "/api/health"): _OWNER_AND_PROBE,
    ("POST", "/api/youtube-canary/run"): _OWNER_AND_PROBE,
    ("POST", "/api/slot/outside-call"): _OWNER_AND_PROBE,
    ("DELETE", "/api/delete"): _OWNER_AND_PROBE,
    ("POST", "/api/generate"): _OWNER_AND_PROBE,
    ("POST", "/api/workspace/save"): _OWNER_AND_PROBE,
    ("GET", "/api/sessions"): _OWNER_AND_PROBE,                # a probe sees and touches probe sessions only
    ("POST", "/api/sessions"): _OWNER_AND_PROBE,
    ("GET", "/api/sessions/{session_id}"): _OWNER_AND_PROBE,
    ("DELETE", "/api/sessions/{session_id}"): _OWNER_AND_PROBE,
    ("GET", "/api/turns"): _OWNER_AND_PROBE,
    ("POST", "/api/turn/cancel"): _OWNER_AND_PROBE,            # a probe stops probe turns only
    ("POST", "/api/turn/inbox/leftovers"): _OWNER_AND_PROBE,
    ("POST", "/api/feedback"): _OWNER_AND_PROBE,
    ("GET", "/api/notifications/pending"): _OWNER_AND_PROBE,
    ("POST", "/api/memory/delete"): _OWNER_AND_PROBE,          # a probe: only rows that hold PROBE_ROW_MARK (the route)

    ("GET", "/api/projects"): _OWNER_AND_PROBE,                # probe: refused archive/delete of an owner project
    ("POST", "/api/projects"): _OWNER_AND_PROBE,
    ("GET", "/api/projects/{pid}"): _OWNER_AND_PROBE,
    ("PATCH", "/api/projects/{pid}"): _OWNER_AND_PROBE,
    ("DELETE", "/api/projects/{pid}"): _OWNER_AND_PROBE,
    ("POST", "/api/projects/{pid}/switch"): _OWNER_AND_PROBE,
    ("POST", "/api/projects/{pid}/resume"): _OWNER_AND_PROBE,
    ("POST", "/api/projects/{pid}/advance"): _OWNER_AND_PROBE,
    ("GET", "/api/projects/{pid}/events"): _OWNER_AND_PROBE,
    ("GET", "/api/projects/{pid}/tasks"): _OWNER_AND_PROBE,
    ("POST", "/api/projects/{pid}/tasks"): _OWNER_AND_PROBE,
    ("PATCH", "/api/projects/{pid}/tasks/{tid}"): _OWNER_AND_PROBE,
    ("DELETE", "/api/projects/{pid}/tasks/{tid}"): _OWNER_AND_PROBE,

    # the proxy to the engine
    **{(m, "/{path:path}"): _OWNER_AND_PROBE
       for m in ("GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS")},
}


def rule_for(method: str, route_path: Optional[str]) -> Rule:
    """The rule of a matched route; an unknown route or method is the owner's alone."""
    return POLICY.get((str(method or "").upper(), route_path or ""), _OWNER_ONLY)


def key_ok(configured, supplied) -> bool:
    """No key configured = the API is open (a deliberate launch setting). Constant-time
    on bytes: ``compare_digest`` raises on a non-ASCII str."""
    if not configured:
        return True
    if not supplied:
        return False
    return secrets.compare_digest(str(supplied).encode("utf-8", "ignore"),
                                  str(configured).encode("utf-8", "ignore"))


def log_auth_rejected(path, ip, ua) -> None:
    """One line per refused key. Never the key bytes. The suite's own probes (loopback AND
    its User-Agent) are written at INFO; a header alone never lowers the level."""
    _ip = str(ip or "")
    _ua = log_safe(ua, 80)
    _self_test = _ip in ("127.0.0.1", "::1", "localhost") and SELF_TEST_UA in _ua
    # the self-test tag goes first: the log cuts long messages
    pretty_log(
        "Auth Rejected",
        (f"[own functional suite] path={log_safe(path)} ip={_ip}"
         if _self_test else
         f"path={log_safe(path)} ip={log_safe(_ip, 64) or '?'} ua={_ua or '?'}"),
        icon=Icons.SHIELD,
        level="INFO" if _self_test else "WARNING",
    )


def _game_token_ok(agent, token) -> bool:
    if not token:
        return False
    try:
        from ..sandbox.services import valid_service_token
        return bool(valid_service_token(getattr(agent.context, "sandbox_manager", None), token))
    except Exception:  # noqa: BLE001 — an unreadable registry opens nothing
        return False


class CallerGate:
    """ASGI middleware: the key and the caller rule, checked BEFORE the body is received
    (a body model or an upload is otherwise parsed in full for a caller who is then
    refused). Sits inside CORS, outside the body cap."""

    def __init__(self, app):
        self.app = app

    @staticmethod
    def _matched_path(scope) -> Optional[str]:
        """The path template of the route that will serve this request; None when no
        route takes this path with this method (no row → the owner's alone)."""
        for route in scope["app"].router.routes:
            match, _ = route.matches(scope)
            if match == Match.FULL:
                return getattr(route, "path", None)
        return None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # the FIRST value of a repeated header, as the routes read it (`request.headers.get`):
        # the gate and the route must judge the same mark
        headers = {}
        for k, v in scope.get("headers") or []:
            headers.setdefault(k.decode("latin-1").lower(), v.decode("latin-1"))
        method = scope.get("method", "")
        rule = rule_for(method, self._matched_path(scope))
        agent = getattr(scope["app"].state, "agent", None)
        configured = getattr(getattr(getattr(agent, "context", None), "args", None), "api_key", None)
        if not rule.public:
            supplied = headers.get("x-ghost-key")
            if not key_ok(configured, supplied):
                if not (rule.game and _game_token_ok(agent, headers.get("x-ghost-service-token"))):
                    client = scope.get("client") or ("", 0)
                    log_auth_rejected(scope.get("path", ""), client[0], headers.get("user-agent"))
                    await _refuse(send, "Invalid API Key")
                    return
            kind = caller_kind(headers)
            if kind == MEMBER and not rule.member:
                await _refuse(send, "This route is the owner's: it is not open to a member's request.")
                return
            if kind == PROBE and not rule.probe:
                await _refuse(send, "This route changes the owner's own data: it is not open to a probe request.")
                return
        await self.app(scope, receive, send)


async def _refuse(send, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send({"type": "http.response.start", "status": 403,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode("ascii"))]})
    await send({"type": "http.response.body", "body": body})
