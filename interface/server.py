import asyncio
import re
import json
import logging
import signal
import argparse
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote
from urllib.parse import urlsplit as _urlsplit
import uuid
from starlette.exceptions import HTTPException as _StarletteHTTPException
from starlette.requests import ClientDisconnect as _ClientDisconnect
from starlette.datastructures import Headers as _Headers
from starlette.routing import Match as _Match
from fastapi import (
    FastAPI, BackgroundTasks, WebSocket, Request, WebSocketDisconnect,
    UploadFile, File, HTTPException, Header, Depends,
)
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware
from fastapi.responses import (
    HTMLResponse, StreamingResponse, FileResponse, JSONResponse, Response,
)
from fastapi.middleware.cors import CORSMiddleware
import httpx
import uvicorn
import os
import secrets
import shutil
import tempfile
import hashlib
import hmac
import math
from datetime import datetime, timezone

def _env_num(name: str, default, cast=float):
    """Env override that cannot crash the process at IMPORT.

    ⚠ These run at module scope under `uvicorn server:app` in a LaunchDaemon
    with KeepAlive. A typo'd or EMPTY value (`export X="$UNSET"`) made
    `float()` raise during import → exit → relaunch → same crash, forever:
    a silent outage with no working endpoint to report it. The codebase
    already had the guarded idiom in four places (`_max_json_bytes`,
    `_stream_cap_bytes`, `_total_stream_cap_bytes`, `_push_ack_grace_s`);
    the timeouts were left on the raw form (R3 lens A)."""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return cast(default)
    try:
        val = cast(raw)
    except (TypeError, ValueError):
        logging.getLogger("GhostInterface").warning(
            "%s=%r is not a number — using %s", name, raw, default)
        return cast(default)
    # ⚠ CLAMP. Every consumer is a timeout or a ceiling, and 0 or negative is
    # worse than a typo: `GHOST_WS_SEND_TIMEOUT=0` makes every broadcast time
    # out on a HEALTHY client, so the log stream discards and closes every
    # peer on the first line. `_push_timeout_s` — the function this helper
    # was modelled on — clamps; the generalisation dropped it and then
    # guarded nine sites (R4 lens A).
    if val <= 0:
        logging.getLogger("GhostInterface").warning(
            "%s=%r is not positive — using %s", name, raw, default)
        return cast(default)
    return val


try:
    # Runtime: uvicorn runs with cwd=interface/, plain module on sys.path.
    import webpush_notify
    import voice
except ModuleNotFoundError:
    # Tests import this file as `interface.server` from the repo root.
    from interface import webpush_notify
    from interface import voice

# GHOST_API_KEY is required. A hardcoded default (e.g. "ghost-secret-123")
# turns the interface server into an open relay for anyone who knows the
# default — if someone forgets to set the env var in prod, the fallback
# silently accepts anyone's requests. Fail loudly at import instead.
try:
    GHOST_API_KEY = os.environ["GHOST_API_KEY"]
except KeyError as _e:
    raise RuntimeError(
        "GHOST_API_KEY environment variable is required. "
        "Set it to the shared secret the agent's main API also uses."
    ) from _e
if not GHOST_API_KEY.strip():
    # An EMPTY/whitespace key passed the presence check above but made
    # `compare_digest` unmatchable, so every route — including `/` — answered
    # 401 while launchd's KeepAlive kept the dead service "up". The agent
    # treats an empty key as auth-OFF, so the two also disagreed. Fail loudly
    # at import instead of booting into a silent all-401 outage.
    raise RuntimeError(
        "GHOST_API_KEY is set but EMPTY. An empty key cannot authenticate any "
        "request — the interface would answer 401 to everything. Set the real "
        "shared secret (see ~/Data/AI/.ghost_api_key)."
    )
# NOTE (2026-08-02): the former `PI_VOICE_URL` Raspberry-Pi voice-server
# proxy target is GONE. Its default `raspberrypi.local` no longer resolves and
# the launcher's `http://disorder:8000` override resolves on the tailnet but
# listens on nothing — so the PWA's mic button had been a no-op against a dead
# host. STT and TTS now run on live local infrastructure (nova's Gemma 4 audio
# node + the macOS speech synthesiser); all voice config lives in
# interface/voice.py. `PI_VOICE_URL` in start-ghost-client.sh is now inert and
# can be dropped from that launcher.

# Hard limit on inbound request body sizes for upload paths. Enforced at the
# ASGI layer by BodySizeLimitMiddleware (see below) BEFORE the body is parsed,
# plus a handler-level backstop in _read_capped_upload.
# ⚠ SCRUB THE URL BAR. The key must ARRIVE as a query parameter — a browser
# cannot set a header on a top-level navigation — but it must not STAY
# there. On 2026-08-29 the master key was found 35 times in a sandbox
# service's access log (`.services/…chess-coach-v3.log`, 0644, INSIDE
# sandbox_dir, where /api/download serves it and containers read it
# directly) because the URL carrying it travelled onward from this page.
# Replacing the history entry the instant the key is in memory means it is
# not copy-pasted, not bookmarked, and not in the next navigation's address
# bar. Paired with `Referrer-Policy: no-referrer` on the same response.
#
# ⚠ A SINGLE CONSTANT ON PURPOSE. This started life as a four-part implicit
# string concatenation inside the injection block, and a mutation that
# commented out only the FIRST part left every token a test looked for
# ("history.replaceState", 'searchParams.delete("key")') still present in
# the rendered page — the pin passed against a scrub that did nothing. As
# one unit, any edit to any part of it changes the string the test compares
# against. (§4DW)
URL_KEY_SCRUB_SCRIPT = (
    '<script>try{const u=new URL(location.href);'
    # ⚠ ASK URLSearchParams, do not string-match. The guard used to be
    # `location.search.includes("key=")`, which is false for `?%6bey=` — a
    # spelling Starlette DECODES and authenticates exactly like `?key=`. The
    # scrub then did nothing and the key stayed in the address bar.
    # `searchParams` decodes names, so `.has("key")` is true for every
    # encoding of it, and `.delete("key")` removes them all.
    'if(u.searchParams.has("key")){u.searchParams.delete("key");'
    'history.replaceState(null,"",u.pathname+u.search+u.hash);}}'
    'catch(e){}</script>\n'
)

# A file for the sandbox: received to disk and sent on from there, never held in memory (§5BA). The agent
# (`api/body_limit.UPLOAD_LIMIT_BYTES`) states the same number; a test holds the two together.
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024
# A body a handler holds in memory (a recording to transcribe, a workspace archive).
MAX_HELD_UPLOAD_BYTES = 100 * 1024 * 1024
# What an upload leaves free on the disk.
DISK_RESERVE_BYTES = 1024 * 1024 * 1024
# The agent answers an upload once it has written it to its disk.
UPLOAD_TIMEOUT_S = 600.0


def _too_large(size, cap: int) -> str:
    return "The file is too large" + (f" ({size / (1024 * 1024):,.0f} MB)" if size else "") + (
        f": the limit is {cap / (1024 * 1024):,.0f} MB.")


#: sizes of the uploads this server is receiving or sending on now
_uploads_in_flight: list = []


def _no_room(size: int):
    """Why the disk cannot take an upload, or None. The agent checks its own two copies when it gets it."""
    size += sum(_uploads_in_flight)
    try:
        free = shutil.disk_usage(tempfile.gettempdir()).free
    except OSError:
        return None
    if free >= size + DISK_RESERVE_BYTES:
        return None
    return (f"Not enough free disk space for this upload: {free / (1024 * 1024):,.0f} MB are free, it needs "
            f"{(size + DISK_RESERVE_BYTES) / (1024 * 1024):,.0f} MB.")


# JSON bodies (chat, tts, workspace/save) are far smaller than file uploads,
# so they get their own, much lower ceiling. Without it, `request.json()`
# slurped an arbitrarily large body into RAM — MAX_CHAT_MESSAGES capped the
# message COUNT, but a single message carrying a multi-GB string sailed
# through.
def _max_json_bytes() -> int:
    return _env_num("GHOST_INTERFACE_MAX_JSON_BYTES", 10 * 1024 * 1024, int)

MAX_JSON_BYTES = _max_json_bytes()

# Hard limit on the number of messages in a chat body. The previous
# version had no cap upstream of the agent.
MAX_CHAT_MESSAGES = 500



# Wall-clock ceiling for a single chat request proxied to the agent
# backend. A long agent turn (deep browser automation, many sequential
# tool calls) can legitimately run for many minutes without flushing any
# SSE bytes to the HTTP response. With the old flat `timeout=600.0`,
# httpx's *read* timeout (the max gap between received bytes) fired at
# 600s, aborted the stream, and the UI rendered a bare "No response"
# because no assistant tokens had arrived yet. Raise the default and make
# it tunable via env. A separate, short connect timeout still fails fast
# when the backend is actually down rather than merely slow.
CHAT_TIMEOUT_S = _env_num("GHOST_CHAT_TIMEOUT", 1800.0)  # 30 min
CHAT_CONNECT_TIMEOUT_S = _env_num("GHOST_CHAT_CONNECT_TIMEOUT", 10.0)

# Per-send ceiling for websocket log broadcasts. A stalled client (lid-closed
# laptop, flaky Wi-Fi) doesn't raise on send — it back-pressures, i.e. the
# await simply never returns — so sends must be bounded or one dead peer
# freezes the whole broadcast (and, transitively, the tail pipe).
WS_SEND_TIMEOUT_S = _env_num("GHOST_WS_SEND_TIMEOUT", 2.0)

# Wall-clock bound on reading an upstream ERROR body snippet for the SSE
# error frame. httpx's read timeout is per-gap, not total, so without this
# a drip-feeding failed upstream could hold the worker for the whole chat
# window while the client's reader sat parked on an empty stream.
UPSTREAM_ERROR_SNIPPET_TIMEOUT_S = 5.0
#: SSE heartbeat (2026-09-11). A reader parked on `new_data_event` sent NO
#: bytes for the whole thinking phase of a turn (30-60s of tools, and up to
#: GHOST_CHAT_TIMEOUT), so any idle timeout between the browser and uvicorn
#: (Tailscale serve, a corporate proxy, an iOS radio sleeping) cut a stream
#: that was perfectly healthy — and the client's only recovery was three
#: blind 1s resume attempts. A comment frame every SSE_PING_S keeps the
#: connection provably alive; SSE parsers skip comment lines by contract
#: (the agent's own ": processing request..." already rides this path).
SSE_PING_S = _env_num("GHOST_SSE_PING_S", 15.0)


def _chat_timeout() -> "httpx.Timeout":
    """httpx Timeout for chat proxying: fail fast on connect, but allow a
    long read/write/pool window so a slow-but-alive agent turn isn't cut
    mid-flight. Passing the positional default sets read/write/pool to
    CHAT_TIMEOUT_S while `connect` is overridden explicitly."""
    return httpx.Timeout(CHAT_TIMEOUT_S, connect=CHAT_CONNECT_TIMEOUT_S)


def _proxy_timeout(total: float) -> "httpx.Timeout":
    """Timeout for the short-lived proxies (upload/download/save/load/voice):
    bounded total, fast connect failure."""
    return httpx.Timeout(total, connect=CHAT_CONNECT_TIMEOUT_S)


# ── credential redaction in access logs ────────────────────────────────────
# uvicorn's access logger records the full request line, INCLUDING the query
# string. The interface authenticates the page load, the manifest and the
# WebSocket upgrade by `?key=` (a browser cannot set a header on a top-level
# navigation), so every one of those requests wrote the 64-char master key
# into a logfile. Measured on 2026-08-29: 44 occurrences in
# `~/Data/AI/Logs/ghost-client.err`, 39 in `.log`, both 0644 and neither
# rotated — while `~/Data/AI/.ghost_api_key` is correctly 0600.
#
# Installed at import so it covers the uvicorn CLI path too (the launcher
# starts this module with `uvicorn server:app`, which never reads a
# log_config from here).
import logging as _logging
import re as _re
from urllib.parse import unquote_plus as _unquote_plus

# ⚠ KEPT IN STEP WITH `src/ghost_agent/distill/redact.py`'s `url_query_secret`
# rule and `src/ghost_agent/main.py`'s `_RedactAccessLog`. This server runs
# as a plain module with `cwd=interface/` and cannot import `ghost_agent`, so
# the logic is duplicated — `tests/test_http_surface_hardening_4dw.py` pins
# the three against one shared corpus so they cannot drift.
#
# The first version listed only `key|token|api_key|secret`, so `password`,
# `apikey`, `access_token`, `auth` and `sig` were all written verbatim; and
# it matched the name LITERALLY, so `?%6bey=` — which Starlette decodes and
# happily authenticates — went straight through.
_QS_SECRET_NAMES = frozenset({
    "key", "apikey", "api_key", "accesskey", "access_key",
    "token", "accesstoken", "access_token", "auth", "authorization",
    "secret", "password", "passwd", "pwd", "sig", "signature", "session",
    "sessionid", "session_id", "credential", "credentials",
})
_QS_PARAM_RE = _re.compile(r"([?&])([^=&\s\"'<>\]}]+)=([^&\s\"'<>\]},;]*)")


def _redact_qs(text: str) -> str:
    def _one(m):
        raw_name = m.group(2)
        try:
            name = _unquote_plus(raw_name).strip().lower().replace("-", "_")
        except Exception:  # noqa: BLE001
            name = raw_name.lower()
        if name in _QS_SECRET_NAMES or name.replace("_", "") in _QS_SECRET_NAMES:
            return f"{m.group(1)}{raw_name}=<REDACTED>"
        return m.group(0)
    return _QS_PARAM_RE.sub(_one, text)


class _RedactSecretsInAccessLog(_logging.Filter):
    """Scrub credential-bearing query parameters from an access record.

    ⚠ `record.args` may be a DICT — `logging` allows
    `log("%(path)s", {"path": ...})` for named-field formatting. The first
    version iterated `record.args` unconditionally, which yields the KEYS of
    a dict and reassigned them as a tuple: the record then raised
    `TypeError: format requires a mapping` at emit time and the line was
    lost entirely. The `try/except` here cannot help with that — the
    corruption happens before anything raises — so the type is checked.
    """

    def filter(self, record):
        try:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    _redact_qs(a) if isinstance(a, str) else a
                    for a in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: (_redact_qs(v) if isinstance(v, str) else v)
                               for k, v in record.args.items()}
            if isinstance(record.msg, str):
                record.msg = _redact_qs(record.msg)
        except Exception:  # noqa: BLE001 — logging must never raise
            pass
        return True


for _ln in ("uvicorn.access", "uvicorn.error", "uvicorn"):
    _lg = _logging.getLogger(_ln)
    if not any(isinstance(f, _RedactSecretsInAccessLog) for f in _lg.filters):
        _lg.addFilter(_RedactSecretsInAccessLog())


_KEY_GATE_DETAIL = "Missing or invalid X-Ghost-Key header."


def _key_matches(supplied) -> bool:
    """THE check of a supplied master key: constant-time, on bytes (a non-ASCII value cannot raise).
    Raw header bytes are read as latin-1, the way Starlette hands a header to a route."""
    if not supplied:
        return False
    if isinstance(supplied, (bytes, bytearray)):
        supplied = bytes(supplied).decode("latin-1")
    return secrets.compare_digest(str(supplied).encode("utf-8"), GHOST_API_KEY.encode("utf-8"))


#: What the page cookie's value is derived from. A browser sends a cookie to EVERY port of its host, so the
#: cookie set by :8080 also reaches the sandbox services on the same host: it must not be the master key.
_PAGE_COOKIE_CONTEXT = b"ghost-ui-page-cookie-v1"


def _page_cookie_token() -> str:
    """The page cookie's value: an HMAC of a fixed label under the key.

    What it opens, exactly: the two page documents (`/`, `/dash`) WITHOUT the key in them (see
    `_keyed_page`: the shell, the face-form name and nothing else of the owner's), and
    `GET /api/push/vapid` (the public VAPID key and an on/off flag). It is not the key: no other
    route, the manifest and the websocket included, takes it, here or on the agent."""
    return hmac.new(GHOST_API_KEY.encode("utf-8"), _PAGE_COOKIE_CONTEXT, hashlib.sha256).hexdigest()


def _page_token_matches(supplied) -> bool:
    if not supplied:
        return False
    return secrets.compare_digest(str(supplied).encode("utf-8"), _page_cookie_token().encode("utf-8"))


def _header_or_page_cookie_ok(request) -> bool:
    """The header, or the page cookie's derived token (never the raw key in a cookie)."""
    return (_key_matches(request.headers.get("x-ghost-key"))
            or _page_token_matches(request.cookies.get(_PAGE_COOKIE)))


async def verify_interface_key(x_ghost_key: str | None = Header(default=None)) -> None:
    """Auth dependency for the interface's API routes: the same `X-Ghost-Key` header the agent's API takes.
    `ApiKeyGateMiddleware` runs the same check before the body is read; this stays as the per-route rule."""
    if not _key_matches(x_ghost_key):
        raise HTTPException(status_code=401, detail=_KEY_GATE_DETAIL)


async def verify_interface_key_or_page_cookie(request: Request,
                                              x_ghost_key: str | None = Header(default=None)) -> None:
    """Header OR the page cookie — for ONE read-only route (2026-09-11).

    The service worker's `pushsubscriptionchange` handler runs with no page
    open and holds no API key; it needs the PUBLIC VAPID key to re-subscribe.
    `/api/push/vapid` returns nothing but that public key and an on/off flag
    — data every subscription already carries — so accepting the HttpOnly,
    SameSite=Lax page cookie there widens nothing. Every state-changing
    route keeps the header-only rule (the cookie must never authorise a
    write: see the note above _PAGE_COOKIE).

    Only the DERIVED token is taken here. A cookie from before it, which still holds the raw key, gets
    401 on this route until one page load has replaced it (`_keyed_page` does): left so on purpose, the
    raw key in a cookie is what the token exists to retire, and the worker retries on its next event.
    """
    if not _header_or_page_cookie_ok(request):
        raise HTTPException(status_code=401, detail=_KEY_GATE_DETAIL)


def _sse_error_frame(message: str, err_type: str) -> bytes:
    """SSE-shaped error frame the UI understands. One helper for ALL the
    terminal markers (buffer-cap, eviction, upstream failure) so the copies
    can't drift apart — the inline duplicates used to be patched one at a
    time."""
    payload = json.dumps({"error": {"message": message, "type": err_type}})
    return b"event: error\ndata: " + payload.encode("utf-8") + b"\n\n"


def _upstream_error_frame(msg: str) -> bytes:
    """SSE error frame for an upstream chat failure."""
    return _sse_error_frame(str(msg)[:400], "UpstreamError")


async def _buffer_error_body(resp, *, limit: int = 4096,
                            total_timeout_s: float = 5.0) -> None:
    """Buffer a failed STREAMED response's body so `_upstream_failure` can
    quote it, with a size AND a total wall-clock bound.

    Mirrors `_read_snippet` in the chat worker, which is bounded because
    httpx's read timeout is per-GAP: without a total bound, reading an error
    body can block for the whole proxy timeout per chunk (R4 lens A)."""
    chunks, got = [], 0

    async def _pull():
        nonlocal got
        async for chunk in resp.aiter_bytes():
            chunks.append(chunk)
            got += len(chunk)
            if got >= limit:
                return          # ⚠ RETURN, not break: a `break` leaves the
                                # generator suspended rather than finished,
                                # and the size bound then can't be told from
                                # the `[:limit]` slice below.
    try:
        await asyncio.wait_for(_pull(), timeout=total_timeout_s)
    except Exception:  # noqa: BLE001 — a missing body is not a new failure
        pass
    finally:
        # ⚠ IN THE `finally`, and this is the whole point. The assignment used
        # to sit inside the `try` AFTER the await, so it was skipped by the
        # very timeout this function exists to impose — and by a peer reset
        # mid-body. The complete error body could arrive in the first chunk
        # and still be thrown away, leaving `_upstream_failure` with nothing
        # but "upstream returned HTTP N": the causeless message this whole
        # helper family was written to eliminate (R5 lens A). `_read_snippet`
        # in the chat worker — which the docstring above says this mirrors —
        # decodes OUTSIDE its try for exactly this reason.
        if chunks:
            resp._content = b"".join(chunks)[:limit]   # what .text decodes


def _agent_away(exc: BaseException) -> str:
    """The sentence for a connection to the agent that failed; "" for any other error. The library's own words
    ("All connection attempts failed") reached the chat at every restart of the agent (§5BJ)."""
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        return "The agent is unreachable; it may be restarting. Try again in a moment."
    if isinstance(exc, (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)):
        return "The connection to the agent was lost before it finished answering."
    return ""


def _upstream_failure(label: str, exc: Exception, *, agent: bool = True) -> JSONResponse:
    """One place that turns an upstream exception into a client response.

    Two defects this closes, both found live (R2 lens A):

    * **A 4xx became a 502.** `raise_for_status()` inside a blanket
      `except Exception` collapsed every upstream status into 502 and threw
      the upstream BODY away — so "unsupported file type: .exe" reached the
      operator as `Upload proxy error: Client error '422 Unprocessable
      Entity' for url '…'`, and a permanent 404 was delivered as a
      RETRYABLE 502. `_proxy_agent_api` already did this correctly; the
      file-shaped proxies never got the same treatment.
    * **An empty diagnosis.** `str(e)` is "" for httpx's whole timeout
      family, which produced 16 causeless `… proxy error:` lines in the live
      log — one of them a dropped human feedback label.
    """
    away = _agent_away(exc) if agent else ""      # the speech routes ask another host
    if away:
        logger.error("%s: %s: %s", label, type(exc).__name__, exc)
        return _err_json(502, away)
    detail = str(exc) or type(exc).__name__
    status = 502
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", 0) >= 400:
        status = resp.status_code
        body = ""
        try:
            body = (resp.text or "")[:_UPSTREAM_BODY_READ]
        except Exception:  # noqa: BLE001 — an UNREAD streamed body
            # `raise_for_status()` on a `stream=True` response leaves the body
            # unread, and `.text` then raises ResponseNotRead — so the two
            # streamed proxies (workspace save, download) fell back to
            # "upstream returned HTTP 404", the exact causeless message this
            # helper was written to remove (R3 lens A). Read it here; callers
            # that `aclose()` in their except must do so AFTER this.
            # A sync `resp.read()` here is DEAD CODE — on an async stream it
            # raises "Attempted to call a sync iterator on an async stream"
            # and lands right back in this handler, which is the same no-op
            # class R3 had just removed elsewhere (R4 lens A). The working
            # half is `_buffer_error_body` in the streamed proxies, so by the
            # time we get here the body is buffered or genuinely gone.
            body = ""
        detail = _upstream_sentence(body)[:400] or f"upstream returned HTTP {status}"
    logger.error("%s: %s", label, detail)
    return _err_json(status, f"{label}: {detail}")


def _upstream_sentence(body: str) -> str:
    """The agent's error as a sentence: `{"detail": "File not found"}` reached the page as
    `Download proxy error: {"detail":"File not found"}` (§4XY). Anything else stays as it is."""
    try:
        d = json.loads(body)
    except (ValueError, TypeError, RecursionError):
        return body
    said = _said(d) if isinstance(d, dict) else ""
    return said[:400] if said else body


#: the whole error is read before it is cut: a body cut at 400 characters no longer parsed, and went out as JSON
_UPSTREAM_BODY_READ = 65536


def _said(v, depth: int = 0) -> str:
    """The sentence inside an error value: a string; a dict's detail/error/message/msg; a validation list's entries
    (`field: message`, the first three)."""
    if isinstance(v, str):
        return v.strip()
    if depth > 3:
        return ""
    if isinstance(v, dict):
        for k in ("detail", "error", "message", "msg"):
            if k in v:
                s = _said(v[k], depth + 1)
                if s:
                    loc = v.get("loc") if k == "msg" else None
                    where = ".".join(str(x) for x in loc if x not in ("body", "query")) if isinstance(loc, list) else ""
                    return f"{where}: {s}" if where else s
        return ""
    if isinstance(v, list):
        return "; ".join(s for s in (_said(x, depth + 1) for x in v[:3]) if s)
    return ""


def _err_json(status: int, msg: str) -> JSONResponse:
    """Helper to return a proper HTTP error code + body. Replaces the
    previous pattern of returning 200 with `{"error": "..."}` which broke
    every client-side retry/backoff loop."""
    return JSONResponse({"error": msg}, status_code=status)


class _JSONBodyError(HTTPException):
    """Malformed-JSON client error rendered in the interface's standard
    {"error": ...} shape (see the app-level handler below) instead of
    FastAPI's default {"detail": ...} — the bundled client (app.js) only
    reads `.error`, so a detail-shaped 400 showed a generic "HTTP 400"."""


async def _json_body_error_handler(request: Request, exc: "_JSONBodyError"):
    return _err_json(exc.status_code, exc.detail)


async def _parse_json_body(request: Request):
    """Parse a JSON request body, mapping malformed JSON to a 400.

    Previously a garbage body raised out of `request.json()` into the
    handler's generic except and surfaced as a 502 "upstream error" — which
    sent client retry/backoff loops chasing a request that can never
    succeed. Size is enforced upstream by BodySizeLimitMiddleware, so this
    only has to classify, not cap."""
    try:
        body = await request.json()
        # what is parsed here is sent on to the agent: it must encode again. A lone surrogate
        # (a string cut inside an emoji) parsed, then failed in the HTTP client, and the answer
        # was a 502 "agent failure" for a request the agent never saw. NaN and Infinity likewise.
        json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return body
    except (ValueError, UnicodeError, RecursionError):
        # json.JSONDecodeError subclasses ValueError; RecursionError: a body nested too deep
        # (a bare 500, or a 502 with interpreter text)
        raise _JSONBodyError(status_code=400, detail="Request body is not valid JSON")


async def _form_error_handler(request: Request, exc):
    """A missing or non-file part of an upload: this server's 400 shape, which the pages read,
    not the framework's 422 list."""
    return _err_json(400, "The request is missing a part or carries one of the wrong kind")

# Parse arguments.
# NB: in the production deployment this module is loaded BY UVICORN
# (`uvicorn server:app …`), so sys.argv belongs to uvicorn and --agent-log
# can never actually arrive here — the env var is the real override. The
# old default was ALSO wrong (`~/AI/…`, missing `Data/`), so
# the live-log tail followed a nonexistent file and the UI's log stream
# (face pulses, planner monologue) was silently dead in prod.
_DEFAULT_AGENT_LOG = os.environ.get(
    "GHOST_AGENT_LOG", os.path.expanduser("~/Data/AI/Logs/ghost-agent.log"))   # §5AL: the home of whoever runs it
parser = argparse.ArgumentParser(description="Ghost Interface Server")
parser.add_argument("--agent-log", default=_DEFAULT_AGENT_LOG, help="Path to the agent log file")
args, unknown = parser.parse_known_args()
AGENT_LOG_PATH = args.agent_log

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GhostInterface")
# One line per call to the agent (a page and the push poller ask several times a minute) was 96 % of
# ghost-client.err, which launchd holds open and nothing rotates. As the Slack bot does (§5BJ).
for _noisy in ("httpx", "httpcore"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# Strong references to the startup background tasks. The event loop holds
# only WEAK references to tasks — an unreferenced create_task() result can
# be garbage-collected mid-flight (documented asyncio footgun), silently
# killing the log stream or the janitor (whose death would let
# active_chat_tasks grow unbounded again).
_BACKGROUND_TASKS: "list[asyncio.Task]" = []


@asynccontextmanager
async def _lifespan(_app: "FastAPI"):
    """Startup/shutdown lifecycle (replaces the deprecated @app.on_event
    handlers): spawn the log streamer + janitor holding hard references,
    and tear both down — plus the shared httpx client — on shutdown."""
    global SHARED_HTTP_CLIENT
    _BACKGROUND_TASKS.append(asyncio.create_task(log_streamer()))
    _BACKGROUND_TASKS.append(asyncio.create_task(_active_chat_tasks_janitor()))
    _BACKGROUND_TASKS.append(asyncio.create_task(_notify_push_poller()))
    _BACKGROUND_TASKS.append(asyncio.create_task(_tls_expiry_watch()))
    try:
        yield
    finally:
        for _task in _BACKGROUND_TASKS:
            _task.cancel()
        await asyncio.gather(*_BACKGROUND_TASKS, return_exceptions=True)
        _BACKGROUND_TASKS.clear()
        # ⚠ IN-FLIGHT CHAT WORKERS FIRST. They live only in
        # `active_chat_tasks[tid]["background_task"]` and were never
        # cancelled: `SHARED_HTTP_CLIENT.aclose()` below then ran underneath
        # them, and their `finally` scheduled a reply-ready push AFTER
        # `_push_probe_tasks.clear()` — producing the exact "Task was
        # destroyed but it is pending" this block says it prevents. Ordering
        # matters: workers, then the probes they spawn, then the client
        # (R3 lens A).
        # ⚠ Only genuine, still-pending tasks from THIS loop. A task left
        # behind by an earlier request (or, in tests, by another module) may
        # belong to a loop that is already closed, and `cancel()` on it
        # raises RuntimeError("Event loop is closed") straight out of
        # shutdown — a teardown fix that breaks teardown (found by the full
        # suite: the test passed alone and failed after its neighbours ran).
        _loop = asyncio.get_running_loop()
        _workers = []
        for _t in list(active_chat_tasks.values()):
            _bg = _t.get("background_task")
            if _bg is None or not isinstance(_bg, asyncio.Task) or _bg.done():
                continue
            # ⚠ ACTUALLY CHECK THE LOOP. The previous version claimed to and
            # did not: it relied on `cancel()` raising for a CLOSED foreign
            # loop, which leaves the open-foreign-loop case — where cancel()
            # succeeds and then `asyncio.gather` raises "attached to a
            # different loop" at attach time, so `return_exceptions=True`
            # cannot catch it. Two concurrently-live TestClients reproduce it
            # (R4 lens A). Same teardown-fix-breaks-teardown class, one loop
            # state along.
            try:
                if _bg.get_loop() is not _loop:
                    continue
                _bg.cancel()
            except RuntimeError:
                continue     # its loop is gone; nothing to await
            _workers.append(_bg)
        if _workers:
            await asyncio.gather(*_workers, return_exceptions=True)
        # Pending reply-push probes (12s grace sleeps) must not outlive
        # the loop — "Task was destroyed but it is pending" otherwise.
        for _task in list(_push_probe_tasks):
            _task.cancel()
        await asyncio.gather(*_push_probe_tasks, return_exceptions=True)
        _push_probe_tasks.clear()
        if SHARED_HTTP_CLIENT is not None and not SHARED_HTTP_CLIENT.is_closed:
            try:
                await SHARED_HTTP_CLIENT.aclose()
            except Exception:
                pass


# ⚠ Interactive docs OFF, schema AUTHENTICATED. FastAPI publishes `/docs`,
# `/redoc` and `/openapi.json` to anyone who can open the port by default —
# a complete map of this server's routes, including the proxy allowlist,
# the workspace endpoints and the push subscription surface. Auth on the
# routes is not a reason to publish the map. The UIs are dropped rather
# than gated because Swagger's own XHR for the schema carries no `?key=`,
# so a gated UI could never load. (§4DW)
app = FastAPI(lifespan=_lifespan, docs_url=None, redoc_url=None,
              openapi_url=None)
app.add_exception_handler(_JSONBodyError, _json_body_error_handler)
from fastapi.exceptions import RequestValidationError as _RequestValidationError  # noqa: E402
app.add_exception_handler(_RequestValidationError, _form_error_handler)

# Shared module-level httpx client. Without this every chat request created
# a fresh AsyncClient (no connection reuse), which exhausts ephemeral ports
# under load. The client is closed in the lifespan shutdown path.
SHARED_HTTP_CLIENT: "httpx.AsyncClient | None" = None

def _get_http_client() -> httpx.AsyncClient:
    global SHARED_HTTP_CLIENT
    if SHARED_HTTP_CLIENT is None or SHARED_HTTP_CLIENT.is_closed:
        SHARED_HTTP_CLIENT = httpx.AsyncClient(timeout=_chat_timeout())
    return SHARED_HTTP_CLIENT

# Mount static files (2026-09-11: with a caching policy).
#
# A bare `StaticFiles` mount emits ETag + Last-Modified and NO Cache-Control,
# so every browser applied its own heuristic freshness — the hand-maintained
# `?v=` strings were the only deliberate cache control the project had, and
# a cold phone load re-validated ~4 MB of vendor script one asset at a time.
# Now: an asset fetched WITH a `?v=` query is immutable for a year (the
# version IS the content key; a bump is a new URL), one fetched without it
# must revalidate every time (still cheap: ETag → 304).
STATIC_IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable"
STATIC_REVALIDATE_CACHE_CONTROL = "public, max-age=0, must-revalidate"


def _is_dash_asset(path: str) -> bool:
    return "/dash/" in str(path or "").replace("\\", "/").lower()      # macOS serves /static/DASH/ too


class VersionedStaticFiles(StaticFiles):
    """StaticFiles that states a Cache-Control policy keyed on `?v=`."""

    def file_response(self, full_path, stat_result, scope, status_code: int = 200):
        response = super().file_response(full_path, stat_result, scope, status_code)
        qs = scope.get("query_string", b"")
        if isinstance(qs, bytes):
            qs = qs.decode("latin-1", errors="replace")
        versioned = any(part.startswith("v=") and len(part) > 2
                        for part in qs.split("&"))
        # §4XY: the dashboard's files are never "immutable". Its modules import each other by
        # `?v=`, so one forgotten bump (or a bump in the wrong file) pinned old code for a year;
        # an ETag round trip per file costs nothing on this network.
        if _is_dash_asset(scope.get("path", "")):
            versioned = False
        response.headers["Cache-Control"] = (
            STATIC_IMMUTABLE_CACHE_CONTROL if versioned else STATIC_REVALIDATE_CACHE_CONTROL)
        if str(response.headers.get("content-type", "")).startswith("text/html"):
            # the static copy of a page is not to be framed either (the page routes say the same)
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "no-referrer"
        return response


static_dir = Path(__file__).parent / "static"
app.mount("/static", VersionedStaticFiles(directory=static_dir), name="static")

# Routes whose bodies are legitimately file-sized; everything else is JSON.
# NB: spelled without the "/api/" prefix so each full route string appears
# exactly once in this file — in its decorator — where the auth regression
# test (test_interface_proxies_require_auth) locates it and checks for the
# verify_interface_key dependency.
# Paths whose bodies are FILE uploads (multipart), capped at
# MAX_UPLOAD_BYTES + framing slack.
#
# ⚠ `workspace/save` is NOT one of them and was wrongly added here in R3.
# Its request body is JSON (`{chat_history: [...]}`) and its handler calls
# `request.json()` — the zip is the RESPONSE. The upload ceiling therefore
# handed a `json.loads` a ~101 MB input (measured ~2.3x peak = ~232 MB, then
# re-serialised to the agent, which has no body cap of its own). It gets its
# own, larger-than-chat-but-BOUNDED JSON ceiling instead (R4 lens A).
_UPLOAD_PATHS = {"/api/" + _suffix for _suffix in
                 ("upload", "workspace/load", "stt")}
_STREAMED_UPLOAD_PATH = "/api/" + "upload"

# A workspace save carries the whole conversation, so it legitimately needs
# more than a chat turn — but bounded, and parsed as JSON.
def _max_workspace_json_bytes() -> int:
    return _env_num("GHOST_INTERFACE_MAX_WORKSPACE_JSON_BYTES",
                    64 * 1024 * 1024, int)

_JSON_CAP_OVERRIDES = {"/api/workspace/save": _max_workspace_json_bytes}
# Multipart framing (boundaries, part headers) rides on top of the file
# bytes, so upload paths get a little slack above MAX_UPLOAD_BYTES —
# otherwise a file at exactly the cap is rejected for its envelope.
_UPLOAD_CAP_SLACK_BYTES = 1024 * 1024


class _BodyTooLarge(BaseException):
    """Raised by the middleware's counting receive when a body overflows.

    Deliberately a BaseException: it must sail through BOTH FastAPI's
    body-parsing `except Exception` (which would remap it to a generic 400)
    and the handlers' own broad `except Exception` blocks (which would
    remap it to a 502) so the middleware can convert it to a proper 413."""
    def __init__(self, cap: int):
        self.cap = cap


class BodySizeLimitMiddleware:
    """Reject oversized request bodies BEFORE any parsing happens.

    A handler-level cap alone (`_read_capped_upload`) is not enough:
    FastAPI/Starlette parses the ENTIRE multipart body (spooling it to
    disk) before the endpoint runs, and `request.json()` slurps the whole
    body into RAM — by the time a handler checks sizes, a multi-GB request
    has already been received. This middleware rejects on the declared
    Content-Length up front, and for chunked bodies that declare nothing it
    counts bytes as they arrive and aborts on overflow."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        # DELETE belongs here: `_proxy_agent_api` explicitly reads DELETE
        # bodies (`method in ("POST", "DELETE")`), so leaving it out let an
        # unbounded body be slurped into RAM on the one route the cap exists
        # to protect (R2 lens A).
        if scope["type"] != "http" or scope.get("method") not in (
                "POST", "PUT", "PATCH", "DELETE"):
            await self.app(scope, receive, send)
            return

        _path = scope.get("path")
        limit = None                # of a file, for the text a person reads
        if _path in _UPLOAD_PATHS:
            limit = MAX_UPLOAD_BYTES if _path == _STREAMED_UPLOAD_PATH else MAX_HELD_UPLOAD_BYTES
            cap = limit + _UPLOAD_CAP_SLACK_BYTES
        elif _path in _JSON_CAP_OVERRIDES:
            cap = _JSON_CAP_OVERRIDES[_path]()
        else:
            cap = MAX_JSON_BYTES

        declared = None
        for name, value in scope.get("headers") or ():
            if name == b"content-length":
                try:
                    declared = int(value)
                except (TypeError, ValueError):
                    declared = None
                break
        if declared is not None and declared > cap:
            await JSONResponse(
                {"error": _too_large(declared, limit) if limit else
                 f"Request body too large ({declared} > {cap} byte cap)"},
                status_code=413,
            )(scope, receive, send)
            return
        takes = declared if declared is not None else cap
        full = _no_room(takes) if limit else None
        if full:
            await JSONResponse({"error": full}, status_code=507)(scope, receive, send)
            return
        if limit:
            _uploads_in_flight.append(takes)

        received = 0
        response_started = False

        async def counting_receive():
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body") or b"")
                if received > cap:
                    raise _BodyTooLarge(cap)
            return message

        async def tracking_send(message):
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _BodyTooLarge as exc:
            # A clean 413 is only possible if the app hasn't started
            # responding; otherwise re-raise and let the connection drop
            # (the alternative is a corrupt half-response).
            if response_started:
                raise
            await JSONResponse(
                {"error": _too_large(0, limit) if limit else f"Request body too large (> {exc.cap} byte cap)"},
                status_code=413,
            )(scope, receive, send)
        finally:
            if limit:
                _uploads_in_flight.remove(takes)


# NB: middleware added LAST wraps the others, so adding the body limit
# BEFORE CORS keeps CORS outermost — its headers still decorate 413s.
app.add_middleware(BodySizeLimitMiddleware)


#: (method, path) that the page cookie's token may open instead of the header (read-only, see
#: `verify_interface_key_or_page_cookie`).
_COOKIE_OR_KEY_ROUTES = frozenset({("GET", "/api/push/vapid")})


def _path_needs_key(path: str) -> bool:
    return path.startswith("/api/") or path == "/openapi.json"


#: the agent's probe request-id prefix (`utils.logging.PROBE_REQUEST_PREFIX`; a test pins them equal)
PROBE_REQUEST_PREFIX = "probe-"


def _mark(headers, name: str) -> str:
    """One caller mark, stripped. A request's headers find it in any case; a plain dict (a caller in
    this file, a test) is asked for the name as written and in lower case."""
    v = headers.get(name)
    if v is None:
        v = headers.get(name.lower())
    return str(v or "").strip()


def _is_probe(headers) -> bool:
    """The probe mark, as the agent reads it (`api/callers.py`): `X-Ghost-Origin: probe`, or a request id
    the client itself named `probe-…`."""
    return (_mark(headers, "X-Ghost-Origin").lower() == "probe"
            or _mark(headers, "X-Request-ID").startswith(PROBE_REQUEST_PREFIX))


def _caller_kind(headers) -> str:
    """Who a keyed request says it is: "member" | "probe" | "owner". The agent's rule (`caller_kind`):
    an `X-Ghost-Requester` that is not the word `owner` is a member, and a member before a probe. The
    marks only ever lower what the sender may do."""
    who = _mark(headers, "X-Ghost-Requester").lower()
    if who and who != "owner":
        return "member"
    return "probe" if _is_probe(headers) else "owner"


# ── who may call what this server answers ITSELF ───────────────────────
# A route that goes on to the agent carries the caller's marks there (`_agent_headers`) and the agent's
# own table decides. The routes below never reach the agent, so the marks were read by nobody: a request
# marked `member` read the owner's reply stream, acked it, and subscribed a device to the owner's pushes.
_TO_THE_AGENT = "agent"          # forwarded with the marks: the agent's gate decides
_OWNER_ONLY = "owner"            # the owner's own state: no member, no probe
_PROBE_TOO = "probe"             # no member; a probe may (it reads nothing of the owner's)
_PROBE_OWN_TASK = "own_task"     # no member; a probe only for a chat task a probe started

#: (method, route path) → rule, for EVERY keyed route. A route with no row is refused to a member and to
#: a probe; `tests/test_interface_review_r1_callers.py` walks the app and fails when a row is missing.
# NB: spelled without the "/api/" prefix, like `_UPLOAD_PATHS`: each full route string appears once in
# this file, in its decorator, where the auth regression tests look for it.
_CALLER_RULES = {(_m, _p if _p.startswith("/") else "/api/" + _p): _rule for (_m, _p), _rule in {
    ("GET", "ui/prefs"): _PROBE_TOO,              # the face form's name, which the page carries anyway
    ("POST", "ui/prefs"): _OWNER_ONLY,
    ("POST", "chat"): _TO_THE_AGENT,
    ("GET", "chat/resume/{task_id}"): _PROBE_OWN_TASK,
    ("POST", "chat/ack/{task_id}"): _PROBE_OWN_TASK,
    ("GET", "chat/task/{task_id}/state"): _PROBE_OWN_TASK,
    ("POST", "chat/cancel/{task_id}"): _PROBE_OWN_TASK,
    ("GET", "push/vapid"): _PROBE_TOO,            # a public key
    ("POST", "push/subscribe"): _OWNER_ONLY,
    ("POST", "push/unsubscribe"): _OWNER_ONLY,
    ("GET", "/openapi.json"): _PROBE_TOO,
    ("POST", "stt"): _PROBE_TOO,                  # the voice nodes: nothing of the owner's is read
    ("POST", "tts"): _PROBE_TOO,
    ("GET", "interface/health"): _PROBE_TOO,
    ("POST", "workspace/save"): _TO_THE_AGENT,
    ("POST", "workspace/load"): _TO_THE_AGENT,
    ("POST", "upload"): _TO_THE_AGENT,
    ("GET", "download/{filename:path}"): _TO_THE_AGENT,
    ("GET", "health"): _TO_THE_AGENT,
    ("GET", "sessions"): _TO_THE_AGENT,
    ("POST", "sessions"): _TO_THE_AGENT,
    ("GET", "sessions/{session_id}"): _TO_THE_AGENT,
    ("DELETE", "sessions/{session_id}"): _TO_THE_AGENT,
    ("GET", "turns"): _TO_THE_AGENT,
    ("POST", "turn/cancel"): _TO_THE_AGENT,
    ("POST", "turn/inbox"): _TO_THE_AGENT,
    ("POST", "turn/inbox/leftovers"): _TO_THE_AGENT,
    ("POST", "turn/interrupt"): _TO_THE_AGENT,
    ("GET", "notifications/pending"): _TO_THE_AGENT,
    ("POST", "notifications/ack"): _TO_THE_AGENT,
    ("POST", "memory/correct"): _TO_THE_AGENT,
    ("POST", "memory/delete"): _TO_THE_AGENT,
    ("POST", "feedback"): _TO_THE_AGENT,
}.items()}


def _caller_refusal(scope) -> "str | None":
    """Why this keyed request's caller may not use the route it asks for; None when it may. Decided from
    the request line and headers alone, like the key."""
    kind = _caller_kind(_Headers(scope=scope))
    if kind == "owner":
        return None
    method = str(scope.get("method") or "").upper()
    for route in app.router.routes:
        if not getattr(route, "methods", None):
            continue
        match, child = route.matches(scope)
        if match is _Match.FULL:
            break
    else:
        return None                              # no such route or method: the router's own 404 / 405
    rule = _CALLER_RULES.get(("GET" if method == "HEAD" else method, route.path))
    if rule == _TO_THE_AGENT:
        return None
    if kind == "member":
        return "This route is not open to a request marked as a member's."
    if rule == _PROBE_TOO:
        return None
    if rule == _PROBE_OWN_TASK:
        task = active_chat_tasks.get(str((child.get("path_params") or {}).get("task_id") or ""))
        if task is None or task.get("probe"):
            return None                          # no such task is the route's own answer
        return "This task is not a probe's: a request marked as a probe may not read or change it."
    return "This route is not open to a request marked as a probe."


class ApiKeyGateMiddleware:
    """The key check for every `/api/*` path, BEFORE the body is received.

    A route dependency runs after FastAPI has read and parsed the body, so a caller without the key had a
    whole multipart upload spooled and parsed before the 401. Here nothing is read: the answer is made from
    the request line and headers alone. The per-route dependencies stay."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not _path_needs_key(scope.get("path") or ""):
            await self.app(scope, receive, send)
            return
        method = str(scope.get("method") or "").upper()
        supplied, preflight = None, False
        for name, value in scope.get("headers") or ():
            if name == b"x-ghost-key" and supplied is None:
                supplied = value
            elif name == b"access-control-request-method":
                preflight = True
        allowed = (
            (method == "OPTIONS" and preflight)          # a CORS preflight carries no credentials by design
            or _key_matches(supplied)
            or ((method, scope.get("path")) in _COOKIE_OR_KEY_ROUTES
                and _header_or_page_cookie_ok(Request(scope))))
        if not allowed:
            await JSONResponse({"detail": _KEY_GATE_DETAIL}, status_code=401)(scope, receive, send)
            return
        if not (method == "OPTIONS" and preflight):
            refused = _caller_refusal(scope)
            if refused:
                await _err_json(403, refused)(scope, receive, send)
                return
        await self.app(scope, receive, send)


# Outside the body limit (a caller without the key gets 401, not a 413 about its body), inside CORS.
app.add_middleware(ApiKeyGateMiddleware)

# CORS for development.
# `allow_origins=["*"]` + `allow_credentials=True` is forbidden by the CORS
# spec (browsers reject it). Auth here flows via the `X-Ghost-Key` header,
# not cookies, so credentials=False is the right setting.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Response compression (2026-09-11). Measured on the shipped bundle:
# 3.98 MB → 1.19 MB (app.js 213K→65K, style.css 79K→18K, the vendored
# mermaid 3.2 MB→966K). Starlette's GZipMiddleware excludes
# `text/event-stream` by default (DEFAULT_EXCLUDED_CONTENT_TYPES), so the
# chat stream, whose per-chunk delivery a compressor would buffer, is left
# alone — pinned in tests/test_interface_batch2_2026_09_11.py rather than
# trusted. Outermost on purpose: it only rewrites response bodies.
GZIP_MINIMUM_SIZE = 1024
app.add_middleware(GZipMiddleware, minimum_size=GZIP_MINIMUM_SIZE)

# Global set of connected websockets
connected_websockets = set()

async def log_streamer():
    """Reads agent logs and broadcasts them to connected clients.

    Wrapped in a restart loop: if the tail subprocess ever EXITS (killed,
    binary error, resource pressure), `readline()` returns b'' and the old
    version just returned — the live log stream stayed dead until the whole
    interface server was restarted. Now it logs and respawns with backoff.
    """
    while True:
        try:
            await _log_streamer_once()
            logger.warning(
                "log tail for %s exited — restarting in 5s", AGENT_LOG_PATH)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("log streamer error (%s) — restarting in 5s", e)
        await asyncio.sleep(5)


#: §4PR: readline's 64 KiB default killed the tail on one long line (and the
#: restart's `-n 10` replayed it into the same failure); a raised limit left
#: the line's tail as a separate "line" after the error (r2). Lines are now
#: cut here: an over-long line is DROPPED whole, and a long one is shortened
#: for the console.
_LOG_LINE_LIMIT = 1024 * 1024
_LOG_LINE_SHOWN = 16 * 1024


async def _log_lines(stream):
    """Yield complete lines (bytes, newline kept); None at EOF. A line over
    `_LOG_LINE_LIMIT` is skipped whole — never split into fragments."""
    buf = bytearray()
    dropping = False
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            if buf and not dropping:
                yield bytes(buf)
            yield None
            return
        buf += chunk
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                if len(buf) > _LOG_LINE_LIMIT:
                    if not dropping:
                        logger.warning("live log: skipped a line over %d bytes", _LOG_LINE_LIMIT)
                    dropping = True
                    buf.clear()
                break
            line, buf = bytes(buf[:nl + 1]), buf[nl + 1:]
            if dropping:
                dropping = False          # the rest of the over-long line
                continue
            if len(line) > _LOG_LINE_LIMIT:
                logger.warning("live log: skipped a line over %d bytes", _LOG_LINE_LIMIT)
                continue
            yield line


async def _log_streamer_once():
    """One tail lifetime: spawn, broadcast lines until the process exits."""
    # stderr → DEVNULL: tail -F writes rotation notices ("file truncated",
    # "has appeared") to stderr, and nothing ever drains that pipe — once
    # the 64KB buffer fills, tail blocks and the live log stream freezes.
    process = await asyncio.create_subprocess_exec(
        "tail", "-n", "10", "-F", AGENT_LOG_PATH,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )

    logger.info(f"Started log streamer for {AGENT_LOG_PATH}")

    try:
        lines = _log_lines(process.stdout)
        while True:
            line = await lines.__anext__()
            if line is None:
                break
            if len(line.rstrip(b"\r\n")) > _LOG_LINE_SHOWN:   # a console line, not a dump
                line = line[:_LOG_LINE_SHOWN] + b" \xe2\x80\xa6[truncated]"

            # errors="replace": a log line with invalid UTF-8 (binary tool
            # output dumped into the log) used to raise UnicodeDecodeError
            # out of this loop — and because cleanup only ran on
            # CancelledError, every escape leaked a live tail while the
            # restart loop spawned another, 5 seconds apart, forever.
            decoded_line = line.decode('utf-8', errors='replace').strip()
            if decoded_line:
                # Detect error for reactivity
                is_error = "ERROR" in decoded_line or "Exception" in decoded_line

                message = json.dumps({
                    "type": "log",
                    "content": decoded_line,
                    "is_error": is_error
                })

                # Snapshot the set BEFORE iterating (a disconnect handler
                # mutating it mid-broadcast raised "Set changed size during
                # iteration"), and send CONCURRENTLY with a per-send
                # timeout: one stalled client (TCP backpressure never
                # raises, its send just never returns) used to freeze the
                # serial loop, stop draining the tail pipe, and wedge the
                # log stream for every other client.
                targets = []
                sends = []
                for ws in list(connected_websockets):
                    targets.append(ws)
                    sends.append(asyncio.wait_for(ws.send_text(message), WS_SEND_TIMEOUT_S))
                results = await asyncio.gather(*sends, return_exceptions=True)

                for ws, result in zip(targets, results):
                    if isinstance(result, BaseException):
                        # discard() instead of remove() — a concurrent
                        # disconnect handler may have already evicted it.
                        connected_websockets.discard(ws)
                        # Close so the endpoint's receive loop tears down
                        # too; bounded — close() on a wedged socket can
                        # itself hang.
                        try:
                            await asyncio.wait_for(ws.close(), timeout=1.0)
                        except Exception:
                            pass
    finally:
        # Reap the tail on EVERY exit path — normal EOF, cancellation, or
        # an unexpected error. Cleanup used to live only in a
        # CancelledError handler, so any other escape left the subprocess
        # running (and `process.wait()` with no timeout let a hung tail
        # block shutdown forever).
        try:
            process.terminate()
        except Exception:
            pass
        try:
            await asyncio.wait_for(process.wait(), timeout=2.0)
        except (asyncio.TimeoutError, ProcessLookupError):
            try:
                process.kill()
            except Exception:
                pass
        except asyncio.CancelledError:
            # A second cancellation can land while we're parked on the
            # wait above (uvicorn abandoning shutdown); still make sure a
            # wedged tail doesn't outlive us.
            try:
                process.kill()
            except Exception:
                pass
            raise

# Name of the cookie that carries page auth once `?key=` has been used.
# Its VALUE is a token derived from the key (`_page_cookie_token`), never the
# key: a browser sends a cookie to every port of the host, the sandbox
# services' ports included.
#
# ⚠ THIS EXISTS BECAUSE THE URL SCRUB TOOK THE KEY OUT OF THE URL.
# Before §4DW the key lived in the address bar, so a reload, a
# session-restore, a bookmark and a notification click all re-sent it. The
# scrub closed a real leak (the key reached a sandbox service's 0644 access
# log by riding the URL) but it also removed the ONLY thing that made the
# page re-openable — a Cmd-R would have landed the operator on the 401 page
# with no way back, and an installed iOS PWA has no address bar to fix it
# in. The cookie restores that, and is strictly safer than the URL it
# replaces: HttpOnly (JS cannot read it, unlike `window.GHOST_API_KEY`),
# SameSite=Lax (Strict until 2026-11-08: it broke the macOS Dock web app),
# never in a Referer, and never in an access log.
#
# It gates ONLY this page. Every state-changing endpoint still requires the
# `X-Ghost-Key` HEADER, so the cookie cannot be used for CSRF; and `/` is a
# GET whose response a cross-origin page cannot read (CORS) or frame
# (X-Frame-Options: DENY).
_PAGE_COOKIE = "ghost_ui_key"
_PAGE_COOKIE_MAX_AGE = 30 * 24 * 3600   # 30 days; rotation is the real revoke

# ⚠ NO KEY IN A PUSH PAYLOAD. This used to be `/?key=<master key>` so the
# notification click would land authenticated. A Web Push payload is
# encrypted to the SUBSCRIPTION's p256dh/auth keys, which the client
# supplies — so anyone who could plant a subscription could decrypt the
# master key straight out of the notification. The page cookie above makes a
# bare `/` open authenticated, so the key does not need to travel here.
_PUSH_CLICK_URL = "/"


def _request_is_https(request: "Request") -> bool:
    """True when the browser's connection is TLS.

    `Secure` cookies are dropped over plain HTTP, and this server is reached
    BOTH ways: over the Tailscale cert from a phone, and over
    http://127.0.0.1 locally. Setting `Secure` unconditionally would silently
    break the local case; never setting it would leak the cookie over a
    plaintext hop. So it follows the actual scheme, honouring a forwarding
    proxy's header when there is one.
    """
    fwd = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip()
    return (fwd or request.url.scheme).lower() == "https"


# ── UI preferences: the face form (2026-09-05) ─────────────────────────
#
# The face form used to persist ONLY in localStorage, which is scoped to
# one origin in one browser on one device — and Safari drops it after a
# week without a visit. So the form picked on the Mac never reached the
# phone PWA, a LAN-IP tab came up different from the Tailscale-name tab,
# and an iOS storage purge quietly reset the face to the default. The
# operator's rule is "the last face used is the default until changed":
# ONE server-side file holds it, `/` carries it into the page as a <meta>
# so the face boots straight into it (no blend from the default), and
# every pick writes it back through the keyed API (app.js). localStorage
# stays as the fallback for a browser whose save never arrived.
_UI_PREFS_FILE_ENV = "GHOST_UI_PREFS_FILE"
# Form names are matrix_graph.js identifiers (`abyssal`, `vortex`, …):
# lowercase word characters only. The value is interpolated into a <meta>
# attribute, so the charset IS the escaping — anything else is refused at
# the door, and refused again on READ so a hand-edited file cannot inject.
_FACE_FORM_RE = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_FACE_FORM_META = "ghost-face-form"


def _ui_prefs_path() -> Path:
    return Path(os.environ.get(
        _UI_PREFS_FILE_ENV, str(Path.home() / "Data/AI/.ghost_ui_prefs.json")))


def _sanitize_ui_prefs(raw) -> dict:
    """The stored/posted shape reduced to the keys and values this server
    vouches for. ONE function for both directions, so a value that cannot
    be written can never be read either."""
    out: dict = {}
    if isinstance(raw, dict):
        ff = raw.get("face_form")
        if isinstance(ff, str) and _FACE_FORM_RE.fullmatch(ff):
            out["face_form"] = ff
    return out


def _read_ui_prefs() -> dict:
    try:
        raw = json.loads(_ui_prefs_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return _sanitize_ui_prefs(raw)


def _write_ui_prefs(prefs: dict) -> None:
    path = _ui_prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(prefs, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)   # atomic: a reader sees the old file or the new one


@app.get("/api/ui/prefs", dependencies=[Depends(verify_interface_key)])
async def ui_prefs_get():
    return JSONResponse(_read_ui_prefs())


@app.post("/api/ui/prefs", dependencies=[Depends(verify_interface_key)])
async def ui_prefs_set(request: Request):
    body = await _parse_json_body(request)
    if not isinstance(body, dict):
        return _err_json(400, "Request body must be a JSON object.")
    # ONE check: every key the client sent must have come back accepted.
    # An unknown key and a malformed value are the same refusal (nothing
    # is half-applied); a separate unknown-keys branch was redundant with
    # this comparison and only differed in wording.
    accepted = _sanitize_ui_prefs(body)
    if set(accepted) != set(body):
        return _err_json(400, "Body may only set face_form, a short lowercase form name.")
    merged = {**_read_ui_prefs(), **accepted}
    try:
        _write_ui_prefs(merged)
    except OSError as e:
        return _err_json(503, "Could not save UI preferences on the server: "
                              f"{e.__class__.__name__}")
    return JSONResponse(merged)


@app.get("/")
async def get(request: Request, key: str | None = None):
    return _keyed_page(request, key, "index.html")


@app.get("/dash")
async def get_dash(request: Request, key: str | None = None):
    """The dashboard (§4XU): the second web client, same key, same API, beside the classic page."""
    return _keyed_page(request, key, "dash/index.html")


def _keyed_page(request: Request, key: str | None, page: str):
    """One of the two pages. ``page`` is one of OUR file names, never request input.

    The document carries the API key ONLY for a request that itself proves the key: `?key=`, the
    `X-Ghost-Key` header, or a cookie from before the derived token that still holds the raw key
    (replaced below). The page then keeps the key in `localStorage` (static/key.js), which belongs to this
    origin, port included.

    A request that shows only the derived cookie token gets the same page with an EMPTY key and no
    manifest link, and the page takes the key from its `localStorage`. The cookie cannot be the proof: a
    browser sends it to every port of this host, so a sandbox service that received it could ask for `/`
    and read the master key out of the document."""
    # `?key=...` is how the key ARRIVES (a browser cannot set a header on a top-level navigation); the
    # cookie set below is how the PAGE stays re-openable, so the URL can be scrubbed without making the
    # page a one-shot.
    cookie = request.cookies.get(_PAGE_COOKIE)
    if key:
        proved = _key_matches(key)          # a wrong ?key= is refused, whatever the cookie says
        allowed = proved
    else:
        proved = _key_matches(request.headers.get("x-ghost-key")) or _key_matches(cookie)
        allowed = proved or _page_token_matches(cookie)
    if not allowed:
        return HTMLResponse(
            content="<h1>401 Unauthorized</h1><p>Append <code>?key=YOUR_KEY</code> to the URL.</p>",
            status_code=401,
        )
    html = (static_dir / page).read_text()
    # The key as a global, which static/key.js (the ONE place the pages read it) stores in localStorage;
    # empty for a cookie-only request, and key.js then reads localStorage.
    # The manifest link is injected too (not static markup): its URL must
    # carry the key — iOS installs the PWA from the manifest's start_url,
    # and an unkeyed start_url would land the installed app on the 401
    # page. Keeping it out of index.html keeps the key out of the
    # unauthenticated /static mount. A cookie-only request gets no link: key.js adds it.
    injected = (
        f'<script>window.GHOST_API_KEY={json.dumps(GHOST_API_KEY if proved else "")};</script>\n'
        # Order matters: the key is captured into `window.GHOST_API_KEY`
        # FIRST, then the URL is scrubbed. Scrubbing before the capture
        # would leave the page unauthenticated.
        + URL_KEY_SCRUB_SCRIPT
    )
    if proved:
        injected += (f'<link rel="manifest" href="/manifest.webmanifest?key={quote(GHOST_API_KEY)}'
                     f'{"&page=dash" if page.startswith("dash/") else ""}">\n')
    # The last face picked (any browser, any device) rides in as a <meta>
    # so matrix_graph.js boots straight into it. Only when a pick has ever
    # been saved: an absent tag means "fall back to localStorage, then the
    # default" (see resolveInitialForm). The value passed _FACE_FORM_RE on
    # read, which is what makes it safe to place in an attribute unescaped.
    prefs = _read_ui_prefs()
    if "face_form" in prefs:
        injected += f'<meta name="{_FACE_FORM_META}" content="{prefs["face_form"]}">\n'
    html = html.replace("</head>", f"{injected}</head>", 1)
    # `no-cache` forces the browser to revalidate the document with the
    # server on every load instead of serving a stale copy from disk
    # cache. Without this, an edit that bumps an asset cache-buster (e.g.
    # `style.css?v=2.7`) never takes effect until the user manually hard-
    # refreshes, because the cached HTML still references the old `?v=`.
    # The document may carry the injected API key, so we also mark it
    # `private` to keep shared proxies from caching it.
    response = HTMLResponse(
        content=html,
        status_code=200,
        headers={
            "Cache-Control": "no-cache, must-revalidate, private",
            # This document may hold the master key in `window.GHOST_API_KEY`.
            # A Referer carrying `?key=` to a sandbox-hosted service is the
            # other half of the 2026-08-29 leak; `no-referrer` closes it for
            # every outbound navigation and subresource.
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
        },
    )
    # Persist page auth so the scrubbed URL is still re-openable: reload,
    # session-restore, "reopen closed tab", and the service worker's
    # `clients.openWindow("/")` on a notification click all work again.
    response.set_cookie(
        _PAGE_COOKIE,
        _page_cookie_token(),
        max_age=_PAGE_COOKIE_MAX_AGE,
        path="/",
        httponly=True,
        # Lax, not Strict (2026-11-08): a macOS Safari web app ("Add to
        # Dock") opens its start URL — the SCRUBBED `/`, no key — as a
        # navigation with no initiating site, and WebKit withheld the Strict
        # cookie on it: the Dock app landed on the 401 page until a reload
        # (log: `GET /` 401 then 200 on one connection). Lax still keeps it
        # off every cross-site subresource, POST and frame; a cross-site
        # top-level GET of `/` returns a page the other site cannot read
        # (CORS) or frame (X-Frame-Options: DENY), and the cookie authorises
        # no write.
        samesite="lax",
        secure=_request_is_https(request),
    )
    return response

@app.get("/manifest.webmanifest")
async def get_manifest(key: str | None = None, page: str | None = None):
    """PWA manifest (key-gated like `/`). iOS requires a manifest for
    Add-to-Home-Screen installation, which in turn is the ONLY context
    Safari delivers web push to. start_url embeds the key so the
    installed app opens authenticated."""
    if not key or not secrets.compare_digest(
        key.encode("utf-8"), GHOST_API_KEY.encode("utf-8")
    ):
        return _err_json(401, "key required")
    manifest = {
        "name": "Ghost",
        "short_name": "Ghost",
        "description": "Ghost agent console",
        # §4XY: installed from the dashboard, the app opens the dashboard
        "start_url": f"{webpush_notify.click_page(page)}?key={quote(GHOST_API_KEY)}",
        "scope": "/",
        "display": "standalone",
        "background_color": "#05060a",
        "theme_color": "#05060a",
        "icons": [
            # No ?v= (§5AM): Safari has been seen skipping icons with a query,
            # so new artwork needs a new file name. An installed app shows its
            # OLD icon until removed and re-added — iOS snapshots it at
            # install time.
            {"src": "/static/icons/ghost-180.png", "sizes": "180x180",
             "type": "image/png"},
            {"src": "/static/icons/ghost-192.png", "sizes": "192x192",
             "type": "image/png"},
            {"src": "/static/icons/ghost-512.png", "sizes": "512x512",
             "type": "image/png"},
        ],
    }
    return JSONResponse(
        manifest,
        media_type="application/manifest+json",
        headers={"Cache-Control": "no-cache, must-revalidate, private"},
    )

#: Root-path icon aliases. Safari probes `/apple-touch-icon.png` (and the
#: -precomposed variant) at the DOCUMENT ROOT whenever the `<link>` in the
#: markup is missing or unusable — and it is unusable more often than you
#: would think: the link carries a `?v=` cache-buster, and the page itself
#: is key-gated, so an Add-to-Home-Screen pass that never sees the HTML
#: still has these to fall back on. Unauthenticated on purpose, exactly
#: like the /static mount they alias: an icon is not a secret, and gating
#: it is what produces a generated letter tile instead of the ghost.
_ICON_180 = static_dir / "icons" / "ghost-180.png"


@app.get("/apple-touch-icon.png", include_in_schema=False)
@app.get("/apple-touch-icon-precomposed.png", include_in_schema=False)
@app.get("/favicon.ico", include_in_schema=False)
async def get_root_touch_icon():
    return FileResponse(
        _ICON_180, media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"})


# ── Service worker rendering (2026-09-11) ─────────────────────────────
# sw.js carries two placeholders. The precache list is derived from the
# assets index.html and the import chain actually reference (their `?v=`
# is the version key), so a bump anywhere changes the list; the build
# stamp also folds in each shipped file's size+mtime, so an edit that
# forgot its bump STILL retires the old cache on the next activate.
_SW_ASSET_RE = re.compile(r"(?:/static/|\./)([A-Za-z0-9_./-]+\.(?:js|css|png))\?v=([0-9][0-9.]*)")
_SW_UNVERSIONED = (
    "/static/vendor/marked.min.js", "/static/vendor/purify.min.js",
    "/static/icons/icon-180.png", "/static/icons/icon-192.png",
)
_SW_SOURCE_FILES = ("index.html", "app.js", "workspace.js")


def _sw_precache_list(root: Path | None = None) -> list:
    root = root or static_dir
    urls = ["/"]
    seen = set()
    for name in _SW_SOURCE_FILES:
        try:
            text = (root / name).read_text(encoding="utf-8")
        except OSError:
            continue
        for m in _SW_ASSET_RE.finditer(text):
            u = f"/static/{m.group(1)}?v={m.group(2)}"
            if u not in seen:
                seen.add(u)
                urls.append(u)
    for u in _SW_UNVERSIONED:
        if u not in seen:
            seen.add(u)
            urls.append(u)
    return urls


def _sw_build_stamp(urls, root: Path | None = None) -> str:
    """Changes with every file the worker may keep: all of /static except the dashboard's own files, which it
    leaves to the server. Only the files on the precache list counted before, and one loaded without `?v=`
    (the vendored three.js) was answered from the old cache for ever (§5BJ)."""
    root = root or static_dir
    h = hashlib.sha256("\n".join(urls).encode("utf-8"))
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith("dash/") or path.name.startswith("."):
            continue
        try:
            if path.is_file():
                st = path.stat()
                h.update(f"\n{rel}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
        except OSError:
            continue
    return h.hexdigest()[:12]


def _render_sw(root: Path | None = None) -> str:
    root = root or static_dir
    urls = _sw_precache_list(root)
    src = (root / "sw.js").read_text(encoding="utf-8")
    return (src.replace("'__GHOST_SW_BUILD__'", json.dumps(_sw_build_stamp(urls, root)))
               .replace("__GHOST_SW_PRECACHE__", json.dumps(urls)))


@app.get("/sw.js")
async def get_sw():
    # no-cache: a stale service worker is the worst kind of stale — it
    # intercepts push events with old code for up to 24h. Revalidate on
    # every load (the file is tiny). Rendered, not served from disk: see
    # _render_sw.
    return Response(
        _render_sw(), media_type="application/javascript",
        headers={"Cache-Control": "no-cache, must-revalidate"})

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, key: str | None = None):
    # Gate the live log stream exactly like the `/` UI. The log carries tool
    # outputs and file contents; without this, ANY LAN host — or any website
    # the operator visits, since WebSockets bypass CORS (cross-site WebSocket
    # hijacking) — could connect and exfiltrate the stream. The browser client
    # passes the injected key as `?key=` (it can't set custom WS headers).
    if not key or not secrets.compare_digest(
        str(key).encode("utf-8"), GHOST_API_KEY.encode("utf-8")
    ):
        await websocket.close(code=1008)  # policy violation
        return
    await websocket.accept()
    connected_websockets.add(websocket)
    try:
        while True:
            # §4PR: a BINARY frame raised KeyError('text') out of
            # receive_text (the frame is already consumed) → an ASGI
            # traceback; the client sends nothing we read, so skip it
            try:
                await websocket.receive_text()
            except KeyError:
                continue
    except WebSocketDisconnect:
        pass
    finally:
        # discard() in a finally: ANY exit path must evict the socket —
        # catching only WebSocketDisconnect left sockets parked in the set
        # after unexpected receive errors until a later broadcast send
        # happened to fail. discard (not remove) because the broadcaster
        # may have already evicted it.
        connected_websockets.discard(websocket)

active_chat_tasks = {}
ACTIVE_TASK_TTL_SECONDS = 600  # 10 minutes
ACTIVE_TASK_HARD_CAP = 200     # absolute ceiling regardless of TTL

# Per-task cumulative buffer cap. Without a ceiling, a runaway upstream
# producer (or a client that opens a stream and never reads) lets
# `task["buffer"]` grow without bound and OOMs the interface server.
# Override via env if needed (e.g. for very large model outputs).
def _stream_cap_bytes() -> int:
    return _env_num("GHOST_INTERFACE_STREAM_CAP", 50_000_000, int)

# Global ceiling across ALL task buffers. The per-task cap alone still
# allowed ACTIVE_TASK_HARD_CAP × per-task cap (~10 GB) in the worst case.
# When the global cap is hit, the offending stream is truncated exactly
# like a per-task overflow (marker and all).
def _total_stream_cap_bytes() -> int:
    return _env_num("GHOST_INTERFACE_TOTAL_STREAM_CAP", 200_000_000, int)

def _total_buffered_bytes() -> int:
    """Bytes currently buffered across ALL chat tasks. The dict is bounded
    by ACTIVE_TASK_HARD_CAP entries, so the per-chunk sum stays cheap."""
    return sum(t.get("buffer_size", 0) for t in active_chat_tasks.values())

def _reclaim_buffered_bytes(needed: int, cap: int) -> None:
    """Evict the OLDEST done tasks' buffers until `needed` more bytes fit
    under `cap`. Done tasks keep their buffers ~10 min for resume replay;
    counting those against the global ceiling would punish brand-new
    streams (truncated on their first chunk) for memory only the janitor
    TTL would eventually free. Live tasks are never touched. Readers
    mid-replay hold the task dict by reference, so popping the entry
    cannot break them — a later resume of the evicted stream just 404s."""
    for tid, t in list(active_chat_tasks.items()):
        if _total_buffered_bytes() + needed <= cap:
            return
        if t.get("done") and t.get("buffer_size", 0) > 0:
            active_chat_tasks.pop(tid, None)

def _enforce_active_task_cap() -> None:
    """Evict down to ACTIVE_TASK_HARD_CAP. Done tasks go first; a live stream
    is never silently dropped — popping a still-running entry left its worker
    raising KeyError and its reader parked on new_data_event forever. If a
    live task must go, cancel it and wake its reader first.

    ⚠ Called at INSERT as well as from the 60s sweep. Enforcement used to be
    sweep-only, so the dict could reach any size within a sweep window
    (measured: 3000 entries). The cap bounds the DICT: its memory, and the
    per-chunk O(N) sum in `_total_buffered_bytes`.

    It does not protect the connection pool. Each LIVE entry holds an open
    `client.stream` on the shared httpx client, whose pool is 100 connections;
    the cap is 200. Past 100 live streams, every further call to the agent
    (a chat, and each short proxy call) waits for a free connection for up to
    the pool timeout (CHAT_TIMEOUT_S for a chat, the proxy's own for the rest)."""
    overflow = len(active_chat_tasks) - ACTIVE_TASK_HARD_CAP
    if overflow <= 0:
        return
    for tid, t in list(active_chat_tasks.items()):
        if overflow <= 0:
            break
        if t.get("done"):
            active_chat_tasks.pop(tid, None)
            overflow -= 1
    for tid, t in list(active_chat_tasks.items()):
        if overflow <= 0:
            break
        bg = t.get("background_task")
        if bg is not None:
            bg.cancel()
        t["error"] = t.get("error") or "evicted: active task cap exceeded"
        t["done"] = True
        ev = t.get("new_data_event")
        if ev is not None:
            ev.set()
        active_chat_tasks.pop(tid, None)
        overflow -= 1
    logger.warning("active chat tasks hit the hard cap (%d) — evicted to %d",
                   ACTIVE_TASK_HARD_CAP, len(active_chat_tasks))


def _sweep_active_chat_tasks(now: float) -> None:
    """One janitor sweep: evict done tasks past their TTL and trim the dict
    to the hard cap. Extracted from the loop so it's directly testable."""
    stale = []
    for tid, t in list(active_chat_tasks.items()):
        if t.get("done"):
            # setdefault, not `or now`: computing a fallback WITHOUT
            # storing it reset the TTL clock on every sweep, so a done
            # task that was never stamped (e.g. cancelled before its
            # worker's first step — the CancelledError lands before the
            # try/finally is even entered) NEVER expired.
            finished_at = t.setdefault("finished_at", now)
            if now - finished_at > ACTIVE_TASK_TTL_SECONDS:
                stale.append(tid)
    for tid in stale:
        active_chat_tasks.pop(tid, None)
    # Hard cap evict-oldest. Done tasks go first; a live stream is
    # never silently dropped — popping a still-running entry left
    # its worker raising KeyError and its reader parked on
    # new_data_event forever (the client connection hung). If we
    # must evict a live task, cancel it and wake its reader first.
    _enforce_active_task_cap()

async def _active_chat_tasks_janitor():
    """Background sweeper that evicts done tasks past their TTL and trims
    the dict to a hard cap. Without this `active_chat_tasks` grows
    unbounded and the interface server OOMs on long uptimes."""
    while True:
        try:
            await asyncio.sleep(60)
            _sweep_active_chat_tasks(time.time())
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.warning(f"active_chat_tasks janitor error: {type(e).__name__}: {e}")

# ── Web push (2026-08-01) ──────────────────────────────────────────────
# Reply-ready pushes for turns that finish while the phone is locked/away,
# plus the agent's notify-severity ledger events. Transport lives in
# webpush_notify.py; iOS prerequisites (installed PWA + trusted cert) are
# documented in docs/reference/interfaces/web_server.html.

def _push_ack_grace_s() -> float:
    return _env_num("GHOST_PUSH_ACK_GRACE", 12.0)

# Strong refs: an unreferenced create_task() result can be GC'd mid-run
# (same reason _BACKGROUND_TASKS exists).
_push_probe_tasks: set = set()

def _schedule_reply_push(task_id: str, user_text: str, task: "dict | None" = None) -> None:
    t = asyncio.create_task(_push_if_unacked(task_id, user_text, task))
    _push_probe_tasks.add(t)
    t.add_done_callback(_push_probe_tasks.discard)


def _reply_push_body(task: dict, user_text: str) -> str:
    """What the reply-ready push says: a failure and a reply cut at the buffer cap are named as such."""
    preview = (user_text or "your request").strip()
    if len(preview) > 120:
        preview = preview[:117] + "…"
    if task.get("error"):
        return f"Failed: {str(task['error'])[:200]}"
    if task.get("agent_failed"):
        # the agent's own error frame, then its end marker: a stream that ended well, a turn that did not.
        # Before "cut short": a failed turn whose stream was also cut is first of all failed.
        return f"Failed — {preview}"
    if task.get("truncated"):
        return f"Reply cut short (too long to keep in full) — {preview}"
    return f"Reply ready — {preview}"


async def _push_if_unacked(task_id: str, user_text: str, task: "dict | None" = None) -> None:
    """After the grace window, push unless the PAGE confirmed delivery.
    The ack (POST /api/chat/ack/{id}) can only come from live JS — a
    locked iPhone can't send it, which is exactly the case that needs
    the push.

    ``task`` is the task itself, held from the moment its worker ended: a
    finished task that is evicted inside the grace (buffer reclaim, the task
    cap) is still unread, and looked up by id it was gone and nothing was sent."""
    try:
        await asyncio.sleep(_push_ack_grace_s())
        if task is None:
            task = active_chat_tasks.get(task_id)
        if (task is None or task.get("client_acked") or task.get("cancelled")
                or task.get("probe")):          # a probe turn is nobody's reply
            return
        if webpush_notify.subscription_count() == 0:
            return
        await webpush_notify.broadcast_async(
            "Ghost", _reply_push_body(task, user_text), url=_PUSH_CLICK_URL,
            tag=f"ghost-turn-{task_id[:8]}")
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.warning(f"reply-ready push failed: {type(e).__name__}: {e}")

def _last_user_text(payload) -> str:
    try:
        for msg in reversed(payload.get("messages") or []):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
    except Exception:
        pass
    return ""

_PUSH_CYCLE_S = 30
_PUSH_PER_CYCLE = 5                 # notices pushed one by one; the older ones of a burst become one line
#: the longest pause between two tries, in cycles: while no push service answers, and while all refuse
_PUSH_OUTAGE_PAUSE = 600 // _PUSH_CYCLE_S
_PUSH_REFUSED_PAUSE = 3600 // _PUSH_CYCLE_S
#: A notice older than this is not pushed, only acknowledged: it is in the bell. Longer than a night of quiet
#: hours, which hold notices back; short enough that weeks of refused sends do not arrive at once.
_PUSH_MAX_AGE_S = 12 * 3600.0


def _notice_key(rec: dict) -> str:
    """One notice's own name: it is sent once however often it is served, and it replaces no other alert."""
    return hashlib.sha256(json.dumps(
        [rec.get("ts"), rec.get("phase"), rec.get("summary")], default=str).encode("utf-8")).hexdigest()[:12]


def _notice_is_old(rec: dict, first_seen: float, now: float) -> bool:
    ts = rec.get("ts")
    return now - (ts if isinstance(ts, (int, float)) else first_seen) > _PUSH_MAX_AGE_S


async def _notify_push_poller():
    """Forward the agent's notify-severity ledger records as web pushes.
    Own consumer name ('web-push') per the watermark contract — never
    steals records from the Slack bot or the in-page bell. Ack AFTER
    pushing (the bell's crash-re-serve convention), and only when nothing
    waits any more: a notice that reached no device is tried again, with
    growing pauses, until it is `_PUSH_MAX_AGE_S` old. Of a burst the newest
    `_PUSH_PER_CYCLE` go out one by one, the others as one line "and N more
    in the bell".

    While the push services refuse every send it asks once an hour only: the
    agent takes a client that asks for one that delivers, and told the owner
    a notice was on its way to a phone that never got one (§5BJ). Any sign
    that a send may work (`webpush_notify.wakes`) ends a pause."""
    consumer = "web-push"
    wait = 0             # cycles still to sit out
    refused = False
    failed = 0           # tries in a row that left a notice undelivered
    woke = webpush_notify.wakes()
    # of the notices not yet acknowledged, by key:
    done: set = set()    # went out, or too old: never sent (again)
    seen: dict = {}      # first seen here, for one without a time of its own
    in_bell: set = set()     # the older ones of a burst: named in one line
    last_acked = None  # skip re-acking an unchanged watermark: an idle
    # ledger otherwise gets notify_consumers.json rewritten every 30s
    # around the clock, killing that file's mtime staleness diagnostic
    # (the Slack poller documents removing exactly this churn).
    trouble = None       # (question, what came back): logged when it changes, not every cycle

    async def ask(what, call):
        """The agent's 200 answer to ``call``, or None."""
        nonlocal trouble
        r = None
        try:
            r = await call
            now = None if r.status_code == 200 else (what, f"HTTP {r.status_code}")
        except httpx.HTTPError as e:
            now = (what, type(e).__name__)      # its str() is often ""
        if now and now != trouble:
            logger.warning("notify push poller: %s failed: %s. Alerts of the agent's notices wait.", *now)
            trouble = now
        elif now is None and trouble and trouble[0] == what:
            logger.info("notify push poller: %s works again (was: %s)", *trouble)
            trouble = None
        return None if now else r

    async def push(title, body, key):
        return await webpush_notify.broadcast_async(title, body, url=_PUSH_CLICK_URL, tag="ghost-notify", key=key)

    while True:
        try:
            await asyncio.sleep(_PUSH_CYCLE_S)
            if webpush_notify.subscription_count() == 0:
                continue
            before, refused = refused, webpush_notify.delivery_state() == "refused"
            if webpush_notify.wakes() != woke:
                woke, wait = webpush_notify.wakes(), 0
            elif refused and not before:
                wait = _PUSH_REFUSED_PAUSE      # a reply-ready push met the refusal
            if wait > 0:
                wait -= 1
                continue
            client = _get_http_client()
            r = await ask("asking the agent", client.get(
                "http://localhost:8000/api/notifications/pending",
                params={"consumer": consumer, "limit": 200},
                headers=_agent_headers(None), timeout=10.0))
            if r is None:
                continue
            if refused:
                wait = _PUSH_REFUSED_PAUSE - 1
            data = r.json()
            if not data.get("enabled"):
                continue
            records = [] if data.get("baseline") else (data.get("records") or [])
            now, fresh, expired = time.time(), {}, 0
            for rec in records:
                key = _notice_key(rec)
                if key in done:
                    continue
                if _notice_is_old(rec, seen.get(key, now), now):
                    expired += key in seen
                    done.add(key)
                    in_bell.discard(key)
                else:
                    seen.setdefault(key, now)
                    fresh[key] = rec
            if expired:
                logger.warning("notify push poller: %d notice(s) reached no device in %d hours: given up "
                               "(they are in the bell)", expired, _PUSH_MAX_AGE_S // 3600)
            single = [key for key in fresh if key not in in_bell]
            in_bell.update(single[:-_PUSH_PER_CYCLE])
            for key in single[-_PUSH_PER_CYCLE:]:
                rec = fresh[key]
                if await push(f"Ghost — {str(rec.get('phase', 'event')).upper()[:40]}",
                              str(rec.get("summary", ""))[:300], key):
                    done.add(key)
                elif webpush_notify.delivery_state() == "refused":
                    break
            else:
                if in_bell and await push("Ghost", f"and {len(in_bell)} more in the bell",
                                          "more-" + max(in_bell)):
                    done |= in_bell
                    in_bell.clear()
            if any(key not in done for key in fresh):
                failed += 1
                refused = webpush_notify.delivery_state() == "refused"
                wait = (_PUSH_REFUSED_PAUSE if refused else min(2 ** min(failed - 1, 10), _PUSH_OUTAGE_PAUSE)) - 1
                continue        # §4ML: unacknowledged, they are served again
            failed = 0
            watermark = data.get("watermark", 0)
            if records or data.get("baseline") or watermark != last_acked:
                resp = await ask("the acknowledgement", client.post(
                    "http://localhost:8000/api/notifications/ack",
                    json={"consumer": consumer, "watermark": watermark},
                    headers=_agent_headers(None), timeout=10.0))
                if resp is None:
                    continue
                last_acked = watermark
                if records:         # an empty answer (quiet hours) acknowledges none of those that wait
                    done.clear()
                    seen.clear()
        except asyncio.CancelledError:
            return
        except Exception as e:
            # type first: 81 of these lines were blank (a timeout's str() is "")
            logger.warning(f"notify push poller error: {type(e).__name__}: {e}")


async def _wait_for_new_data(task, timeout: float | None = None) -> bool:
    """Park on the task's data event for at most ``timeout`` seconds.

    True = woken by data (or done/cancel); False = timed out, the caller
    emits a heartbeat and re-checks the buffer. The re-check is deliberate:
    it also recovers a reader whose wake was lost to another reader
    clearing the SAME event between its own clear and wait (the original
    stream + a resume stream share one Event), which used to park it
    forever — the permanent-spinner shape.
    """
    if timeout is None:
        timeout = SSE_PING_S
    try:
        await asyncio.wait_for(task["new_data_event"].wait(), timeout=timeout)
        return True
    except asyncio.TimeoutError:
        return False


#: The end of a stream the user stopped: a frame with no text for the clients to mark the reply, then the
#: ordinary terminal marker.
_STOPPED_FRAME = b'data: {"ghost":{"stopped":true}}\n\n'
_DONE_FRAME = b"data: [DONE]\n\n"


_DONE_LINE_RE = re.compile(rb"data: ?\[DONE\][ \t\r]*")
_DONE_LINE_MAX = 64
#: The agent's own word that its turn failed, in its two spellings, each an SSE line. `event: error` is
#: written by `routes.py` (the streaming path's `except`). A data line whose JSON opens with the key
#: `error` is written by the model client and the final-generation stream (`llm.py`, `agent.py`
#: `_stream_or_abort_frames`): a stall, a broken or failed model stream. The pages show both as an error.
_ERROR_LINE_RE = re.compile(rb"event: ?error[ \t\r]*")
_ERROR_DATA_RE = re.compile(rb'data: ?\{\s*"error"\s*:')


class _DoneMarkerScan:
    """Whether the agent's stream has said its end marker: an SSE line that is `data: [DONE]` or
    `data:[DONE]`, wherever it sits in a chunk and however the chunks cut it. Reply text cannot be taken
    for it: it travels inside a JSON string, which holds no raw newline, so it never starts a line.

    Fed every chunk in order; `feed` returns the answer so far. A marker with no newline after it yet
    counts (the agent may close right there), and stops counting if the same line goes on.

    `failed` is True once a whole line said the turn failed (`_ERROR_LINE_RE`, `_ERROR_DATA_RE`). The
    agent's end marker still follows, so the stream itself ends well; the reply-ready push reads this to
    say "Failed"."""

    __slots__ = ("_open", "_seen", "failed")

    def __init__(self):
        self._open = b""         # the head of the line not yet ended: one byte past the cap = too long to be a marker
        self._seen = False
        self.failed = False

    def feed(self, chunk: bytes) -> bool:
        parts = bytes(chunk or b"").split(b"\n")
        last = len(parts) - 1
        for i, part in enumerate(parts):
            head = (part if i else self._open + part)[:_DONE_LINE_MAX + 1]
            if i == last:
                self._open = head
                continue
            short = len(head) <= _DONE_LINE_MAX
            if short and _DONE_LINE_RE.fullmatch(head):
                self._seen = True
            elif (short and _ERROR_LINE_RE.fullmatch(head)) or _ERROR_DATA_RE.match(head):
                self.failed = True
        return self._seen or (len(self._open) <= _DONE_LINE_MAX and bool(_DONE_LINE_RE.fullmatch(self._open)))


async def _relay_task_stream(task, offset: int = 0):
    """Replay a buffered chat task to ONE HTTP client as SSE bytes.

    ``offset`` is a CHUNK index into ``task["buffer"]`` (the i-th upstream
    HTTP chunk), NOT a byte offset — yielding ``task["buffer"][i]`` ships
    an entire chunk per iteration (the byte-index version yielded one byte
    at a time). Out-of-range offsets are clamped rather than trusted.

    Shared by the primary stream and /api/chat/resume so the two readers
    cannot drift (the resume reader once dropped the terminal marker).
    """
    offset = int(offset or 0)
    offset = max(0, min(offset, len(task["buffer"])))
    while True:
        # Clear BEFORE reading the buffer length. The previous order
        # (drain, then clear, then wait) had a race: the worker could
        # append + set between the drain check and the clear, wiping the
        # set and stranding the reader until the *next* chunk.
        task["new_data_event"].clear()
        while offset < len(task["buffer"]):
            yield task["buffer"][offset]
            offset += 1
        if task["done"]:
            # Surface the TERMINAL status: truncation as an SSE-shaped
            # marker so the UI can warn that output was cut; an upstream
            # failure (agent down, 5xx) as an error frame — HTTP 200 with
            # an EMPTY stream rendered a bare "No response" with no
            # diagnostic.
            if task.get("cancelled"):
                # A user's Stop: EVERY reader is told (another tab resuming this task got a clean end
                # and kept the partial text as a complete reply).
                yield _STOPPED_FRAME
                if not task.get("saw_done"):
                    yield _DONE_FRAME
            elif task.get("truncated"):
                yield _sse_error_frame(
                    "stream truncated: "
                    + task.get("truncated_reason", "per-task buffer cap exceeded"),
                    "BufferCapExceeded",
                )
            elif task.get("error"):
                yield _upstream_error_frame(task["error"])
            elif task.get("upstream_ended") is False:
                # the worker ended (cancelled at shutdown) before the agent's stream did
                yield _sse_error_frame(
                    "the interface stopped before the reply finished", "RelayInterrupted")
            break
        if not await _wait_for_new_data(task):
            yield b": ping\n\n"


#: §4RB: the levels the page may choose (the agent validates again)
_EFFORT_LEVELS = ("low", "medium", "high", "xhigh")


def _effort_header(value) -> dict:
    """The upstream header for the page's effort choice; {} for auto or junk."""
    v = str(value or "").strip().lower().replace("-", "")
    return {"X-Ghost-Effort": v} if v in _EFFORT_LEVELS else {}


def _progress_header(value) -> dict:
    """§4UT/§4UY S10: the upstream header for the page's step mode — "off" = the steps only (the page keeps
    its "steps hidden · show" line; no Nova sentence is asked for), anything else = steps and sentences."""
    return {"X-Ghost-Progress": "steps" if str(value or "").strip().lower() == "off" else "1"}


#: The probe headers the agent reads (`routes.py`, §4FB/§4MV/§4MW/§4UF). The
#: web chat dropped them all, so a turn through this interface could not be
#: marked as a probe — a test of web chat taught the agent and moved the
#: owner's mood like a real message.
_PROBE_FOLLOWERS = ("X-Ghost-Arm", "X-Ghost-Probe-Rule",
                    "X-Ghost-Probe-Self-Image", "X-Ghost-Probe-Self-Image-Rule")


def _probe_headers(headers) -> dict:
    """The incoming probe mark for the upstream turn: `X-Ghost-Origin: probe`
    plus the experiment headers that only mean something on a probe. A client that
    named its request `probe-…` (X-Request-ID) is a probe too: this server does not
    pass the client's id on, so it says so with the origin mark. {} for
    every other request — an arm or rule header without the mark is not
    forwarded (the agent would ignore it, and it is not this page's to send)."""
    if not _is_probe(headers):
        return {}
    out = {"X-Ghost-Origin": "probe"}
    for name in _PROBE_FOLLOWERS:
        v = headers.get(name)
        if v:
            # review r1 m8: the bytes as they arrived — httpx encodes a str value as ASCII, so a Greek
            # probe rule raised UnicodeEncodeError; starlette decoded latin-1, so this round-trips exactly
            out[name] = str(v).encode("latin-1", "replace")
    return out


#: Who a request is from and where it shows, as the agent reads them (`routes.py`). Dropped here, a request
#: marked `member` ran as the owner through this server.
_CALLER_MARKS = ("X-Ghost-Requester", "X-Ghost-Member", "X-Ghost-Surface", "X-Ghost-Screen")
_CALLER_MARK_MAX = 128


def _mark_is_sendable(v: str) -> bool:
    """A mark this server can pass on whole. ``v`` is the header as Starlette hands it over: the raw bytes
    read as latin-1, one character per byte. Refused: the C0 controls (CR and LF among them) and DEL, and a
    value over `_CALLER_MARK_MAX` bytes. Bytes 0x80-0xff are NOT refused: they are how UTF-8 spells every
    non-ASCII letter (`Ελένα` is `ce 95 ce bb ce ad ce bd ce b1`, and 0x95 read as a "C1 control" got the
    request a 400)."""
    return len(v) <= _CALLER_MARK_MAX and not any(ord(c) < 0x20 or ord(c) == 0x7f for c in v)


def _agent_headers(request, extra: "dict | None" = None) -> dict:
    """THE headers of a request this server sends to the agent: the key, plus the caller's marks copied
    from ``request`` (the probe mark with its followers, and `_CALLER_MARKS`). ``request`` is None only for
    this server's own calls (the notification poller). ``extra`` cannot replace the key or a mark.

    A mark with a control character or over `_CALLER_MARK_MAX` characters refuses the request (400):
    dropping it would run the request as the owner."""
    out = dict(extra or {})
    out["X-Ghost-Key"] = GHOST_API_KEY
    headers = getattr(request, "headers", None)
    if headers is None:
        return out
    out.update(_probe_headers(headers))
    for name in _CALLER_MARKS:
        v = headers.get(name)
        if not isinstance(v, str) or v == "":      # absent
            continue
        if not _mark_is_sendable(v):
            raise _JSONBodyError(status_code=400, detail=f"Invalid {name} header.")
        out[name] = v.encode("latin-1", "replace")      # as it arrived (see `_probe_headers`)
    return out


def _client_timeout(headers) -> "str | None":
    """The caller's `X-Ghost-Client-Timeout` when it is a plain finite positive number of seconds."""
    raw = str(headers.get("X-Ghost-Client-Timeout") or "").strip()
    if not re.fullmatch(r"[0-9]{1,9}(?:\.[0-9]{1,6})?", raw, flags=re.ASCII):
        return None
    v = float(raw)
    return raw if math.isfinite(v) and v > 0 else None


@app.post("/api/chat", dependencies=[Depends(verify_interface_key)])
async def chat_proxy(request: Request):
    """Proxies chat requests to the Ghost Agent."""
    try:
        body = await _parse_json_body(request)
        # A valid-JSON but non-object body ([], "x", 5) would make body.get
        # below raise AttributeError → caught as a 502 + leaked str(e). Reject
        # it cleanly as a 400 client error.
        if not isinstance(body, dict):
            return _err_json(400, "Request body must be a JSON object.")
        # Reject grossly oversized chat bodies upfront — no point shipping
        # 100K messages downstream just to have the agent trim them.
        msgs = body.get("messages", [])
        if isinstance(msgs, list) and len(msgs) > MAX_CHAT_MESSAGES:
            return _err_json(413, f"Too many messages ({len(msgs)} > {MAX_CHAT_MESSAGES} cap)")
        is_streaming = body.get("stream", False)
        # §4RB: the reasoning-effort selector (low / medium / high / xhigh; absent =
        # auto) rides the body from the page and goes upstream as a header —
        # the agent's chat schema has no such field
        _effort = _effort_header(body.pop("reasoning_effort", None))
        # §4UY S10: the page's step mode rides the body too — "off" asks for the steps without their
        # sentences (no Nova call per step); the agent's chat schema has no such field
        _progress = _progress_header(body.pop("progress", None))
        # §4XU-b: the dashboard's tiles also show what the tools returned
        if body.pop("step_results", None) is True:
            _progress["X-Ghost-Results"] = "1"
        _probe = _probe_headers(request.headers)
        _sid = body.get("session_id")

        if is_streaming:
            task_id = str(uuid.uuid4())
            # The PROXY mints the agent's request id (2026-09-11) and sends
            # it upstream as X-Request-ID — the contract the Slack bot
            # already uses. Before this the id existed only inside the
            # agent, surfaced on the FIRST content frame, i.e. after the
            # whole tool/thinking phase — exactly when Stop gets pressed —
            # so /api/chat/cancel could not name the turn and the client
            # fell back to matching the prompt's first 40 characters.
            request_id = uuid.uuid4().hex[:8]
            if _probe:
                # review r1 m7: the agent renames a probe turn to `probe-<id>`; minted that way here, Stop
                # (/api/turn/cancel) and the turn inbox name the turn the agent runs
                request_id = PROBE_REQUEST_PREFIX + request_id
            stream_cap = _stream_cap_bytes()
            # §4JP: the agent budgets its turn loop toward the client's
            # deadline — it reserves the last minutes for a state report
            # instead of being cut mid-tool at CHAT_TIMEOUT_S (req fd89fd6d:
            # 30 min of work, a 60 s sleep started with 61 s left, and the
            # stitched narration delivered as the reply).
            # §4SD: "inf" on the STREAMED path — CHAT_TIMEOUT_S bounds the gap
            # between bytes, not the request, so a build that keeps writing code
            # runs until it stalls. The non-streamed path below receives nothing
            # until the end, so it really does hang up at CHAT_TIMEOUT_S.
            # A client that states its own deadline (the macOS app: 900) is taken at its word.
            # Built HERE, before the task exists: a refused caller mark must answer 400.
            _up_headers = _agent_headers(request, extra={
                "X-Ghost-Client-Timeout": _client_timeout(request.headers) or "inf",
                **_progress,                  # §4UT: the page shows the agent's steps
                **_effort,
                "X-Request-ID": request_id})
            _enforce_active_task_cap()   # BEFORE inserting, not 60s later
            active_chat_tasks[task_id] = {
                "request_id": request_id,
                "buffer": [],
                "buffer_size": 0,
                "stream_cap": stream_cap,
                "truncated": False,
                "done": False,
                "error": None,
                "probe": bool(_probe),          # no reply-ready push for a probe turn
                "session_id": _sid if isinstance(_sid, str) else "",   # a stop word names the conversation
                "upstream_ended": False,        # True once the agent's stream ran to its end
                "saw_done": False,              # the agent's own `data: [DONE]` is in the buffer
                "agent_failed": False,          # the agent's own `event: error` is in the buffer
                "new_data_event": asyncio.Event(),
                "background_task": None
            }

            async def background_stream_worker(t_id, payload):
                client = _get_http_client()  # reuse pooled client
                total_cap = _total_stream_cap_bytes()
                # Hold the entry directly: if the janitor evicts this task
                # from the dict mid-stream, `active_chat_tasks[t_id]` would
                # raise KeyError in the handlers/finally below, leaving
                # done/new_data_event unset and the reader hung.
                t = active_chat_tasks.get(t_id)
                if t is None:
                    return
                _marker = _DoneMarkerScan()
                try:
                    async with client.stream("POST", "http://localhost:8000/api/chat", json=payload, headers=_up_headers, timeout=_chat_timeout()) as response:
                        try:
                            response.raise_for_status()
                        except httpx.HTTPStatusError:
                            # Read a bounded slice of the error body while
                            # the stream is still open — the bare status
                            # line ("Server error '500'") gave the UI
                            # nothing actionable. Bounded in TIME as well
                            # as size: httpx's read timeout is per-gap, so
                            # a drip-feeding upstream could otherwise hold
                            # the worker (and its parked reader) far past
                            # the point where the old raise_for_status
                            # failed instantly.
                            snippet = b""

                            async def _read_snippet():
                                nonlocal snippet
                                async for part in response.aiter_bytes():
                                    snippet += part
                                    if len(snippet) >= _UPSTREAM_BODY_READ:
                                        break

                            try:
                                await asyncio.wait_for(
                                    _read_snippet(), timeout=UPSTREAM_ERROR_SNIPPET_TIMEOUT_S)
                            except Exception:
                                pass
                            detail = _upstream_sentence(snippet.decode("utf-8", errors="replace")).strip()
                            msg = f"The agent answered with an error (HTTP {response.status_code})"
                            msg += f": {detail[:300]}" if detail else "."
                            raise RuntimeError(msg) from None
                        async for chunk in response.aiter_bytes(chunk_size=None):
                            # Enforce buffer caps. A stuck client + runaway
                            # producer would otherwise OOM us; drop further
                            # chunks and flag the task as truncated.
                            chunk_len = len(chunk) if chunk else 0
                            # Global ceiling: ALL buffers together must
                            # stay under the total cap. Free finished
                            # streams' resume buffers first — otherwise a
                            # few large completed turns would brown-out
                            # every NEW stream until the janitor TTL fired.
                            if _total_buffered_bytes() + chunk_len > total_cap:
                                _reclaim_buffered_bytes(chunk_len, total_cap)
                            if _total_buffered_bytes() + chunk_len > total_cap:
                                t["truncated"] = True
                                t["truncated_reason"] = "global buffer cap exceeded"
                                t["new_data_event"].set()
                                break
                            if t["buffer_size"] + chunk_len > t["stream_cap"]:
                                # break, not continue: continuing kept draining
                                # the upstream for the rest of the turn (up to
                                # 30 min) while throwing every byte away.
                                # Breaking exits the `async with`, which closes
                                # the upstream connection promptly.
                                t["truncated"] = True
                                t["truncated_reason"] = "per-task buffer cap exceeded"
                                t["new_data_event"].set()
                                break
                            t["buffer"].append(chunk)
                            t["buffer_size"] += chunk_len
                            t["saw_done"] = _marker.feed(chunk)
                            t["agent_failed"] = _marker.failed
                            t["new_data_event"].set()
                        else:
                            t["upstream_ended"] = True
                    t["done"] = True
                except asyncio.CancelledError:
                    t["done"] = True
                    raise
                except Exception as e:
                    # ⚠ `str(e)` is the EMPTY STRING for httpx's whole
                    # timeout family (ReadTimeout, ConnectTimeout,
                    # PoolTimeout, WriteTimeout — verified against httpx
                    # 0.28.1). Every consumer of this field tests it for
                    # TRUTHINESS: the SSE error frame (below), the resume
                    # path, the reply-ready push ("Reply ready" instead of
                    # "Failed"), and the task-state probe. So an agent that
                    # stalled past GHOST_CHAT_TIMEOUT produced NO error
                    # frame — and the client, seeing no error, persisted its
                    # partial text into the durable session as a completed
                    # reply. Never store an empty diagnosis.
                    if t.get("saw_done"):
                        t["upstream_ended"] = True      # its end marker is in the buffer
                    else:
                        # after the agent's end marker the reply is whole: a connection that
                        # drops while closing is not a failed reply ("Failed" push, error frame)
                        logger.warning("chat relay ended: %s: %s", type(e).__name__, e)
                        t["error"] = _agent_away(e) or str(e) or f"{type(e).__name__} contacting the agent"
                    t["done"] = True
                finally:
                    t["finished_at"] = time.time()
                    t["new_data_event"].set()
                    # Reply-ready push: fires after the grace window unless
                    # live page JS acked delivery (locked phones can't).
                    # The task itself is handed over: an eviction inside the grace must not lose the push.
                    try:
                        _schedule_reply_push(t_id, _last_user_text(payload), t)
                    except Exception:
                        pass

            # Start detached generation task
            bg_task = asyncio.create_task(background_stream_worker(task_id, body))
            active_chat_tasks[task_id]["background_task"] = bg_task

            async def stream_generator():
                task = active_chat_tasks.get(task_id)
                if task is None:
                    # The janitor's hard-cap path can cancel+pop a live task
                    # before this generator's first iteration; dereferencing
                    # None then aborted the stream with a TypeError instead
                    # of the intended error marker.
                    yield _sse_error_frame(
                        "stream evicted before it started (server at capacity)",
                        "TaskEvicted",
                    )
                    return
                async for chunk in _relay_task_stream(task, 0):
                    yield chunk

            headers = {
                "Cache-Control": "no-cache, no-store, must-revalidate, private",
                "Pragma": "no-cache",
                "Expires": "0",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Task-ID": task_id,
                # Known from t=0 (see the mint above): the client can label
                # and cancel the turn before the first content frame.
                "X-Request-ID": request_id,
                "Access-Control-Expose-Headers": "X-Task-ID, X-Request-ID"
            }
            return StreamingResponse(stream_generator(), media_type="text/event-stream; charset=utf-8", headers=headers)
        else:
            # Reuse the shared pooled client so non-streaming chat doesn't
            # spin up a fresh AsyncClient (and a fresh connection pool) per
            # request, exhausting ephemeral ports under load.
            client = _get_http_client()
            response = await client.post(
                "http://localhost:8000/api/chat",
                json=body,
                headers=_agent_headers(request, extra={
                    "X-Ghost-Client-Timeout": str(int(CHAT_TIMEOUT_S)),   # §4JP
                    **_effort}),                                           # §4RB
                timeout=_chat_timeout(),
            )
            # Propagate the upstream status — returning the body with an
            # implicit 200 masks agent 4xx/5xx errors and defeats the
            # client's retry/backoff contract (_err_json).
            try:
                payload = response.json()
            except Exception:
                if response.status_code >= 400:
                    return _err_json(response.status_code, response.text[:500])
                raise
            return JSONResponse(payload, status_code=response.status_code)

    except HTTPException:
        raise
    except Exception as e:
        return _upstream_failure("Chat proxy error", e)

@app.get("/api/chat/resume/{task_id}", dependencies=[Depends(verify_interface_key)])
async def chat_resume_proxy(task_id: str, offset: int = 0):
    """Resume a buffered chat stream.

    ``offset`` is a CHUNK index into the task's buffer (the i-th upstream
    HTTP chunk), NOT a byte offset. The bundled client always sends 0
    (full replay); a client passing a byte count would silently skip
    whole chunks, so `_relay_task_stream` clamps it instead of trusting it.
    """
    task = active_chat_tasks.get(task_id)
    if not task:
        return _err_json(404, "Task not found or expired")


    headers = {
        "Cache-Control": "no-cache, no-store, must-revalidate, private",
        "Pragma": "no-cache",
        "Expires": "0",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no"
    }
    return StreamingResponse(_relay_task_stream(task, offset), media_type="text/event-stream; charset=utf-8", headers=headers)

@app.post("/api/chat/ack/{task_id}", dependencies=[Depends(verify_interface_key)])
async def chat_ack_proxy(task_id: str):
    """Client delivery confirmation (2026-08-01). Server-side "the stream
    drained" is NOT proof the user saw the reply — a locked iPhone's dead
    socket can swallow the tail into TCP buffers without an error. Only
    JS actually running in the page can confirm receipt; the absence of
    this ack within the grace window is what triggers the reply-ready
    web push."""
    task = active_chat_tasks.get(task_id)
    if not task:
        return _err_json(404, "not found")
    if not (task.get("done") or task.get("saw_done")):
        # An ack says "the reply was shown". Of a turn that still runs it cannot be true, and kept it
        # silenced the push for a reply that then finished unread. The agent's own end marker in the
        # buffer IS the whole reply: a client that read it acks before the agent closes its stream.
        return _err_json(409, "still running")
    task["client_acked"] = True
    return {"ok": True}

@app.get("/api/push/vapid", dependencies=[Depends(verify_interface_key_or_page_cookie)])
async def push_vapid_key():
    """VAPID public key for pushManager.subscribe. `enabled:false` when no
    keypair is provisioned (push feature off, not an error).

    `enabled` reads `can_send()`, not `public_key()`: the latter is a weaker
    condition than sending needs, so a corrupt PEM reported push as ON while
    every send returned 0 (R2 lens A).

    `delivery` says what the sends met: "ok" | "refused" | "unknown" (`webpush_notify.delivery_state`)."""
    key = webpush_notify.public_key()
    return {"enabled": bool(webpush_notify.can_send()), "key": key,
            "delivery": webpush_notify.delivery_state()}

@app.get("/openapi.json", include_in_schema=False,
         dependencies=[Depends(verify_interface_key)])
async def _authenticated_openapi():
    """The built-in was turned off at construction; this is the same schema
    behind the same key check every other endpoint uses."""
    return JSONResponse(app.openapi())


def _push_store_unavailable(exc: Exception) -> JSONResponse:
    """503 for a subscriptions file this server cannot read or write (never "removed: false", never a bare 500)."""
    logger.error("push subscriptions store unavailable: %s: %s", type(exc).__name__, exc)
    return _err_json(503, "Push subscriptions file cannot be read or written on the server "
                          f"({type(exc).__name__}); nothing was changed.")


@app.post("/api/push/subscribe", dependencies=[Depends(verify_interface_key)])
async def push_subscribe(request: Request):
    body = await _parse_json_body(request)
    if not isinstance(body, dict):
        return _err_json(400, "Request body must be a JSON object.")
    sub = body.get("subscription")
    if not isinstance(sub, dict):
        return _err_json(400, "Malformed push subscription.")
    page = body.get("page")
    if not isinstance(page, str):
        # the classic page names none: the page that sent this is in its Referer. Without one, what is stored stays
        try:
            path = _urlsplit(request.headers.get("referer") or "").path
        except ValueError:
            path = ""
        page = {"/": "classic", "/dash": "dash"}.get(path)
    try:
        added = webpush_notify.add_subscription(sub, page=page)
    except OSError as e:
        return _push_store_unavailable(e)
    if not added:
        # `add_subscription` returns False for BOTH a malformed payload and
        # a subscriptions file this process refuses to overwrite. Telling a
        # perfectly good device that its payload is bad sends the operator
        # to debug the phone (R3 lens A).
        if not webpush_notify.store_is_readable():
            return _err_json(
                503, "Push subscriptions file is unreadable on the server; "
                     "refusing to overwrite it. Repair or remove "
                     "~/Data/AI/.ghost_push_subs.json.")
        return _err_json(400, "Malformed push subscription.")
    # `"test": true` (the owner has just turned alerts on): one alert to this address, and what became of it
    test = await webpush_notify.send_test_async(sub["endpoint"]) if body.get("test") is True else None
    return {"ok": True, "count": webpush_notify.subscription_count(), "test": test,
            "last": webpush_notify.last_outcome(sub["endpoint"])}

@app.post("/api/push/unsubscribe", dependencies=[Depends(verify_interface_key)])
async def push_unsubscribe(request: Request):
    body = await _parse_json_body(request)
    if not isinstance(body, dict):
        return _err_json(400, "Request body must be a JSON object.")
    endpoint = body.get("endpoint")
    if not isinstance(endpoint, str):
        return _err_json(400, "endpoint required")
    try:
        removed = webpush_notify.remove_subscription(endpoint)
    except (webpush_notify.SubscriptionsUnreadable, OSError) as e:
        return _push_store_unavailable(e)
    return {"ok": True, "removed": removed}      # False = no such subscription

@app.get("/api/chat/task/{task_id}/state", dependencies=[Depends(verify_interface_key)])
async def chat_task_state(task_id: str):
    """Cheap liveness probe for the in-flight-turn resume flow (2026-08-01).

    The client persists its task id across page kills (iOS lock/close) and
    asks here BEFORE reattaching: streaming a full replay just to discover
    a 404 would waste the buffer's bandwidth, and a plain resume 404 was
    indistinguishable from a network error in the UI. `exists:false` is a
    normal answer (TTL swept / proxy restarted), not an error — the client
    then falls back to session-store reconciliation."""
    task = active_chat_tasks.get(task_id)
    if not task:
        return {"exists": False}
    return {
        "exists": True,
        "done": bool(task.get("done")),
        "error": task.get("error"),
        "truncated": bool(task.get("truncated")),
        # A turn the user STOPPED is not a turn to reattach to. Without this
        # the resume probe saw a live task and replayed the stream the user
        # had deliberately ended (R2 lens A).
        "cancelled": bool(task.get("cancelled")),
        "chunks": len(task.get("buffer", [])),
        "request_id": task.get("request_id"),
    }

AGENT_CANCEL_TIMEOUT_S = 4.0
#: §4RD: after the agent accepted a Stop, how long the relay may keep reading
#: so the agent's stream ends on its own (its record and session text run)
STOP_DRAIN_GRACE_S = 5.0


async def _within(awaitable, seconds: float):
    """Await with a TOTAL wall-clock bound (httpx's timeouts are per phase). Raises asyncio.TimeoutError.
    Not `asyncio.wait_for`: on Python 3.10 it can swallow the caller's own cancellation."""
    fut = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({fut}, timeout=seconds)
    except asyncio.CancelledError:
        fut.cancel()
        raise
    if not done:
        fut.cancel()
        raise asyncio.TimeoutError()
    return fut.result()


async def _cancel_agent_turn(request_id: str, request=None) -> dict:
    """POST the agent's real turn cancel for ``request_id``, with the marks of the request that asked
    for it. Bounded: AGENT_CANCEL_TIMEOUT_S in all, connecting included.

    Returns the agent's verdict (``{"cancelled": bool, ...}``); a transport
    failure is reported as ``cancelled: False`` with the reason, never
    raised — the client needs the honest answer, not a 500.
    """
    headers = _agent_headers(request)        # outside the try: a refused mark is the caller's 400
    client = _get_http_client()
    try:
        resp = await _within(client.post(
            "http://localhost:8000/api/turn/cancel",
            json={"request_id": request_id},
            headers=headers,
            timeout=httpx.Timeout(AGENT_CANCEL_TIMEOUT_S),
        ), AGENT_CANCEL_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001 — reported, not raised
        return {"cancelled": False,
                "error": _agent_away(e) or str(e) or f"{type(e).__name__} contacting the agent"}
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("cancelled", False)
    data["status_code"] = resp.status_code
    return data


async def _finish_stopped_task(task: dict, verdict: "dict | None") -> None:
    """THE end of a task whose turn was stopped: mark it, let the relay read the agent's own end of the
    stream for the drain grace, then end the relay and wake the readers."""
    # The user ENDED this turn — a "Reply ready" push after they hit Stop
    # would be noise (the push probe checks this flag), and every reader's
    # stream ends with the stopped frame.
    task["cancelled"] = True
    task["stop_verdict"] = verdict
    bg = task.get("background_task")
    # A cooperative cancel ends the stream on the agent's next chunk —
    # give the relay a few seconds to read that end before cutting it.
    if verdict and isinstance(bg, asyncio.Future) and not bg.done():
        try:
            await asyncio.wait_for(asyncio.shield(bg), STOP_DRAIN_GRACE_S)
        except asyncio.CancelledError:
            if not bg.cancelled():          # r1: only the relay's own cancel (the janitor) is ours to absorb
                raise
        except Exception:  # noqa: BLE001 — a timeout or the worker's own error: cut it below
            pass
    if bg and not (isinstance(bg, asyncio.Future) and bg.done()):
        bg.cancel()
    task["done"] = True
    # Stamp + wake HERE, not only in the worker's finally: a reader
    # parked on new_data_event otherwise stayed parked until the
    # cancelled worker got around to its finally — and a worker
    # cancelled before its first step never runs that finally at all,
    # which also left the task without a finished_at for the janitor.
    task.setdefault("finished_at", time.time())
    ev = task.get("new_data_event")
    if ev is not None:
        ev.set()


@app.post("/api/chat/cancel/{task_id}", dependencies=[Depends(verify_interface_key)])
async def chat_cancel_proxy(task_id: str, request: Request = None):
    """Stop a turn: cancel the agent's turn, and only then end the proxy relay.

    The proxy minted the request id (see chat_proxy), so it names the turn
    itself; the agent's verdict rides back under ``agent``. The answer is
    200 either way (the bundled clients read ``agent.cancelled``):

    * ``{"status": "cancelled", ...}`` — the agent accepted. The task is
      marked cancelled and its relay ends (after the drain grace).
    * ``{"status": "not_cancelled", ...}`` — the agent refused or could not be
      reached. The turn runs on, so the task and its relay are LEFT RUNNING:
      its reply can still be read and resumed.

    A task the proxy never assigned an id to (legacy shape) has no agent turn
    to name: its relay is cut and the answer is ``{"status": "cancelled"}``.
    """
    task = active_chat_tasks.get(task_id)
    if not task or task["done"]:
        return _err_json(404, "not_found_or_done")
    rid = task.get("request_id")
    if task.get("cancelled"):
        # A Stop was already accepted and its drain grace is running: asking the agent again gets
        # "no such turn", and cutting the relay now would lose the end the first Stop is waiting for.
        return {"status": "cancelled", "request_id": rid, "agent": task.get("stop_verdict")}
    # §4RD: the AGENT first, then the relay. Tearing the relay down first
    # hung up on the agent mid-reply: its drain was closed at a yield, so
    # the turn's record, outcome and session text never ran, and the Stop
    # read as a dropped client (req e2c7c7f4: 46 min, no ledger row).
    verdict = None
    if rid:
        _agent_headers(request)          # a refused mark is THIS caller's 400, whoever asks the agent
        # ONE question to the agent per Stop. A second Stop that arrives while the first still waits
        # for the answer asked again, was told "no such turn" (the first had just been accepted) and
        # reported a stopped turn as not stopped: it waits for the first one's verdict instead.
        asking = task.get("stop_asking")
        mine = asking is None
        if mine:
            asking = task["stop_asking"] = asyncio.ensure_future(_cancel_agent_turn(rid, request))
        try:
            verdict = await asyncio.shield(asking)       # shielded: one caller leaving does not lose it
        finally:
            if mine and task.get("stop_asking") is asking:
                del task["stop_asking"]
        if not (isinstance(verdict, dict) and verdict.get("cancelled") is True):
            return {"status": "not_cancelled", "request_id": rid, "agent": verdict}
        if task.get("cancelled"):                         # the other Stop is ending the task
            return {"status": "cancelled", "request_id": rid, "agent": verdict}
    await _finish_stopped_task(task, verdict)
    if rid:
        return {"status": "cancelled", "request_id": rid, "agent": verdict}
    return {"status": "cancelled"}


@app.post("/api/workspace/save", dependencies=[Depends(verify_interface_key)])
async def workspace_save_proxy(request: Request):
    """Proxies workspace save request and returns the zipped state."""
    try:
        body = await _parse_json_body(request)
        # Shared pooled client (consistent with chat) — the response is
        # closed by the stream generator; the client itself must stay open.
        client = _get_http_client()
        # Close resp on any failure BEFORE the StreamingResponse takes
        # ownership — otherwise every upstream error leaks an open
        # streamed connection.
        resp = None
        try:
            req = client.build_request(
                "POST", "http://localhost:8000/api/workspace/save", json=body,
                headers=_agent_headers(request),
                timeout=_proxy_timeout(120.0),
            )
            resp = await client.send(req, stream=True)
            resp.raise_for_status()

            headers = {}
            if "content-disposition" in resp.headers:
                headers["content-disposition"] = resp.headers["content-disposition"]
            # ⚠ THE INCOMPLETE-ARCHIVE MARKER HAS TO SURVIVE THE PROXY (§4GK
            # round 5). The agent answers 200 + `X-Ghost-Archive-Omitted: N`
            # when it could not read N files, and this fresh header dict
            # copied only `content-disposition` — so the one signal that the
            # zip is SHORT died here, on every browser save. The operator was
            # told "Workspace saved successfully", restored from it later,
            # and the restore wiped the sandbox and wrote back the readable
            # subset. `omitted.json` inside the archive survives, but nobody
            # opens a zip they were told was fine.
            if "x-ghost-archive-omitted" in resp.headers:
                headers["x-ghost-archive-omitted"] = resp.headers["x-ghost-archive-omitted"]
        except Exception:
            if resp is not None:
                # Read the error body BEFORE closing: `raise_for_status()` on
                # a streamed response leaves it unread, and the handler's
                # `_upstream_failure` then has nothing to report but the
                # status. BOUNDED — httpx's read timeout is per-GAP, not
                # total, so an unbounded read of an error body can hang for
                # the whole proxy timeout per chunk (R4 lens A).
                try:
                    await _buffer_error_body(resp)
                finally:
                    # SHIELDED: a client disconnect during the (up to 5s)
                    # buffer window otherwise skips aclose() and strands a
                    # pooled connection — 100 connections, 1800s pool
                    # timeout, so the 101st request parks for half an hour
                    # (R5 lens A).
                    await asyncio.shield(resp.aclose())
            raise

        async def stream_generator():
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            finally:
                await resp.aclose()
        return StreamingResponse(stream_generator(), media_type="application/zip", headers=headers)
    except HTTPException:
        raise
    except Exception as e:
        return _upstream_failure("Workspace save proxy error", e)


async def _read_capped_upload(upload: UploadFile) -> bytes:
    """Read an UploadFile body in chunks and refuse anything bigger than
    MAX_HELD_UPLOAD_BYTES. BodySizeLimitMiddleware rejects oversized requests
    before parsing; this is the handler-level backstop (and the per-FILE
    cap — the middleware only sees the whole multipart body).

    Defensive notes:
      * Chunks must be `bytes`/`bytearray`. A `MagicMock(spec=UploadFile)`
        in tests returns AsyncMock-wrapped non-bytes values which would
        otherwise loop forever (MagicMock.__len__ is 0, and the truthy
        check passes), so we raise on any non-bytes chunk explicitly.
      * Hard iteration cap as a belt-and-braces guard against a hostile
        UploadFile implementation that returns endless empty-ish chunks.
    """
    total = 0
    chunks: list[bytes] = []
    max_iters = (MAX_HELD_UPLOAD_BYTES // 65536) + 32
    for _ in range(max_iters):
        chunk = await upload.read(65536)
        if not chunk:
            break
        if not isinstance(chunk, (bytes, bytearray)):
            raise HTTPException(
                status_code=400,
                detail=f"Upload returned non-bytes chunk ({type(chunk).__name__})",
            )
        total += len(chunk)
        if total > MAX_HELD_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds {MAX_HELD_UPLOAD_BYTES // (1024*1024)} MB cap",
            )
        chunks.append(bytes(chunk))
    else:
        # Loop hit max_iters without breaking — pathological producer.
        raise HTTPException(
            status_code=413,
            detail="Upload iteration cap exceeded — refusing pathological producer.",
        )
    return b"".join(chunks)


@app.post("/api/workspace/load", dependencies=[Depends(verify_interface_key)])
async def workspace_load_proxy(file: UploadFile = File(...), request: Request = None):
    """Proxies workspace zip to unpack and load state."""
    try:
        body = await _read_capped_upload(file)
        client = _get_http_client()
        response = await client.post(
            "http://localhost:8000/api/workspace/load",
            files={"file": (file.filename, body, file.content_type)},
            headers=_agent_headers(request),
            timeout=_proxy_timeout(120.0),
        )
        response.raise_for_status()
        return response.json()
    except HTTPException:
        raise
    except Exception as e:
        return _upstream_failure("Workspace load proxy error", e)

async def _upload_source(upload: UploadFile):
    """What to send on for an upload: the file it was received into, read piece by piece while it is sent (§5BA).
    An object without such a file is read under the in-memory cap."""
    size, src = getattr(upload, "size", None), getattr(upload, "file", None)
    if type(size) is not int or not callable(getattr(src, "seek", None)):
        return await _read_capped_upload(upload)
    if size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=_too_large(size, MAX_UPLOAD_BYTES))
    await upload.seek(0)
    return src


@app.post("/api/upload", dependencies=[Depends(verify_interface_key)])
async def upload_proxy(file: UploadFile = File(...), session_id: str = "", on_conflict: str = "",
                       request: Request = None):
    """Proxies file upload to the Ghost Agent. §4SX B0: the session id is
    forwarded so the upload lands in THAT conversation's focused project."""
    try:
        body = await _upload_source(file)
        client = _get_http_client()
        response = await client.post(
            "http://localhost:8000/api/upload",
            params={**({"session_id": session_id[:200]} if session_id else {}),
                    **({"on_conflict": "rename"} if on_conflict.strip().lower() == "rename" else {})} or None,
            files={"file": (file.filename, body, file.content_type)},
            headers=_agent_headers(request),
            timeout=_proxy_timeout(UPLOAD_TIMEOUT_S),
        )
        response.raise_for_status()
        return response.json()
    except HTTPException:
        raise
    except Exception as e:
        return _upstream_failure("Upload proxy error", e)

#: the file's size in bytes, as the agent stated it (the dashboard reads it before loading a chart file)
_FILE_SIZE_HEADER = "x-ghost-file-size"


@app.get("/api/download/{filename:path}", dependencies=[Depends(verify_interface_key)])
async def download_proxy(filename: str, request: Request, session_id: str = "", project_id: str = ""):
    """Proxies file download from the Ghost Agent. §4SX B0: the session (query
    or ``X-Ghost-Session``) is forwarded so a bare name resolves under THAT
    conversation's focused project; an explicit ``project_id`` is forwarded too."""
    # Validated like every session id here: a bad value is the caller's 400 (a non-ASCII or
    # newline-bearing one failed inside httpx and came back as a 502).
    _sid = session_id or request.headers.get("X-Ghost-Session") or ""
    if _sid:
        _sid = _safe_session_id(_sid)
    if project_id and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", project_id):
        raise HTTPException(status_code=400, detail="Invalid project id")
    # Reject path traversal upfront. The route matcher uses `:path` so it
    # would accept `..` segments. The downstream API also validates, but
    # we should fail fast. A SEGMENT only: `notes..final.txt` is a file name.
    if filename.startswith("/") or ".." in filename.replace("\\", "/").split("/"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    try:
        client = _get_http_client()
        # Same leak guard as workspace_save: close on pre-stream failure.
        resp = None
        try:
            # quote(): the path param arrives DECODED, so a filename
            # containing "?", "#" or "%" pasted raw into the upstream URL
            # changed the request's meaning ("report?v=2.pdf" turned
            # everything after "?" into a query string). safe="/" keeps
            # subdirectory paths working.
            req = client.build_request(
                "GET", f"http://localhost:8000/api/download/{quote(filename)}",
                params={"project_id": project_id} if project_id else None,
                headers=_agent_headers(request, extra={"X-Ghost-Session": _sid} if _sid else None),
                timeout=_proxy_timeout(120.0),
            )
            resp = await client.send(req, stream=True)
            resp.raise_for_status()

            headers = {}
            if "content-type" in resp.headers:
                headers["content-type"] = resp.headers["content-type"]
            if "content-disposition" in resp.headers:
                headers["content-disposition"] = resp.headers["content-disposition"]
            # The length, when the bytes go out as they came in (httpx decodes an encoded body:
            # its length would be the wrong one). The page reads it before loading a chart file.
            if "content-length" in resp.headers and "content-encoding" not in resp.headers:
                headers["content-length"] = resp.headers["content-length"]
                # ...and again under a name of our own: the gzip layer drops Content-Length from every
                # answer it compresses (which is every browser's), so the page's size check read nothing.
                headers[_FILE_SIZE_HEADER] = resp.headers["content-length"]
            # Agent-authored files serve from the SAME origin as the app and
            # its injected key. The UI only ever inlines images and PDFs —
            # but a pasted /api/download/x.html URL would render agent HTML
            # same-origin. Force HTML-ish types to download instead, and
            # never let the browser sniff its way to the same place.
            headers["x-content-type-options"] = "nosniff"
            ctype = headers.get("content-type", "").lower()
            if "html" in ctype or "xml" in ctype or "svg" in ctype:
                headers["content-disposition"] = "attachment"
        except Exception:
            if resp is not None:
                # Read the error body BEFORE closing: `raise_for_status()` on
                # a streamed response leaves it unread, and the handler's
                # `_upstream_failure` then has nothing to report but the
                # status. BOUNDED — httpx's read timeout is per-GAP, not
                # total, so an unbounded read of an error body can hang for
                # the whole proxy timeout per chunk (R4 lens A).
                try:
                    await _buffer_error_body(resp)
                finally:
                    # SHIELDED: a client disconnect during the (up to 5s)
                    # buffer window otherwise skips aclose() and strands a
                    # pooled connection — 100 connections, 1800s pool
                    # timeout, so the 101st request parks for half an hour
                    # (R5 lens A).
                    await asyncio.shield(resp.aclose())
            raise

        async def stream_generator():
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            finally:
                await resp.aclose()

        return StreamingResponse(stream_generator(), headers=headers)
    except HTTPException:
        raise
    except Exception as e:
        return _upstream_failure("Download proxy error", e)

@app.post("/api/stt", dependencies=[Depends(verify_interface_key)])
async def stt_proxy(request: Request):
    """Transcribe an uploaded voice clip on nova (stt-service when
    GHOST_STT_URL is set, else the Gemma 4 audio node).

    Formerly a proxy to a Raspberry-Pi voice server that no longer exists;
    now ffmpeg transcode + nova (see interface/voice.py). The wire contract
    is unchanged — app.js reads ``{"text": ...}`` and auto-sends it as a chat
    message — so the existing push-to-talk UI needs no changes.
    """
    try:
        form = await request.form()
        file = form.get("file")
        if file is None:
            return _err_json(400, "Missing 'file' part")
        # A text form field named "file" arrives as a plain str — calling
        # .read() on it raised AttributeError and surfaced as a misleading
        # 502. It's a client error: say so.
        if not hasattr(file, "read"):
            return _err_json(400, "'file' must be an uploaded file, not a text field")
        file_content = await _read_capped_upload(file)
        # turn=1 (a hands-free conversation): also say whether the speaker seems to have finished
        turn = {} if form.get("turn") == "1" else None
        text = await voice.transcribe(file_content, client=_get_http_client(), **({} if turn is None else {"turn": turn}))
        return {"text": text, **(turn or {})}
    except voice.VoiceError as e:
        # Carries its own status so a client-side problem (unusable upload,
        # over-length clip) isn't reported as a backend failure.
        logger.error(f"STT failed: {type(e).__name__}: {e}")
        return _err_json(e.status, str(e))
    except HTTPException:
        raise
    except _StarletteHTTPException as e:
        # §4PR: request.form() raises STARLETTE's class (a malformed or
        # oversized multipart) — a client error, not a 502 at ERROR
        return _err_json(e.status_code, str(e.detail))
    except _ClientDisconnect:
        return _err_json(400, "The client disconnected during the upload.")
    except Exception as e:
        return _upstream_failure("STT proxy error", e, agent=False)

@app.post("/api/tts", dependencies=[Depends(verify_interface_key)])
async def tts_proxy(request: Request):
    """Speak text (nova's tts-service for English, else the local macOS
    synthesiser, see voice.py) and return WAV bytes.

    Formerly a streaming proxy to the (now nonexistent) Pi voice server. Both
    synthesisers are fast, so the response is a single buffered body rather
    than a stream — app.js calls ``res.blob()`` and hands the result to
    ``new Audio()``, which needs the complete object anyway.
    """
    try:
        body = await _parse_json_body(request)
        if not isinstance(body, dict):
            return _err_json(400, "Request body must be a JSON object.")
        if not isinstance(body.get("text", ""), str):   # §4PR: was a 502
            return _err_json(400, "'text' must be a string.")
        audio = await voice.synthesize(body.get("text", ""), client=_get_http_client())
        return Response(content=audio, media_type="audio/wav")
    except voice.VoiceError as e:
        logger.error(f"TTS failed: {type(e).__name__}: {e}")
        return _err_json(e.status, str(e))
    except HTTPException:
        raise
    except Exception as e:
        return _upstream_failure("TTS proxy error", e, agent=False)

# ── Agent API passthrough proxies (2026-07-28) ─────────────────────────
# The workspace UI (sessions rail, notifications, status strip, memory
# correction) consumes agent read/manage endpoints the interface never
# exposed — the browser only ever talks to THIS server (which injects the
# shared key), so each needs an authenticated passthrough. This is an
# explicit ALLOWLIST, not a /{path:path} catch-all: a generic forwarder
# would silently widen the agent surface reachable from the LAN every
# time the agent grows a route.

def _query_pairs(request) -> list:
    """The query as (name, value) pairs in the order sent, repeats included."""
    qp = request.query_params
    return list(qp.multi_items() if hasattr(qp, "multi_items") else qp.items())


async def _proxy_agent_api(request: Request, method: str, upstream_path: str,
                           timeout_s: float = 30.0):
    """Forward a JSON request to the agent API, preserving query params and
    raw body, and propagate the upstream status + JSON body back. Bodies are
    already capped by BodySizeLimitMiddleware; forwarding the raw bytes
    (rather than re-parsing) keeps upstream error semantics intact."""
    client = _get_http_client()
    body = await request.body() if method in ("POST", "DELETE") else None
    headers = _agent_headers(request, extra={
        "Content-Type": request.headers.get("content-type", "application/json")} if body else None)
    try:
        resp = await client.request(
            method, f"http://localhost:8000{upstream_path}",
            # every pair as sent: a dict kept only the last of a repeated parameter
            params=_query_pairs(request) or None,
            content=body if body else None,
            headers=headers,
            timeout=_proxy_timeout(timeout_s),
        )
    except Exception as e:
        # ⚠ This used to read `{e or type(e).__name__}` — a NO-OP, because an
        # exception OBJECT is always truthy, so the `or` never fired and the
        # f-string still rendered an empty `str(e)`. The fix looked right and
        # changed nothing (R3 lens A). Route through the one helper that gets
        # this right, for all 12 allowlist routes including /api/turn/cancel
        # and /api/feedback.
        return _upstream_failure(f"Agent proxy error ({upstream_path})", e)
    if not resp.content:
        # No body is an answer, not a failure (it was `502 {"error": ""}`). 204 and 304 may not carry
        # a body at all; any other status goes out with an empty object.
        if resp.status_code in (204, 304):
            return Response(status_code=resp.status_code)
        return JSONResponse({}, status_code=resp.status_code)
    try:
        payload = resp.json()
    except Exception:
        return _err_json(resp.status_code if resp.status_code >= 400 else 502,
                         resp.text[:300])
    return JSONResponse(payload, status_code=resp.status_code)


@app.get("/api/health", dependencies=[Depends(verify_interface_key)])
async def health_proxy(request: Request):
    """Agent runtime health for the status strip/panel."""
    return await _proxy_agent_api(request, "GET", "/api/health")

@app.get("/api/sessions", dependencies=[Depends(verify_interface_key)])
async def sessions_list_proxy(request: Request):
    return await _proxy_agent_api(request, "GET", "/api/sessions")

@app.post("/api/sessions", dependencies=[Depends(verify_interface_key)])
async def sessions_create_proxy(request: Request):
    return await _proxy_agent_api(request, "POST", "/api/sessions")

def _safe_session_id(session_id: str) -> str:
    """Reject ids that could step OUT of the /api/sessions/ segment.

    quote(safe='') does not encode dots, and httpx normalizes dot
    segments — so a raw `/api/sessions/..` would reach `/api` upstream
    and land in the agent's /{path:path} catch-all, defeating the
    explicit-allowlist design by one segment. Session ids are uuids (or
    our web-* mints); a tight charset costs nothing.

    The charset MIRRORS the store's own id guard
    (``core/sessions._ID_RE`` = ``^[A-Za-z0-9_-]{1,64}$``) on purpose. It
    used to be laxer — dots allowed, 128 chars — so ids the proxy waved
    through were rejected by the store's ``_path()``, which returns None
    and makes every write a silent no-op: the tab looked fine and NOTHING
    persisted (review R1 M10). Fail at the door instead. Keep the two
    patterns in lockstep; the laxer one is always the bug."""
    sid = str(session_id or "")
    if not sid or ".." in sid or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", sid):
        raise HTTPException(status_code=400, detail="Invalid session id")
    return sid


@app.get("/api/sessions/{session_id}", dependencies=[Depends(verify_interface_key)])
async def sessions_get_proxy(request: Request, session_id: str):
    # quote(): same lesson as download_proxy — the decoded path param must
    # be re-encoded before being pasted into the upstream URL.
    return await _proxy_agent_api(
        request, "GET", f"/api/sessions/{quote(_safe_session_id(session_id), safe='')}")

@app.delete("/api/sessions/{session_id}", dependencies=[Depends(verify_interface_key)])
async def sessions_delete_proxy(request: Request, session_id: str):
    return await _proxy_agent_api(
        request, "DELETE", f"/api/sessions/{quote(_safe_session_id(session_id), safe='')}")

# ── Interface-local health + TLS expiry (2026-09-11) ──────────────────
# /api/health is a pure passthrough to the agent, so the UI could not tell
# "agent down" from "interface pool exhausted" from "the certificate is
# about to lapse" — and the Let's-Encrypt-via-Tailscale cert the phone PWA
# depends on had a renewal note in the launcher and nothing watching it.
# On expiry the PWA, the service worker and web push all die at once with
# only a browser interstitial to say why.
TLS_WARN_DAYS = 14
_STARTED_AT = time.time()


def _tls_cert_path(argv=None, env=None) -> "Path | None":
    """The certificate uvicorn was started with: `--ssl-certfile X` or
    `--ssl-certfile=X` on argv (the launcher's form), else GHOST_TLS_CERTFILE."""
    argv = list(sys.argv if argv is None else argv)
    env = os.environ if env is None else env
    for i, a in enumerate(argv):
        if a == "--ssl-certfile" and i + 1 < len(argv):
            return Path(argv[i + 1])
        if a.startswith("--ssl-certfile="):
            return Path(a.split("=", 1)[1])
    if env.get("GHOST_TLS_CERTFILE"):
        return Path(env["GHOST_TLS_CERTFILE"])
    return None


def tls_cert_status(path: "Path | None" = None, now: "datetime | None" = None) -> dict:
    """{cert_file, not_after (ISO), days_left, warn, error}. Never raises."""
    path = _tls_cert_path() if path is None else path
    out = {"cert_file": str(path) if path else None, "not_after": None,
           "days_left": None, "warn": False, "error": None}
    if not path:
        out["error"] = "no certificate configured (plain HTTP?)"
        return out
    try:
        from cryptography import x509
        pem = Path(path).read_bytes()
        cert = x509.load_pem_x509_certificate(pem)
        na = getattr(cert, "not_valid_after_utc", None)
        if na is None:
            na = cert.not_valid_after.replace(tzinfo=timezone.utc)
        now = now or datetime.now(timezone.utc)
        days = (na - now).total_seconds() / 86400.0
        out["not_after"] = na.isoformat()
        out["days_left"] = round(days, 2)
        out["warn"] = days < TLS_WARN_DAYS
    except Exception as e:  # noqa: BLE001 — a health probe reports, never raises
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


async def _tls_expiry_watch():
    """Log the expiry state once a day so the operator sees it in the
    stream, not only in a health probe nobody opened."""
    while True:
        try:
            st = tls_cert_status()
            if st.get("days_left") is not None:
                if st["days_left"] < 0:
                    logger.error("TLS certificate %s EXPIRED %.1f days ago — renew: tailscale cert <host>",
                                 st["cert_file"], -st["days_left"])
                elif st["warn"]:
                    logger.warning("TLS certificate %s expires in %.1f days — renew: tailscale cert <host>",
                                   st["cert_file"], st["days_left"])
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(24 * 3600)


@app.get("/api/interface/health", dependencies=[Depends(verify_interface_key)])
async def interface_health():
    """What the INTERFACE knows about itself (no upstream call)."""
    return {
        "ok": True,
        "uptime_s": round(time.time() - _STARTED_AT, 1),
        "active_tasks": len(active_chat_tasks),
        "buffered_bytes": _total_buffered_bytes(),
        "ws_clients": len(connected_websockets),
        "sse_ping_s": SSE_PING_S,
        "tls": tls_cert_status(),
    }


@app.get("/api/turns", dependencies=[Depends(verify_interface_key)])
async def turns_proxy(request: Request):
    return await _proxy_agent_api(request, "GET", "/api/turns")

@app.post("/api/turn/cancel", dependencies=[Depends(verify_interface_key)])
async def turn_cancel_proxy(request: Request):
    """The agent's turn cancel by request id, passed through (the Stop button, and the page's fallback
    after /api/chat/cancel was refused)."""
    resp = await _proxy_agent_api(request, "POST", "/api/turn/cancel")
    await _note_turn_cancelled(request, resp)
    return resp


async def _note_turn_cancelled(request: Request, resp) -> None:
    """A cancel the agent ACCEPTED on this route stops a turn whose stream a chat task here may still
    relay (the page falls back to this route when /api/chat/cancel was refused). That task ends as a
    stopped one, in the background: the answer to this request does not wait for the drain grace."""
    try:
        verdict = json.loads(bytes(resp.body))
        if not (isinstance(verdict, dict) and verdict.get("cancelled") is True):
            return
        asked = json.loads(await request.body() or b"{}")
        rid = (asked.get("request_id") if isinstance(asked, dict) else None) or verdict.get("request_id")
    except Exception:  # noqa: BLE001 — bookkeeping only; the agent's answer goes back as it is
        return
    if not rid or not isinstance(rid, str):
        return
    _mark_tasks_stopped(verdict, rids=[rid])


#: How long after its stream ended a task can still be marked as stopped. A hard cancel tears the stream
#: down first and answers the cancel a moment later: by then the task is "done", and left unmarked it was
#: pushed as "Reply ready" and replayed to a later reader as a whole reply.
STOP_LATE_MARK_S = 30.0


def _may_be_marked_stopped(t: dict, now: float) -> bool:
    if t.get("cancelled"):
        return False
    if not t.get("done"):
        return True
    # ended already (the agent ends a hard-stopped stream with its end marker too, so the marker does
    # not tell a whole reply from a stopped one; the agent accepting the cancel does): only a reply nobody confirmed reading, and only just now. A reply that was read
    # (acked), or that ended long ago, is a finished reply whatever is cancelled afterwards.
    return (not t.get("client_acked")
            and now - float(t.get("finished_at") or now) <= STOP_LATE_MARK_S)


def _mark_tasks_stopped(verdict: dict, rids=(), session: str = "") -> list:
    """Mark the chat task(s) of a turn the agent says it stopped, and end their relays in the background
    (the caller's answer does not wait for the drain grace). By the request ids the agent or the caller
    named; with none named, the newest task of ``session``. Returns the tasks marked."""
    now = time.time()
    rids = {r for r in rids if isinstance(r, str) and r}
    tasks = list(active_chat_tasks.values())
    if rids:
        hit = [t for t in tasks if t.get("request_id") in rids and _may_be_marked_stopped(t, now)]
    elif session and isinstance(session, str):
        hit = [t for t in tasks if t.get("session_id") == session and not t.get("done")
               and _may_be_marked_stopped(t, now)][-1:]
    else:
        hit = []
    for t in hit:
        t["cancelled"] = True                     # now: the push probe and the next reader see it at once
        t["stop_verdict"] = verdict
        job = asyncio.create_task(_finish_stopped_task(t, verdict))
        _push_probe_tasks.add(job)            # held, and cancelled with the rest at shutdown
        job.add_done_callback(_push_probe_tasks.discard)
    return hit


async def _note_inbox_stop(request: Request, resp) -> None:
    """A stop WORD sent to the turn inbox: the agent answers `path: "cancel"` and has stopped the turn(s)
    it names (`request_ids`). The page sends nothing else, so this is the only moment this server learns
    of it: the chat task ends as a stopped one, exactly as after `/api/turn/cancel`."""
    try:
        answer = json.loads(bytes(resp.body))
        if not (isinstance(answer, dict) and answer.get("path") == "cancel"):
            return
        named = answer.get("request_ids")
        rids = [answer.get("request_id")] + (list(named) if isinstance(named, list) else [])
        rids = [r for r in rids if isinstance(r, str) and r]
        asked = json.loads(await request.body() or b"{}")
        session = asked.get("session_id") if isinstance(asked, dict) else ""
    except Exception:  # noqa: BLE001 — bookkeeping only; the agent's answer goes back as it is
        return
    _mark_tasks_stopped(answer, rids=rids, session=session if isinstance(session, str) else "")

# §4RZ step 6a: a message sent while this conversation's turn runs. The
# agent answers the path (inject / cancel / status / queue); the page acts
# on it. Status codes and bodies pass through unchanged.
@app.post("/api/turn/inbox", dependencies=[Depends(verify_interface_key)])
async def turn_inbox_proxy(request: Request):
    resp = await _proxy_agent_api(request, "POST", "/api/turn/inbox")
    await _note_inbox_stop(request, resp)
    return resp

@app.post("/api/turn/inbox/leftovers", dependencies=[Depends(verify_interface_key)])
async def turn_inbox_leftovers_proxy(request: Request):
    """Messages the turn accepted but never read — the page sends them as
    normal messages after the reply."""
    return await _proxy_agent_api(request, "POST", "/api/turn/inbox/leftovers")

@app.post("/api/turn/interrupt", dependencies=[Depends(verify_interface_key)])
async def turn_interrupt_proxy(request: Request):
    """Stop the running tool call(s) only; the turn goes on (200 / 404 no
    running turn for this sender / 409 nothing running)."""
    return await _proxy_agent_api(request, "POST", "/api/turn/interrupt")

@app.get("/api/notifications/pending", dependencies=[Depends(verify_interface_key)])
async def notifications_pending_proxy(request: Request):
    return await _proxy_agent_api(request, "GET", "/api/notifications/pending")

@app.post("/api/notifications/ack", dependencies=[Depends(verify_interface_key)])
async def notifications_ack_proxy(request: Request):
    return await _proxy_agent_api(request, "POST", "/api/notifications/ack")

@app.post("/api/memory/correct", dependencies=[Depends(verify_interface_key)])
async def memory_correct_proxy(request: Request):
    return await _proxy_agent_api(request, "POST", "/api/memory/correct")

@app.post("/api/memory/delete", dependencies=[Depends(verify_interface_key)])
async def memory_delete_proxy(request: Request):
    return await _proxy_agent_api(request, "POST", "/api/memory/delete")

@app.post("/api/feedback", dependencies=[Depends(verify_interface_key)])
async def feedback_proxy(request: Request):
    """Human outcome label (👍/👎 on an agent reply) → the agent's
    corrections sidecar. Body: {request_id, signal, note?, source?}."""
    return await _proxy_agent_api(request, "POST", "/api/feedback")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
