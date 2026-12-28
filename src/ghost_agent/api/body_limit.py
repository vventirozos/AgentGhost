"""ASGI request-body size cap for the AGENT app (§4DW, 2026-08-29).

The interface server has had `BodySizeLimitMiddleware` for a while; the
agent — the process that binds 0.0.0.0 when a key is configured, and the
one holding every model, index and sandbox handle — had NOTHING. Measured
on 2026-08-29: a single 150 MB POST to `/api/upload` took the live daemon's
RSS from 509 MB to 960 MB, and the body was fully received before any
handler could look at it.

A handler-level cap cannot fix that. Starlette parses the ENTIRE multipart
body (spooling to disk) before the endpoint function is entered, and
`request.json()` reads the whole body into RAM first. By the time
`_read_capped` runs, the bytes are already here. The cap has to sit at the
ASGI layer, in front of parsing:

  * declared `Content-Length` over the cap  -> 413 immediately, body never
    read;
  * chunked / undeclared                    -> count bytes as they arrive
    and abort the moment the running total crosses the cap.

`BodyTooLarge` is a BaseException so it survives FastAPI's body-parsing
`except Exception` and the handlers' own broad excepts. Every method is
capped (the catch-all proxy forwards the body of any method it serves), and
the larger caps go only to a POST on the exact path of a route that takes
such a body.

Deliberately NOT shared with the interface's copy: the two servers are
separate processes with separate launchers, the interface runs as a plain
module with `cwd=interface/` and cannot import `ghost_agent`, and their
path tables differ (the interface has `/api/stt`, which the agent has no
route for). `tests/test_http_surface_hardening_4dw.py` pins the two against
one shared corpus so they cannot drift apart silently.
"""

from __future__ import annotations

import os

from fastapi.responses import JSONResponse


def _env_num(name: str, default: int) -> int:
    """Env override that cannot crash the process at IMPORT.

    This module is imported by `create_app()` inside a LaunchDaemon with
    KeepAlive. A typo'd or EMPTY value (`export X="$UNSET"`) raising here
    would be an import-time crash -> exit -> relaunch -> same crash,
    forever, with no endpoint left to report the outage. Same reasoning,
    and same idiom, as `interface/server.py::_env_num`.
    """
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return int(default)
    try:
        val = int(str(raw).strip())
    except (TypeError, ValueError):
        return int(default)
    return val if val > 0 else int(default)


#: §5BA: a file for the sandbox goes from the socket to disk and is never held in memory. The web server
#: (interface/server.py, a separate program) states the same number; a test holds the two together.
UPLOAD_LIMIT_BYTES = 1024 * 1024 * 1024
#: a workspace archive is unpacked from memory, so it keeps the smaller limit
WORKSPACE_LOAD_LIMIT_BYTES = 100 * 1024 * 1024
#: what an upload leaves free on the disk: the databases and the log live there too
DISK_RESERVE_BYTES = 1024 * 1024 * 1024


def max_upload_bytes() -> int:
    return _env_num("GHOST_AGENT_MAX_UPLOAD_BYTES", UPLOAD_LIMIT_BYTES)


def max_workspace_load_bytes() -> int:
    return min(WORKSPACE_LOAD_LIMIT_BYTES, max_upload_bytes())


def too_large(what: str, size, cap: int) -> str:
    """The refusal a person reads."""
    def mb(n):
        return f"{n / (1024 * 1024):,.0f} MB"
    return f"{what} is too large" + (f" ({mb(size)})" if size else "") + f": the limit is {mb(cap)}."


#: sizes of the uploads that are being received or stored now
_in_flight: list = []


def no_room(size: int, target=None):
    """Why an upload of ``size`` bytes does not fit, or None. It is received into the temp folder and then written to
    ``target`` (the sandbox): twice on one disk, or once on each of two. Uploads under way count whole: a part of them
    may be on the disk already, which errs on the side of room for the databases."""
    import shutil
    import tempfile
    disks = {}                                  # by total size: two volumes of one APFS pool share their free space
    for folder in (tempfile.gettempdir(), target or tempfile.gettempdir()):
        try:
            use = shutil.disk_usage(folder)
        except OSError:
            use = None
        if use is not None:
            disk = disks.setdefault(use.total, [use.free, 0])
            disk[:] = [min(disk[0], use.free), disk[1] + 1]
    for free, copies in disks.values():
        need = copies * (size + sum(_in_flight)) + DISK_RESERVE_BYTES
        if free < need:
            return (f"Not enough free disk space for this upload: {free / (1024 * 1024):,.0f} MB are free, it needs "
                    f"{need / (1024 * 1024):,.0f} MB while it is stored"
                    + (f" beside {len(_in_flight)} other upload(s) under way" if _in_flight else "") + ".")
    return None


def _sandbox_of(scope):
    try:
        return str(scope["app"].state.agent.context.sandbox_dir)
    except (KeyError, AttributeError):
        return None


def max_json_bytes() -> int:
    return _env_num("GHOST_AGENT_MAX_JSON_BYTES", 10 * 1024 * 1024)


def max_workspace_json_bytes() -> int:
    """A workspace save carries a whole conversation, so it legitimately
    needs more than a chat turn — but bounded, and parsed as JSON."""
    return _env_num("GHOST_AGENT_MAX_WORKSPACE_JSON_BYTES", 64 * 1024 * 1024)


# Multipart framing (boundaries, part headers) rides on top of the file
# bytes, so upload paths get slack above the file cap — otherwise a file at
# exactly the cap is rejected for its envelope.
UPLOAD_CAP_SLACK_BYTES = 1024 * 1024

# Paths that carry a FILE, not JSON. Matched EXACTLY, as the router matches
# them: any other spelling (`/api/upload/`, `//api/upload`) is served by the
# catch-all proxy, which reads its body into memory, and gets the JSON cap.
UPLOAD_PATHS = {"/api/upload": max_upload_bytes, "/api/workspace/load": max_workspace_load_bytes}

# Paths whose JSON is legitimately larger than a chat turn.
JSON_CAP_OVERRIDES = {"/api/workspace/save": max_workspace_json_bytes}

# The one method the routes above answer. Every other method on these paths
# reaches the catch-all too.
_BIG_CAP_METHOD = "POST"


class BodyTooLarge(BaseException):
    """Raised by the counting receive when a body overflows.

    A BaseException on purpose: it must sail through FastAPI's body-parsing
    `except Exception` (which would remap it to a generic 400) and through
    the handlers' own broad `except Exception` blocks (which would remap it
    to a 502) so the middleware can convert it into a proper 413.
    """

    def __init__(self, cap: int):
        self.cap = cap


def cap_for_path(path, method: str = "POST") -> int:
    """The byte ceiling for one request: the larger caps for a POST to exactly
    an upload or workspace-save path, the JSON cap for everything else."""
    path = str(path or "")
    if str(method or "").upper() == _BIG_CAP_METHOD:
        if path in UPLOAD_PATHS:
            return UPLOAD_PATHS[path]() + UPLOAD_CAP_SLACK_BYTES
        override = JSON_CAP_OVERRIDES.get(path)
        if override is not None:
            return override()
    return max_json_bytes()


def _request_path(scope) -> str:
    """The path as the client sent it. `scope["path"]` is percent-decoded, so
    two spellings can decode to one; the raw one is compared when it is there,
    and a raw spelling that differs from the route's never gets the larger
    cap (the smaller cap on a real route is the safe direction)."""
    raw = scope.get("raw_path")
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).split(b"?", 1)[0].decode("latin-1")
    return str(scope.get("path") or "")


class BodySizeLimitMiddleware:
    """Reject oversized request bodies BEFORE any parsing happens."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        # Every method is capped: the catch-all proxy forwards a GET's body too.
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = _request_path(scope)
        cap = cap_for_path(path, scope.get("method"))
        is_file = path in UPLOAD_PATHS and str(scope.get("method") or "").upper() == _BIG_CAP_METHOD
        limit = cap - UPLOAD_CAP_SLACK_BYTES if is_file else cap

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
                {"error": too_large("The file", declared, limit) if is_file else
                          f"Request body too large "
                          f"({declared} > {cap} byte cap)"},
                status_code=413,
            )(scope, receive, send)
            return
        # an undeclared size (chunked) counts as the most it may be only when the disk could not take that
        takes = declared if declared is not None else cap
        full = no_room(takes, _sandbox_of(scope)) if is_file else None
        if full:
            await JSONResponse({"error": full}, status_code=507)(scope, receive, send)
            return
        if is_file:
            _in_flight.append(takes)

        received = 0
        response_started = False

        async def counting_receive():
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body") or b"")
                if received > cap:
                    raise BodyTooLarge(cap)
            return message

        async def tracking_send(message):
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except BodyTooLarge as exc:
            # A clean 413 is only possible while the app has not started
            # responding; otherwise re-raise and let the connection drop —
            # the alternative is a corrupt half-response.
            if response_started:
                raise
            await JSONResponse(
                {"error": too_large("The file", 0, limit) if is_file else
                          f"Request body too large (> {exc.cap} byte cap)"},
                status_code=413,
            )(scope, receive, send)
        finally:
            if is_file:
                _in_flight.remove(takes)
