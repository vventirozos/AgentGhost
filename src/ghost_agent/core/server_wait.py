"""§5BI: a running request waits for a model server that restarts.

Owner's rule: up to ``WAIT_MAX_S`` in all, said in one progress line, ended by a Stop at once (the wait is an ordinary
``await``: whoever cancels the call cancels it). What counts as "away" is a connection refused or lost before any part
of the answer, an HTTP 503, the same said as the first event of a stream (`event_as_error`), and a server that takes
the connection but answers nothing (`ServerWait.answers`): Splash listens before it loads its model.

Who may wait how long is one piece of knowledge per client (`_Known`), not one per call:
  * the calls of one request share that request's 60 seconds, until one of its answers is complete;
  * background calls share the OUTAGE's 60 seconds, so a server that is gone does not cost each of them a minute; and
    before each new try they stand back while the owner is being served;
  * a call with a deadline of its own never waits past it.
"""
import asyncio
import inspect
import json
import logging
import math
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import httpx

from ..utils.logging import Icons, pretty_log

logger = logging.getLogger("GhostAgent")

#: a sent request without an answer for this long: the server is asked a small question, answered within PING_S or not
SILENT_S = 2.5
PING_S = 1.5
WAIT_MAX_S = 60.0
#: an outage nobody saw for this long is over: the next failure is a new one
OUTAGE_FORGOTTEN_S = 600.0
RESTARTING = "The model server is restarting, waiting for it."
BUSY = "The model server is busy, waiting for it."
#: Splash 1.9.x: the codes of a server that has no engine now. Its other 503s (a full queue) are a server that works.
_GONE_CODES = frozenset({"engine_recovering", "runtime_unavailable", "server_shutdown"})
_REQUESTS_MAX = 64


def _error_of(frame: Any) -> Dict[str, Any]:
    err = frame.get("error") if isinstance(frame, dict) else None
    return err if isinstance(err, dict) else {}


def away_line(exc: BaseException) -> str:
    """The progress line for a failure that waiting can mend, or "" for any other. Only for a call that has had no part
    of its answer: the caller knows that."""
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadError,
                        httpx.WriteError)):
        return RESTARTING
    if not isinstance(exc, httpx.HTTPStatusError) or exc.response.status_code != 503:
        return ""
    try:
        err = _error_of(exc.response.json())
    except Exception:  # noqa: BLE001 — no body, not read, not JSON: a 503 all the same
        err = {}
    code = err.get("code")
    # llama-server says {"code": 503, "message": "Loading model", "type": "unavailable_error"}
    return BUSY if isinstance(code, str) and code not in _GONE_CODES else RESTARTING


def _gone(code: Any) -> bool:
    """Splash's codes; 503 is llama-server's, also as an event: "server is shutting down" ends its open streams."""
    return code == 503 or code in _GONE_CODES


def server_gone(frame: Any) -> bool:
    """Does this error frame of a stream say that the server went away in the middle (ours or Splash's own)?"""
    return isinstance(frame, dict) and (frame.get("server_gone") is True or _gone(_error_of(frame).get("code")))


def read_frame(line: Any) -> Tuple[bool, bool, Optional[Dict[str, Any]]]:
    """(carries a part of the answer, is a regular end, the frame when it is an error) of one line of a chat stream.

    A regular end, for both engines: the chunk with a ``finish_reason`` (Splash and llama-server send it last of the
    choices), the usage chunk after it (no choices), or ``[DONE]``. An error frame is an end that was said, too."""
    if isinstance(line, (bytes, bytearray)):
        line = line.decode("utf-8", "replace")
    if not isinstance(line, str) or not line.startswith("data:"):
        return False, False, None
    body = line[5:].strip()
    if body == "[DONE]":
        return False, True, None
    try:
        frame = json.loads(body)
    except ValueError:
        return False, False, None
    if not isinstance(frame, dict):
        return False, False, None
    choices = frame.get("choices")
    if frame.get("error") and not choices:
        return False, True, frame
    if not choices:
        return False, isinstance(frame.get("usage"), dict), None
    first = choices[0] if isinstance(choices, list) and isinstance(choices[0], dict) else {}
    delta = first.get("delta") or {}
    part = any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls"))
    return part, bool(first.get("finish_reason")), None


def event_as_error(frame: Dict[str, Any], request: httpx.Request) -> Optional[httpx.HTTPStatusError]:
    """The refusal a server sent as the first event of a stream, as the HTTP error it would have been: Splash answers
    200 and a keep-alive after 2 s of waiting, so any later refusal can only be an event. None: not a refusal."""
    err = _error_of(frame)
    if err.get("type") == "invalid_request_error":
        status = 400
    elif _gone(err.get("code")):
        status = 503
    else:
        return None
    return httpx.HTTPStatusError(f"HTTP {status}: {err.get('message') or 'no reason given'}", request=request,
                                 response=httpx.Response(status, json=frame, request=request))


async def sse_lines(resp: Any):
    """The lines of a stream, cut at ``\\n`` only. httpx's ``aiter_lines`` also cuts at U+2028, U+2029 and U+0085, which
    may stand raw inside a JSON string: that chunk was then lost without a word."""
    if not isinstance(resp, httpx.Response):
        async for line in resp.aiter_lines():           # a stand-in that has lines of its own
            yield line
        return
    held = []
    async for part in resp.aiter_bytes():
        *whole, rest = part.split(b"\n")
        for piece in whole:
            held.append(piece)
            yield b"".join(held).rstrip(b"\r").decode("utf-8", "replace")
            held.clear()
        if rest:
            held.append(rest)
    if held:
        yield b"".join(held).rstrip(b"\r").decode("utf-8", "replace")


def let_go(task: "asyncio.Future") -> None:
    """End a sent request nobody waits for any more; an answer that came in the same moment is closed."""
    if not task.done():
        task.cancel()
    elif not task.cancelled() and task.exception() is None and hasattr(task.result(), "aclose"):
        asyncio.ensure_future(task.result().aclose())


class _Known:
    """What one client knows about its model server being away."""

    def __init__(self):
        self.requests: "OrderedDict[str, Dict[str, float]]" = OrderedDict()
        self.since = self.last = 0.0                    # the outage: first and latest failure seen (0 = none)

    def failed(self, now: float) -> None:
        if not self.since or now - self.last > OUTAGE_FORGOTTEN_S:
            self.since = now
        self.last = now

    def request(self, rid: str) -> Dict[str, float]:
        rec = self.requests.setdefault(rid, {"used": 0.0, "base": 0.0, "open": 0})
        self.requests.move_to_end(rid)
        while len(self.requests) > _REQUESTS_MAX:
            self.requests.popitem(last=False)
        return rec

    def answered(self, rid: str) -> None:
        self.since = self.last = 0.0
        self.requests.pop(rid, None)


def known(client: Any) -> _Known:
    k = getattr(client, "_server_known", None)
    if not isinstance(k, _Known):
        k = client._server_known = _Known()
    return k


class ServerWait:
    """The waiting of ONE call to the main server. After a failure `pause` says how long to sleep before the next try,
    or None to give up; `line` is what a stream has to show itself when no progress list is open."""

    def __init__(self, client: Any, rid: str = "", *, background: bool = False, deadline: Optional[float] = None):
        self.client, self.known = client, known(client)
        self.rid = "" if background or rid in ("", "SYSTEM") else rid
        self.background, self.deadline = background, deadline
        self.tries, self._t0, self._slept = 0, 0.0, 0.0
        self._rec: Optional[Dict[str, float]] = None
        self._shown, self.line, self._over = False, "", False

    def pause(self, exc: BaseException, since: Optional[float] = None) -> Optional[float]:
        """``since``: the call has been silent from then on (else: it failed now). Silence is said at once."""
        line = away_line(exc)
        if not line:
            return None
        now = time.monotonic()
        if line == RESTARTING:
            self.known.failed(now)
        if not self.tries:
            self._t0 = now if since is None else since
            if self.rid:
                self._rec = self.known.request(self.rid)
                if not self._rec["open"]:
                    self._rec["base"] = self._rec["used"]
                self._rec["open"] += 1
        spent = max(now - self._t0, self._slept)
        if self._rec is not None:
            self._rec["used"] = max(self._rec["used"], self._rec["base"] + spent)
            left = WAIT_MAX_S - self._rec["used"]
        else:
            left = WAIT_MAX_S - max(spent, now - self.known.since if self.known.since else 0.0)
        if self.deadline is not None:
            left = min(left, self.deadline - now)
        if left <= 0:
            if self.tries and not self._over:
                self._over = True
                pretty_log("Model Server", f"still away after {spent:.0f} s — giving up", level="ERROR", icon=Icons.FAIL)
            return None
        self.tries += 1
        wait = min(3.0, max(1.0, float(self.tries), _retry_after(exc)), left)
        self._slept += wait
        if self.tries == 1:
            pretty_log("Model Server", f"{line} ({type(exc).__name__}; at most {left:.0f} s)", level="WARNING",
                       icon=Icons.RETRY)
        # one lost connection is not a restart: said from the second on
        if (self.tries > 1 or since is not None) and not self._shown:
            self._shown = True
            from .progress import server_wait_line
            if not server_wait_line(line):
                self.line = line
        return wait

    async def sleep(self, seconds: float, label: str = "") -> None:
        await asyncio.sleep(seconds)
        if await self._pinged():
            await self._other_model()
        if self.background:                             # the owner's request asks the returning server first
            await self.client._wait_for_foreground_clear(label)

    async def _other_model(self) -> bool:
        """The server is back: does it run another model now? (The agent asks, and lines itself up with it.)"""
        back = getattr(self.client, "on_server_back", None)
        return bool(await back()) if inspect.iscoroutinefunction(back) else False

    async def _pinged(self) -> Optional[bool]:
        """Does the server answer anything now? ``/health`` is answered beside running work by both engines, and by
        Splash only once it is loaded. None: cannot be told from here."""
        try:
            resp = await self.client.http_client.get("/health", timeout=PING_S)
            return resp.status_code != 503
        except httpx.PoolTimeout:                       # our own connections are all in use
            return None
        except httpx.TransportError:
            return False
        except Exception:  # noqa: BLE001 — a client that cannot ask
            return None

    async def answers(self, sent: "asyncio.Future", until: Optional[float] = None):
        """Wait for a request just sent. A long silence can be right (a queue, a long prompt, an answer that is not
        streamed), so the server is ASKED: while it answers nothing at all, the silence is the wait for a restart, from
        the send on. Yields the frames of `take_line` / `hide`; raises ConnectTimeout when the time is over, and
        asyncio.TimeoutError at ``until``."""
        begun, step, alive = time.monotonic(), SILENT_S, False
        while True:
            left = None if until is None else max(0.0, until - time.monotonic())
            waits = [w for w in (None if alive else step, left) if w is not None]
            await asyncio.wait({sent}, timeout=min(waits) if waits else None)
            if sent.done():
                return
            if left is not None and time.monotonic() >= until:
                raise asyncio.TimeoutError()
            if alive:
                continue
            ping = asyncio.ensure_future(self._pinged())
            try:
                await asyncio.wait({sent, ping}, return_when=asyncio.FIRST_COMPLETED)
                if sent.done():
                    return
                said = ping.result()
            finally:
                ping.cancel()
            if said is not False:
                alive = said is True
                frame = self.hide()
                if alive and self.tries and await self._other_model() and not sent.done():
                    # this request still has the form of the model that is gone: `pause` sends it again
                    raise httpx.ConnectTimeout("the model server came back with another model")
            else:
                exc = httpx.ConnectTimeout("the model server takes the connection but does not answer")
                step = self.pause(exc, since=begun)
                if step is None:
                    raise exc
                step = max(0.0, step - PING_S)          # the question takes the rest of the pause
                frame = self.take_line()
            if frame:
                yield frame

    async def answer(self, call: Any) -> Any:
        """`answers` for a call that shows nothing itself: its result."""
        sent = asyncio.ensure_future(call)
        try:
            async for _ in self.answers(sent):
                pass
            return sent.result()
        finally:
            if not sent.done():
                let_go(sent)

    def take_line(self) -> Optional[bytes]:
        """The frame a stream yields for its reader to show (`wait_text`), once per change."""
        line, self.line = self.line, ""
        return _line_frame(line) if line else None

    def hide(self) -> Optional[bytes]:
        """The line goes: the server answers again, or the call gives up. What was waited stays counted. A frame where
        `take_line` gave one."""
        shown, self._shown, self.line = self._shown, False, ""
        if not shown:
            return None
        from .progress import server_wait_line
        return None if server_wait_line("") else _line_frame("")

    def close(self) -> None:
        """The call is over, however it ended."""
        if self._rec is not None:
            self._rec["open"] = max(0, self._rec["open"] - 1)
            self._rec = None
        self.hide()

    def answered(self) -> None:
        """A complete answer: the request has its whole minute again, and the outage is over."""
        over = bool(self.known.since)
        self.known.answered(self.rid)
        if over:
            # the helper pools live on the same server: their breaker need not wait out its minute
            from .llm import _node_key
            main, breaker = _node_key(getattr(self.client, "upstream_url", "")), self.client.circuit_breaker
            for url in [u for u, s in list(breaker._states.items())
                        if s.get("state") != "closed" and _node_key(u) == main]:
                breaker.record_success(url)


def _retry_after(exc: BaseException) -> float:
    try:
        value = float(exc.response.headers.get("Retry-After") or 0)            # type: ignore[attr-defined]
        return value if math.isfinite(value) else 0.0
    except (AttributeError, TypeError, ValueError):
        return 0.0


_LINE_PREFIX = b'data: {"ghost": {"server_wait": '


def _line_frame(text: str) -> bytes:
    return _LINE_PREFIX + json.dumps(text).encode() + b'}, "choices": []}\n\n'


def wait_text(chunk: Any) -> Optional[str]:
    """The line of a `take_line` / `hide` frame ("" = it goes), or None for any other chunk."""
    if not isinstance(chunk, (bytes, bytearray)) or not bytes(chunk).startswith(_LINE_PREFIX):
        return None
    return str(json.loads(bytes(chunk)[5:])["ghost"]["server_wait"])
