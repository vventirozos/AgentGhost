from ..core import model_profile as _model_profile   # §4VM
from ..core import call_text as _call_text
import asyncio
import concurrent.futures
import datetime
import errno
import functools
import json
import re
import stat as _stat
import sys
import threading
import time
import uuid
import httpx
import os
import io
import zipfile
from pathlib import Path
from fastapi import APIRouter, Request, BackgroundTasks, Security, HTTPException, Depends, Response, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.security.api_key import APIKeyHeader
from starlette.background import BackgroundTask
from ..utils.helpers import get_utc_timestamp
from ..utils.helpers import env_positive
import logging
from ..utils.logging import (Icons, pretty_log, ORIGIN_PROBE, PROBE_REQUEST_PREFIX, is_probe_request_id,
                             client_deadline_context, parse_requester_role,
                             requester_role_context, parse_requester_member,
                             requester_member_context)

logger = logging.getLogger("GhostAgent")

#: §4SD: an SSE comment sent while a streamed turn runs without text — with no
#: time ceiling a build can run for hours of tool calls with no byte on the
#: wire, and a client's read timeout (the web interface: GHOST_CHAT_TIMEOUT,
#: 4 h) would hang up and cancel it. SSE parsers ignore comment lines.
STREAM_KEEPALIVE_S = 30.0
STREAM_KEEPALIVE_FRAME = b": keepalive\n\n"

#: §4RD: the session's copy of a streamed reply the client closed mid-way
STREAM_CUT_NOTE = "_(Reply cut off: the stream was closed before it ended.)_"

#: §5AU: the most a request that got the turn lock spends on reading again what the
#: one in front of it in its conversation stored, once that is being written
HISTORY_WAIT_S = 1.0
#: §5AU r3: …and how long it waits before that for a streamed final that is still being
#: generated, and for a client that has stopped taking it
STREAMED_REPLY_WAIT_S = 15.0
STALLED_CLIENT_WAIT_S = 0.5
#: §5AU: how long the store of a request the client left waits for its turn to
#: unwind, and for one that was already being finished
CLOSED_TURN_WAIT_S = 15.0
FINISHING_TURN_WAIT_S = 600.0


#: §5AU: a request stopped before any text of its reply: the store keeps the
#: question alone (`_persist_session` reads the note)
_STOPPED_ALONE = "_(Turn cancelled: cancelled by user.)_"


class _SessionWrite:
    """§5AU: one request's place in its conversation: ``ran`` once it holds the
    turn lock, ``storing`` once its text is known and being written, ``done``
    once it is stored (or never will be). ``sending`` is when the piece its
    client is being sent now was handed over, 0.0 between two pieces."""
    __slots__ = ("ran", "storing", "done", "sending")

    def __init__(self):
        self.ran, self.storing, self.done = False, False, asyncio.Event()
        self.sending = 0.0

    def being_answered(self) -> bool:
        """Its reply is still being generated for a client that takes it."""
        return (self.ran and not self.storing and not self.done.is_set()
                and not (self.sending and time.monotonic() - self.sending >= STALLED_CLIENT_WAIT_S))


def _session_writes(agent, session_id: str) -> list:
    """The conversation's requests not stored yet, oldest first (a copy)."""
    return list((agent.__dict__.get("_session_writes") or {}).get(session_id) or [])


def _stores_finished(agent) -> dict:
    """How many requests of each conversation are over: a change tells a reader that
    what it read may be old."""
    return agent.__dict__.setdefault("_session_stores_finished", {})


def _session_write_done(agent, session_id: str, mine) -> None:
    if not mine.done.is_set():
        _over = _stores_finished(agent)
        _over[session_id] = _over.get(session_id, 0) + 1
    mine.done.set()
    table = agent.__dict__.get("_session_writes") or {}
    rows = table.get(session_id) or []
    if mine in rows:
        rows.remove(mine)
    if not rows:
        table.pop(session_id, None)


async def _wait_for_writes(rows, timeout: float) -> None:
    end = time.monotonic() + timeout
    for r in rows:
        left = end - time.monotonic()
        if left <= 0:
            return
        try:
            await asyncio.wait_for(r.done.wait(), left)
        except asyncio.TimeoutError:
            return

# ── Store calls off the event loop (§4GI, 2026-09-13) ─────────────────────────
# The operator "surgery" routes (memory correct/delete; until §4TD also the
# lesson-twin delete and the lesson quarantine, removed with the lesson store)
# called the vector store DIRECTLY from an `async def` handler.
# `VectorMemory.correct_fragment` takes the store's `threading.RLock` — the
# same lock the idle tick's maintenance holds from a worker thread for
# seconds. That froze the event loop:
# every SSE stream, `/api/health` and the reaper stalled for the duration,
# and past `GHOST_STREAM_IDLE_TIMEOUT` the user's turn was aborted as an
# "upstream stall". ONE helper now runs every such call in a worker thread
# under a bounded wait; `tests/test_4gi_api_routes.py` enumerates the
# handlers from the AST and fails if a store call bypasses it.
# §4GI: `env_positive`, not a bare float() — a typo in the env var would
# otherwise raise at MODULE IMPORT and the agent would not boot
# (tests/test_env_timeout_constants.py caught the first version).
_STORE_CALL_TIMEOUT_S = max(1.0, env_positive("GHOST_STORE_CALL_TIMEOUT", 30.0))


class StoreCallTimeout(Exception):
    """A store call did not return inside `_STORE_CALL_TIMEOUT_S`."""


# ⚠ STORE CALLS GET THEIR OWN POOL (§4GJ round 4, 2026-09-13). The first
# version used `asyncio.to_thread`, which runs on the loop's DEFAULT
# executor — the one every other `run_in_executor(None, ...)` in this
# process shares (359 call sites across 38 modules at last count). A store
# call that times out is deliberately NOT cancelled (see below), so each
# timeout ABANDONS a worker of that shared pool for as long as the store
# stays wedged, and nothing bounds how many can pile up. Measured: 20
# wedged store calls blocked an unrelated `asyncio.to_thread` for 3 s, and
# 18 of the abandoned mutations landed after their 504 — i.e. 18 operator
# retries of one stuck route stop every tool call in the agent. A private,
# bounded pool moves the blast radius back inside this module: when it is
# full the next store call queues and answers 504 on its own budget, and the
# sandbox, the file tools and the embedder keep their threads.

def _store_worker_count() -> int:
    """How wide the store pool is. Env-tunable, like its sibling timeout.

    ⚠ IT WAS A HARD-CODED 8 (§4GK round 5) sitting next to an
    env-configurable `_STORE_CALL_TIMEOUT_S`. One `notifications_pending`
    poll issues up to 50 sequential store calls, so the pool width is
    exactly the number an operator watching store 504s wants to move — and
    it was the one number in this pair they could not move without editing
    the source. `env_positive`, not `int(os.getenv(...))`: a typo must not
    raise at module import and stop the agent from booting.
    """
    return max(1, int(env_positive("GHOST_STORE_WORKERS", 8)))


_STORE_EXECUTOR_WORKERS = _store_worker_count()
_STORE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=_STORE_EXECUTOR_WORKERS, thread_name_prefix="ghost-store")
#: Submitted store calls that have not finished. Only used to tell a RUNNING
#: call from a QUEUED one at interpreter exit — see `_shutdown_store_executor`.
_STORE_INFLIGHT = set()


def _shutdown_store_executor(executor=None) -> None:
    """Drop QUEUED store calls at interpreter exit, and never wait.

    ⚠ NOTHING EVER SHUT THIS POOL DOWN (§4GK round 5). Its threads are
    non-daemon — `ThreadPoolExecutor` has not made daemon threads since 3.9
    — so `concurrent.futures.thread`'s own atexit hook joins them, and that
    hook DRAINS the queue first: every store mutation still queued behind a
    wedged one runs during interpreter shutdown, against half-finalised
    modules. Cancelling the queue is the half we control. A call already
    RUNNING in a wedged thread still blocks exit and nothing in-process can
    change that, so name it in the log rather than leave the operator
    staring at a process that will not die.

    ⚠ AND MOVING IT OFF `atexit` GAVE UP `atexit`'s ISOLATION (§4GK round 7).
    `atexit._run_exitfuncs` wraps every callback in its own try/except and
    carries on; `threading._shutdown` does NOT — it walks
    `_threading_atexits` with nothing around the call, so ONE exception out
    of this function skips every hook registered before it, including
    `concurrent.futures`' `_python_exit`, and then the whole non-daemon join
    loop underneath it. The body is not exception-free: it runs at
    finalisation, where `logger.warning` reaches handlers whose streams may
    already be closed (`ValueError: I/O operation on closed file` is the
    ordinary one) — a store-pool warning could take the interpreter's thread
    shutdown with it. So the body carries the isolation the channel no
    longer provides, and the last-resort report goes to the raw stream
    because that is what is left when logging is gone.
    """
    try:
        ex = executor if executor is not None else _STORE_EXECUTOR
        running = [f for f in list(_STORE_INFLIGHT) if f.running()]
        ex.shutdown(wait=False, cancel_futures=True)
        if running:
            logger.warning(
                "%d store call(s) still running at exit — the interpreter "
                "cannot exit until they return (the store is wedged)",
                len(running))
    except BaseException as exc:          # noqa: BLE001 - see the docstring
        try:
            sys.stderr.write(
                f"store-pool shutdown hook failed ({type(exc).__name__}: "
                f"{exc}); continuing interpreter shutdown\n")
        except Exception:                 # pragma: no cover - stderr is gone
            pass


import atexit as _atexit


def _register_store_shutdown(hook=_shutdown_store_executor) -> str:
    """Register `hook` so it runs BEFORE the executor's own shutdown hook.

    ⚠ `atexit.register` MADE THE WHOLE THING DEAD CODE (§4GK round 6).
    `concurrent.futures.thread` registers `_python_exit` through
    `threading._register_atexit`, and `threading._shutdown()` runs those
    hooks — and then JOINS every non-daemon thread — inside
    `wait_for_thread_shutdown()`, which precedes `_PyAtExit_Call`. So the
    executor's hook drained the queue and joined the workers FIRST and
    `_shutdown_store_executor` arrived afterwards with nothing left to
    cancel. Measured on this interpreter against this module: one wedged
    store call, three queued behind it, interpreter exits — all three
    queued mutations RAN during shutdown against half-finalised modules,
    the exact behaviour the docstring above says it prevents. The
    "store is wedged" warning could not fire either (`running` is 0 by
    then), which is why nothing ever looked wrong.

    `threading._register_atexit` runs its hooks in REVERSE registration
    order, before the join loop. `concurrent.futures.thread` is already
    imported by the `ThreadPoolExecutor(...)` above, so its hook is
    registered first and ours runs ahead of it. The name is private, so
    the plain `atexit` path stays as a fallback: a hook that runs late is
    what we had, and it is better than an import error at boot.
    """
    register = getattr(threading, "_register_atexit", None)
    if register is not None:
        register(hook)
        return "threading"
    _atexit.register(hook)           # pragma: no cover - 3.9+ always has it
    return "atexit"


#: Which channel the hook above actually got — read by the pin, and by an
#: operator wondering why queued store calls landed after a shutdown.
_STORE_SHUTDOWN_CHANNEL = _register_store_shutdown()


async def _store_call(fn, *args, timeout: float = None, **kwargs):
    """Run a blocking store method in a worker thread with a bounded wait.

    A call that has STARTED is not cancelled on timeout (a half-applied
    Chroma write is worse than a late one): the handler stops waiting and
    answers 504 while the thread finishes on its own. A call still QUEUED is
    the opposite outcome and gets the opposite treatment — it is cancelled,
    so it cannot land minutes after its own 504. It is a thread of
    `_STORE_EXECUTOR`, never the process-wide default one.

    ⚠ THE DOCSTRING USED TO CLAIM THE FIRST FOR BOTH (§4GK round 5), which
    held only while a worker was free. Once all `_STORE_EXECUTOR_WORKERS`
    are busy, `asyncio.wait_for` cancels a still-queued
    `concurrent.futures.Future` SUCCESSFULLY (measured) and the mutation
    never runs at all. One 504 covered two opposite facts — "your edit
    probably landed, late" and "your edit did not happen" — with nothing on
    the wire to tell them apart. The exception now says which it was.
    """
    budget = float(timeout if timeout is not None else _STORE_CALL_TIMEOUT_S)
    cf = _STORE_EXECUTOR.submit(functools.partial(fn, *args, **kwargs))
    _STORE_INFLIGHT.add(cf)
    cf.add_done_callback(_STORE_INFLIGHT.discard)
    try:
        return await asyncio.wait_for(asyncio.wrap_future(cf), timeout=budget)
    except asyncio.TimeoutError as e:
        # `cancel()` succeeds only for a call that never started — which is
        # precisely the case the old docstring got wrong.
        never_started = cf.cancel()
        raise StoreCallTimeout(
            f"{getattr(fn, '__name__', 'store call')} did not return within "
            f"{budget:.0f}s "
            + (f"(all {_STORE_EXECUTOR_WORKERS} store workers were busy: this "
               f"call never started and has been cancelled — it did NOT take "
               f"effect)"
               if never_started else
               "(the store is busy — a consolidation may hold its lock; the "
               "call is still running and may still take effect)")
        ) from e


def _store_timeout_response(exc: Exception) -> JSONResponse:
    return JSONResponse({"error": str(exc)}, 504)


# ── Proxied inference goes through the main-slot bookkeeping (§4GI) ───────────
# `api_generate` and the catch-all proxy posted straight through
# `http_client`. A chat turn increments `foreground_tasks` (the background
# scheduler's "a user is active" signal), takes `_main_node_lock` for a
# non-streaming main call, and counts a stream in `_inflight_by_url` — the
# stream watchdog's stall verdict reads `_own_inflight(base)` to tell "the
# node is busy with OUR other request" from "the upstream stalled". A proxied
# completion was invisible to all three: a user turn queued behind it was
# aborted as an "Upstream Stream Stall (sole in-flight request)". The two
# routes now do the same bookkeeping, in the same order, through one helper.
import contextlib as _contextlib


@_contextlib.asynccontextmanager
async def _main_node_request(llm, *, hold_lock: bool):
    """Book a request against the MAIN node the way a chat turn does.

    ``hold_lock=True`` mirrors the non-streaming main path (serialised on
    `_main_node_lock`); ``False`` mirrors the streaming path (in-flight
    counted, no lock). Every step is optional on the client (test doubles,
    older clients) — a missing attribute is skipped, never raised on.
    """
    base = str(getattr(llm, "upstream_url", "") or "")
    from ..core import engine as _engine
    hold_lock = hold_lock and not _engine.is_splash()     # §5BI: it runs several and orders them (`LLMClient._main_call`)
    # isinstance, not truthiness: a MagicMock client (the API tests) answers
    # every getattr with a MagicMock, which is neither a lock nor a counter
    fg_lock = getattr(llm, "_foreground_lock", None)
    count_fg = (isinstance(fg_lock, asyncio.Lock)
                and isinstance(getattr(llm, "foreground_tasks", None), int))
    # ⚠ THE RELEASE MUST NOT AWAIT (round 3, 2026-09-13). The first version
    # mutated the counter under `async with fg_lock` at BOTH ends. The
    # decrement lives in a `finally` that runs on client disconnect, and
    # `Lock.acquire()` there is an await point: with the lock contended (a
    # background call polls it about once a second) and a second cancellation
    # delivered — uvicorn's disconnect followed by shutdown — the acquire
    # raises `CancelledError`, the decrement never runs, and
    # `foreground_tasks` stays at 1 for the life of the process. `core/agent`
    # hard-gates the biological tick on that counter, so all idle work stops.
    # Reproduced: 2 cancels + a contended lock leaks; 1 cancel does not.
    #
    # `+=` / `-=` on an int has NO await point, so on one event loop it is
    # already atomic with respect to every other coroutine — the lock buys
    # nothing for a single-statement mutation and costs the release its
    # cancellation-safety. `llm.py`'s own compound reader holds the lock
    # across a two-field read with no await between them, which a synchronous
    # mutation here cannot interleave with. (This is why the in-flight
    # release, a plain `stack.callback`, survived the same cancellation while
    # the counter did not.) `llm.py` keeps its awaited form: those decrements
    # are not on a path a client can cancel.
    if count_fg:
        llm.foreground_tasks = int(llm.foreground_tasks) + 1
    try:
        async with _contextlib.AsyncExitStack() as stack:
            main_lock = getattr(llm, "_main_node_lock", None)
            if hold_lock and isinstance(main_lock, asyncio.Lock):
                await stack.enter_async_context(main_lock)
            # ⚠ COUNT ONLY ON THE PATH THAT DOES NOT HOLD THE LOCK (§4GJ
            # round 4). The first version did both: it took `_main_node_lock`
            # AND `_inflight_inc(base)`. `LLMClient._own_inflight` already
            # adds one for a HELD main lock — that is the documented contract
            # ("a held lock is worth exactly one more in-flight request
            # against the main URL and needs no second counter"), and llm.py's
            # own locked paths deliberately do not increment. So a proxied
            # `/api/generate` counted itself twice: one real stream plus one
            # generate read as 3 against a truth of 2, which on a 2-slot node
            # is exactly the "Stream Stall (Self-Queued)" condition — the
            # watchdog aborted the USER's live stream to make room for a
            # request that did not exist.
            inc, dec = getattr(llm, "_inflight_inc", None), getattr(llm, "_inflight_dec", None)
            if not hold_lock and callable(inc) and callable(dec):
                inc(base)
                stack.callback(dec, base)
            yield
    finally:
        if count_fg:
            llm.foreground_tasks = max(0, int(llm.foreground_tasks) - 1)


#: Client headers that must never reach the upstream: every CREDENTIAL the
#: client sent us, and the full HOP-BY-HOP / body-framing set (RFC 9110 §7.6.1)
#: that belongs to THIS connection and that httpx recomputes for its own.
#:
#: ⚠ FOUR NAMES WAS NOT THE CLASS (§4GJ round 4, 2026-09-13). The first
#: version stripped `x-ghost-key`, `authorization`, `host`, `content-length`
#: and forwarded everything else verbatim — confirmed by driving the real
#: app: `proxy-authorization`, `cookie`, `connection`, `te` and `upgrade`
#: all reached the upstream. `authorization` was stripped because it is a
#: credential, and `proxy-authorization` and `cookie` are the SAME
#: credential class: with a remote `--upstream-url` they leave the machine
#: to a third party. `transfer-encoding` is the framing half: the JSON peek
#: re-feeds the body to httpx as BYTES, so httpx sets its own
#: `Content-Length` — a chunked JSON POST then carried both framings, which
#: 502'd here (confirmed) and hands a laxer upstream a CL.TE desync
#: primitive. Strip the class, not the names that happened to hurt.
_PROXY_STRIP_HEADERS = frozenset({
    # credentials the client presented to THIS API
    "x-ghost-key", "authorization", "proxy-authorization", "cookie",
    # body framing httpx recomputes for its own request
    "host", "content-length", "transfer-encoding",
    # hop-by-hop: they describe this connection, not the proxied one
    "connection", "keep-alive", "proxy-authenticate", "proxy-connection",
    "te", "trailer", "trailers", "upgrade",
})


def _forwardable_headers(headers) -> dict:
    return {k: v for k, v in dict(headers).items() if str(k).lower() not in _PROXY_STRIP_HEADERS}

router = APIRouter()

# Hard ceiling on messages in ONE /api/chat body. The durable store caps a
# session at 600; a request carrying more than this is a client bug or an
# attack, and the merge's DP table is O(stored x incoming).
MAX_REQUEST_MESSAGES = 2000


def _log_internal_error(context_label: str) -> str:
    """Log the current exception under a short correlation id and return the
    id. The wire response gets only the id — never the raw exception text —
    so a malformed-input repro can't reveal internal paths / URLs / Python
    error internals to the client."""
    eid = uuid.uuid4().hex[:8]
    logger.error("[err_id=%s] internal error in %s", eid, context_label, exc_info=True)
    return eid

API_KEY_NAME = "X-Ghost-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

def _mark_foreground(agent, delta: int) -> None:
    """Adjust the llm client's active-user-request counter (see
    LLMClient.foreground_requests — it parks background LLM work for the
    whole life of a user request, not just per LLM call). Tolerant of
    mocked/missing clients: instrumentation must never break a request,
    so it only touches a counter that is actually an int."""
    try:
        llm = getattr(getattr(agent, "context", None), "llm_client", None)
        cur = getattr(llm, "foreground_requests", None)
        if isinstance(cur, int):
            llm.foreground_requests = max(0, cur + delta)
    except Exception:
        pass


def _restamp_sse_request_id(chunk, req_id: str):
    """Rewrite the ``id`` of every JSON ``data:`` frame in ``chunk`` to
    ``chatcmpl-<req_id>`` — the agent's OWN request id.

    ⚠ WHY (2026-09-05). On the streamed-final-generation path the agent
    forwards the upstream llama-server's SSE frames verbatim, and those
    carry llama's completion id (``chatcmpl-`` + 32 random characters).
    Every client that labels a turn (web UI thumbs, CLI) reads the request
    id off the frames — the contract `core/feedback.normalize_request_id`
    documents — so it POSTed llama's id, while the trajectory was filed
    under the agent's ``req_id`` (``4f6dc15d``). ``/api/feedback`` then
    answered "no trajectory found" for EVERY streamed turn, and the
    operator's labels — the scarcest signal the learning stack has — were
    lost silently. Slack was immune only because it mints its own
    ``X-Request-ID``. This is the one choke point every client-bound
    streaming frame passes through, so it is the place to fix the id.

    Bytes in, bytes out; ``[DONE]``, SSE comments, ``event:`` lines and
    anything unparseable pass through untouched. A chunk may carry several
    frames (split on the blank line); each JSON object frame gets the id,
    including ones that had none — the client captures the first ``id`` it
    sees, and an id-less first frame would leave it holding llama's from
    the second."""
    if not req_id:
        return chunk
    try:
        raw = chunk.decode("utf-8") if isinstance(chunk, (bytes, bytearray)) else str(chunk)
    except Exception:  # noqa: BLE001 — undecodable bytes: not ours to touch
        return chunk
    if '"id"' not in raw and "data:" not in raw:
        return chunk
    stamped = f"chatcmpl-{req_id}"
    out = []
    changed = False
    for frame in raw.split("\n\n"):
        stripped = frame.strip()
        if stripped.startswith("data:"):
            payload = stripped[len("data:"):].strip()
            # Only JSON OBJECTS are candidates: `[DONE]`, arrays and prose
            # fail the `{` gate (a separate `[DONE]` test was dead code —
            # the mutation batch proved it equivalent, §4EX).
            if payload.startswith("{"):
                try:
                    d = json.loads(payload)
                except ValueError:
                    d = None
                if isinstance(d, dict) and d.get("id") != stamped:
                    d["id"] = stamped
                    frame = "data: " + json.dumps(d, ensure_ascii=False)
                    changed = True
        out.append(frame)
    if not changed:
        return chunk
    result = "\n\n".join(out)
    return result.encode("utf-8") if isinstance(chunk, (bytes, bytearray)) else result


_SSE_DONE = b"data: [DONE]"
_SSE_STAMPED_ID = re.compile(rb'"id"\s*:\s*"chatcmpl-([A-Za-z0-9_#-]{1,80})"')   # turns.py uniquifies as id#N


def _turn_usage_frame(agent, req_id: str) -> bytes | None:
    """One SSE frame with the turn's token totals (``ghost.usage``), or
    None when unknown — an absent frame is honest, a zero is not (same rule
    as the non-streaming ``usage`` block). Totals are summed across every
    upstream call the turn made so far (tool rounds + final), the same
    counter the trajectory books."""
    try:
        _llm = getattr(getattr(agent, "context", None), "llm_client", None)
        u = _llm.usage_for(req_id) if (_llm is not None and req_id) else None
        # isinstance + int(): a MagicMock client answers anything (see the
        # non-streaming path) — real values only.
        if not isinstance(u, dict) or not u:
            return None
        usage = {
            "prompt_tokens": int(u.get("tokens_in") or 0),
            "completion_tokens": int(u.get("tokens_out") or 0),
            "cached_tokens": int(u.get("cached_tokens") or 0),
            "calls": int(u.get("calls") or 0),
        }
        if int(u.get("unmetered_calls") or 0) > 0:       # §4KV: prompt tokens missing
            usage["unmetered_calls"] = int(u.get("unmetered_calls") or 0)
            usage["tokens_out_estimated"] = int(u.get("tokens_out_estimated") or 0)
        frame = {"id": f"chatcmpl-{req_id}", "object": "chat.completion.chunk",
                 "choices": [], "ghost": {"usage": usage}}
        return f"data: {json.dumps(frame)}\n\n".encode("utf-8")
    except Exception:  # noqa: BLE001 — accounting never breaks a reply
        return None


def _sse_done_at(chunk: bytes) -> int:
    """Offset of a ``data: [DONE]`` FRAME in ``chunk``, else -1. Only at a
    frame start (offset 0 or right after a blank line): the same text inside
    a content delta (a reply about SSE) is JSON, where a newline is the two
    characters ``\\n``, so it never follows a raw blank line (review r1 M1:
    a bare substring search split such a frame and lost reply text)."""
    if chunk.startswith(_SSE_DONE):
        return 0
    at = chunk.find(b"\n\n" + _SSE_DONE)
    return at + 2 if at >= 0 else -1


async def _with_turn_usage(gen, agent, request_id: str | None):
    """Pass the stream through; just before its FIRST ``[DONE]`` frame add
    one ``ghost.usage`` frame (2026-10-27, for the token counters). The
    request id is the agent's own, read off the LAST restamped
    ``chatcmpl-<id>`` frame — the turn registry may have uniquified a
    colliding header id (``id#2``), and usage is booked under that one
    (review r1 m2); the header's id only when no frame carried one.
    Clients stop at the first ``[DONE]``, so a later one gets nothing."""
    req_id = ""
    sent = False
    try:
        async for chunk in gen:
            if not sent and isinstance(chunk, (bytes, bytearray)):
                at = _sse_done_at(chunk)
                for m in _SSE_STAMPED_ID.finditer(chunk if at < 0 else chunk[:at]):
                    req_id = m.group(1).decode("ascii")
                if at >= 0:
                    sent = True
                    frame = _turn_usage_frame(agent, req_id or request_id or "")
                    if frame is not None:
                        if at:
                            yield chunk[:at]
                        yield frame
                        chunk = chunk[at:]
            yield chunk
    finally:
        # For a consumer that closes this generator explicitly. Starlette
        # does not on a disconnect (review r1 m4): both generators are then
        # finalized together, as the body alone was before; the foreground
        # release is _BookedStreamingResponse's either way.
        await gen.aclose()


def _sse_delta_text(chunk) -> str:
    """Extract the assistant text from one SSE chunk the agent's streamer
    emitted (``data: {"choices":[{"delta":{"content": "..."}}]}``).

    Used to reconstruct what the user saw on the streamed-final-generation
    path, which bypasses the finalize tail — without this a session would
    record the user's message and no reply. Anything unparseable (the
    ``[DONE]`` sentinel, an SSE comment, an error frame) contributes "".
    """
    try:
        if isinstance(chunk, (bytes, bytearray)):
            chunk = chunk.decode("utf-8", "replace")
        if not isinstance(chunk, str):
            return ""
        out = []
        for line in chunk.split("\n"):          # §5BI: not at U+2028 / U+0085, which may stand inside the JSON
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if not payload or payload == "[DONE]":
                continue
            d = json.loads(payload)
            for choice in (d.get("choices") or []):
                text = (choice.get("delta") or {}).get("content")
                if isinstance(text, str):
                    out.append(text)
        return "".join(out)
    except Exception:  # noqa: BLE001 — accounting must never break the stream
        return ""


def _sse_is_stream_prefix(chunk) -> bool:
    """§4KO R3: the agent marks the frame that replays the stream prefix (prior
    intermediate text, a rule's outcome line) with ``ghost.stream_prefix`` — text
    that is not this generation's, so no leaked-reasoning cut may touch it."""
    try:
        if isinstance(chunk, (bytes, bytearray)):
            chunk = chunk.decode("utf-8", "replace")
        for line in str(chunk).split("\n"):
            payload = line.strip()[len("data:"):].strip() if line.strip().startswith("data:") else ""
            if payload.startswith("{") and (json.loads(payload).get("ghost") or {}).get("stream_prefix") is True:
                return True
    except Exception:  # noqa: BLE001 — accounting must never break the stream
        return False
    return False


from .bodies import BadBody, flag as _flag, parse_json as _parse_json, read_json_object, scrub_json as _scrub_json  # noqa: E402
from .callers import (PROBE as _PROBE, PROBE_ROW_MARK as _PROBE_ROW_MARK, caller_kind as _caller_kind,  # noqa: E402
                      log_safe as _log_safe)
from .callers import SELF_TEST_UA as _SELF_TEST_UA, key_ok as _key_ok, log_auth_rejected as _log_auth_rejected  # noqa: E402


def get_agent(request: Request):
    return request.app.state.agent

async def verify_api_key(request: Request, api_key: str = Security(api_key_header)):
    """The key, checked on the route as well as in `callers.CallerGate` (one rule,
    `callers.key_ok`): a route mounted on an app without the gate is still closed."""
    agent = get_agent(request)
    if not _key_ok(agent.context.args.api_key, api_key):
        try:
            _ip = request.client.host if request.client else ""
        except Exception:  # noqa: BLE001
            _ip = ""
        _log_auth_rejected(request.url.path, _ip, request.headers.get("user-agent"))
        raise HTTPException(status_code=403, detail="Invalid API Key")
    return api_key


#: §4PP: session ids that key per-conversation agent state (the state of
#: work) but are NOT durable server-side sessions — the client carries the
#: history. The Slack bot's ids.
_CONVERSATION_KEY_PREFIXES = ("slack:",)


def is_conversation_key_only(session_id) -> bool:
    return isinstance(session_id, str) and session_id.startswith(_CONVERSATION_KEY_PREFIXES)

@router.get("/")
async def root_check():
    return Response(content="Ollama is running", media_type="text/plain")

@router.head("/")
async def root_head():
    return Response(content="OK", media_type="text/plain")

@router.get("/api/version")
async def api_version():
    return {"version": "0.1.24"}

@router.post("/api/show")
async def api_show(request: Request):
    return {
        "modelfile": "# Modelfile generated by Ghost Agent\nFROM ghost-model",
        "parameters": "stop \"<|im_start|>\"\nstop \"<|im_end|>\"",
        "template": "<|im_start|>system\n{{ .System }}<|im_end|>\n<|im_start|>user\n{{ .Prompt }}<|im_end|>\n<|im_start|>assistant\n",
        "details": {
            "format": "gguf", "family": "qwen3", "families": ["qwen3"], "parameter_size": "27B", "quantization_level": "Q4_K_M"
        }
    }

@router.get("/api/tags")
async def list_models(request: Request):
    model_name = request.app.state.args.model
    return {
        "models": [
            {
                "name": model_name, "model": model_name, "modified_at": get_utc_timestamp(),
                "size": 1000000000, "digest": "sha256:qwen3.8-27b",
                "details": {"format": "gguf", "family": "qwen3", "families": ["qwen3"], "parameter_size": "27B", "quantization_level": "Q4_K_M"}
            }
        ]
    }

@router.get("/v1/models", dependencies=[Security(verify_api_key)])
async def list_openai_models(request: Request):
    model_name = request.app.state.args.model
    return {
        "object": "list",
        "data": [
            {"id": model_name, "object": "model", "created": int(datetime.datetime.now().timestamp()), "owned_by": "ghost-system"}
        ]
    }


def _youtube_route_health(context) -> dict:
    try:
        from ..memory.youtube_canary import health_view
        return health_view(context)
    except Exception:  # noqa: BLE001 — health must never raise
        return {"state": "unknown"}


@router.post("/api/youtube-canary/run", dependencies=[Security(verify_api_key)])
async def youtube_canary_run(request: Request):
    """Operator trigger (§4KH): start one canary probe now, off-loop, ignoring
    the cadence, the boot delay AND the foreground gate (an explicit request).
    Used after `bin/update-youtube-stack.sh` to get the RECOVERED notice
    without waiting a day. Returns whether a probe STARTED plus the view as it
    was BEFORE this probe; poll `/api/health` → `youtube_route` for the
    result (a probe takes 5–60 s)."""
    agent = get_agent(request)
    try:
        from ..memory.youtube_canary import health_view, maybe_run
        started = bool(maybe_run(agent, force=True))
        return JSONResponse({"started": started, "youtube_route_before": health_view(agent.context),
                             "poll": "/api/health → youtube_route"})
    except Exception:  # noqa: BLE001
        _eid = _log_internal_error("youtube canary run")     # the error text stays in the log
        return JSONResponse({"started": False, "error": f"the check could not start (error id {_eid})"},
                            status_code=500)


# §4SX D5: the Phase C operator route POST /api/operator/run-probe is REMOVED — `run` is advertised to the model,
# and live checks drive it through probe-header chat turns (X-Ghost-Origin: probe).


@router.put("/api/operator/labs/{lab_id}/secrets", dependencies=[Security(verify_api_key)])
async def operator_lab_secrets(lab_id: str, request: Request):
    """§4SX D3: a kept app's secret VALUES are set here by the operator, never through the model (tool args are
    recorded in last_config.json and transcripts). Body {"secret_values": {NAME: value}}. Nothing of the body is
    logged or stored agent-side; the labs host keeps them. Owner origin (a probe header → probe origin: the host
    allows it only on a lab a probe made)."""
    import re as _re
    if not _re.fullmatch(r"lab_[0-9a-f]{8}", lab_id or ""):
        return JSONResponse({"error": "bad lab id"}, status_code=400)
    body = await read_json_object(request)
    vals = body.get("secret_values")
    if not isinstance(vals, dict) or not vals or not all(isinstance(k, str) and isinstance(v, str)
                                                        for k, v in vals.items()):
        return JSONResponse({"error": "body must be {\"secret_values\": {NAME: value, …}}"}, status_code=400)
    ctx = getattr(get_agent(request), "context", None)
    from ..tools.labs import LabsNoAnswer, LabsUnreachable, _call, labs_configured
    if not labs_configured(ctx):
        return JSONResponse({"error": "no labs host is configured"}, status_code=503)
    origin = "probe" if str(request.headers.get("x-ghost-origin") or "").strip().lower() == "probe" else "owner"
    try:
        st, out = await _call(ctx, "PUT", f"/v1/labs/{lab_id}/secrets", origin=origin,
                              json_body={"secret_values": vals}, timeout=120)
    except (LabsUnreachable, LabsNoAnswer) as e:
        return JSONResponse({"error": f"labs host: {type(e).__name__}"}, status_code=502)
    out = out if isinstance(out, dict) else {}
    # the host answers names only — pass that through, never the values
    return JSONResponse({k: out.get(k) for k in ("lab_id", "secrets", "error", "message") if k in out},
                        status_code=st)


def _model_facts() -> dict:
    """§4VM: which model profile is in use and how well tokens are counted."""
    try:
        from ..core import model_boot
        from ..utils.token_counter import calibration
        return {"name": _model_profile.main().name, "why": _model_profile.main_why(),
                "server_model": model_boot.last().get("server_model", ""),
                # §4YP: the engine of the last FINISHED sync (profile and tokenizer made for it)
                "engine": model_boot.last().get("engine", ""),
                "tokens": calibration()}
    except Exception:  # noqa: BLE001
        return {}


def _effort_enabled() -> bool:
    try:
        from ..core.effort import enabled
        return bool(enabled())
    except Exception:  # noqa: BLE001
        return False


def _effort_names() -> dict:
    try:
        from ..core.effort import level_names
        return dict(level_names())
    except Exception:  # noqa: BLE001
        return {}


def _effort_default_known() -> str:
    try:
        from ..core.effort import known_server_default
        return str(known_server_default() or "")
    except Exception:  # noqa: BLE001
        return ""


_MOOD_NEUTRAL = {"label": "neutral", "intensity": 0, "manner": "", "set_at": "", "source": "auto", "cause": "",
                 "held_until": "", "rest": "neutral",
                 # §4UD: the manner's stepped level and end, the ONE label a face shows, why the state is unreadable
                 "manner_intensity": 0, "manner_until": "", "face": "neutral", "problem": "",
                 # §4UG: the pair's two numbers as the owner's view reads them (the face blends its looks by
                 # them), and the mood's shade for a moment (relieved / chastened / proud) with when it was set
                 "p": 0.0, "e": 0.0, "shade": "", "shade_at": "",
                 # §4UG-f: the shade's age by the SERVER's clock (seconds; null without a shade) — a face judges
                 # freshness from it, not from its own clock against the stamp (clock skew)
                 "shade_age_s": None}


def _level(value) -> int:
    """An intensity as health sends it: an int 0–3, anything else 0."""
    return max(0, min(3, value)) if isinstance(value, int) and not isinstance(value, bool) else 0


def _dated_cause(cause: str, at) -> str:
    """§5BH: the mood's cause with how long ago it happened — a face shows it hours later. At most 200 characters."""
    from ..tools.introspect import _exp_age
    age = _exp_age(at) if cause and isinstance(at, str) else ""
    tail = f" ({age})" if age and age != "just now" else ""
    return cause[:200 - len(tail)] + tail


def _health_mood(context) -> dict:
    """The ``mood`` block of ``/api/health`` (2026-09-11; §4TC: one shape, always
    an object): label ("neutral" when there is none), intensity 0–3, the manner
    the owner set with its level now and its end, since when, who set it ("auto"
    | "owner"), the hold's end, where the mood rests, ``face`` — the one label a
    face shows — and ``problem`` ("" unless the state file could not be read).

    §4UD r2: the whole block is made from ONE ``state.mood()`` read (a second
    read let a thumb land between the label and the face, and
    ``SelfModel.stats()`` rebuilt a search index on the event loop — ~50 ms):
    ``face`` is ``selfhood.mood.face_label`` of that view and the resting
    point, the only rule for the look. A read: it never moves the mood. Every
    field is read with a default, so a mock or a boot without a self-model
    gives the neutral block; it never raises."""
    mood = dict(_MOOD_NEUTRAL)
    try:
        from ..selfhood import mood as _M
        _st = getattr(getattr(context, "self_model", None), "state", None)
        # F12: an unreadable state.json reads as neutral — say so beside it
        _problem = getattr(_st, "load_problem", "")
        mood["problem"] = _problem.strip()[:120] if isinstance(_problem, str) else ""
        _rest_fn = getattr(_st, "rest", None)
        _rest = _rest_fn() if callable(_rest_fn) else (0.0, 0.0)
        mood["rest"] = mood["face"] = _M.rest_label(_rest)
        _read = getattr(_st, "mood", None)
        _m = _read() if callable(_read) else None
        _label = getattr(_m, "label", None)
        _n = getattr(_m, "intensity", None)
        if not (isinstance(_label, str) and isinstance(_n, int) and not isinstance(_n, bool)):
            return mood
        # a label no face knows is no mood: label, intensity and face always agree
        _n = max(0, min(3, _n)) if _label in _M.LABELS else 0
        _manner = getattr(_m, "manner", "")
        _manner = _manner if isinstance(_manner, str) else ""
        # the end of the manner's day: the last step still ahead (§4TS: ``(stamp, 0)``)
        _steps = getattr(_m, "manner_steps", ()) or ()
        _last = _steps[-1] if isinstance(_steps, (tuple, list)) and _steps else None
        _until = _last[0] if isinstance(_last, (tuple, list)) and _last and isinstance(_last[0], str) else ""
        _held = getattr(_m, "held_until", "")
        _face = _M.face_label(_label, _n, _rest)
        mood.update({
            "label": _label if _n else "neutral", "intensity": _n,
            "manner": _manner,
            "manner_intensity": _level(getattr(_m, "manner_intensity", 0)) if _manner else 0,
            "manner_until": _until[:40] if _manner else "",
            "set_at": str(getattr(_m, "set_at", "") or "") if _n else "",
            "source": "owner" if (_n and getattr(_m, "source", "") == "owner") else "auto",
            # §4TX: why, in the system's own words (never a message), and the owner's hold
            "cause": _dated_cause(_M.plain_cause(getattr(_m, "cause", "")), getattr(_m, "cause_at", "")) if _n else "",
            "held_until": (_held[:40] if isinstance(_held, str) else "") if _n else "",
            "face": _face,
        })
        try:                                     # §4UG: additions — a failure here leaves the block as it was
            def _unit(v) -> float:
                v = float(v)                     # review (face): min(1.0, nan) is 1.0 — a NaN is 0, not "max"
                return round(max(-1.0, min(1.0, v)), 3) if v == v else 0.0
            mood["p"] = _unit(getattr(_m, "p", 0.0))
            mood["e"] = _unit(getattr(_m, "e", 0.0))
            _shade_store = getattr(getattr(context, "self_model", None), "shade", None)
            _cur = _shade_store.current() if _shade_store is not None else None
            if isinstance(_cur, dict):
                mood["shade"], mood["shade_at"] = str(_cur.get("shade") or "")[:24], str(_cur.get("at") or "")[:40]
                # §4UG-f review: the shade's age by the AGENT's clock — a client whose own clock is off judged
                # freshness against the wrong now and dropped (or replayed) moments
                try:
                    import datetime as _dt
                    from ..selfhood.mood import parse_iso_utc as _piso
                    _at = _piso(mood["shade_at"])
                    if _at is not None:
                        mood["shade_age_s"] = round(max(0.0, (_dt.datetime.now(_dt.timezone.utc) - _at).total_seconds()), 1)
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            mood["p"], mood["e"], mood["shade"], mood["shade_at"], mood["shade_age_s"] = 0.0, 0.0, "", "", None
        return mood
    except Exception as e:  # noqa: BLE001 — health must never raise
        logger.debug("health: mood block unreadable (%s: %s); neutral sent", type(e).__name__, e)
        return mood


def _health_character(context) -> dict:
    """§4UG: the ``character`` block of ``/api/health`` — the three dials (-2..2) a face reads to rest and
    react in this character's way; {} when the character is off or cannot be read. A read; never raises."""
    try:
        from ..selfhood import character as _character
        from ..selfhood.loop import home_from_memory_dir
        if not _character.enabled():
            return {}
        home = home_from_memory_dir(getattr(context, "memory_dir", None))
        if home is None:
            return {}
        if _character.unreadable(home):
            return {}                   # the file is there and cannot be read: no dials, not the starting ones
        d = _character.dials(home)
        return {name: _character.clamp(d.get(name, 0)) for name in _character.DIALS}
    except Exception as e:  # noqa: BLE001 — health must never raise
        logger.debug("health: character block unreadable (%s)", type(e).__name__)
        return {}


@router.get("/api/health", dependencies=[Security(verify_api_key)])
async def api_health(request: Request):
    """Runtime introspection for the operator + NetMon + the RSS supervisor
    (IMPROVEMENTS.md #21). Everything here is cheap and read-only. MUST stay
    registered ABOVE the /{path:path} catch-all so it isn't proxied upstream.

    Two silent-failure detectors it surfaces: `memory_system_loaded=false`
    means a degraded boot that disabled ALL biological phases while HTTP keeps
    answering; `biological_watchdog_alive=false` means the self-improvement
    daemon died."""
    import time as _time
    app = request.app
    agent = getattr(app.state, "agent", None)
    context = getattr(agent, "context", None)
    llm = getattr(context, "llm_client", None)

    rss_mb = None
    try:
        import psutil
        rss_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:
        pass

    try:
        live_tasks = len([t for t in asyncio.all_tasks() if not t.done()])
    except Exception:
        live_tasks = None

    bio_task = getattr(app.state, "biological_task", None)
    boot_mono = getattr(app.state, "boot_monotonic", None)

    sched = getattr(context, "scheduler", None)
    try:
        sched_jobs = len(sched.get_jobs()) if sched is not None else 0
    except Exception:
        sched_jobs = None

    # Off-main node pools (2026-07-11). Auxiliary LLM work (verifier,
    # conversation compaction, constraint audit, task classification…) can be
    # offloaded to secondary boxes so it never occupies the single main
    # inference slot. Without this block there was NO WAY to confirm from
    # outside whether a configured node was actually wired — you'd have to
    # read the boot log. Empty pool = that work runs on the main model.
    _pool_names = ("worker", "critic", "coding", "vision", "image_gen")
    nodes = {}
    for _p in _pool_names:
        try:
            _clients = getattr(llm, f"{_p}_clients", None) or []
            nodes[_p] = [str(c.get("url") or "") for c in _clients
                         if isinstance(c, dict)]
        except Exception:  # noqa: BLE001 — health must never raise
            nodes[_p] = []

    # Circuit-breaker view of those nodes (2026-07-22). `nodes` above lists
    # what is CONFIGURED; the breaker tracks what is actually ANSWERING.
    # Without this, a tripped/dead node is indistinguishable from a healthy
    # one on the very endpoint used to verify node offload. Shape:
    # url → {state: closed|open|half_open, failures: int, open_since: float|None}.
    # Includes every URL the breaker has tracked (a configured node with no
    # traffic yet simply has no entry). getattr-guarded so a mock/partial
    # llm_client can never 500 the health endpoint.
    node_health = {}
    try:
        _get_status = getattr(getattr(llm, "circuit_breaker", None), "get_status", None)
        _status = _get_status() if callable(_get_status) else {}
        if isinstance(_status, dict):
            node_health = {
                str(_u): {
                    "state": _s.get("state"),
                    "failures": _s.get("failures"),
                    "open_since": _s.get("open_since"),
                }
                for _u, _s in _status.items() if isinstance(_s, dict)
            }
    except Exception:  # noqa: BLE001 — health must never raise
        node_health = {}

    # The mood, for the faces and the status text: see `_health_mood`.
    mood = _health_mood(context)

    # §4RQ: seconds the main slot is still kept for the conversation that last
    # used it (§4RP, GHOST_SLOT_KEEP_S); 0 when nothing owns it. Read by
    # callers outside the agent that share the llama slot (Eva's World mind),
    # so they leave a fresh conversation in place like the re-warm does.
    slot_keep_left_s = 0.0
    try:
        from ..core.llm import slot_kept, slot_keep_s
        if llm is not None and slot_kept(llm):
            _used = float(getattr(llm, "_slot_session_used"))
            slot_keep_left_s = round(max(0.0, slot_keep_s() - (_time.monotonic() - _used)), 1)
    except Exception:  # noqa: BLE001 — health must never raise
        slot_keep_left_s = 0.0

    return JSONResponse({
        "status": "ok",
        "mood": mood,
        "character": _health_character(context),
        "slot_keep_left_s": slot_keep_left_s,
        "rss_mb": rss_mb,
        "rss_limit_mb": float(os.environ.get("GHOST_MAX_RSS_MB", "0") or "0"),
        "uptime_s": round(_time.monotonic() - boot_mono, 1) if boot_mono else None,
        "asyncio_tasks": live_tasks,
        "foreground_requests": getattr(llm, "foreground_requests", None),
        "reasoning_effort": _effort_enabled(),            # §4RB: the web UI shows its selector only then
        "reasoning_effort_default": _effort_default_known(),   # §4RW: the CLI bar's Default icon
        "reasoning_effort_names": _effort_names(),        # §4WD: the model's own word per level, for the clients' labels
        "model_profile": _model_facts(),                  # §4VM
        "foreground_tasks": getattr(llm, "foreground_tasks", None),
        "biological_watchdog_alive": (bio_task is not None and not bio_task.done()),
        "memory_system_loaded": getattr(context, "memory_system", None) is not None,
        # §4BO: the drain budget is in-memory by design, so without this
        # the operator's only view of "did my drain run, how much is
        # left" is watching the live log stream.
        # Read DEFENSIVELY, per this endpoint's standing contract: a
        # partial or mocked agent must never 500 the health probe. Both
        # of these went in un-coerced first and did exactly that —
        # `int(MagicMock)` and `MagicMock.isoformat()` are not JSON
        # serializable, and ten health tests turned red.
        "scheduler_jobs": sched_jobs,
        # §4KH: the YouTube route canary's last verdict (ok / walled /
        # helper_down / tor_down / error / not_yet_run) — read from its
        # state file, so a dead tick shows as a stale `last_run`.
        "youtube_route": _youtube_route_health(context),
        "nodes": nodes,
        "node_health": node_health,
        "config": getattr(app.state, "resolved_config", {}),
    })


@router.post("/api/slot/outside-call", dependencies=[Security(verify_api_key)])
async def api_slot_outside_call(request: Request):
    """§4RQ: a client outside the agent that shares the main llama slot (first
    Eva's World mind, deleted 10-26; since 12-02 the fly-sim scientist) says when its call starts and ends. "start" is REFUSED (409)
    while a request is live or a conversation keeps the slot — the last word
    on the gate is the agent's own. §4VY: under GHOST_CONV_KEEP (no keep
    window) a kept conversation is saved to disk first and the call let in
    (`GhostAgent._conv_before_outside`); refused if that fails, a request
    starts during the save, or the caller left meanwhile. "end" marks the slot as holding foreign
    state, so the head comes back before the next call instead of a 28k
    re-prefill. Registered above the catch-all.

    10-26 (operator: the looks were missing from the agent's log): each call
    is logged as a background line (📞 "outside call"), with the client's
    optional ``detail`` (≤300 chars): why it woke, how the call ended. A
    third state, "result", only logs (her decision is applied after "end")."""
    body = await read_json_object(request)
    state = str((body or {}).get("state") or "")
    label = str((body or {}).get("label") or "")[:40]
    detail = " ".join(str((body or {}).get("detail") or "").split())[:300]
    if state not in ("start", "end", "result"):
        return JSONResponse({"error": "state must be start, end or result"}, status_code=400)
    if state == "result":
        _log_outside_call(f"result: {detail}" if detail else "result (no summary)")
        return JSONResponse({"ok": True})
    agent = getattr(request.app.state, "agent", None)
    llm = getattr(getattr(agent, "context", None), "llm_client", None)
    if llm is None:
        return JSONResponse({"error": "no llm client"}, status_code=503)
    from ..core.llm import conv_keep_enabled, note_outside_call, slot_kept
    if state == "start":
        fg = int(getattr(llm, "foreground_requests", 0) or 0)
        streams = int(getattr(llm, "_main_streams_open", 0) or 0)
        why = f"{fg} request(s) live" if fg > 0 or streams > 0 else ""
        if not why and slot_kept(llm):            # (§4YP: never kept on Splash)
            _displace = getattr(agent, "_conv_before_outside", None)
            if (conv_keep_enabled() and callable(getattr(llm, "before_background_dispatch", None))
                    and callable(_displace)):
                # §4VY (bug 12-03): under GHOST_CONV_KEEP a kept conversation
                # has no window — refusing waited forever. It goes to disk
                # first, as before a background call, and the call is let in.
                why = await _displace(label)
                if not why and await request.is_disconnected():
                    # the caller gave up during the save (fly-sim: a 30 s
                    # timeout): granting would leave a "live" outside call
                    # that never ends. The conversation is on disk and the
                    # slot is free — its next start gets in at once.
                    why = "the caller left during the conversation save"
                if not why:
                    # review r1: that check awaited — the gate is read once more
                    # with nothing between it and the grant
                    if (int(getattr(llm, "foreground_requests", 0) or 0) > 0
                            or int(getattr(llm, "_main_streams_open", 0) or 0) > 0):
                        why = "a request started during the conversation save"
                    elif slot_kept(llm):
                        why = "a conversation took the slot during the save"
            else:
                why = "a conversation keeps the slot"     # (the keep window, as before)
        if why:
            _log_outside_call(f"call refused ({label or 'unlabelled'}): {why}")
            return JSONResponse({"ok": False, "reason": why}, status_code=409)
        note_outside_call(llm, state, label)
        _log_outside_call("call started" + (f" — {detail}" if detail else ""))
        return JSONResponse({"ok": True})
    started = getattr(llm, "_outside_call_started", None)
    took = f" after {time.monotonic() - started:.0f}s" if isinstance(started, (int, float)) else ""
    note_outside_call(llm, state, label)
    _log_outside_call(f"call ended{took}" + (f" ({detail})" if detail else ""))
    return JSONResponse({"ok": True})


def _log_outside_call(text: str) -> None:
    """A background line (SYSTEM tag) whatever request context the HTTP call
    arrived in: the call is not a request of the agent's."""
    from ..utils.logging import request_id_context
    tok = request_id_context.set("SYSTEM")
    try:
        pretty_log("outside call", text, icon=Icons.OUTSIDE_CALL)
    finally:
        request_id_context.reset(tok)


@router.post("/api/pull")
async def api_pull(request: Request):
    return {"status": "success"}

@router.delete("/api/delete", dependencies=[Security(verify_api_key)])
async def api_delete(request: Request):
    # Ollama-compatible: DELETE /api/delete removes a pulled model. We
    # serve a single canonical model and never let the user actually
    # delete it, but returning 200/success for ANY name was misleading —
    # clients couldn't distinguish "deleted my model" from "no such
    # model." Validate against the configured model name.
    body = await read_json_object(request, optional=True)
    name = body.get("model") or body.get("name")
    configured = request.app.state.args.model
    if name and name != configured:
        return JSONResponse(
            {"error": {"message": f"model '{name}' not found", "type": "NotFound"}},
            status_code=404,
        )
    return {"status": "success"}

@router.post("/api/generate", dependencies=[Security(verify_api_key)])
async def api_generate(request: Request):
    agent = get_agent(request)
    # Bound BEFORE the try: the except handler below reports with it, and a
    # name bound only inside the try makes that handler raise NameError
    # instead (the `_wrote` class the §4GJ enumeration catches — committed
    # here inside §4GJ's own round-3 fix, and caught by its own gate).
    from ..core.llm import _MAIN_FALLBACK_TIMEOUT_S as _main_budget
    body = await read_json_object(request)

    prompt = body.get("prompt", "")
    model = body.get("model", "default")
    stream = body.get("stream", False)

    # Always request a non-streaming upstream completion: this handler
    # parses the body with resp.json(), and the local "stream" emulation
    # below sends the full response as a single NDJSON frame anyway.
    # Forwarding stream=True made the upstream return SSE frames, so
    # resp.json() raised and every Ollama-style streaming client got a 500.
    chat_payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False
    }

    try:
        _llm = agent.context.llm_client
        # a non-streaming MAIN call: serialised on the node lock like a turn's
        #
        # ⚠ BOUNDED (round 3, 2026-09-13). This POST passed no `timeout=`, so
        # it inherited httpx's 1200s default WHILE HOLDING the process-wide
        # `_main_node_lock` — one wedged upstream parks every chat turn and
        # every embedding for twenty minutes, and Starlette does not cancel
        # the handler when the client disconnects. `core/llm` bounds every
        # other locked main POST for exactly this reason; reuse ITS budget
        # (`GHOST_MAIN_FALLBACK_TIMEOUT`, 300s) rather than inventing a
        # second number that can drift from it.
        async with _main_node_request(_llm, hold_lock=True):
            resp = await asyncio.wait_for(
                # §4VM: posted directly — in the main model's own words, like a turn's
                _llm.http_client.post("/v1/chat/completions", json=_model_profile.shape_main(chat_payload)),
                timeout=_main_budget,
            )
        resp.raise_for_status()
        llm_resp = resp.json()
        if _call_text.applies(_model_profile.main()):       # §5BI: posted past the client, which does this
            _call_text.clean_message(llm_resp, drop=True, messages=chat_payload["messages"])
        content = llm_resp["choices"][0]["message"]["content"]
    except (asyncio.TimeoutError, httpx.TimeoutException):
        # The lock is already released (the `async with` unwound) — say so
        # with the status that means it, not a 500 the client will retry.
        #
        # The CONNECTION is gone by the time this line runs: `wait_for`
        # cancels the POST and waits for httpx's teardown, and a raw-socket
        # upstream sees EOF in the same millisecond as the 504 (measured
        # against a real httpx client, §4GJ round 4 — the round-4 report's
        # "0 cancelled" is the upstream ignoring the disconnect, not a
        # connection left open here). What we CANNOT do from this side is
        # make a non-streaming llama-server drop the generation it has
        # already started, so say out loud that the slot may still be warm:
        # the operator reading the stream is the only one who can tell a
        # queue from a stall.
        pretty_log("Proxy Timeout",
                   f"/api/generate: upstream did not answer within "
                   f"{_main_budget:.0f}s — connection closed, main slot "
                   f"released (a non-streaming upstream may still be "
                   f"generating this answer into the void)",
                   icon=Icons.WARN, level="WARNING")
        return JSONResponse(
            {"error": f"upstream did not answer within {_main_budget:.0f}s"}, 504)
    except httpx.HTTPStatusError as e:
        # ⚠ AN UPSTREAM FAULT IS NOT OUR FAULT (§4GJ round 4). The
        # `raise_for_status()` above sat under the generic `except
        # Exception`, so a 503 from llama-server came back as a 500 with an
        # error id and a logged traceback — telling the client "the agent
        # broke" and burying the one fact that matters in the log. The
        # catch-all proxy has always answered 502 for exactly this
        # condition; these two routes front the same upstream and must not
        # disagree about whose failure it is.
        _status = getattr(getattr(e, "response", None), "status_code", "?")
        pretty_log("Proxy Upstream Error",
                   f"/api/generate: upstream answered {_status}",
                   icon=Icons.FAIL, level="ERROR")
        return JSONResponse(
            {"error": f"upstream error (status {_status})"}, 502)
    except httpx.RequestError as e:
        # ⚠ AND AN UPSTREAM THAT NEVER ANSWERED IS ALSO NOT OUR FAULT (§4GK
        # round 5). Round 4 closed only `HTTPStatusError` — the case where
        # llama-server is up enough to reply. The COMMON case is the one it
        # left open: the node is down, restarting, or drops the connection
        # mid-response, i.e. `ConnectError` / `RemoteProtocolError` /
        # `ReadError`. Measured against a real socket: a refused connect and
        # a mid-response RST both came back from `/api/generate` as a 500
        # with an error id and a logged traceback, while `catch_all` — the
        # OTHER route onto the same upstream — answered 502 for both. Round
        # 4's own rationale is the standard: these two must not disagree
        # about whose failure it is. `TimeoutException` is a `RequestError`
        # too, so its 504 handler stays ABOVE this one.
        pretty_log("Proxy Upstream Error",
                   f"/api/generate: upstream unreachable — "
                   f"{type(e).__name__}: {e}",
                   icon=Icons.FAIL, level="ERROR")
        return JSONResponse(
            {"error": f"upstream unreachable ({type(e).__name__})"}, 502)
    except Exception:
        _eid = _log_internal_error("api_generate")
        return JSONResponse({"error": f"internal error (error_id={_eid})"}, 500)

    if stream:
         async def generator():
             yield json.dumps({
                 "model": model,
                 "created_at": get_utc_timestamp(),
                 "response": content,
                 "done": True
             }).encode('utf-8') + b"\n"
         return StreamingResponse(generator(), media_type="application/x-ndjson")
    else:
        return {
            "model": model,
            "created_at": get_utc_timestamp(),
            "response": content,
            "done": True
        }


_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._:#-]{1,64}")


def _client_request_id(request) -> "str | None":
    """The client's ``X-Request-ID`` (None: not sent). It is logged, registered and
    looked up by cancel, so it is a short token; anything else is refused."""
    raw = (request.headers.get("X-Request-ID") or "").strip()
    if not raw:
        return None
    if not _REQUEST_ID_RE.fullmatch(raw):
        raise BadBody("X-Request-ID must be 1 to 64 letters, digits or . _ : # -")
    return raw


def _note_client_gone(agent, request_id, task=None) -> None:
    """§5AS r2 (K2-m10): the client went away while its turn ran, and the turn is about to be
    cancelled for it. Noted (unless the turn was STOPPED: that is a stop) so that a tool
    which can finish without a reader — a long transcription — is not rolled back as if the
    owner had stopped it. See `utils.tool_stop.client_gone`.
    r3 (T3-K3): noted under the id the turn RUNS under, read from the registry by the
    turn's ``task`` — the route's own id is None for a plain stream without X-Request-ID
    (the agent then makes one up) and is not the turn's when the registry had to make it
    unique (`rid#2`); both made the disconnect a stop."""
    try:
        from ..core.turns import get_turn_registry
        if task is not None:
            for _t in get_turn_registry(agent).list():
                if _t.task is task:
                    request_id = _t.req_id
                    break
        if not request_id:
            return
        if get_turn_registry(agent).is_cancelled(request_id):
            return
        from ..utils.tool_stop import note_client_gone
        note_client_gone(request_id)
    except Exception:  # noqa: BLE001 — never break the close
        pass


def _sessions(context, agent=None):
    """The session store, with eviction wired to forget what is kept beside a session and
    to leave alone a session a request is running in."""
    from ..core.sessions import get_session_store
    store = get_session_store(context)
    if store is not None and getattr(store, "on_evict", None) is None:
        try:
            store.on_evict = lambda sid: _forget_conversation(context, sid)
        except Exception:  # noqa: BLE001 — a store that takes no hook
            pass
    if store is not None and agent is not None and getattr(store, "is_busy", None) is None:
        try:
            from ..core.turns import get_turn_registry as _gtr_busy
            store.is_busy = lambda sid: _gtr_busy(agent).in_session(sid)
        except Exception:  # noqa: BLE001
            pass
    return store


def _member_id_of(request) -> str:
    """§4QG: the `X-Ghost-Member` id of a MEMBER request, else "". An owner
    request carries no member id whatever it sends."""
    _h = getattr(request, "headers", None) or {}
    if parse_requester_role(_h.get("X-Ghost-Requester")) != "member":
        return ""
    return parse_requester_member(_h.get("X-Ghost-Member"))


def _member_copy(request, content):
    """What a channel member receives: the reply without the loop breakers'
    internal `[ATTEMPT_ABORTED_*]` tokens (§4KM h). The owner's reply and the
    trajectory keep them; a member has no stored session (§4KJ R9)."""
    if parse_requester_role(request.headers.get("X-Ghost-Requester")) != "member":
        return content
    from ..core.agent import strip_abort_markers
    return strip_abort_markers(content)


@router.post("/chat", dependencies=[Security(verify_api_key)])
@router.post("/v1/chat/completions", dependencies=[Security(verify_api_key)])
@router.post("/api/chat", dependencies=[Security(verify_api_key)])
async def chat_proxy(request: Request, background_tasks: BackgroundTasks):
    agent = get_agent(request)
    # Body parse failures used to bubble up as a raw 500 with no JSON
    # payload — clients then saw an HTML error page instead of a
    # parseable error. Wrap the parse so malformed JSON / empty body
    # produces an OpenAI-shaped error JSON with a 400 status, matching
    # the error contract the rest of the route already provides for
    # handler exceptions.
    # §5AO: the strict reader (no NaN, no half surrogate: a stored session that held
    # one could not be read back). A non-object body keeps its own message below.
    body = _parse_json(await request.body())
    if not isinstance(body, dict):
        return JSONResponse(
            {
                "error": {
                    "message": (
                        "Request body must be a JSON object, got "
                        f"{type(body).__name__}"
                    ),
                    "type": "InvalidRequestShape",
                }
            },
            status_code=400,
        )
    # §4RZ: the agent writes the queued messages a turn READ here; a client
    # value would be stored as history (forged rows) or crash the persist
    body.pop("_queued_delivered", None)
    body.pop("_history_refresh", None)      # §5AU: likewise the route's own (below)
    body.pop("_ghost_pause_note", None)     # §5BL: likewise

    # ---- request validation (HTTP boundary) ---------------------------
    # Stops three classes of garbage from reaching `agent.handle_chat`:
    #   1. `messages: []` (or missing) — used to silently produce
    #      fabricated content from injected system state.
    #   2. `messages: "not a list"` / each-message-not-a-dict — used to
    #      crash `handle_chat` with `'str' object has no attribute 'get'`
    #      leaking Python internals as a 500.
    #   3. Unknown role values — passed through to the upstream LLM and
    #      surfaced as an "upstream error 400 template parser failed"
    #      string masquerading as an assistant reply.
    # Errors here are 422 with OpenAI-style `{error:{message,type}}`.
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return JSONResponse(
            {"error": {
                "message": "`messages` must be a non-empty list of message objects",
                "type": "InvalidRequestShape",
            }},
            status_code=422,
        )
    # ⚠ The AGENT'S OWN route has no body-size middleware (api/app.py adds
    # only CORS), so nothing bounded `messages` here — the interface's
    # 500-message cap protects proxied traffic only, and any key holder (the
    # Slack bot, bin/ scripts) reaches this route raw. `merge_history_detail`
    # then allocates a (stored+1) x (m+1) DP table synchronously on the event loop:
    # measured 3.57s and +332 MB at m=100,000, from a ~3 MB body (R3 lens C).
    if len(messages) > MAX_REQUEST_MESSAGES:
        return JSONResponse(
            {"error": {
                "message": (f"too many messages ({len(messages)} > "
                            f"{MAX_REQUEST_MESSAGES} cap)"),
                "type": "InvalidRequestShape",
            }},
            status_code=413,
        )
    allowed_roles = {"system", "user", "assistant", "tool", "function"}
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            return JSONResponse(
                {"error": {
                    "message": f"messages[{i}] must be an object, got {type(m).__name__}",
                    "type": "InvalidRequestShape",
                }},
                status_code=422,
            )
        role = m.get("role")
        if role not in allowed_roles:
            return JSONResponse(
                {"error": {
                    "message": (
                        f"messages[{i}].role={role!r} is not one of "
                        f"{sorted(allowed_roles)}"
                    ),
                    "type": "InvalidRequestShape",
                }},
                status_code=422,
            )

        # Content shape. `null`/absent content is valid ONLY on an assistant
        # message that carries tool_calls (the standard tool-calling turn).
        # Everywhere else a message with no usable content used to slip
        # through to the agent, which then fabricates a reply from nothing
        # (e.g. a `user` turn with content=null produced a greeting instead
        # of a 422). Reject null / wrong-typed / empty-user content here.
        content = m.get("content")
        if content is None:
            if not (role == "assistant" and m.get("tool_calls")):
                return JSONResponse(
                    {"error": {
                        "message": (
                            f"messages[{i}].content is required (null is allowed "
                            "only on an assistant message with tool_calls)"
                        ),
                        "type": "InvalidRequestShape",
                    }},
                    status_code=422,
                )
        elif not isinstance(content, (str, list)):
            return JSONResponse(
                {"error": {
                    "message": (
                        f"messages[{i}].content must be a string or list, got "
                        f"{type(content).__name__}"
                    ),
                    "type": "InvalidRequestShape",
                }},
                status_code=422,
            )
        elif role == "user" and isinstance(content, str) and not content.strip():
            return JSONResponse(
                {"error": {
                    "message": f"messages[{i}].content is empty; a user message must carry content",
                    "type": "InvalidRequestShape",
                }},
                status_code=422,
            )

    # `model` is optional in many clients (Ollama leaves it implicit).
    # If supplied AND it doesn't match the configured model, return 404
    # rather than silently rerouting to the upstream. We don't 404 a
    # missing key — that preserves Ollama compatibility.
    requested_model = body.get("model")
    configured_model = agent.context.args.model
    if requested_model and requested_model != configured_model:
        return JSONResponse(
            {"error": {
                "message": (
                    f"model {requested_model!r} not found; configured "
                    f"model is {configured_model!r}"
                ),
                "type": "ModelNotFound",
            }},
            status_code=404,
        )
    model = requested_model or configured_model
    stream = _flag(body, "stream")
    try:                                           # §4OJ-c: every chat request through the API is quote-bound
        from ..core.quote_bound import ELIGIBLE_KEY   # (on THIS body — nothing the turn spawns inherits it)
        if isinstance(body, dict):
            body[ELIGIBLE_KEY] = True
    except Exception:  # noqa: BLE001
        pass

    # Extract Request ID if provided (for Slack Bot correlation)
    request_id = _client_request_id(request)
    from ..utils.logging import (prompt_arm_context, parse_prompt_arm, probe_rule_context,
                                 probe_self_image_context, parse_probe_self_image)
    prompt_arm_context.set("")                    # §4MV: production never carries an arm
    probe_rule_context.set("")                    # §4MW: …nor a rule under test
    probe_self_image_context.set(("", ""))        # §4UF: …nor a self-image under test
    # §4FB (2026-09-06): `X-Ghost-Origin: probe` marks a DIAGNOSTIC turn —
    # an operator/Claude probe exercising the live path. It runs exactly
    # like a user turn but must never teach (no lesson, reflection,
    # calibration or credit). The mark travels as a request-id PREFIX so
    # every population reader agrees — see `core/agent.turn_origin`.
    if (request.headers.get("X-Ghost-Origin") or "").strip().lower() == ORIGIN_PROBE:
        if not is_probe_request_id(request_id):
            request_id = PROBE_REQUEST_PREFIX + (
                str(request_id or "").strip() or uuid.uuid4().hex[:8])
        # §4MV: a probe may select an experiment arm
        _arm = parse_prompt_arm(request.headers.get("X-Ghost-Arm"))
        if _arm == "quote_bound" and stream:
            _arm = ""                    # §4OJ r1 M1: the quote rewrite runs on the non-streamed reply only
        prompt_arm_context.set(_arm)
        # §4MW: a candidate rule under test (the replay-the-real-failure loop)
        probe_rule_context.set(str(request.headers.get("X-Ghost-Probe-Rule") or "")[:800])
        # §4UF: a candidate self-image under test (sentence, and optionally the rule text under it)
        probe_self_image_context.set(parse_probe_self_image(
            request.headers.get("X-Ghost-Probe-Self-Image"),
            request.headers.get("X-Ghost-Probe-Self-Image-Rule")))
        # (§4FF's `X-Ghost-Prompt-Variant` probe header was retired here on
        # 2026-09-21, §4JG — no prompt variant exists to select.)
    # Who is asking (multi-user surfaces only). Anything but "member" is the
    # owner — the API key is the owner's credential; a client that serves
    # other people MUST send "member" per request. No request-id prefix
    # means anything to the agent.
    # Set in the request's own context (no reset needed: each request runs in
    # its own task context). The agent reads it via `requester_is_member()`;
    # the streamed final re-enters it inside its generator.
    requester_role_context.set(parse_requester_role(request.headers.get("X-Ghost-Requester")))
    _caller = _caller_kind(request.headers)
    # §4QG: which member — keys the member's own files; honoured on a member
    # request only ("" otherwise, and for a member that did not say: fail closed)
    requester_member_context.set(_member_id_of(request))
    # §4KY: is the reply posted where other people read it?
    from ..utils.logging import parse_reply_surface, reply_surface_context
    reply_surface_context.set(parse_reply_surface(request.headers.get("X-Ghost-Surface")))
    # §4YN: pictures of the owner's screen: shown to the model, kept nowhere
    from ..utils.logging import screen_turn_context
    _screen = ((request.headers.get("X-Ghost-Screen") or "").strip() == "1"
               and parse_requester_role(request.headers.get("X-Ghost-Requester")) != "member")
    screen_turn_context.set(_screen)

    # §4JP: the client's own timeout, when it says so (the web interface
    # sends GHOST_CHAT_TIMEOUT). The turn loop reserves the last minutes of
    # it for a state report instead of being cut mid-tool. Absent or
    # malformed → 0.0 = no deadline (Slack, CLI, probes without the header).
    try:
        _cdl = float(request.headers.get("X-Ghost-Client-Timeout") or 0.0)
    except (TypeError, ValueError):
        _cdl = 0.0
    client_deadline_context.set(_cdl if _cdl > 0 else 0.0)
    # §4RB: the operator's reasoning-effort override (web UI); "" = auto. The
    # agent reads it only while GHOST_REASONING_EFFORT=1.
    from ..core.effort import parse_override as _parse_effort
    from ..utils.logging import effort_override_context
    effort_override_context.set(_parse_effort(request.headers.get("X-Ghost-Effort")))

    # ---- durable sessions (2026-07-11) --------------------------------
    # With `session_id`, the SERVER is the source of truth for history: the
    # stored conversation is merged into this request, and the turn is
    # appended after it completes. `merge_history` tolerates both client
    # styles — a thin client sending only the new message, and a fat client
    # (today's web UI) replaying the whole conversation — so a fat client
    # can't double the history. Absent `session_id`, behaviour is exactly as
    # before (fully client-carried), so every existing client keeps working.
    _session_id = body.get("session_id")
    if parse_requester_role(request.headers.get("X-Ghost-Requester")) == "member":
        _session_id = None     # a stored session is the owner's history (§4KJ R9)
    if _screen:
        _session_id = None     # §4YN: the app holds the conversation; `body["session_id"]` stays its key
    if is_conversation_key_only(_session_id):
        # §4PP: the Slack bot's `slack:<thread|dm>:<user>` keys the STATE OF
        # WORK only (§4OE-1); the bot sends the thread's history itself. Fed
        # to the session store it failed the id charset on every owner turn
        # ("session NOT persisted … not durable" — a false alarm), and a
        # store that accepted it would merge one long rolling DM
        # history into every DM request. `body["session_id"]` is untouched.
        _session_id = None
    _sess_store = None
    _new_msgs = []
    _sess_started = time.monotonic()      # a session cleared after this is not written back by this turn
    _resent = None                      # §5CA: the stored row this request sends again
    _sess_base = None
    _my_write = None                      # §5AU: this request's place in the conversation
    if _session_id:
        from ..core.sessions import merge_history_detail
        # an id the store cannot keep (a client's own key, like the Slack one) is the
        # conversation's key only: the store itself loads and stores nothing under it
        _sess_store = _sessions(agent.context, agent)
        if _sess_store is not None:
            # ⚠ THE 504 IS THE PROMISE, NOT THE EXCEPTION (§4GJ round 4).
            # This was the one `_store_call` on the chat hot path with no
            # handler — and it sits ABOVE the `if stream:` split, so a
            # wedged session store took BOTH chat paths down with a bare
            # text/plain `500 Internal Server Error` from Starlette's
            # handler: no `error.message`, no `error.type`, nothing the web
            # UI or the Slack bot can render, and a status that says "the
            # agent is broken" about a store that is merely busy.
            _over_before = _stores_finished(agent).get(str(_session_id), 0)     # §5AU: before the read — what it may miss
            try:
                _existing = await _store_call(_sess_store.get, str(_session_id))
                if callable(getattr(_sess_store, "without_deleted", None)):
                    # §5BA: a page still shows a conversation that was deleted, and sends it back
                    _own = await _store_call(_sess_store.without_deleted, str(_session_id), messages)
                    messages = _own if isinstance(_own, list) else messages
            except StoreCallTimeout as e:
                return JSONResponse(
                    {"error": {"message": str(e), "type": "StoreCallTimeout"}},
                    status_code=504)
            if _caller == _PROBE and _existing is None:
                # nothing stored yet under this id: it may be the owner's first, still
                # running request, whose session a probe's write would make a probe's
                from ..core.turns import get_turn_registry as _gtr_sess
                if _gtr_sess(agent).in_session_not_probe(str(_session_id)):
                    return JSONResponse(
                        {"error": {"message": "this session is the owner's: a probe request may use "
                                              "only a session a probe made (send a new session_id)",
                                   "type": "NotAProbeSession"}}, status_code=403)
            if _caller == _PROBE and _existing is not None and _existing.kind != "probe":
                # §5AO: a probe got the owner's history as its prompt and wrote into it
                return JSONResponse(
                    {"error": {"message": "this session is the owner's: a probe request may use "
                                          "only a session a probe made (send a new session_id)",
                               "type": "NotAProbeSession"}}, status_code=403)
            _stored = _existing.messages if _existing is not None else []
            _sess_base = len(_stored)
            # The ALIGNMENT reports what this turn adds — the caller no
            # longer guesses it from `_merged[len(_stored):]` (§4BU C2).
            # That slice is only correct when merged is stored PLUS
            # something, and every fat-replay branch REPLACES stored: past
            # the message cap it re-appended already-stored messages
            # every turn, and when the lengths matched it produced an empty
            # tail, so `_persist_session` early-returned and the user's
            # message and the reply were SILENTLY NEVER PERSISTED.
            from ..core.sessions import history_notes, model_messages, without_times
            _sent = without_times(messages)                          # §5BL: only the store says when
            _merged, _new_msgs = merge_history_detail(_stored, _sent)
            _resent = dict(_merged[-1]) if _merged and not _new_msgs else None      # §5CA: stored before, asked again
            body["_ghost_pause_note"] = history_notes(_merged)          # §5BL: read before the times go
            # §4KP: client keys never reach the model. §5AU: copies — the turn writes its own
            # system prompt into the message it is given, and that was stored as the client's
            _merged = [dict(m) for m in model_messages(_merged)]
            body["messages"] = _merged
            messages = _merged
            _my_write = _SessionWrite()
            agent.__dict__.setdefault("_session_writes", {}).setdefault(str(_session_id), []).append(_my_write)

            async def _history_refresh() -> None:
                """§5AU: called by the turn once it holds the lock. A request that waited
                read the conversation before the one in front was stored: read it again
                and merge as on arrival. Nobody in front (the usual case): nothing is touched.
                Who is in front is asked HERE: two that arrive together both read before
                either is listed, and the lock decides who was first (r3)."""
                nonlocal _new_msgs, _sess_base, _resent
                _rows = _session_writes(agent, str(_session_id))
                _at = _rows.index(_my_write) if _my_write in _rows else len(_rows)
                # had the lock before this one, or stands before it and only stores its question
                _in_front = [w for i, w in enumerate(_rows) if w is not _my_write and (w.ran or i < _at)]
                _my_write.ran = True
                _until = time.monotonic() + STREAMED_REPLY_WAIT_S
                while time.monotonic() < _until and any(w.being_answered() for w in _in_front):
                    await asyncio.sleep(0.02)
                _storing = [w for w in _in_front if w.storing]
                if not _storing and _stores_finished(agent).get(str(_session_id), 0) == _over_before:
                    return                      # nothing was stored since the history was read

                async def _read_again():
                    await _wait_for_writes(_storing, HISTORY_WAIT_S)
                    return await _store_call(_sess_store.get, str(_session_id))

                _t = asyncio.ensure_future(_read_again())
                try:
                    if not (await asyncio.wait({_t}, timeout=HISTORY_WAIT_S))[0]:
                        logger.warning("session %s: the store is slow — this request goes on without what was "
                                       "stored while it waited", str(_session_id)[:24])
                        return
                    _now = _t.result()
                    if _now is None:
                        return
                    _again, _tail = merge_history_detail(_now.messages, _sent)
                    body["messages"] = [dict(m) for m in model_messages(_again)]
                    body["_ghost_pause_note"] = history_notes(_again)
                except Exception:  # noqa: BLE001 — the history as it was read on arrival stands
                    _log_internal_error("session re-read")
                    return
                finally:
                    _t.cancel()
                _new_msgs, _sess_base = _tail, len(_now.messages)
                _resent = dict(_again[-1]) if _again and not _tail else None
                logger.info("session %s: %+d message(s) stored while this request waited",
                            str(_session_id)[:24], len(_now.messages) - len(_stored))

            body["_history_refresh"] = _history_refresh

    _persisted = False
    _turn_id = ""                       # the id the agent gave a request that came without one

    async def _persist_session(assistant_text: str, prefix_len: int = 0) -> None:
        """Append this turn (new user messages + the reply) to the session.
        Runs AFTER the turn, so a failed turn never leaves a dangling user
        message with no reply. Never raises into the response path."""
        # An EMPTY tail is not a reason to drop the reply. When a client
        # re-sends a history whose last message is already stored (a prior
        # turn that produced no assistant content leaves the store ending in
        # a bare user message), the tail is empty — and this early return
        # then threw away the reply the agent had just generated, leaving
        # that user message unanswered in the durable file forever, so every
        # later replay repeated the same turn (R2 lens C).
        nonlocal _persisted
        if _sess_store is None or not _session_id or _persisted:
            return                      # §5AU: once per request, whichever ending comes first
        _persisted = True
        try:
            await _persist_once(assistant_text, prefix_len)
        finally:
            _session_write_done(agent, str(_session_id), _my_write)

    async def _persist_once(assistant_text: str, prefix_len: int) -> None:
        # §4SB: a reply that is ONLY the cancel note is no reply — store the
        # request alone (the store takes a turn ending in a user row), so no
        # later history or smart-memory arc carries a "_(Turn cancelled" stub
        # (live 10-29 05:36: one was consolidated into smart memory)
        # (§4SD r3: a hard-limit stop's "Files written so far" line is no reply
        # either — the state of work keeps the files)
        _stopped = 0
        if re.fullmatch(r"_\(Turn cancelled:[^\n]*?\.\)_"
                        r"(?:\s*No output was produced before the cancellation\.)?"
                        r"(?:\s*Files written so far: [^\n]*\.)?",
                        str(assistant_text or "").strip()):
            if "cancelled by user" in str(assistant_text):          # §5CA: not one that ran out of time, which may still be wanted
                _stopped = 1 + len(body.get("_queued_delivered") or [])
            assistant_text, prefix_len = "", 0
        # §5BA: what was saved from the owner's file is named, also in a reply that broke off before its end
        from ..utils.provenance import saved_from_file_line
        _saved = saved_from_file_line(request_id or _turn_id)
        if _saved and _saved.strip() not in str(assistant_text or ""):
            assistant_text = str(assistant_text).rstrip() + _saved if str(assistant_text or "").strip() else _saved.strip()
        # queued messages the turn READ belong before its reply: [u1, q1, a]
        # (the route pops a client's value; only the agent writes this list)
        _turn_msgs = list(_new_msgs) + list(body.get("_queued_delivered") or [])
        if not _turn_msgs and not str(assistant_text or "").strip() and _resent is None:
            return
        try:
            if _my_write is not None and not _my_write.ran and _new_msgs:
                # §5AU: a request that ended in the queue; a later one of a client that
                # sends its whole history may have stored this question already
                _now = await _store_call(_sess_store.get, str(_session_id))
                _since = _now.messages[_sess_base or 0:] if _now is not None else []
                if any(m.get("role") == "user" and m.get("content") == _new_msgs[-1].get("content") for m in _since):
                    return
            # `append_turn` writes and fsyncs — on the loop it stalled every
            # other request for the duration of a disk sync (§4GJ round 3).
            await _store_call(_sess_store.append_turn, str(_session_id),
                              _turn_msgs, str(assistant_text or ""), prefix_len,
                              kind=("probe" if _caller == _PROBE else ""),
                              started_at=_sess_started, base_len=_sess_base, stopped=_stopped, resent=_resent)
        except Exception:  # noqa: BLE001 — a persist failure never breaks the reply
            _log_internal_error("session append")

    _closing = False                    # a background store below owns this request's place

    async def _persist_in_order(text: str, prefix_len: int = 0) -> None:
        # a request that never got the turn lock is stored after the ones in front of it
        if _my_write is not None and not _my_write.ran:
            _rows = _session_writes(agent, str(_session_id))
            if _my_write in _rows:
                await _wait_for_writes(_rows[:_rows.index(_my_write)], FINISHING_TURN_WAIT_S)
        await _persist_session(text, prefix_len)

    def _persist_in_background(text: str, prefix_len: int = 0):
        from ..utils.logging import spawn_bg as _spawn_store
        nonlocal _closing
        _closing = True
        if _my_write is not None:
            _my_write.storing = True
        return _spawn_store(_persist_in_order(text, prefix_len), name="session-store")

    async def _persist_whole(text: str, prefix_len: int = 0) -> None:
        """§5AU: as `_persist_session`, and a client that leaves meanwhile cancels only the wait."""
        _t = _reply_stored[0] if _reply_stored else _persist_in_background(text, prefix_len)
        if _t is not None:
            await asyncio.shield(_t)

    _kept_answer = ""                   # §5AV E-2: the finished answer of a turn cancelled while it was rewritten

    def _stopped_text() -> str:
        return f"{_kept_answer.rstrip()}\n\n{_STOPPED_ALONE}" if _kept_answer else _STOPPED_ALONE

    async def _persist_stopped() -> None:
        """A hard stop: the question alone (and the answer that was being rewritten).
        One that was still waiting ends now; its store waits."""
        if _my_write is None or _my_write.ran:
            await _persist_whole(_stopped_text())
        else:
            _persist_in_background(_stopped_text())

    def _stopped_frames():
        """What a hard stop shows: nothing, or the answer that was being rewritten."""
        if _kept_answer:
            yield f"data: {json.dumps({'choices': [{'delta': {'content': _stopped_text()}}]})}\n\n".encode()
        yield b"data: [DONE]\n\n"           # a hard stop: end the stream properly

    def _turn_entry(task):
        from ..core.turns import get_turn_registry as _gtr_e
        return next((t for t in _gtr_e(agent).list() if t.task is task), None)

    def _turn_entry_by_id(rid):
        from ..core.turns import get_turn_registry as _gtr_i
        return _gtr_i(agent).get(rid)

    _reply_stored: list = []            # the store of a finished reply, once it runs

    async def _run_turn():
        """The turn. §5AU: a finished reply is stored from here, in the step that frees the
        turn lock, so the next request finds it whether or not this one's client reads.
        When only the checks after the answer broke, the answer is the reply, and says so."""
        nonlocal _kept_answer, _turn_id
        try:
            _out = await _turn_or_its_answer()
            _turn_id = str(_out[2] or "")
        except BaseException as e:
            _kept_answer = str(getattr(e, "ghost_kept", "") or "")
            if _my_write is not None:
                _my_write.storing = True        # who ends the request stores its question next
            raise
        if isinstance(_out[0], str):
            _kept = _out[0]
            if not stream:
                try:
                    from ..core.quote_bound import strip_leftover_markers
                    _kept = strip_leftover_markers(_kept)
                except Exception:  # noqa: BLE001
                    pass
            _reply_stored.append(_persist_in_background(_kept))
        return _out

    async def _turn_or_its_answer():
        try:
            return await agent.handle_chat(body, background_tasks, request_id=request_id)
        except Exception as e:  # noqa: BLE001 — re-raised unless the answer exists
            _answer = getattr(e, "ghost_answer", "")
            if not (isinstance(_answer, str) and _answer.strip()):
                raise
            _eid = _log_internal_error("the checks after the answer")
            return (f"{_answer.rstrip()}\n\n_(An internal error stopped the last checks of this answer, "
                    f"error_id={_eid}.)_", int(time.time()), request_id or "")

    def _failure_text(head: str, e: BaseException) -> str:
        """What a request that broke tells the owner: the error id and what was done."""
        _did = getattr(e, "ghost_done", "")
        return head + (f"\n\nWhat was done before that:\n\n{_did}" if isinstance(_did, str) and _did.strip() else "")

    def _client_left(task, shown: str = "") -> None:
        """§5AU: the client went away before the reply was complete. The turn is cancelled,
        unless its answer is already written; the conversation keeps the question, what
        was shown with a mark, or the whole reply when the turn finished after all."""
        nonlocal _closing
        _entry = _turn_entry(task)
        from ..core.turns import get_turn_registry as _gtr_l, REASON_USER as _ru
        _stop_why = ((str(_entry.reason or "") or _ru) if _entry is not None and _entry.cancelled
                     else _ru if _gtr_l(agent).task_was_stopped(task) else "")
        # its answer is written: the turn ends by itself; one the owner stopped does not
        _finishing = bool(_entry is not None and _entry.finalizing and not _entry.cancelled)
        if _finishing:
            _entry.client_gone = task           # /clear ends it
        if not task.done():
            _note_client_gone(agent, request_id, task)      # §5AS r2 (K2-m10): not a stop
            if not _finishing:
                task.cancel()
        elif not task.cancelled() and task.exception() is None:
            # r9: a streamed final whose drain never started: closed here, in one step
            # (its tail hands the drained rows back and unregisters the turn)
            _late = task.result()[0][0]
            if hasattr(_late, "aclose"):
                try:
                    _late.aclose().send(None)
                except (StopIteration, StopAsyncIteration, RuntimeError):
                    pass

        async def _store():
            # after the unwind: it hands the messages the turn never read back first
            if not task.done():
                await asyncio.wait({task}, timeout=FINISHING_TURN_WAIT_S if _finishing else CLOSED_TURN_WAIT_S)
            _note = f"_(Turn cancelled: {_stop_why}.)_" if _stop_why else STREAM_CUT_NOTE
            # §5AV E-2: a finished answer, not the start of its rewrite
            _text = f"{(_kept_answer or shown).rstrip()}\n\n{_note}".lstrip()
            if task.done() and not task.cancelled():
                if task.exception() is not None:
                    _text = _failure_text((f"{shown.rstrip()}\n\n" if shown.strip() else "")
                                          + "internal server error", task.exception())
                else:
                    _reply = task.result()[0][0]
                    if isinstance(_reply, str):
                        _text = _reply                  # finished after all: whole, no mark
                    elif hasattr(_reply, "aclose"):
                        _kept_u = str(getattr(_entry, "kept_answer", "") or "")
                        _text = f"{_kept_u.rstrip()}\n\n{_note}" if _kept_u else _text
                        await _reply.aclose()           # an unstarted streamed final: its tail closes the turn
            await _persist_in_order(_text)

        _closing = True
        try:
            from ..utils.logging import spawn_bg as _spawn_left
            _spawn_left(_store(), name="session-cut")
        except Exception:  # noqa: BLE001 — never break the close
            _log_internal_error("session store after a closed stream")

    if stream:
        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }

        # ⚠ THE MARK IS RELEASED AROUND THE SEND, NOT INSIDE THE GENERATOR
        # (§4GJ round 4, 2026-09-13). This is round 3's CRITICAL again, on
        # the path that carries the actual user traffic: the proxy path was
        # given `_BookedStreamingResponse` and this one was left with a
        # `finally` inside the body generator. A `finally` in a generator
        # only runs when something advances or closes it — and on a
        # mid-stream client disconnect Starlette CANCELS `stream_response`
        # while it is suspended in `await send(...)`, so nothing is ever
        # thrown into the generator. It is finalised by the CYCLIC garbage
        # collector, whenever that happens to run. Measured on the real
        # ASGI app over raw sockets: 20 mid-stream disconnects left
        # `foreground_requests` at 11, still 11 after five seconds, 0 only
        # after an explicit `gc.collect()` — and with `gc.disable()` it
        # never came back at all. `core/llm` reads
        # `foreground_requests > 0` as "a user is active" and parks EVERY
        # background LLM call for up to ten minutes on that reading, so a
        # handful of users closing their browser tabs silently switches the
        # whole background stack off.
        #
        # The release is idempotent and lives in both places on purpose:
        # the response's `finally` covers the send (including a client that
        # was gone before the first chunk, where the generator never runs at
        # all), and the generator's own `finally` covers a consumer that
        # iterates the body without going through the ASGI call.
        _fg_released = False
        _begun = False          # §5AU: the turn was started
        _reading = None         # §5AU: True while the generator below may still store something

        async def _release_foreground():
            nonlocal _fg_released
            if not _fg_released:
                _fg_released = True
                _mark_foreground(agent, -1)
            if _my_write is not None and not _closing and _reading is not True and not _begun:
                _persist_in_background(STREAM_CUT_NOTE)      # §5AU: gone before the turn began — the question stays
            if _my_write is not None and not _closing and _reading is not True:
                _session_write_done(agent, str(_session_id), _my_write)      # nothing will be stored any more

        # §4MP: the tools-on generation's text streams as it is generated —
        # an owner's streamed request only (a member's turn never streams,
        # R8). GHOST_STREAM_TAP=0 restores the finished-reply path.
        _tap = None
        # A client that cannot take streamed text back (piped CLI output)
        # sends `X-Ghost-Stream: final` and gets the finished reply only.
        if (os.environ.get("GHOST_STREAM_TAP", "1").strip().lower() not in ("0", "false", "no", "off")
                and (request.headers.get("X-Ghost-Stream") or "").strip().lower() != "final"
                and parse_requester_role(request.headers.get("X-Ghost-Requester")) != "member"):
            from ..core.reply_tap import ReplyTap
            if not request_id:
                request_id = str(uuid.uuid4())[:8]      # the agent's own format (handle_chat)
            _tap = ReplyTap(request_id, model, int(time.time()))
            # §4UT: steps only for a client that shows them (the web console's proxy, the CLI)
            # §4UY S10: `1` = steps and their sentences (a Nova call each), `steps` = the steps only (the web
            # page with steps turned off keeps its one "steps hidden · show" line and costs no Nova call)
            _prog = (request.headers.get("X-Ghost-Progress") or "").strip().lower()
            _tap.progress_wanted = _prog in ("1", "steps")
            _tap.progress_sentences = _prog == "1"
            # §4XU-b: and a short preview of what the calls returned (the dashboard only; never a member: above)
            _tap.progress_results = (request.headers.get("X-Ghost-Results") or "").strip() == "1"

        async def stream_generator():
            # Track whether any real content chunk has shipped to the
            # client. If yes, an additional `delta.content` error chunk
            # would APPEND to the partial response the user already
            # sees — "Here is the answ" + "CRITICAL SERVER ERROR:
            # ConnectionResetError" mashed together. Once content has
            # started, the `event: error` SSE frame is enough for
            # programmatic detection; emitting an extra content chunk
            # corrupts the visible reply.
            nonlocal _reading, _begun
            _reading = True
            content_started = False
            _broken_reply = ("", 0)
            try:
                # Yield an SSE comment to send HTTP headers instantly and keep reverse proxies alive
                yield b": processing request...\n\n"

                import contextvars as _cv
                from ..core.reply_tap import reply_tap_context as _rtc
                from ..core.progress import is_progress_frame as _is_progress

                async def _turn_capturing_context():
                    _r = await _run_turn()
                    return _r, _cv.copy_context()

                def _restore_turn_context(_turn_ctx):
                    # r2 M1: awaited in place, the turn's context variables
                    # (trajectory id, event project, conversation key…) stayed
                    # visible to the streamed drain below; a task runs on a
                    # COPY — put back every value the turn changed
                    _here = _cv.copy_context()
                    for _var, _val in _turn_ctx.items():
                        if _var is _rtc:
                            continue
                        if _var not in _here or _here[_var] is not _val:
                            _var.set(_val)

                _begun = True
                if _tap is None:
                    # §4SD review: a keepalive while the turn runs — with no
                    # time ceiling a build can go hours without a byte, and the
                    # web interface's read timeout (GHOST_CHAT_TIMEOUT, 4 h)
                    # then hangs up and cancels it. The turn runs as a task, so
                    # its context is put back for the drain (review: the slot
                    # key was lost and the next turn re-read the whole head).
                    _plain_taken = False
                    _plain = asyncio.ensure_future(_turn_capturing_context())
                    try:
                        while not (await asyncio.wait({_plain}, timeout=STREAM_KEEPALIVE_S))[0]:
                            yield STREAM_KEEPALIVE_FRAME
                        if _plain.cancelled():
                            _plain_taken = True
                            await _persist_stopped()
                            for _sf in _stopped_frames():
                                yield _sf
                            return
                        _plain_taken = True
                        (content, created_time, req_id), _plain_ctx = _plain.result()
                    finally:
                        if not _plain_taken:
                            _client_left(_plain)    # the client went away mid-turn (parity: the await was cancelled)
                    _restore_turn_context(_plain_ctx)
                else:
                    # §4MP: run the turn as a task and forward the tap's
                    # frames while it generates (the task copies this
                    # context, so the agent finds the tap)
                    _tok = _rtc.set(_tap)
                    try:
                        _turn = asyncio.ensure_future(_turn_capturing_context())
                    finally:
                        _rtc.reset(_tok)
                    _get = None
                    _taken = False          # r9: the turn's result was read below
                    try:
                        while not _turn.done():
                            if _get is None:
                                _get = asyncio.ensure_future(_tap.queue.get())
                            _done, _ = await asyncio.wait({_turn, _get}, timeout=STREAM_KEEPALIVE_S,
                                                          return_when=asyncio.FIRST_COMPLETED)
                            if not _done:
                                # §4SD review: tool turns stream no text (84 %);
                                # without a byte for 4 h the interface hangs up
                                # and the build is cancelled. The pending get is
                                # KEPT — a new one would race it for the next frame.
                                yield STREAM_KEEPALIVE_FRAME
                                continue
                            if _get in _done:
                                _f = _get.result()
                                if not _is_progress(_f):      # §4UT: a progress step is not the reply
                                    content_started = True
                                yield _f
                            else:
                                _get.cancel()
                            _get = None
                        if _get is not None and _get.done() and not _get.cancelled():
                            # review: the turn ended while a keepalive was being
                            # sent and the pending get had already taken a frame
                            _f = _get.result()
                            content_started = content_started or not _is_progress(_f)
                            yield _f
                            _get = None
                        while not _tap.queue.empty():
                            _f = _tap.queue.get_nowait()
                            content_started = content_started or not _is_progress(_f)
                            yield _f
                        if _turn.cancelled():
                            # §4MR: a HARD stop cancelled the turn task itself
                            # (the registry holds it now). Live text must not
                            # stay as the reply of a stopped turn: retract it
                            # and end the stream properly.
                            _taken = True
                            await _persist_stopped()
                            for _rf in _tap.retract_before_stream():
                                yield _rf
                            pretty_log("Reply Stream", f"{request_id} stopped — streamed text retracted",
                                       icon=Icons.WARN)
                            for _sf in _stopped_frames():
                                yield _sf
                            return
                        _taken = True
                        (content, created_time, req_id), _turn_ctx = _turn.result()
                    finally:
                        if _get is not None and not _get.done():
                            _get.cancel()      # r2: a disconnect inside the wait left it pending
                        if not _taken:
                            # §4RD-c: the client went away while the turn ran (or, r9, at a
                            # frame, and the turn finished before this close ran)
                            _client_left(_turn, _tap.sent)
                    _restore_turn_context(_turn_ctx)

                if hasattr(content, '__aiter__'):
                    # Streamed final generation: accumulate the deltas so the
                    # session records what the user actually saw (this path
                    # bypasses the finalize tail, so nothing else knows the
                    # text). Parse-failure of a chunk just contributes nothing.
                    _acc, _pre = [], []
                    # §4KO: a leaked reasoning prefix is not stored as history;
                    # the stream prefix (a rule's outcome line) is kept whole
                    from ..core.agent import strip_raw_orphan_reasoning
                    from ..core.sessions import utf16_len
                    _stream_ended = False
                    _final_entry = _turn_entry_by_id(req_id)        # §5AV: a hang-up unregisters it before the close below
                    _held_done = b""        # §5AU: sent once the reply is stored — a client that asks again on it finds it
                    try:
                        # §4SB r7: the tap's retract frames yield INSIDE the guarded
                        # region — a hang-up at one of them closes `content` below
                        # (unstarted: its tail hands the drained rows back)
                        if _tap is not None:
                            for _rf in _tap.retract_before_stream():
                                yield _rf
                            if _tap.released_generations:
                                # §4MR: the instrument must see the forced finals too
                                pretty_log("Reply Stream",
                                           f"{req_id} retracted for a streamed final"
                                           + (f" · retracted: {', '.join(_tap.retracts)}" if _tap.retracts else ""),
                                           icon=Icons.WARN)
                        async for chunk in content:
                            _at = _sse_done_at(chunk) if isinstance(chunk, bytes) else -1
                            if _at >= 0:            # alone, or behind the last text in one chunk
                                chunk, _held_done = chunk[:_at], chunk[_at:]
                                if not chunk:
                                    continue
                            content_started = True
                            (_pre if _sse_is_stream_prefix(chunk) else _acc).append(_sse_delta_text(chunk))
                            # The frames are llama-server's, with llama's id;
                            # the feedback contract is OUR id (see the helper).
                            yield _restamp_sse_request_id(chunk, req_id)
                        _stream_ended = True
                    except Exception:
                        _stream_ended = True    # an error, not a hang-up: the handler below reports it (r1)
                        _broken_reply = ("".join(_pre) + strip_raw_orphan_reasoning("".join(_acc)),
                                         utf16_len("".join(_pre)))
                        raise
                    finally:
                        if not _stream_ended:
                            _entry = _turn_entry_by_id(req_id)      # read before the close unregisters it
                            _cut_kept = str(getattr(_final_entry, "kept_answer", "") or "")
                            _cut_note = (f"_(Turn cancelled: {_entry.reason}.)_"
                                         if _entry is not None and _entry.cancelled else STREAM_CUT_NOTE)
                            # §4SB r6 (review MAJOR): the final's drain hands back the
                            # drained rows it never answered in ITS finally — await-free,
                            # so one synchronous step runs it NOW, before the cut-persist
                            # below copies the rows (a hang-up closes this generator
                            # first; the inner one only when the GC gets to it). A close
                            # that does wait is finished off this frame.
                            try:
                                _cl = content.aclose()
                                try:
                                    _cl.send(None)
                                except (StopIteration, StopAsyncIteration, RuntimeError):
                                    pass
                                else:
                                    # r7: the drain's finally awaits nothing (pinned by
                                    # AST); a close that suspends anyway is left to the
                                    # generator hook — resuming it here would corrupt it
                                    logger.warning("final close suspended on %s — left to the hook", req_id)
                            except Exception:  # noqa: BLE001 — never break the close
                                pass
                            # §4RD: the client went away mid-reply (closed at the
                            # yield: GeneratorExit/OSError, or cancelled) — the
                            # session keeps what streamed, marked cut, so the next
                            # message's history has it (§5AU: nothing yet → the question
                            # and the mark). A task: nothing may be awaited reliably
                            # inside a closing generator.
                            try:
                                _cut_pre = "".join(_pre)
                                _cut = (_cut_pre + strip_raw_orphan_reasoning("".join(_acc))).rstrip()
                                if _cut_kept and _cut_kept.strip() not in _cut:     # §5AV E-2: left while it was rewritten
                                    _cut_pre, _cut = "", _cut_kept.rstrip()
                                if not _held_done and not _cut.endswith(_cut_note):
                                    _cut = f"{_cut}\n\n{_cut_note}".lstrip()
                                _persist_in_background(_cut, utf16_len(_cut_pre))
                            except Exception:  # noqa: BLE001 — never break the close
                                _log_internal_error("session store of a cut stream")
                    _pre_text = "".join(_pre)
                    await _persist_whole(_pre_text + strip_raw_orphan_reasoning("".join(_acc)),
                                         utf16_len(_pre_text))   # §4KP: JS string units, any device
                    if _held_done:
                        yield _held_done
                else:
                    await _persist_whole(content)
                    content = _member_copy(request, content)
                    # A reply the system answered without a model turn
                    # (an owner command, a member's post link) has NO
                    # trajectory, so no label can ever land on it: say so on
                    # the wire and the UI renders no thumbs (§4EX). `is
                    # True` — a MagicMock agent answers truthy to anything.
                    _unlabelable = (getattr(agent, "is_trivial_reply", None) is not None
                                    and agent.is_trivial_reply(req_id) is True)
                    _extra = {"ghost": {"labelable": False}} if _unlabelable else None
                    if _tap is not None and _tap.released_generations:
                        # §4MP: the rest of the reply, or a retract and all of it
                        _tap.bind(req_id)
                        for chunk in _tap.finish(content, extra=_extra, created=created_time):
                            content_started = True
                            yield chunk
                        pretty_log("Reply Stream",
                                   (f"retracted streamed text ({', '.join(_tap.retracts)}) · "
                                    f"{len(content or '')} chars sent instead"
                                    if _tap.retracts else
                                    f"{_tap.outcome} · {len(content or '')} chars"),
                                   icon=Icons.WARN if _tap.retracts else Icons.LLM_REPLY,
                                   level="WARNING" if _tap.retracts else "INFO",
                                   # §4NV: a normal commit is bookkeeping
                                   durable_only=not _tap.retracts)
                    else:
                        async for chunk in agent.context.llm_client.stream_openai(
                                model, content, created_time, req_id, extra=_extra):
                            content_started = True
                            yield chunk
            except Exception as e:
                # Opaque error id on the wire (matches the non-streaming path) —
                # the raw str(e) leaked upstream URLs / file paths / Python
                # internals to the client on the DEFAULT (streaming) chat path.
                _eid = _log_internal_error("chat_proxy (streaming)")
                err_msg = _failure_text(f"internal server error (error_id={_eid})", e)
                # §5AU: the question is kept, with what the owner is told or was shown
                _was_shown, _shown_pre = _broken_reply
                await _persist_whole(*((f"{_was_shown.rstrip()}\n\n_(Reply cut off: an internal error ended it, "
                                        f"error_id={_eid}.)_", _shown_pre) if _was_shown.strip() else (err_msg,)))
                error_event = {"error": {"message": err_msg, "type": "InternalError"}}
                if _tap is not None:
                    # r2 M4: streamed text is not the reply of a failed turn
                    for _rf in _tap.retract_before_stream():
                        yield _rf
                        content_started = False     # nothing of the reply is shown any more
                    if _tap.released_generations:
                        pretty_log("Reply Stream", f"{request_id} retracted for an error",
                                   icon=Icons.WARN)
                yield f"event: error\ndata: {json.dumps(error_event)}\n\n".encode('utf-8')
                # Only emit a content chunk for visual display when
                # NO content has streamed yet — otherwise it gets
                # concatenated to the partial reply the client has
                # already rendered.
                if not content_started:
                    yield f"data: {json.dumps({'choices': [{'delta': {'content': err_msg}}]})}\n\n".encode('utf-8')
                yield b"data: [DONE]\n\n"
                return
            finally:
                _reading = False
                await _release_foreground()

        # Mark a user request active for its WHOLE lifecycle (agent loop +
        # final-answer streaming) so background LLM work parks instead of
        # stealing the inference slot between this request's tool calls.
        # See LLMClient.foreground_requests. Taken HERE, not in the
        # generator, so that the release above has something to pair with
        # even when the generator is never entered.
        _mark_foreground(agent, +1)

        def _sending(now: bool) -> None:
            if _my_write is not None:
                _my_write.sending = time.monotonic() if now else 0.0

        _body = stream_generator()
        if parse_requester_role(request.headers.get("X-Ghost-Requester")) != "member":
            _body = _with_turn_usage(_body, agent, request_id)     # owner only
        return _BookedStreamingResponse(
            _body, media_type="text/event-stream", headers=headers,
            release=_release_foreground, sending=_sending)
    
    # Non-streaming fallback. Any exception in handle_chat used to bubble
    # up as a raw 500 with no JSON body — clients then saw an HTML error
    # page instead of a parseable error. Mirror the streaming path's
    # error-shape (OpenAI-style ``error.message``/``error.type``) so the
    # Slack bot and web UI can render a useful message to the user.
    _mark_foreground(agent, +1)
    try:
        content, created_time, req_id = await _run_turn()
    except asyncio.CancelledError:
        # §5AO: a hard stop (or the stop of a waiting request) cancels this task; the
        # caller of a non-streamed chat then got no answer at all. A cancel that is not
        # a caller's stop (the server going down) still travels.
        from ..core.turns import get_turn_registry as _gtr_stop
        if not _gtr_stop(agent).task_was_stopped(asyncio.current_task()):
            # §5AU: the question, and that it was cut (§5AV: with the answer that was being rewritten)
            _persist_in_background(f"{_kept_answer.rstrip()}\n\n{STREAM_CUT_NOTE}".lstrip())
            raise
        if not _kept_answer:
            await _persist_stopped()
            return JSONResponse({"error": {"message": "the request was stopped before it produced a reply",
                                           "type": "TurnCancelled"}}, status_code=409)
        content, created_time, req_id = _stopped_text(), int(time.time()), request_id or ""
    except Exception as e:
        # The detailed stack lives in the log. The wire response gets a
        # generic message + an opaque exception type so a malformed-body
        # repro doesn't reveal Python internals (e.g. "'str' object has
        # no attribute 'get'"). The error-id lets you correlate to logs.
        err_id = uuid.uuid4().hex[:8]
        logger.error(
            f"[err_id={err_id}] Non-streaming error in chat_proxy: "
            f"{type(e).__name__}: {e}",
            exc_info=True,
        )
        _why = _failure_text(f"internal error while handling chat request (error_id={err_id})", e)
        await _persist_whole(_why)
        return JSONResponse(
            {
                "error": {
                    "message": _why,
                    "type": "InternalError",
                }
            },
            status_code=500,
        )
    finally:
        _mark_foreground(agent, -1)

    try:                                           # §4OJ-b: no quote marker ever reaches a client
        from ..core.quote_bound import strip_leftover_markers
        content = strip_leftover_markers(content)
    except Exception:  # noqa: BLE001
        pass
    await _persist_whole(content)
    content = _member_copy(request, content)

    # Token cost for the whole turn, summed across every upstream call it
    # made (tool rounds + verifier) — NOT one completion's usage. Surfaced
    # because the eval harness had a `tokens_used` field whose only producer
    # was a hardcoded 0, so every SuiteResult reported `total_tokens: 0`.
    # Omitted entirely when unknown: an absent key is honest, a zero is not.
    _payload = {
        "id": f"chatcmpl-{req_id}", "object": "chat.completion", "created": created_time, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "message": {"role": "assistant", "content": content},
        "done": True, "created_at": get_utc_timestamp()
    }
    try:
        _llm = getattr(getattr(agent, "context", None), "llm_client", None)
        _usage = _llm.usage_for(req_id) if _llm is not None else None
        # `isinstance(dict)` + int() are load-bearing, not defensive noise: a
        # MagicMock client returns a truthy mock whose .get() is also a mock,
        # which serialises to a 500 rather than a reply. Real values only.
        if isinstance(_usage, dict) and _usage:
            _in = int(_usage.get("tokens_in") or 0)
            _out = int(_usage.get("tokens_out") or 0)
            _payload["usage"] = {
                "prompt_tokens": _in,
                "completion_tokens": _out,
                "total_tokens": _in + _out,
                "prompt_tokens_details": {
                    "cached_tokens": int(_usage.get("cached_tokens") or 0)},
                "ghost_llm_calls": int(_usage.get("calls") or 0),
            }
    except Exception:  # noqa: BLE001 — never fail a reply over accounting
        pass
    return JSONResponse(_payload)

def _scratchpad_snapshot(sp) -> dict:
    """Namespace-preserving scratchpad snapshot for session export.

    Prefers the lock-held `export_state()` (real Scratchpad); degrades to
    the legacy flat `_data` read for scratchpad-like doubles that only
    carry `_data` (and returns {} when neither yields a dict)."""
    if sp is None:
        return {}
    try:
        state = sp.export_state()
        if isinstance(state, dict):
            return state
    except Exception:
        pass
    try:
        flat = dict(getattr(sp, "_data", {}) or {})
        return flat if isinstance(flat, dict) else {}
    except Exception:
        return {}


@router.post("/api/workspace/save", dependencies=[Security(verify_api_key)])
async def save_workspace(request: Request):
    """Packages the current chat history, scratchpad, and sandbox into a downloadable zip."""
    agent = get_agent(request)
    _refuse_during_a_load(agent)
    # Empty / malformed body used to surface as a bare 500
    # `Internal Server Error` with no JSON envelope. Accept "no body"
    # as "save with empty chat history" and reject malformed bodies
    # with a structured 400.
    # §5AO: the one body reader (NaN, a lone surrogate, a body that is not an object: 400)
    body = await read_json_object(request, optional=True)
    chat_history = body.get("chat_history", [])
    if not isinstance(chat_history, list):
        # a load refuses a session.json whose chat_history is not a list
        return JSONResponse(
            {"error": {"message": "chat_history must be a list",
                       "type": "InvalidRequestShape"}},
            status_code=400,
        )
    session_data = {
        "chat_history": chat_history,
        # export_state(): lock-held, namespace-preserving snapshot — the
        # raw _data read raced live mutation and lost scope tags. Falls
        # back to the legacy flat read for scratchpad-like test doubles
        # that only carry `_data`.
        "scratchpad": _scratchpad_snapshot(getattr(agent.context, 'scratchpad', None))
    }
    # §5AT: the notes the pad keeps out of view (a free-chat note behind a project's note of the same key)
    try:
        _hidden = agent.context.scratchpad.export_hidden()
        if isinstance(_hidden, list) and _hidden:
            session_data["scratchpad_hidden"] = _hidden
    except Exception:  # noqa: BLE001 — a pad without hidden notes
        pass
    sandbox_dir = agent.context.sandbox_dir

    # The zip is built in a WORKER THREAD to a SPOOL FILE, not inline in the
    # coroutine to an in-memory buffer. The old version did a synchronous
    # os.walk + deflate of the entire sandbox on the event loop — freezing
    # every other request/SSE stream for its duration — and then held the
    # whole archive in RAM with no ceiling (the load side caps at 500 MB; the
    # save side had none), a self-inflicted OOM vector on a 94%-RAM box. Now
    # the walk/compress runs off-loop, a byte ceiling aborts a runaway
    # archive, and FileResponse streams the spool + deletes it on completion.
    class _WorkspaceTooLarge(Exception):
        pass

    #: Members this build could not read or does not archive (symlinks,
    #: special files), as {path, reason}. An unreadable
    #: file used to be a bare `continue` (§4GJ round 4): nothing logged,
    #: nothing on the wire, and a 200 carrying an archive the operator
    #: believes is their whole workspace. A restore from it then DELETES the
    #: sandbox and writes back the subset that happened to be readable — so
    #: the silent omission is what turns a permissions glitch into data loss.
    #: The list rides back on the response header and, so it survives the
    #: download, as a member of the archive itself.
    omitted = []

    def _member_info(arcname: str, st, *, is_dir: bool = False) -> zipfile.ZipInfo:
        """A ZipInfo carrying the file's OWN mode and mtime.

        ⚠ `writestr(str, ...)` mints its own ZipInfo, stamps it with the
        archive time and hardcodes `external_attr = 0o600 << 16` — the
        earlier `zip_file.write(path, arcname)` read both off the file.
        Confirmed after the §4GJ R3 rewrite: `run.sh` came back `0o600`
        instead of `0o755` (nothing in the restored sandbox is executable
        any more) and every mtime was rewritten to the moment of the save,
        so every incremental tool that compares timestamps sees the whole
        tree as just-changed. The fix is to hand `writestr` a ZipInfo we
        built ourselves.
        """
        if is_dir and not arcname.endswith("/"):
            arcname += "/"
        if st is not None:
            try:
                dt = time.localtime(st.st_mtime)[:6]
            except (OSError, OverflowError, ValueError):
                # An mtime the platform cannot even break down — and WHICH
                # WAY it cannot matters (§4GK round 6). Round 5 clamped every
                # unrepresentable stamp to the MAXIMUM date, so a far-PAST one
                # was archived as 2107-12-31: measured, `time.localtime(-1e18)`
                # raises OSError [Errno 84] and the file came back stamped 127
                # years in the future, on the same line that exists to clamp
                # "BOTH ends". The sign of the stamp is the direction:
                # anything below the epoch is past (the small negatives that
                # DO break down land in 1969 and clamp up to 1980 below),
                # anything above it that fails is future
                # (`time.localtime(1e18)` → OSError EINVAL).
                dt = (_ZIP_DOS_MIN_DATE_TIME if st.st_mtime < 0
                      else _ZIP_DOS_MAX_DATE_TIME)
            mode = _stat.S_IMODE(st.st_mode)
        else:
            dt = time.localtime()[:6]
            mode = 0o755 if is_dir else 0o644
        # ⚠ THE DOS STAMP HAS A CEILING TOO (§4GK round 5). Round 4 clamped
        # an mtime UP to the 1980 zip epoch and stopped there.
        # `ZipInfo.FileHeader` packs the date as `(year-1980) << 9 | month << 5
        # | day` into a USHORT, so a year ≥ 2108 raises `struct.error` — a
        # plain `Exception`, which the member loop's `except (OSError,
        # ValueError)` below does not catch. It escaped `_build_zip` entirely
        # and the route's generic handler answered an opaque 500: ONE file
        # with a far-future stamp made EVERY workspace save 500 until someone
        # found it. The sandbox is model-writable (`touch -d 2200-01-01`,
        # `os.utime`, an unpacked archive carrying bogus stamps, clock skew),
        # so this is reachable on purpose as well as by accident — confirmed
        # with `os.utime(f, (7258118400, 7258118400))` on a file AND on a
        # directory, both 500. The round-4 rewrite is what introduced it:
        # `writestr(str, data)` stamped the archive time and could never hit
        # the ceiling; the ZipInfo that reads the file's OWN mtime can.
        if dt[0] < 1980:                       # the zip epoch; older stamps clamp
            dt = _ZIP_DOS_MIN_DATE_TIME
        elif dt[0] > _ZIP_DOS_MAX_DATE_TIME[0]:
            dt = _ZIP_DOS_MAX_DATE_TIME        # …and later ones clamp down
        zi = zipfile.ZipInfo(arcname, dt)
        zi.compress_type = zipfile.ZIP_STORED if is_dir else zipfile.ZIP_DEFLATED
        zi.external_attr = (mode & 0xFFFF) << 16
        if is_dir:
            zi.external_attr |= 0x10           # FILE_ATTRIBUTE_DIRECTORY
        elif st is not None:
            zi.file_size = st.st_size          # so the zip64 decision is right
        return zi

    def _note_unarchivable(rel_dir: Path, file_names, dir_fd) -> None:
        """Record what the walk does not list in one folder: every symlink,
        every special file (FIFO, socket, device), and every entry or
        sub-folder it could not examine or open. None is archived, and a
        load deletes what is not in the archive, so each is named."""
        regular = set(file_names)
        at_root = str(rel_dir) == "."
        try:
            names = sorted(os.listdir(dir_fd))
        except OSError:
            return
        for name in names:
            if name in regular or (at_root and name == "acquired_skills"):
                continue
            path = name if at_root else str(rel_dir / name)
            try:
                mode = os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode
            except OSError as exc:
                # the walk drops what it cannot stat (a folder without the x bit)
                omitted.append({"path": path, "reason": f"could not be examined: {_member_reason(exc)}",
                                "partial": False})
                continue
            if _stat.S_ISREG(mode):
                continue
            if _stat.S_ISDIR(mode):
                # the walk skips a folder it cannot open, with everything in it
                try:
                    sub_fd = os.open(name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                                     | getattr(os, "O_NOFOLLOW", 0),      # a directory open never waits
                                     dir_fd=dir_fd)
                except OSError as exc:
                    omitted.append({"path": path + "/",
                                    "reason": f"folder could not be read: {_member_reason(exc)}",
                                    "partial": False})
                    continue
                try:
                    os.listdir(sub_fd)
                except OSError as exc:
                    omitted.append({"path": path + "/",
                                    "reason": f"folder could not be read: {_member_reason(exc)}",
                                    "partial": False})
                finally:
                    os.close(sub_fd)
                continue
            what = ("symlink" if _stat.S_ISLNK(mode) else "FIFO" if _stat.S_ISFIFO(mode)
                    else "socket" if _stat.S_ISSOCK(mode) else "special file")
            omitted.append({
                "path": path,
                "reason": f"{what}: not archived",
                "partial": False,
            })

    def _build_zip() -> str:
        import tempfile
        fd, tmp_path = tempfile.mkstemp(suffix=".zip", prefix="ws_save_")
        os.close(fd)
        try:
            # ⚠ allowZip64 STAYS TRUE (§4GJ round 4). The 4th positional of
            # `ZipFile` is `allowZip64`, whose own default is True; passing
            # False capped the archive at 65,535 members, far below the
            # 500 MB byte ceiling — one `node_modules` under the sandbox
            # clears that on its own. `LargeZipFile` is then raised at
            # CLOSE, after the whole tree has been compressed, and this
            # route answered an opaque 500 where the byte path answers an
            # honest 413.
            with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED,
                                 allowZip64=True) as zip_file:
                zip_file.writestr("session.json", json.dumps(session_data, indent=2))
                total = 0
                # §4GJ R3: never archive through a symlink the model planted
                # under the mount. `os.walk` refuses linked DIRECTORIES but
                # lists linked FILES, and `zip_file.write` follows them — so
                # a link to a host secret was archived as a regular member
                # and `restore` wrote those bytes back into the sandbox.
                # `walk_nofollow` lists regular files only and hands back a
                # directory fd, so the read is atomic with the listing (a
                # per-entry `is_symlink()` pre-check leaves a swap window);
                # the restore half refuses a member landing on a link.
                from ..tools.file_system import (read_bytes_nofollow_fd,
                                                 walk_nofollow)
                _save_room = _load_path_room(sandbox_dir)
                _too_big = _past_the_save_limit(sandbox_dir, _MAX_WORKSPACE_SAVE_BYTES)
                for dirpath, file_names, _dir_fd in walk_nofollow(sandbox_dir):
                    _rel_dir = Path(dirpath).relative_to(sandbox_dir)
                    # Left out by design, as the load keeps it: the TOP-LEVEL
                    # `acquired_skills` only. A folder of that name deeper in
                    # the tree is the owner's work and is archived.
                    if _rel_dir.parts and _rel_dir.parts[0].startswith(_NOT_ERASED_YET):
                        if len(_rel_dir.parts) == 1:        # erased data that waits beside its copy (§5BA)
                            omitted.append({"path": f"{_rel_dir}/", "partial": False,
                                            "reason": "erased data that waits to be moved into its kept copy"})
                        continue
                    if _rel_dir.parts[:1] == ("acquired_skills",):
                        continue
                    if _rel_dir.parts[:1] == (".browser_profile",):      # §5BD: logins are secrets, in no copy
                        if len(_rel_dir.parts) == 1:
                            omitted.append({"path": ".browser_profile/", "partial": False,
                                            "reason": "the browser's logins are not saved: log in again after a load"})
                        continue
                    _note_unarchivable(_rel_dir, file_names, _dir_fd)
                    # The DIRECTORY itself is a member (§4GJ round 4). The
                    # file-only loop dropped every directory that held no
                    # files: `empty_dir`, and the interior nodes of a deep
                    # tree, simply vanished from the archive — a restore
                    # recreated leaf parents implicitly and nothing else, so
                    # a build tree came back missing the empty directories
                    # its tooling expects (confirmed: `empty_dir`, `nested`
                    # and `nested/deep` were all absent).
                    # §5AO r2: what the load would refuse (it refuses the WHOLE archive) is
                    # left out here and named: a backup that cannot be restored was only
                    # found out at restore time
                    if str(_rel_dir) != "." and not _loadable_member(str(_rel_dir), _save_room):
                        omitted.append({"path": f"{_rel_dir}/", "partial": False,
                                        "reason": "nested deeper or named longer than a load takes"})
                        continue
                    _too_long = [n for n in file_names if not _loadable_member(
                        n if str(_rel_dir) == "." else f"{_rel_dir}/{n}", _save_room)]
                    for _n in _too_long:
                        omitted.append({"path": _n if str(_rel_dir) == "." else f"{_rel_dir}/{_n}",
                                        "partial": False,
                                        "reason": "nested deeper or named longer than a load takes"})
                    if _too_long:
                        file_names = [n for n in file_names if n not in set(_too_long)]
                    if str(_rel_dir) != ".":
                        # ⚠ THE WHOLE DIRECTORY MEMBER IS INSIDE THE TRY
                        # (§4GK round 5). Only the `fstat` was guarded; the
                        # `_member_info` + `writestr` that follow it were
                        # bare, so the two halves of ONE walk disagreed about
                        # what an unarchivable member is: an unarchivable
                        # FILE became an `omitted` record and a 200, while an
                        # unarchivable DIRECTORY aborted the build and the
                        # route answered 500. That asymmetry is how the
                        # far-future mtime above took the whole save down
                        # from a directory as well as from a file.
                        try:
                            try:
                                _dst = os.fstat(_dir_fd)
                            except OSError:
                                _dst = None
                            zip_file.writestr(
                                _member_info(f"sandbox/{_rel_dir}", _dst, is_dir=True), b"")
                        except (OSError, ValueError) as exc:
                            omitted.append({
                                "path": f"{_rel_dir}/",
                                "reason": f"{type(exc).__name__}: {exc}",
                                "partial": False,
                            })
                    for file_name in file_names:
                        file_path = Path(dirpath) / file_name
                        arcname = f"sandbox/{file_path.relative_to(sandbox_dir)}"
                        if str(file_path) in _too_big:
                            omitted.append({
                                "path": str(file_path.relative_to(sandbox_dir)), "partial": False,
                                "reason": f"left out for its size ({_too_big[str(file_path)] / (1024 * 1024):,.0f} MB): a save "
                                          f"holds {_MAX_WORKSPACE_SAVE_BYTES // (1024 * 1024)} MB in all"})
                            continue
                        try:
                            # `follow_symlinks=False`: the listing already
                            # excluded links, and this must not become the
                            # one call that follows one.
                            st = os.stat(file_name, dir_fd=_dir_fd,
                                         follow_symlinks=False)
                        except OSError:
                            st = None
                        # bytes already written into the archive for this
                        # member, so a read that dies MID-COPY is reported as
                        # a truncated member rather than as a missing one —
                        # the two need different action from whoever restores
                        # it, and "omitted" would be a small lie about a
                        # member that is physically in the file.
                        _progress = [0]
                        try:
                            data = None
                            if st is None or st.st_size <= _ZIP_INLINE_MEMBER_BYTES:
                                data = read_bytes_nofollow_fd(
                                    file_name, dir_fd=_dir_fd,
                                    max_bytes=_ZIP_INLINE_MEMBER_BYTES + 1)
                                if len(data) > _ZIP_INLINE_MEMBER_BYTES:
                                    # it grew between the stat and the read:
                                    # stream it rather than ship a truncated
                                    # member
                                    data = None
                            if data is None:
                                total += _stream_member(zip_file, arcname, st,
                                                        file_name, _dir_fd, total,
                                                        _progress)
                            else:
                                total += len(data)
                                if total > _MAX_WORKSPACE_SAVE_BYTES:
                                    raise _WorkspaceTooLarge()
                                zip_file.writestr(_member_info(arcname, st), data)
                        except (OSError, ValueError) as exc:
                            omitted.append({
                                "path": str(file_path.relative_to(sandbox_dir)),
                                "reason": f"{type(exc).__name__}: {exc}",
                                "partial": _progress[0] > 0,
                            })
                            total += _progress[0]
                            continue
                if omitted:
                    # Inside the archive too: the header below is gone the
                    # moment the browser has saved the file, and the person
                    # who restores it months later is the one who needs to
                    # know what is not in here.
                    zip_file.writestr("omitted.json", json.dumps(omitted, indent=2))
            return tmp_path
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _stream_member(zip_file, arcname: str, st, name, dir_fd, total: int,
                       progress: list) -> int:
        """Compress one member straight from its descriptor, in chunks.

        ⚠ PER-MEMBER RAM WAS UNBOUNDED (§4GJ round 4). The read helper takes
        `max_bytes=<the 500 MB archive cap>`, so a single large member was
        materialised whole and then handed to the deflater whole: measured
        215 MB → 369 MB RSS while archiving ONE 150 MB file, on a box that
        already runs at 94% memory. The byte ceiling bounded the ARCHIVE,
        never the member. Small files still go through the nofollow read
        helper (one syscall, atomic with the listing, and no per-member zip
        handle for the thousands of tiny files that make up a sandbox);
        anything large is copied through a fixed buffer instead.

        The symlink guarantee is unchanged: the open is `O_NOFOLLOW`
        relative to the walk's directory fd — the same open the read helper
        does — and the fstat re-checks that this is a regular file, so the
        bytes can only come from the file the walk listed.
        """
        # ⚠ `O_NONBLOCK` IS PART OF THAT PARITY (§4GK round 5). The read
        # helper opens `O_RDONLY | O_NOFOLLOW | O_NONBLOCK`; this open
        # dropped the third flag, and it is the only one that stops a
        # non-regular final component from blocking BEFORE the `S_ISREG`
        # check below can reject it. Measured: on a FIFO the helper opened
        # and rejected immediately while this open was still parked after
        # 1.5 s. It is reachable as a TOCTOU the model owns on its own
        # mount — listed and stat'd as a regular file over the inline
        # ceiling, then swapped for a FIFO or a device node before this
        # line — and the cost is total: `_build_zip` runs inside
        # `asyncio.to_thread`, which has NO timeout, so the request never
        # completes and a default-executor worker is gone for the life of
        # the process.
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(name, flags, dir_fd=dir_fd) if dir_fd is not None \
            else os.open(str(name), flags)
        try:
            fst = os.fstat(fd)
            if not _stat.S_ISREG(fst.st_mode):
                raise ValueError(f"{name}: not a regular file")
            from ..tools.file_system import _block_if_regular
            _block_if_regular(fd, fst)                          # §4SD: virtiofs EAGAIN
            written = 0
            with zip_file.open(_member_info(arcname, st if st is not None else fst),
                               "w") as dst:
                while True:
                    chunk = os.read(fd, _ZIP_COPY_CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    if total + written > _MAX_WORKSPACE_SAVE_BYTES:
                        raise _WorkspaceTooLarge()
                    dst.write(chunk)
                    progress[0] = written
            return written
        finally:
            os.close(fd)

    try:
        tmp_path = await asyncio.to_thread(_build_zip)
    except _WorkspaceTooLarge:
        return JSONResponse(
            {"error": {"message": f"Workspace exceeds the {_MAX_WORKSPACE_SAVE_BYTES // (1024*1024)} MB save limit.",
                       "type": "WorkspaceTooLarge"}},
            status_code=413,
        )
    except Exception:
        eid = _log_internal_error("workspace_save")
        return JSONResponse({"error": f"internal error (error_id={eid})"}, status_code=500)

    filename = f"workspace_{get_utc_timestamp().replace(':', '')}.zip"

    def _cleanup(path=tmp_path):
        try:
            os.unlink(path)
        except OSError:
            pass

    # An incomplete archive says so, on the response and on the stream. A 200
    # with a silently short archive is the one answer this route must never
    # give (§4GJ round 4).
    _resp_headers = {}
    if omitted:
        _resp_headers["X-Ghost-Archive-Omitted"] = str(len(omitted))
        pretty_log("Workspace Save Partial",
                   f"{len(omitted)} entr(ies) could not be read or are not archived (links, special files) and are NOT in "
                   f"the archive (see omitted.json inside it): "
                   f"{', '.join(o['path'] for o in omitted[:5])}"
                   + (" …" if len(omitted) > 5 else ""),
                   icon=Icons.WARN, level="WARNING")

    return FileResponse(
        tmp_path,
        media_type="application/zip",
        filename=filename,
        headers=_resp_headers or None,
        background=BackgroundTask(_cleanup),
    )

#: what a handler may hold in memory of one upload (a workspace archive); `/api/upload` streams to disk
#: and has its own limit (`body_limit.max_upload_bytes`, §5BA)
_MAX_UPLOAD_BYTES = 100 * 1024 * 1024
# Ceiling on a workspace SAVE archive (uncompressed input bytes). Mirrors the
# load-side 500 MB inflate cap so save and load are symmetric.
_MAX_WORKSPACE_SAVE_BYTES = 500 * 1024 * 1024
# A member at or below this is read whole (one atomic nofollow read); anything
# larger is streamed through `_ZIP_COPY_CHUNK_BYTES` at a time, so the archiver's
# peak RAM is set by THIS number and not by the largest file in the sandbox.
_ZIP_INLINE_MEMBER_BYTES = 4 * 1024 * 1024
_ZIP_COPY_CHUNK_BYTES = 1024 * 1024
#: The last instant a DOS date field can hold: 7 bits of year above 1980, and
#: seconds in 2-second units. Anything later cannot be written into a zip
#: header at all — see `_member_info`.
_ZIP_DOS_MAX_DATE_TIME = (2107, 12, 31, 23, 59, 58)
#: ...and the first. Both ends are named because the fallback for an mtime
#: that will not break down has to pick ONE of them, and picking the wrong
#: one stamps a 1930s file as 2107 (§4GK round 6).
_ZIP_DOS_MIN_DATE_TIME = (1980, 1, 1, 0, 0, 0)


def _is_within(base: Path, candidate: Path) -> bool:
    """True iff resolved ``candidate`` is ``base`` or strictly inside it.

    Robust against the prefix-``startswith`` sibling-directory bypass (e.g.
    ``/data/sandbox`` matching ``/data/sandbox_evil``) that a bare
    ``str(p).startswith(str(base))`` check allows.
    """
    try:
        candidate.resolve().relative_to(base.resolve())
        return True
    except (ValueError, OSError):
        return False


# ── the restore side of the mode/mtime fix (§4GK round 5) ────────────────────
# Round 4 taught the ARCHIVE to carry each member's own mode and mtime and
# stopped there: `write_bytes()` + `mkdir()` applied neither, so the defect it
# reported — "nothing in the restored sandbox is executable any more", "every
# mtime rewritten to the moment of the save" — stayed true for everyone who
# restores THROUGH THE AGENT. Measured on a real save→load round trip: the zip
# carried `run.sh` at 0o755 (round 4's own pin passes) and the restored file
# was 0o644 with an mtime of now. Only an external `unzip` ever saw the fix.
#
# Both helpers are fd-based at the call site: the tree is model-writable and
# the write sits behind a check-then-write, so the mode and the mtime must
# land on the descriptor we opened `O_NOFOLLOW`, never on a path that can be
# swapped for a link between the check and the chmod.

def _archived_mode(zip_info) -> int | None:
    """The member's own permission bits, or None if the archive has none.

    A DOS-only archive (anything not written by a unix zipper) carries no
    mode in the high half of `external_attr` — restoring the 0 it decodes to
    would make every member unreadable, so "no mode" means "leave the
    default". setuid/setgid/sticky are dropped: the archive is model-supplied
    input and nothing in a restored sandbox needs them.
    """
    raw = (zip_info.external_attr >> 16) & 0xFFFF
    if raw == 0:
        return None
    return raw & 0o777


def _archived_mtime(zip_info) -> float | None:
    """The member's stamp as an epoch float, or None if it will not convert.

    `date_time` is a DOS stamp clamped into 1980..2107 by the save side, but
    this archive can come from anywhere — an unconvertible tuple means "leave
    the mtime alone", not "abort the restore".
    """
    try:
        return time.mktime(tuple(zip_info.date_time) + (0, 0, -1))
    except (ValueError, OverflowError, OSError):
        return None


def _restore_base(path: Path, root) -> Path:
    """§4XC r2: the folder a restore helper walks from — the sandbox root the
    route passes, or (a direct caller with no root) the entry's own parent."""
    return Path(root) if root is not None else Path(path).parent


def _restore_file_member(path: Path, data, zip_info, root=None) -> None:
    """Write one archived file back with its own mode and mtime. ``data`` is the bytes, or a
    callable returning an iterator of chunks (a large member is never held whole).

    `O_NOFOLLOW` is the enforcement behind the caller's symlink refusal, not
    a replacement for it: the caller still refuses a destination (or parent)
    that is already a link, and this open refuses one planted in the window
    between that check and the write.
    """
    # §4XC r2 D: O_NONBLOCK — a FIFO planted at the name fails (ENXIO) instead of
    # holding the open until a reader appears; a non-regular target is refused
    flags = (os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0))
    from ..utils.host_paths import pinned_parent, _block_if_regular
    with pinned_parent(_restore_base(path, root), path) as (dfd, name):   # §4XC r2: parents never followed
        fd = os.open(name, flags, 0o600, dir_fd=dfd)
    try:
        if not _stat.S_ISREG(_block_if_regular(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        for chunk in (data() if callable(data) else (data,)):
            view = memoryview(chunk)
            while view:
                view = view[os.write(fd, view):]
        mode = _archived_mode(zip_info)
        if mode is not None:
            os.fchmod(fd, mode)
        mtime = _archived_mtime(zip_info)
        if mtime is not None and os.utime in os.supports_fd:
            os.utime(fd, (mtime, mtime))
    finally:
        os.close(fd)


def _restore_dir_metadata(path: Path, zip_info, root=None) -> None:
    """Apply an archived DIRECTORY's mode and mtime — after its contents.

    Deferred on purpose: a directory archived 0o500 (or 0o555) applied at
    `mkdir` time makes every member inside it unwritable and the restore
    dies half-way through a sandbox it has already wiped. Extracting the
    whole archive first and stamping the directories afterwards also gets
    the mtimes right, since writing a member into a directory bumps it.
    """
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    from ..utils.host_paths import pinned_parent
    try:
        with pinned_parent(_restore_base(path, root), path) as (dfd, name):   # §4XC r2
            fd = os.open(name, flags, dir_fd=dfd)
    except (OSError, ValueError):
        return                       # gone, or swapped for a link: not ours
    from ..utils.host_paths import _block_if_regular
    _block_if_regular(fd)            # §4SD contract (a directory fd: nothing to switch)
    try:
        mode = _archived_mode(zip_info)
        if mode is not None:
            os.fchmod(fd, mode)
        mtime = _archived_mtime(zip_info)
        if mtime is not None and os.utime in os.supports_fd:
            os.utime(fd, (mtime, mtime))
    except OSError:
        pass                         # a mode we cannot set is not a failed restore
    finally:
        os.close(fd)


# ── the restored mode must not TRAP the workspace (§4GK round 6) ─────────────
# Round 5's deferred-directory comment reasons about exactly one hazard — a
# 0o555 directory applied before its contents land — and solves it WITHIN one
# restore. It does not survive one call later. Measured on a plain save→load
# round trip with no crafted archive, on a sandbox the model can chmod:
#
#   save Monday   (dist/ 0o555, holding bundle.js)
#   save Tuesday  (the same, plus dist/vendor.js)
#   restore Monday  -> 200, and the live sandbox now has a 0o555 dist/
#   restore Tuesday -> HTTP 500, PermissionError .../live/dist/vendor.js
#
# Three faults compound into that 500, and the third is why it is permanent:
#   1. the wipe called `shutil.rmtree(item, ignore_errors=True)`, which
#      CANNOT unlink inside a non-writable directory — so the frozen tree
#      survived the "clean" wipe and its stale contents were carried into the
#      "restored" workspace, silently;
#   2. `os.open(O_CREAT)` for a NEW member inside it fails EACCES, and
#      `_restore_file_member`'s caller re-raised every errno but ELOOP — into
#      the route's generic handler, i.e. an opaque 500 AFTER the sandbox had
#      already been wiped;
#   3. and nothing repaired the directory, so every later archive carrying a
#      new member under it 500s at the same point, for ever.
#
# The helpers below are the repair. They are fd-based and `O_NOFOLLOW` for the
# same reason the two above are: this tree is model-writable and every one of
# these paths was checked a moment earlier.

def _member_reason(exc: OSError) -> str:
    """Why one member could not be restored, in a form that can go on the
    wire: the errno NAME and the OS's own text, never the exception's repr.

    ⚠ `str(exc)` PUT ABSOLUTE HOST PATHS IN THE RESPONSE (§4GK round 7).
    `PermissionError(13, 'Permission denied', '/Users/.../sandboxes/<id>/
    live/dist/vendor.js')` renders every one of those characters into
    `unrestored[].reason`, four lines above the handler whose comment reads
    "Don't leak internal exception text to the client" — the sandbox's real
    location on the host, its id, and the server's user, handed to whoever
    uploaded the archive. The member's own RELATIVE path is already in
    `unrestored[].path`, which is the part the operator needs.
    """
    name = errno.errorcode.get(exc.errno, str(exc.errno))
    return f"{name}: {exc.strerror or type(exc).__name__}"


def _owner_access_at(pfd: int, name: str) -> bool:
    """Owner rwx on the directory ``name`` of the directory ``pfd`` — opened
    O_NOFOLLOW relative to it, or (unreadable) chmod'ed through ``pfd`` by
    name with follow_symlinks=False after an lstat that refuses a link."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(name, flags, dir_fd=pfd)
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EPERM):
            return False
        try:
            st = os.stat(name, dir_fd=pfd, follow_symlinks=False)
            if not _stat.S_ISDIR(st.st_mode):
                return False             # a link or a file: not ours to chmod
            os.chmod(name, _stat.S_IMODE(st.st_mode) | 0o700, dir_fd=pfd, follow_symlinks=False)
            return True
        except OSError:
            return False
    try:
        from ..utils.host_paths import _block_if_regular
        mode = _stat.S_IMODE(_block_if_regular(fd).st_mode)   # §4SD contract (a directory: nothing to switch)
        if mode & 0o700 != 0o700:
            os.fchmod(fd, mode | 0o700)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _add_owner_access(path: Path, root=None) -> bool:
    """Give the OWNER rwx on one directory. True if it now has it.

    Never follows a link (a symlinked component is not ours to chmod) and
    never touches anything but the owner bits: this is "can the server still
    manage its own sandbox", not a permissions rewrite.

    ⚠ IT COULD NOT REPAIR WHAT IT COULD NOT OPEN (§4GK round 7). The whole
    helper hangs off `os.open(O_RDONLY)`, so it repaired exactly the modes
    that still grant the owner READ: 0o555 and 0o444 heal, and 0o333, 0o111,
    0o000 — a `chmod 111 dist` from inside the sandbox, or an archive
    carrying that mode on a directory — fail at the `open` and return False
    before a single bit is changed. Measured end to end: a top-level `dist/`
    at 0o111 survives the wipe (`rmtree` cannot unlink inside it) and its
    stale contents are carried into the "restored" workspace, which is fault
    1 of the round-6 comment above, unfixed for a whole class of modes.

    The fallback repairs through the PARENT's descriptor: `lstat` first, so a
    symlink or a plain file is never touched, and `follow_symlinks=False` so
    that even a link swapped in during the window is chmod'ed as a link
    rather than through to whatever it points at. That is the same property
    `O_NOFOLLOW` gives the fast path, kept by a different mechanism.

    §4XC r2: done relative to the PARENT's fd, walked from ``root`` (the
    sandbox root) with O_NOFOLLOW at every component — the parents are never
    followed either. The root itself is repaired from ITS parent's fd.
    """
    from ..utils.host_paths import pinned_parent
    path = Path(path)
    base = Path(root) if root is not None and path != Path(root) else path.parent
    try:
        with pinned_parent(base, path) as (pfd, name):
            return _owner_access_at(pfd, name)
    except (OSError, ValueError):
        return False


def _chmod_owner_via_parent(path: Path, root=None) -> bool:
    """`_add_owner_access` for a directory we cannot open for reading.

    Everything here is about NOT following a link: `lstat` decides it is a
    real directory (a symlink lstats as a link and is refused outright), the
    chmod goes through the parent's own descriptor by NAME, and
    `follow_symlinks=False` means a link planted in the window is chmod'ed
    as a link instead of reaching its target. Where the platform cannot do
    that, the repair is declined rather than performed unsafely — an
    unrepaired directory is reported by name; a chmod through a link is a
    hole in the sandbox.

    §4XC r2: kept as the name for the fallback; it is `_add_owner_access`
    now (the fd-relative open and the by-name chmod are one helper).
    """
    return _add_owner_access(path, root)


def _unfreeze_tree(root: Path, base=None) -> None:
    """Make every real directory under `root` removable, top-down.

    `os.walk` needs r+x to list a directory and `rmtree` needs w to unlink
    inside it; a 0o555 directory has the first and not the second, which is
    the whole of fault 1 above. Top-down matters: each directory is
    unfrozen from its parent's listing BEFORE the walk descends into it.
    `followlinks=False` plus the `O_NOFOLLOW` in `_add_owner_access` means a
    symlinked subdirectory is listed and skipped, never chmod'ed through.

    §4XC r2: walked with ``host_paths.walk_fd`` (each folder opened
    O_DIRECTORY|O_NOFOLLOW|O_NONBLOCK — a link or FIFO is never followed or
    waited on; os.fwalk opened sub-folders with a plain O_RDONLY) from ``root`` opened through the
    pinned walk from ``base`` (the sandbox root); each sub-directory is
    repaired relative to its parent's fd.
    """
    from ..utils.host_paths import pinned_parent
    root = Path(root)
    _add_owner_access(root, base)
    b = Path(base) if base is not None and root != Path(base) else root.parent
    try:
        with pinned_parent(b, root) as (pfd, name):
            from ..utils.host_paths import walk_fd           # §4XC r2 D: never os.fwalk (plain-open subfolders)
            for _dp, dirnames, _files, dfd in walk_fd(name, pfd, topdown=True):
                for d in dirnames:
                    _owner_access_at(dfd, d)
    except (OSError, ValueError):
        pass


def _unfreeze_chain(path: Path, stop: Path) -> bool:
    """Unfreeze every existing directory from `stop` down to `path`.

    Used when a member cannot be written: the frozen directory may be the
    parent, or any ancestor between it and the sandbox root that the wipe
    could not clear. Walks DOWN from `stop` so it can never chmod outside the sandbox,
    and returns True if at least one directory was reachable — the caller
    retries once on that.

    ⚠ IT SKIPPED THE ROOT, WHICH IS THE ONLY ANCESTOR A TOP-LEVEL MEMBER HAS
    (§4GK round 7). `rel.parts` is EMPTY for a member sitting directly in the
    sandbox — the overwhelmingly common case — so `touched` stayed False, the
    caller's one retry never ran, and the frozen directory the helper exists
    to repair was the one it could not reach. `chmod 555 /workspace` from
    inside the container was enough: every top-level member came back
    unwritable, with a repair that had never been attempted. `stop` is the
    sandbox root itself, so unfreezing it is still inside the mount.
    """
    try:
        root = stop.resolve()
        rel = path.resolve().relative_to(root)
    except (ValueError, OSError):
        return False
    cur, touched = root, _add_owner_access(root, root)
    for part in rel.parts:
        cur = cur / part
        touched = _add_owner_access(cur, root) or touched
    return touched


def _pinned_mkdirs(stop: Path, path: Path) -> None:
    """`mkdir -p` of ``path`` below ``stop``, each folder created and opened
    O_NOFOLLOW relative to its parent's fd (a link anywhere: ELOOP/ENOTDIR,
    never followed). A FILE at the last component is EEXIST, at an earlier
    one ENOTDIR — as `mkdir(parents=True, exist_ok=True)` reported them."""
    from ..utils.host_paths import rel_parts_under, _DIR_FLAGS
    stop = Path(stop).resolve()
    if Path(path) == stop or Path(path).resolve() == stop:
        return
    try:
        parts = rel_parts_under(stop, path)
    except ValueError:
        raise OSError(errno.EXDEV, "outside the sandbox") from None
    fd = os.open(str(stop), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        for i, part in enumerate(parts):
            try:
                os.mkdir(part, 0o755, dir_fd=fd)
            except FileExistsError:
                pass
            try:
                nfd = os.open(part, _DIR_FLAGS, dir_fd=fd)
            except NotADirectoryError:
                if i == len(parts) - 1 and not _stat.S_ISLNK(os.stat(part, dir_fd=fd, follow_symlinks=False).st_mode):
                    raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST))
                raise
            os.close(fd)
            fd = nfd
    finally:
        os.close(fd)


def _mkdir_unfreezing(path: Path, stop: Path) -> str | None:
    """`mkdir -p`, repairing a frozen ancestor once. The reason it could
    not, or None.

    The directory half of the same trap: `mkdir` inside a 0o555 ancestor
    raises EACCES exactly as `os.open(O_CREAT)` does, and it sat OUTSIDE the
    restore's try, so it reached the generic 500 without even the errno
    check (§4GK round 6).

    ⚠ "REPORT, NEVER RAISE" WAS WRITTEN FOR TWO ERRNOS (§4GK round 7).
    Everything else still re-raised — into the route's generic handler,
    AFTER the wipe, which is the precise outcome the rule exists to
    eliminate. Confirmed by driving the real route: a zip holding both
    `sandbox/a` (a file) and `sandbox/a/b.txt` gives EEXIST here on `a/`
    (`mkdir(exist_ok=True)` raises when the path exists and is NOT a
    directory) and ENOTDIR one level deeper — a 500 with the workspace
    already gone and no `unrestored` to say which member did it. One
    upload, and the whole sandbox is destroyed for an archive that a
    zipper can produce by accident. The retry stays EACCES/EPERM-only:
    unfreezing an ancestor cannot fix EEXIST, and pretending to repair is
    how a second failure gets a misleading reason.
    """
    for attempt in (1, 2):
        try:
            _pinned_mkdirs(stop, path)          # §4XC r2: never through a planted link
            return None
        except OSError as exc:
            repairable = exc.errno in (errno.EACCES, errno.EPERM)
            if attempt == 2 or not repairable or not _unfreeze_chain(path, stop):
                return _member_reason(exc)
    return None                          # pragma: no cover - loop returns first


async def _read_capped(upload: UploadFile) -> bytes:
    """Read an UploadFile body with a hard size cap. Without this, a
    multi-GB upload exhausts memory and disk.

    Chunks must be `bytes`/`bytearray`. Test fixtures often pass
    `MagicMock(spec=UploadFile)` whose `read()` returns a MagicMock — that
    MagicMock has `__len__` defaulting to 0, so a naive byte-counting
    loop would never terminate. We require real bytes and additionally
    cap iterations as a belt-and-braces guard.
    """
    total = 0
    chunks: list[bytes] = []
    max_iters = (_MAX_UPLOAD_BYTES // 65536) + 32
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
        if total > _MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds {_MAX_UPLOAD_BYTES // (1024*1024)} MB cap",
            )
        chunks.append(bytes(chunk))
    else:
        raise HTTPException(
            status_code=413,
            detail="Upload iteration cap exceeded — refusing pathological producer.",
        )
    return b"".join(chunks)


async def _upload_source(upload: UploadFile):
    """§5BA: what to write for an upload: the file the server received it into, checked against the limit and
    never read whole. An object without such a file is read under the small in-memory cap."""
    size, src = getattr(upload, "size", None), getattr(upload, "file", None)
    if type(size) is not int or not callable(getattr(src, "seek", None)):
        return await _read_capped(upload)
    from .body_limit import max_upload_bytes, too_large
    if size > max_upload_bytes():
        raise HTTPException(status_code=413, detail=too_large("The file", size, max_upload_bytes()))
    await upload.seek(0)
    return src


def _past_the_save_limit(sandbox_dir: Path, cap: int) -> dict:
    """§5BA: ``{path: size}`` of the largest files, as many as must stay out for the rest to fit a workspace save. One
    file can be 1 GB since then, and that one made every save fail."""
    from ..tools.file_system import walk_nofollow
    sizes = []
    for folder, names, dir_fd in walk_nofollow(sandbox_dir):
        if os.path.relpath(folder, sandbox_dir).split(os.sep)[0].startswith(("acquired_skills", _NOT_ERASED_YET)):
            continue
        for name in names:
            try:
                sizes.append((os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_size, str(Path(folder) / name)))
            except OSError:
                continue
    total, out = sum(size for size, _ in sizes), {}
    for size, path in sorted(sizes, reverse=True):
        if total <= cap:
            break
        out[path], total = size, total - size
    return out


def _wipe_item(sandbox_dir: Path, item: Path) -> None:
    """§4XC r2: one top-level entry of the sandbox removed for a workspace LOAD —
    unfrozen, removed and unlinked through the pinned walk from the sandbox root
    (`shutil.rmtree`/`unlink` by path followed a parent swapped for a link
    mid-wipe). A folder that stays is reported by the caller."""
    from ..utils.host_paths import rmtree_under, unlink_under
    if item.is_dir() and not item.is_symlink():
        _unfreeze_tree(item, sandbox_dir)
        try:
            rmtree_under(sandbox_dir, item)
        except OSError:
            pass             # what stayed is reported by the caller
    else:
        unlink_under(sandbox_dir, item)


#: §4XC E: one workspace load at a time per sandbox (the wipe and the unpack run in worker threads now;
#: two loads interleaving would each wipe what the other unpacked)
_LOAD_LOCKS: dict = {}


def _serialised_load(fn):
    @functools.wraps(fn)
    async def wrapper(request, *a, **k):
        try:
            key = str(get_agent(request).context.sandbox_dir)
        except Exception:  # noqa: BLE001 — the handler reports a broken agent itself
            key = ""
        lock = _LOAD_LOCKS.setdefault(key, asyncio.Lock())
        async with lock:
            return await fn(request, *a, **k)
    return wrapper


def _refuse_during_a_load(agent) -> None:
    """A save or an upload while a load rewrites the sandbox: the save archived the
    half-empty tree and said nothing; the upload was wiped or survived by timing."""
    try:
        lock = _LOAD_LOCKS.get(str(agent.context.sandbox_dir))
    except Exception:  # noqa: BLE001
        lock = None
    if lock is not None and lock.locked():
        raise HTTPException(status_code=409, detail="A workspace load is running: try again when it has ended.")


def _turns_in_flight(agent) -> int:
    """How many requests run or wait for their turn. An unreadable registry counts as none: the
    load is the operator's own action and must not be blocked by a broken counter."""
    try:
        from ..core.turns import get_turn_registry
        return len(get_turn_registry(agent).list())
    except Exception:  # noqa: BLE001
        return 0


#: A load reads the two compression methods a save writes. Both inflate under a byte bound here;
#: bzip2 and lzma have no bounded decompress call, so a member using them is refused.
_LOAD_METHODS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
#: Ceiling on the bytes a load inflates, counted as they are produced (the save side's cap).
_MAX_LOAD_BYTES = 500 * 1024 * 1024
#: session.json is parsed in memory. A save's request body is capped at 64 MB of JSON (body_limit)
#: and is re-indented on the way into the archive, so twice that covers every archive a save wrote.
_MAX_LOAD_SESSION_BYTES = 128 * 1024 * 1024
#: Above a sandbox that holds a dependency tree (one node_modules passes 65,535 entries) and low
#: enough that the worker thread ends in about a minute (measured: ~0.2 ms a member).
_MAX_LOAD_MEMBERS = 200_000
_LOAD_READ_CHUNK = 256 * 1024
#: A member path no filesystem here can hold whole (PATH_MAX is 1024 on macOS) is refused, and
#: so is one nested deeper than any real tree: creating a chain of thousands of folders took
#: minutes under the load's locks and left a tree the next load could not clear.
_MAX_LOAD_PATH_BYTES = 1024
#: the wipe's own bound (`host_paths.MAX_TREE_DEPTH`): a load that restored a deeper tree left
#: one no later load could clear
_MAX_LOAD_PATH_DEPTH = 64
_MAX_LOAD_NAME_BYTES = 255
#: every member's folders are walked component by component (measured: ~0.08 ms a component), and
#: the load holds its lock and the turn lock throughout: 200,000 members 100 deep took 28 minutes.
#: Two million components is a few minutes at worst and ten times a large dependency tree.
_MAX_LOAD_COMPONENTS = 2_000_000
#: session.json is parsed in memory: 8 MB of `{},` cost 520 MB. The count of structural
#: characters bounds the number of values whatever their size; a real conversation of the
#: largest size a save takes holds far fewer.
_MAX_LOAD_SESSION_VALUES = 4_000_000
#: Top-level folders a load does not own: never wiped, and no member is extracted into them.
#: `projects/` holds the project store's workspaces (released ones are read-only on purpose);
#: `acquired_skills/` is not in a save at all.
_LOAD_KEPT_TOP = ("acquired_skills", "projects")
#: …and `core/erased_copies.PARKED`: what an erase could not move yet (a test pins them equal). It is in no save, and
#: a load neither removes it nor writes into it.
_NOT_ERASED_YET = ".not_erased_yet-"
_MAX_OMITTED_LIST_BYTES = 16 * 1024 * 1024


class _LoadRefused(Exception):
    """The archive was refused before anything in the sandbox changed."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class _BadMember(Exception):
    """One member cannot be read; the text completes "Archive member X …"."""


def _member_chunks(buf, zip_info, left: list):
    """The ONE reader of archive content: yields a member's real bytes in bounded chunks.

    ``buf`` is the whole archive, ``left`` a one-item list holding the bytes the load may still
    inflate. Raises `_BadMember` for an encrypted member, a compression method a save never
    writes, a stream that is cut short, holds more than the declared size or fails its CRC, and
    `_LoadRefused` (413) when the running total passes the cap. Nothing is inflated past the
    bound: the deflate calls carry ``max_length``.
    """
    import struct
    import zlib
    if zip_info.flag_bits & 0x1:
        raise _BadMember("is encrypted")
    if zip_info.compress_type not in _LOAD_METHODS:
        raise _BadMember(f"uses compression method {zip_info.compress_type}; a workspace archive "
                         f"holds only stored and deflated members")
    off = zip_info.header_offset
    head = bytes(buf[off:off + 30])
    if len(head) != 30 or head[:4] != b"PK\x03\x04":
        raise _BadMember("has no local header")
    if struct.unpack("<H", head[6:8])[0] & 0x1:
        raise _BadMember("is encrypted")
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    start = off + 30 + name_len + extra_len
    end = start + zip_info.compress_size
    if end > len(buf):
        raise _BadMember("is cut short")
    declared = zip_info.file_size
    state = {"n": 0, "crc": 0}

    def _count(data) -> None:
        state["n"] += len(data)
        if state["n"] > declared:
            raise _BadMember(f"holds more data than the {declared} bytes it declares")
        left[0] -= len(data)
        if left[0] < 0:
            raise _LoadRefused(413, f"Archive inflates to more than the "
                                    f"{_MAX_LOAD_BYTES // (1024 * 1024)} MB cap. Nothing was changed.")
        state["crc"] = zlib.crc32(data, state["crc"])

    if zip_info.compress_type == zipfile.ZIP_STORED:
        if zip_info.compress_size != declared:
            raise _BadMember("is stored with a size that differs from the one it declares")
        for pos in range(start, end, _LOAD_READ_CHUNK):
            data = bytes(buf[pos:min(pos + _LOAD_READ_CHUNK, end)])
            _count(data)
            yield data
    else:
        inflater = zlib.decompressobj(-15)
        pos = start
        try:
            while not inflater.eof:
                piece = buf[pos:min(pos + 65536, end)]
                pos += len(piece)
                data = inflater.decompress(piece, _LOAD_READ_CHUNK)
                while True:
                    if data:
                        _count(data)
                        yield data
                    if inflater.eof or not inflater.unconsumed_tail:
                        break
                    data = inflater.decompress(inflater.unconsumed_tail, _LOAD_READ_CHUNK)
                # with the input used up the inflater can still hold output (a full
                # chunk came out last): it is asked again until nothing more comes
                if not len(piece) and not data:
                    break
        except zlib.error:
            raise _BadMember("is not a valid deflate stream") from None
        if not inflater.eof:
            raise _BadMember("is cut short")
    if state["n"] != declared:
        raise _BadMember(f"holds {state['n']} bytes and declares {declared}")
    if state["crc"] & 0xFFFFFFFF != zip_info.CRC:
        raise _BadMember("fails its checksum (CRC)")


def _member_label(zip_info) -> str:
    return repr(str(zip_info.filename)[:200])


def _load_path_room(sandbox_dir):
    """Bytes a member's path may take under THIS sandbox on this system, or None when it
    cannot be told. Judged before the wipe: a longer member failed with ENAMETOOLONG after it."""
    if sandbox_dir is None:
        return None
    try:
        real = os.path.realpath(sandbox_dir)
        try:
            limit = int(os.pathconf(real, "PC_PATH_MAX"))      # 1024 on macOS, 4096 on Linux
        except (OSError, ValueError, AttributeError):
            limit = 1024
        return limit - 1 - len(os.fsencode(real)) - 1
    except (OSError, ValueError):
        return None


def _loadable_member(rel: str, room=None) -> bool:
    """Would `_plan_workspace_load` take a member at this path under the sandbox? The one
    statement of the path limits, used by the save (which leaves out and names what a load
    would refuse) and by the plan. ``room``: `_load_path_room` of the sandbox."""
    parts = (rel[:-1] if rel.endswith("/") else rel).split("/")
    if room is not None and len(rel.encode("utf-8", "surrogatepass")) > room:
        return False
    return not (len(rel.encode("utf-8", "surrogatepass")) > _MAX_LOAD_PATH_BYTES
                or len(parts) > _MAX_LOAD_PATH_DEPTH
                or any(len(part.encode("utf-8", "surrogatepass")) > _MAX_LOAD_NAME_BYTES for part in parts))


def _plan_workspace_load(zip_bytes: bytes, sandbox_dir=None) -> dict:
    """Everything that can refuse a load, done before the sandbox is touched.

    A workspace archive is what `save_workspace` writes: ``session.json`` at the top and the
    sandbox tree under ``sandbox/`` (an empty sandbox saves ``session.json`` alone). An archive
    with neither is refused. ``session.json`` must be an object whose ``chat_history`` is a list
    and whose ``scratchpad`` is an object (either may be absent or null). Every file member under
    ``sandbox/`` is read once through `_member_chunks`. Returns ``{session, members, ignored}``;
    raises `_LoadRefused`.
    """
    import struct
    unchanged = "Nothing was changed."
    try:
        zip_ref = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    except (zipfile.BadZipFile, NotImplementedError, ValueError, OverflowError,
            struct.error, EOFError):
        raise _LoadRefused(400, "Invalid zip file format") from None
    with zip_ref:
        infos = zip_ref.infolist()
        if len(infos) > _MAX_LOAD_MEMBERS:
            raise _LoadRefused(413, f"Archive holds {len(infos)} members; the cap is "
                                    f"{_MAX_LOAD_MEMBERS}. {unchanged}")
        declared = sum(max(0, zi.file_size) for zi in infos)
        if declared > _MAX_LOAD_BYTES:
            raise _LoadRefused(413, f"Archive inflates to {declared // (1024 * 1024)} MB; cap is "
                                    f"{_MAX_LOAD_BYTES // (1024 * 1024)} MB. {unchanged}")
        session_info = next((zi for zi in infos if zi.filename == "session.json"), None)
        members = []
        components = 0
        _room = _load_path_room(sandbox_dir)
        for zi in infos:
            if zi.filename.startswith("sandbox/") and zi.filename[len("sandbox/"):]:
                rel = zi.filename[len("sandbox/"):]
                # A member's name is a path UNDER the sandbox, as a save writes it: no step
                # up, no absolute part, nothing a filesystem cannot hold. Judged here, before
                # the wipe: `../sandbox/projects/x` passed the kept-folder rule (its first
                # part is `..`) and was written into a project folder.
                parts = (rel[:-1] if rel.endswith("/") else rel).split("/")
                if (len(rel.encode("utf-8", "surrogatepass")) > _MAX_LOAD_PATH_BYTES
                        or len(parts) > _MAX_LOAD_PATH_DEPTH):
                    raise _LoadRefused(400, f"Archive member {_member_label(zi)} is nested deeper "
                                            f"than {_MAX_LOAD_PATH_DEPTH} levels or its path is "
                                            f"longer than {_MAX_LOAD_PATH_BYTES} bytes. {unchanged}")
                if ("\x00" in rel or any(
                        part in ("", ".", "..")
                        or len(part.encode("utf-8", "surrogatepass")) > _MAX_LOAD_NAME_BYTES
                        for part in parts)):
                    raise _LoadRefused(400, f"Archive member {_member_label(zi)} is not a path "
                                            f"under the sandbox (a `..` or empty step, or a name "
                                            f"longer than {_MAX_LOAD_NAME_BYTES} bytes). {unchanged}")
                if not _loadable_member(rel, _room) and _loadable_member(rel):
                    # judged before the wipe: the member failed with ENAMETOOLONG after it
                    raise _LoadRefused(400, f"Archive member {_member_label(zi)} would have a path "
                                            f"longer than this system takes under the sandbox. {unchanged}")
                components += len(parts)
                members.append((zi, rel))
        if components > _MAX_LOAD_COMPONENTS:
            raise _LoadRefused(413, f"Archive members are {components} path steps in all; the cap "
                                    f"is {_MAX_LOAD_COMPONENTS}. {unchanged}")
        if session_info is None and not members:
            raise _LoadRefused(400, "Not a workspace archive: it holds neither session.json nor "
                                    f"a sandbox/ folder. {unchanged}")
        buf = memoryview(zip_bytes)
        left = [_MAX_LOAD_BYTES]
        session = None
        current = infos[0]                 # the member being read, for the refusal's sentence
        try:
            if session_info is not None:
                current = session_info
                if session_info.file_size > _MAX_LOAD_SESSION_BYTES:
                    raise _BadMember(f"is larger than "
                                     f"{_MAX_LOAD_SESSION_BYTES // (1024 * 1024)} MB")
                raw = b"".join(_member_chunks(buf, session_info, left))
                if raw.count(b",") + raw.count(b"{") + raw.count(b"[") > _MAX_LOAD_SESSION_VALUES:
                    raise _BadMember(f"holds more than {_MAX_LOAD_SESSION_VALUES} values")
                try:
                    # A save writes what the scratchpad holds, a NaN included: read as a save
                    # wrote it, then made storable (`scrub_json`), so no save is refused by
                    # its own load and no NaN reaches the answer.
                    session = _scrub_json(json.loads(raw.decode("utf-8-sig")))
                except (ValueError, UnicodeDecodeError, RecursionError):
                    raise _LoadRefused(400, f"session.json is not valid JSON. {unchanged}") from None
                del raw
                if not isinstance(session, dict):
                    raise _LoadRefused(400, f"session.json must be a JSON object, got "
                                            f"{type(session).__name__}. {unchanged}")
                for key, kind, word in (("chat_history", list, "a list"),
                                        ("scratchpad", dict, "an object")):
                    if session.get(key) is not None and not isinstance(session[key], kind):
                        raise _LoadRefused(400, f"session.json: {key} must be {word}. {unchanged}")
            for zi, _rel in members:
                if zi.is_dir():
                    continue
                current = zi
                for _chunk in _member_chunks(buf, zi, left):
                    pass
        except _BadMember as bad:
            raise _LoadRefused(400, f"Archive member {_member_label(current)} {bad}. "
                                    f"{unchanged}") from None
        ignored = len(infos) - len(members) - (1 if session_info is not None else 0)
        # what the save could not archive (it wrote the list into the archive): the load
        # deletes those entries like everything else, so its answer counts them
        omitted_at_save, not_in_zip = 0, []
        _om = next((zi for zi in infos if zi.filename == "omitted.json"), None)
        if _om is not None and _om.file_size > 0:
            # §5BA: it names what the load must leave alone, so one that cannot be read refuses the load
            try:
                if _om.file_size > _MAX_OMITTED_LIST_BYTES:
                    raise _BadMember("is too large")
                _raw = b"".join(_member_chunks(buf, _om, [_MAX_OMITTED_LIST_BYTES]))
                if _raw.count(b",") + _raw.count(b"{") + _raw.count(b"[") > _MAX_LOAD_SESSION_VALUES:
                    raise _BadMember(f"holds more than {_MAX_LOAD_SESSION_VALUES} values")
                _rows = json.loads(_raw.decode("utf-8"))
            except _BadMember as bad:
                raise _LoadRefused(400, f"Archive member {_member_label(_om)} {bad}: what the save left out is not "
                                        f"known. {unchanged}") from None
            except (ValueError, RecursionError):
                raise _LoadRefused(400, "omitted.json is not valid JSON, so what the save left out is not known. "
                                        f"{unchanged}") from None
            _rows = _rows if isinstance(_rows, list) else []
            omitted_at_save = len(_rows)
            not_in_zip = sorted({r["path"] for r in _rows if isinstance(r, dict) and _plain_relative(r.get("path"))})
            if components + sum(p.count("/") + 1 for p in not_in_zip) > _MAX_LOAD_COMPONENTS:
                raise _LoadRefused(413, f"omitted.json names more than {_MAX_LOAD_COMPONENTS} path steps. {unchanged}")
        return {"session": session, "members": members, "ignored": ignored,
                "omitted_at_save": omitted_at_save, "not_in_zip": not_in_zip}


def _plain_relative(path) -> bool:
    """A name `omitted.json` may give: a path under the sandbox, as a save writes it. The list comes with an uploaded
    file: anything else in it is passed over."""
    if not isinstance(path, str) or not path or "\x00" in path:
        return False
    return not any(part in ("", ".", "..") for part in (path[:-1] if path.endswith("/") else path).split("/"))


def _fold(path) -> str:
    import unicodedata
    return unicodedata.normalize("NFC", str(path)).casefold()


def _left_out_and_here(sandbox_dir: Path, names: list) -> list:
    """§5BA: of what the save left out (``names``, untrusted), the files and folders that are in the workspace now:
    ``[(path, is_folder, (device, inode))]``. Looked up through the pinned walk, no link followed; a link itself is no file to keep."""
    from ..utils.host_paths import lstat_under
    out = {}
    for name in names:
        parts = name.rstrip("/").split("/")
        folder = name.endswith("/") or len(parts) > _MAX_LOAD_PATH_DEPTH      # too deep for a zip: its folder stays
        rel = "/".join(parts[:_MAX_LOAD_PATH_DEPTH])
        if _is_kept_top(sandbox_dir, parts[0]):
            continue                            # kept whole anyway
        try:
            st = lstat_under(sandbox_dir, sandbox_dir / rel)
            mode = st.st_mode
        except (OSError, ValueError):
            continue
        if _stat.S_ISREG(mode) or (_stat.S_ISDIR(mode) and folder):
            out[rel] = (_stat.S_ISDIR(mode), (st.st_dev, st.st_ino))
    return [(rel, *what) for rel, what in sorted(out.items())]


def _is_kept_top(sandbox_dir: Path, name: str) -> bool:
    """True when the top-level ``name`` is a folder a load does not own — by name in any case
    or unicode form (a filesystem may fold them onto one folder), or because it IS one of them
    on disk."""
    import unicodedata
    plain = unicodedata.normalize("NFKC", name).casefold()
    if plain in _LOAD_KEPT_TOP or plain.startswith(_NOT_ERASED_YET):
        return True                  # also when the folder is not there yet
    try:
        st = os.lstat(sandbox_dir / name)
    except (OSError, ValueError):
        return False
    for kept in _LOAD_KEPT_TOP:
        try:
            if os.path.samestat(st, os.lstat(sandbox_dir / kept)):
                return True
        except OSError:
            continue
    return False


def _wipe_for_load(sandbox_dir: Path, report: dict, not_in_zip=()) -> None:
    """Remove every top-level entry a load owns. What stayed is named in ``not_cleared``; the
    folders it does not own are named in ``kept``. ``not_in_zip``: what the save left out of this archive. Those files
    exist nowhere else, so they stay (``kept_files``), and only what lies beside them goes."""
    here = _left_out_and_here(sandbox_dir, list(not_in_zip))
    report["kept_files"] = [rel + "/" * folder for rel, folder, _id in here]
    # by name as a folding filesystem sees it, and for what stays also by identity: the list may spell it another way
    stay = {(_fold(rel), ident) for rel, _folder, ident in here}
    on_the_way = {_fold("/".join(rel.split("/")[:n])) for rel, _f, _id in here for n in range(1, rel.count("/") + 1)}
    _wipe_folder(sandbox_dir, "", stay, on_the_way, report)


def _wipe_folder(sandbox_dir: Path, folder: str, stay: set, on_the_way: set, report: dict) -> None:
    from ..utils.host_paths import listdir_in_sandbox, lstat_under
    try:
        names = sorted(listdir_in_sandbox(sandbox_dir, sandbox_dir / folder if folder else None))
    except (OSError, ValueError):
        if not folder:
            raise
        report["not_cleared"].append(folder)
        return
    for child in names:
        name = f"{folder}/{child}" if folder else child
        item = sandbox_dir / name
        if not folder and _is_kept_top(sandbox_dir, name):
            report["kept"].append(name)
            continue
        st = None
        if stay:
            with _contextlib.suppress(OSError, ValueError):
                st = lstat_under(sandbox_dir, item)
        if st is not None and (_fold(name), (st.st_dev, st.st_ino)) in stay:
            continue
        if st is not None and _stat.S_ISDIR(st.st_mode) and _fold(name) in on_the_way:
            _add_owner_access(item, sandbox_dir)
            _wipe_folder(sandbox_dir, name, stay, on_the_way, report)
            continue
        try:
            _wipe_item(sandbox_dir, item)
        except (OSError, ValueError) as exc:
            report["not_cleared"].append(f"{name} ({type(exc).__name__})")
            continue
        if item.exists() or item.is_symlink():
            report["not_cleared"].append(name)
        else:
            report["wiped"] = True          # something of the old workspace is gone from here on


def _extract_for_load(sandbox_dir: Path, zip_bytes: bytes, members: list, report: dict) -> None:
    """Write the planned members back with their modes and mtimes. A member that cannot be
    written is named in ``unrestored`` and the loop carries on: the old workspace is gone by
    now, so one member's failure must not hide the rest."""
    buf = memoryview(zip_bytes)
    unrestored = report["unrestored"]
    refused_link = "REFUSED: a symlink appeared at the destination during the restore"
    dir_members = []
    import unicodedata as _ud
    try:
        _root = sandbox_dir.resolve()
    except OSError:
        _root = sandbox_dir
    here = {_fold(_root / rel.rstrip("/")) for rel in report.get("kept_files", ())}
    written = set()             # destinations of this load, as a folding filesystem sees them
    for zip_info, rel_path in members:
        report["pending"] -= 1
        try:
            top = Path(os.path.normpath(rel_path)).parts[:1]
            if top and _is_kept_top(sandbox_dir, top[0]):
                report["skipped_members"] += 1
                continue
            extracted_path = (sandbox_dir / rel_path).resolve()
            if not _is_within(sandbox_dir, extracted_path):
                unrestored.append({"path": rel_path,
                                   "reason": "REFUSED: escapes the sandbox (zip slip)"})
                continue
            # the kept-folder rule on the place the bytes would land, not on the spelling
            # (`_is_within` above is the containment; this only names the top folder)
            _landed = Path(os.path.relpath(extracted_path, _root)).parts[:1]
            if _landed and _is_kept_top(sandbox_dir, _landed[0]):
                report["skipped_members"] += 1
                continue
            if here and os.path.lexists(extracted_path) and any(
                    _fold(p) in here for p in (extracted_path, *extracted_path.parents)):
                if not zip_info.is_dir():
                    unrestored.append({"path": rel_path, "reason": "the workspace's own file stays: the archive's "
                                                                   "omitted.json says that the save left it out"})
                continue
            if not zip_info.is_dir():
                _key = _ud.normalize("NFC", str(extracted_path)).casefold()
                if _key in written and os.path.lexists(extracted_path):
                    # two members, one file here (names that differ only in case or unicode
                    # form): the second used to replace the first and the load said success
                    unrestored.append({"path": rel_path, "reason":
                                       "REFUSED: this filesystem holds it as the same file as "
                                       "an earlier member of the archive"})
                    continue
                written.add(_key)
            if extracted_path == sandbox_dir:
                # its mode and mtime are not the archive's to set
                unrestored.append({"path": rel_path, "reason": "REFUSED: names the sandbox root"})
                continue
            if zip_info.is_dir():
                why = _mkdir_unfreezing(extracted_path, sandbox_dir)
                if why:
                    unrestored.append({"path": rel_path, "reason": why})
                    continue
                dir_members.append((extracted_path, zip_info))     # stamped after its contents
                continue
            why = _mkdir_unfreezing(extracted_path.parent, sandbox_dir)
            if why:
                unrestored.append({"path": rel_path, "reason": why})
                continue
            # `_is_within` resolved the path; a link already at the destination would still
            # redirect the bytes, so it is refused, and O_NOFOLLOW covers the window after this
            if extracted_path.is_symlink() or extracted_path.parent.is_symlink():
                unrestored.append({"path": rel_path,
                                   "reason": "REFUSED: destination (or its parent) is a symlink"})
                continue

            def _payload(zi=zip_info):
                return _member_chunks(buf, zi, [_MAX_LOAD_BYTES])

            try:
                _restore_file_member(extracted_path, _payload, zip_info, sandbox_dir)
                report["restored"] += 1
                continue
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    unrestored.append({"path": rel_path, "reason": refused_link})
                    continue
                # a frozen ancestor (EACCES/EPERM) is repaired and the write tried once more
                if (exc.errno not in (errno.EACCES, errno.EPERM)
                        or not _unfreeze_chain(extracted_path.parent, sandbox_dir)):
                    unrestored.append({"path": rel_path, "reason": _member_reason(exc)})
                    continue
            try:
                _restore_file_member(extracted_path, _payload, zip_info, sandbox_dir)
                report["restored"] += 1
            except OSError as exc:
                unrestored.append({"path": rel_path, "reason": refused_link
                                   if exc.errno == errno.ELOOP else _member_reason(exc)})
        except OSError as member_exc:
            unrestored.append({"path": rel_path, "reason": _member_reason(member_exc)})
        except (_BadMember, _LoadRefused) as bad:
            unrestored.append({"path": rel_path, "reason": f"UNREADABLE: {bad}"})
        except ValueError:
            unrestored.append({"path": rel_path, "reason": "REFUSED: not a usable path"})
    # Deepest first: a directory's mtime is final only once everything inside it is written.
    for dir_path, dir_info in sorted(dir_members, key=lambda pair: len(pair[0].parts),
                                     reverse=True):
        _restore_dir_metadata(dir_path, dir_info, sandbox_dir)


async def _in_thread_to_the_end(fn):
    """Run ``fn`` in a worker thread and wait for it even when the request is cancelled: the
    locks the caller holds must cover all of the thread's work."""
    task = asyncio.ensure_future(asyncio.to_thread(fn))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.wait([task])
            except asyncio.CancelledError:      # cancelled again: the thread is still writing
                continue
        raise


@router.post("/api/workspace/load", dependencies=[Security(verify_api_key)])
@_serialised_load
async def load_workspace(request: Request, file: UploadFile = File(...)):
    """Restores a workspace: the archive is validated whole, then the sandbox is cleared and
    the archive unpacked (both in a worker thread).

    Answers ``status`` ``success`` (everything is back), ``partial`` (200: ``unrestored`` and
    ``not_cleared`` say what is missing or left over) or ``failed`` (500: the restore stopped;
    the same lists plus ``not_attempted``). A refused archive is a 4xx and changes nothing.
    ``kept`` names the top-level folders a load does not own and ``skipped_members`` counts the
    archive's members under them, which are never extracted.
    """
    agent = get_agent(request)
    sandbox_dir = agent.context.sandbox_dir.resolve()
    # §4XY: a load wipes the sandbox, and it used to do so under a request that was working in it
    # (another tab, Slack, a scheduled task). Refused while anything runs or waits; nothing is touched.
    if _turns_in_flight(agent):
        return _load_refused(agent)
    zip_bytes = await _read_capped(file)
    # §5AT (sweep m4): a load wiped `.jobs` and `.services` under a running job or a live service and answered
    # "success" — the job went on writing into a registry that was gone. Refused, like a load under a running
    # request. (Asked BEFORE the turn check below, which must stay the last thing before the lock is taken.)
    _live = await asyncio.to_thread(_sandbox_live_work, agent)
    if _live:
        return _load_refused_live_work(_live)
    # the read took time, so it is asked again; then the turn lock is held until the files are back: a request
    # that arrives during the load waits for its end instead of starting in a half-emptied sandbox (§4XY r2)
    sem = getattr(agent, "agent_semaphore", None)
    sem = sem if isinstance(sem, asyncio.Semaphore) else None
    if _turns_in_flight(agent) or (sem is not None and sem.locked()):
        return _load_refused(agent)
    if sem is not None:
        await sem.acquire()                # free, and nothing was awaited since that was asked: it does not wait
    report = {"not_cleared": [], "unrestored": [], "kept": [], "skipped_members": 0,
              "restored": 0, "pending": 0, "wiped": False}

    def _work() -> dict:
        plan = _plan_workspace_load(zip_bytes, sandbox_dir)
        report["pending"] = len(plan["members"])
        report["omitted_at_save"] = plan.get("omitted_at_save", 0)
        _wipe_for_load(sandbox_dir, report, plan["not_in_zip"])         # sets `wiped` when it removed something
        if plan["members"]:
            report["wiped"] = True                  # from here files are written
        _extract_for_load(sandbox_dir, zip_bytes, plan["members"], report)
        return plan

    def _answer(status: str, chat_history: list, **more) -> dict:
        notes = []
        if report["skipped_members"]:
            notes.append(f"{report['skipped_members']} archive member(s) under "
                         f"{' and '.join(n + '/' for n in _LOAD_KEPT_TOP)} were not restored: a load "
                         f"never writes into those folders (they are still in the archive).")
        if report.get("omitted_at_save"):
            here, n = report.get("kept_files") or [], report["omitted_at_save"]
            notes.append(f"The save left {n} entr(ies) out of this archive (listed in its omitted.json)."
                         + (f" {len(here)} of them stayed in the workspace as they were: {', '.join(here[:5])}"
                            f"{' …' if len(here) > 5 else ''}." if here else "")
                         + (" What is not in the workspace now could not be brought back." if len(here) < n else ""))
        _pad = report.get("scratchpad")
        if _pad and (_pad["cleared"] or _pad["kept"] or _pad["skipped_projects"] or _pad["project_notes_restored"]):
            notes.append(f"Scratchpad: {_pad['cleared']} note(s) outside the kept projects were removed and "
                         f"{_pad['restored']} free-chat note(s) restored from the archive; {_pad['kept']} note(s) "
                         f"of {len(_pad['kept_projects'])} project(s) were kept as they are.")
            if _pad["project_notes_restored"]:
                notes.append(f"{_pad['project_notes_restored']} project note(s) of the archive were restored, "
                             f"for projects that had none.")
            if _pad["skipped_projects"]:
                notes.append("The archive's notes for these projects were NOT loaded: " + "; ".join(
                    f"{x['project']} ({x['notes']} note(s): {x['reason']})" for x in _pad["skipped_projects"]) + ".")
        return {"status": status, "chat_history": chat_history,
                **({"scratchpad": _pad} if _pad else {}),
                "not_cleared": report["not_cleared"], "unrestored": report["unrestored"],
                "kept": report["kept"], "kept_files": report.get("kept_files", []), "skipped_members": report["skipped_members"],
                "restored": report["restored"], "omitted_at_save": report.get("omitted_at_save", 0),
                **({"note": " ".join(notes)} if notes else {}), **more}

    try:
        try:
            plan = await _in_thread_to_the_end(_work)
        except _LoadRefused as refused:
            raise HTTPException(status_code=refused.status, detail=refused.detail)
        except Exception:
            # Don't leak internal exception text to the client.
            _eid = _log_internal_error("workspace/load")
            if not report["wiped"]:
                raise HTTPException(status_code=500, detail=f"Workspace load failed (error id {_eid}). "
                                                            f"Nothing was changed.")
            return JSONResponse(status_code=500, content=_answer(
                "failed", [], not_attempted=report["pending"],
                error=f"The restore stopped part-way (error id {_eid}): the old workspace was "
                      f"cleared and {report['restored']} file(s) were written back."))

        session = plan["session"]
        chat_history = (session or {}).get("chat_history") or []
        scratchpad = getattr(agent.context, "scratchpad", None)
        if session is not None and scratchpad:
            try:
                # §5AT (sweep m3): the load keeps `projects/`, and it erased the notes of every project with
                # one `clear()`, without a word. Now only what the load replaces goes, and the answer says it.
                # r2: in a worker thread — it reads the project store and commits to the pad's file.
                _pad = await asyncio.to_thread(_restore_scratchpad_for_load, agent.context, scratchpad, session)
                report["scratchpad"] = _pad
                if _pad["restored"] < _pad["given"]:                             # §5AS r2 (S2-m5)
                    report["unrestored"].append({
                        "path": "session.json",
                        "reason": f"{_pad['given'] - _pad['restored']} of {_pad['given']} scratchpad note(s) "
                                  f"were not restored (the scratchpad is full)"})
            except Exception:
                _eid = _log_internal_error("workspace/load scratchpad")
                report["unrestored"].append({
                    "path": "session.json",
                    "reason": f"the scratchpad could not be restored (error id {_eid})"})
        incomplete = bool(report["not_cleared"] or report["unrestored"])
        if incomplete or report["skipped_members"]:
            pretty_log("workspace/load",
                       f"{'incomplete restore' if incomplete else 'restore'}: "
                       f"{len(report['not_cleared'])} entr(ies) survived the wipe "
                       f"{report['not_cleared'][:5]}, {len(report['unrestored'])} member(s) not "
                       f"restored {[u['path'] for u in report['unrestored'][:5]]}, "
                       f"{report['skipped_members']} member(s) under {report['kept']} skipped",
                       icon=Icons.WARN, level="WARNING" if incomplete else "INFO")
        return _answer("partial" if incomplete else "success", chat_history)
    finally:
        if sem is not None:
            sem.release()


def _restore_scratchpad_for_load(context, scratchpad, session: dict) -> dict:
    """§5AT (sweep m3; r2: R2-N2, m6) — what a workspace load does to the scratchpad. Blocking (the pad's file,
    the project store): the route runs it in a worker thread.

      * it REPLACES the free-chat notes and the runtime's keys with the archive's free-chat ones;
      * it KEEPS the notes of every project that exists, as they are (the load never writes into `projects/`,
        so those projects are the same after it);
      * the archive's notes OF A PROJECT are restored only for a project that exists and has NO notes anywhere
        — none in the pad, none stored. They become its stored notes. For every other project they are skipped,
        and the answer names it. (Round 1 loaded them into the pad for any project not in the pad at that
        moment: the project's next snapshot then replaced its newer stored notes with the archive's — main
        only ever cleared them at the next request.)

    A project counts as gone, or as having no notes, only when the store SAYS so."""
    from ..memory.scratchpad import Scratchpad, is_project_note
    done = {"cleared": 0, "kept": 0, "kept_projects": [], "restored": 0, "given": 0,
            "project_notes_restored": 0, "skipped_projects": []}
    given = session.get("scratchpad") or {}
    if not isinstance(scratchpad, Scratchpad):
        scratchpad.clear()                      # a pad without scopes: all of it is the load's
        done["given"] = len(given)
        _n = scratchpad.restore_state(given)    # namespace-preserving; the legacy flat shape lands in the GLOBAL scope
        done["restored"] = _n if isinstance(_n, int) else len(given)
        return done
    store = getattr(context, "project_store", None)

    def _exists(ns: str):
        """True / False, or None when the store cannot say."""
        try:
            return store.get_project(ns) is not None if store is not None else False
        except Exception:  # noqa: BLE001
            return None
    held = {}                                   # scope -> the keys it holds now, shown or hidden
    for n in scratchpad.all_notes():
        if is_project_note(n["key"], n["namespace"]):
            held.setdefault(str(n["namespace"]), set()).add(n["key"])
    for ns in scratchpad.loaded_namespaces():
        held.setdefault(ns, set())
    keep = sorted(ns for ns in held if _exists(ns) is not False)
    done["kept_projects"] = keep
    done["kept"] = sum(len(held[ns]) for ns in keep)
    free, per_project = {}, {}
    for k, v in given.items():
        ns = v.get("namespace") if isinstance(v, dict) and "value" in v and "namespace" in v else None
        if not ns:
            free[k] = v                         # free chat's, and the legacy flat shape
        elif isinstance(ns, str) and is_project_note(k, ns):
            per_project.setdefault(ns, {})[k] = v.get("value")
        # else: a request's or a background job's scope of the process that saved — nobody's now
    hidden_free = []
    for e in session.get("scratchpad_hidden") if isinstance(session.get("scratchpad_hidden"), list) else []:
        if not isinstance(e, dict) or not isinstance(e.get("key"), str) or "value" not in e:
            continue
        ns = e.get("namespace")
        if not ns:
            hidden_free.append(e)
        elif isinstance(ns, str) and is_project_note(e["key"], ns):
            per_project.setdefault(ns, {}).setdefault(e["key"], e["value"])
    done["given"] = len(free)
    with scratchpad.transaction():              # a stop leaves the free-chat notes of before, or the archive's
        done["cleared"] = len(scratchpad.clear_except(keep))
        done["restored"] = scratchpad.restore_state(free)
        scratchpad.restore_hidden(hidden_free)  # behind a kept project's note of the same key, else shown
        # the project the pad is on: its own notes are the ones shown, not the free-chat ones just restored
        scratchpad.surface(scratchpad.active_namespace)
    for ns, notes in sorted(per_project.items()):
        why = ""
        exists = _exists(ns)
        if exists is False:
            why = "no such project now"
        elif exists is None:
            why = "the project store could not be read"
        elif held.get(ns):
            why = "the project has notes of its own"
        else:
            try:
                from ..tools.projects import _stored_notes
                if _stored_notes(store, ns):
                    why = "the project has notes of its own"
                else:
                    # the pad may hold it, empty: its next request reads the stored notes. Released FIRST — a
                    # pad that still says "emptied" would store that over them
                    scratchpad.release_namespace(ns)
                    store.log_event(ns, None, "scratchpad_snapshot", {"keys": dict(notes)})
                    done["project_notes_restored"] += len(notes)
            except Exception:  # noqa: BLE001
                logger.warning("workspace/load: the archive's notes of project %s were not stored", ns,
                               exc_info=True)
                why = "the project store could not be read or written"
        if why:
            done["skipped_projects"].append({"project": ns, "notes": len(notes), "reason": why})
    return done


def _sandbox_live_work(agent) -> str:
    """§5AT (sweep m4): "2 running job(s), 1 live service(s)" when the sandbox has work a load would cut off,
    else "". A context without a real sandbox has none.

    r2 (R2-N3) — the load's OWN rule: a job or a service that is ALIVE in a container that is RUNNING. Round 1
    used the shutdown's rule (`sandbox_has_live_work`), which is about keeping a container up and so counts
    every service row it cannot read as live: with the container stopped — nothing can be running in it —
    any old row, even one recorded dead, refused every load. In a running container each row is read now
    (`ServiceSupervisor.live_count`): a dead one does not count, one whose reading fails does (it may be up)."""
    mgr = getattr(getattr(agent, "context", None), "sandbox_manager", None)
    if mgr is None or not isinstance(getattr(mgr, "host_workspace", None), (str, Path)):
        return ""
    jobs = svcs = 0
    try:
        from ..sandbox.services import get_service_supervisor
        ssup = get_service_supervisor(mgr)
        if ssup is None or not ssup._container_running_now():
            return ""                           # no container, or a stopped one: nothing runs in it
        svcs = int(ssup.live_count(skip_recorded_dead=True))    # read now, bounded in time
    except Exception:  # noqa: BLE001 — like `_turns_in_flight`: a broken counter does not block the operator
        logger.warning("workspace/load: the services could not be read", exc_info=True)
    try:
        from ..sandbox.jobs import get_job_supervisor
        jsup = get_job_supervisor(mgr)
        _j = jsup.list_entries() if jsup else []
        jobs = len([e for e in (_j if isinstance(_j, list) else [])
                    if isinstance(e, dict) and str(e.get("state") or "") == "running"])
    except Exception:  # noqa: BLE001
        logger.warning("workspace/load: the jobs could not be read", exc_info=True)
    return f"{jobs} running job(s), {svcs} live service(s)" if (jobs or svcs) else ""


def _load_refused_live_work(why: str) -> JSONResponse:
    return JSONResponse(status_code=409, content={
        "error": f"The sandbox has work in progress ({why}). A workspace load removes its files and the records "
                 f"that track it (.jobs, .services): stop the jobs and the services, or wait for them to end, "
                 f"then load again. Nothing was changed."})


def _load_refused(agent) -> JSONResponse:
    n = _turns_in_flight(agent)
    what = f"{n} request{' is' if n == 1 else 's are'} running or waiting" if n else "The agent is working in the background"
    return JSONResponse(status_code=409, content={
        "error": f"{what}. A workspace load replaces the files in use: stop the work or wait, then load again."})


@router.get("/api/sessions", dependencies=[Security(verify_api_key)])
async def sessions_list(request: Request, limit: int = 50, include_probe: bool = False):
    """Durable server-side conversations, most recently updated first.

    Summaries only (id / title / timestamps / message_count) — a session list
    must stay cheap. Fetch bodies with GET /api/sessions/{id}."""
    agent = get_agent(request)
    store = _sessions(agent.context, agent)
    if store is None:
        return JSONResponse({"enabled": False, "sessions": []})
    # §4GJ round 3: the session store is a STORE (files + fsync), reached via
    # a helper rather than a context attribute — which is why the first
    # enumeration could not see it. `list()` reads up to `limit` session
    # files; measured at 117 ms of blocked loop at the 200-session cap.
    try:
        # §5AO: a probe's sessions are its own: not in the owner's list, and all a probe sees
        sessions = await _store_call(store.list, limit=limit, kinds=(
            "probe" if _caller_kind(request.headers) == _PROBE else "all" if include_probe else "owner"))
    except StoreCallTimeout as e:
        return _store_timeout_response(e)
    return JSONResponse({"enabled": True, "sessions": sessions})


@router.post("/api/sessions", status_code=201,
             dependencies=[Security(verify_api_key)])
async def sessions_create(request: Request):
    """Create an empty session; returns its id. Optional body {"title": ...}.
    (Clients may also just POST /api/chat with a fresh `session_id` — the
    session is created on first append.)"""
    agent = get_agent(request)
    store = _sessions(agent.context, agent)
    if store is None:
        raise HTTPException(status_code=503, detail="sessions are not enabled")
    body = await read_json_object(request, optional=True)
    title = body.get("title")
    try:
        sess = await _store_call(store.create, title=str(title or ""),
                                 kind=("probe" if _caller_kind(request.headers) == _PROBE else ""))
    except StoreCallTimeout as e:
        return _store_timeout_response(e)
    if sess is None:
        raise HTTPException(status_code=500, detail="session create failed")
    return JSONResponse(sess.summary(), status_code=201)


@router.get("/api/sessions/{session_id}", dependencies=[Security(verify_api_key)])
async def sessions_get(request: Request, session_id: str):
    """Full conversation (including messages) — used to RESUME a session on a
    different client than the one that started it."""
    agent = get_agent(request)
    from ..core.sessions import get_session_store
    store = get_session_store(agent.context)
    if store is None:
        raise HTTPException(status_code=503, detail="sessions are not enabled")
    try:
        sess = await _store_call(store.get, session_id)
    except StoreCallTimeout as e:
        return _store_timeout_response(e)
    if sess is None:
        raise HTTPException(status_code=404, detail="session not found")
    _refuse_probe_on_owner_session(request, sess)
    # `sess` is a VALUE returned BY the store, not the store: `to_dict()` is
    # an in-memory shape change with no IO, so it stays on the loop.
    return JSONResponse(sess.to_dict())


def _refuse_probe_on_owner_session(request, sess) -> None:
    """§5AO: one rule for every session route and for chat: a probe request reads,
    writes and deletes only sessions a probe made."""
    if sess is not None and _caller_kind(request.headers) == _PROBE and sess.kind != "probe":
        raise HTTPException(status_code=403, detail="this session is the owner's: not open to a probe request")


async def _end_left_turns(turns, session_id: str) -> None:
    """§5AU: a request whose client left while its last checks ran is only finishing its
    record: /clear ends it, as the hang-up itself did before. Not when another request of
    the conversation still has its client: /clear is refused then, and changes nothing (r3)."""
    left = [t.client_gone for t in turns.list() if t.session_id == session_id]
    if None in left:
        return
    for task in left:
        task.cancel()
    if left:
        await asyncio.wait(left, timeout=2.0)


def _forget_conversation(context, session_id: str) -> None:
    """What the agent keeps beside a session's messages, under the same id: the work of its last request, the state of
    a stopped one, its checklist, and the project it was in. §4XX: /clear empties a conversation and goes on under the
    SAME id, and the next message was told of the work before it. Blocking: run in a worker thread."""
    from ..core.agent import forget_mood_heard
    from ..core.request_scope import conversation_key_for_session
    from ..core.step_memory import forget_last_work
    from ..core.task_state import clear_state_of_work
    from ..tools.checklist import forget_conversation as forget_checklist
    key = conversation_key_for_session(session_id)
    projects = getattr(context, "project_store", None)
    if projects is not None:
        projects.clear_focus(key)
    forget_checklist(context, key)
    clear_state_of_work(getattr(context, "scratchpad", None), session_id)
    forget_last_work(session_id)
    from ..core.tail_notes import forget as forget_carried_notes
    forget_carried_notes(context, session_id)       # §5BI: the state notes of its earlier questions
    from ..tools.memory import forget_conversation_marks
    forget_conversation_marks(session_id, key)      # §5AO: holds, handed-back marks, open previews
    forget_mood_heard(session_id, key)              # §5BH: "you already let this mood show here"


@router.delete("/api/sessions/{session_id}", dependencies=[Security(verify_api_key)])
async def sessions_delete(request: Request, session_id: str):
    """404: nothing was stored (also on an agent without a session store); the notes under the id are gone all the
    same. Any other error: the conversation is still there (a 504's delete may still finish on its own)."""
    agent = get_agent(request)
    from ..core.sessions import _ID_RE
    from ..core.turns import get_turn_registry
    turns = get_turn_registry(agent)
    if is_conversation_key_only(session_id):
        # §5BE K4: `/clear` in the owner's Slack DM. The messages are Slack's; the notes under the key are here
        if _caller_kind(request.headers) == _PROBE:
            raise HTTPException(status_code=403, detail="this conversation is the owner's: not open to a probe request")
        if turns.in_session(session_id):
            raise HTTPException(status_code=409, detail="a request is still running in this session; stop it first")
        try:
            await _store_call(_forget_conversation, agent.context, session_id)
        except StoreCallTimeout as e:
            return _store_timeout_response(e)
        return JSONResponse({"deleted": True, "id": session_id})
    if not _ID_RE.match(session_id):
        raise HTTPException(status_code=404, detail="session not found")
    if _caller_kind(request.headers) != _PROBE:
        await _end_left_turns(turns, session_id)
    if turns.in_session(session_id):             # its end would store the request and its notes again
        raise HTTPException(status_code=409, detail="a request is still running in this session; stop it first")
    store = _sessions(agent.context, agent)
    try:
        if _caller_kind(request.headers) == _PROBE:
            # a probe deletes a session a probe made, and nothing else: an id with no
            # stored session may be the owner's conversation, whose notes live under it
            _sess = await _store_call(store.get, session_id) if store is not None else None
            _refuse_probe_on_owner_session(request, _sess)
            if _sess is None:
                raise HTTPException(status_code=404, detail="session not found")
        # the notes first: if this fails the messages are untouched, and a second try does both
        await _store_call(_forget_conversation, agent.context, session_id)
        _deleted = await _store_call(store.delete, session_id) if store is not None else False
    except StoreCallTimeout as e:
        return _store_timeout_response(e)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        _log_internal_error("session delete")
        raise HTTPException(status_code=500, detail="the agent could not delete the session") from e
    turns.forget_session(session_id)
    if not _deleted:
        raise HTTPException(status_code=404, detail="session not found")
    return JSONResponse({"deleted": True, "id": session_id})


@router.get("/api/turns", dependencies=[Security(verify_api_key)])
async def turns_list(request: Request):
    """In-flight turns — the one holding the global turn lock plus anything
    queued behind it. Turns are serialized (Semaphore(1)), so this is how you
    see WHY the agent appears unresponsive."""
    agent = get_agent(request)
    from ..core.turns import get_turn_registry
    reg = get_turn_registry(agent)
    turns = reg.list()
    current = reg.current()
    rows = [t.to_dict() for t in turns]
    if _caller_kind(request.headers) == _PROBE:
        # §5AO: a probe sees that a turn runs (its tests wait on it), not what the owner asked
        for row, t in zip(rows, turns):
            if t.kind != "probe":
                row["preview"], row["session_id"] = "", ""
                row["tools_now"] = []
    return JSONResponse({
        "turns": rows,
        "running": current.req_id if current is not None else None,
        "queued": sum(1 for t in turns if not t.running),
    })


@router.post("/api/turn/cancel", dependencies=[Security(verify_api_key)])
async def turn_cancel(request: Request):
    """Cancel an in-flight turn and RELEASE the global turn lock.

    Body: ``{"request_id": "...", "hard": false}`` — ``request_id`` defaults
    to the currently-running turn. Cooperative by default (the turn stops at
    its next boundary and returns partial work); ``hard=true`` cancels the
    asyncio task outright, which is the guaranteed release for a turn wedged
    inside a long upstream call. A QUEUED turn is always hard-cancelled.

    This is the real thing: the interface's /api/chat/cancel only stops the
    proxy's buffered stream, leaving the agent working and the lock held.
    """
    agent = get_agent(request)
    body = await read_json_object(request, optional=True)
    from ..core.turns import get_turn_registry
    _reg = get_turn_registry(agent)
    _rid = body.get("request_id") or None
    if _rid is not None and not isinstance(_rid, str):
        raise BadBody("request_id must be a string")
    _hard = _flag(body, "hard")
    _caller = _caller_kind(request.headers)
    if _rid and _caller == _PROBE and _reg.get(_rid) is None and not is_probe_request_id(_rid):
        # a probe turn is registered under `probe-<id>`; its client knows the id it sent
        _rid = PROBE_REQUEST_PREFIX + _rid
    _turn = _reg.get(_rid) if _rid else _reg.current()
    if _turn is not None and _caller == _PROBE and _turn.kind != "probe":
        # §5AO: as the inbox does (`_inbox_sender`). A probe's stop ended the owner's
        # request and was handed the owner's queued messages.
        return JSONResponse({"cancelled": False,
                             "error": "that request is not a probe's: a probe request stops probe turns only"},
                            status_code=403)
    from ..core import queued_messages as qm
    _interrupted = []
    if _turn is not None and _turn.running and _turn.kind in qm.OPEN_KINDS:
        # §4SB: BEFORE cancel — a cooperative flag is never read by a running
        # tool batch, and interrupt_tools refuses a turn already cancelled
        _interrupted = _reg.interrupt_tools(_turn.req_id)
    result = _reg.cancel(_turn.req_id if _turn is not None else _rid, hard=_hard)
    if _turn is not None and result.get("cancelled") and qm.enabled():
        # r8: pressing Stop holds like typing "stop" — a yes registered
        # before it (handed back, or waiting on the turn lock) cannot
        # confirm. Only ever removes authority; owner turns only.
        # §4SB: off = the pre-§4RZ behaviour (no hold), like the inbox.
        from ..tools.memory import note_queued_withdrawal
        note_queued_withdrawal(_turn.session_id, _turn.kind, "stop")
    if _turn is not None and result.get("cancelled"):
        result["interrupted"] = _interrupted
        if _interrupted:
            pretty_log("Tool Interrupt", f"[{_turn.req_id[:8]}] stop button: "
                       + ", ".join(_interrupted), icon=Icons.STOP)
    _note_handed_back(_turn, result)
    return JSONResponse(result, status_code=200 if result.get("cancelled")
                        else 404)


def _note_handed_back(turn, result: dict) -> None:
    """Queued messages a cancelled turn never read go back to the client to
    send as normal requests: re-sent, each starts when the inbox ACCEPTED it,
    so a hold typed after it still withdraws it (§4RZ r7). The accept times
    stay server-side."""
    items = result.pop("undelivered_items", None) or []
    if turn is not None and items:
        from ..tools.memory import note_handed_back
        note_handed_back(turn.session_id, turn.kind, items)
        # §4SB: hand-backs were invisible in the agent log
        pretty_log("Queued Message", f"[{turn.req_id[:8]}] {len(items)} undelivered handed back "
                   "to the client (cancel)", icon=Icons.QUEUED_MSG)


def _inbox_sender(request) -> str:
    """The kind of sender a queued-message POST declares — the same headers
    the chat route reads. Unlike /api/turn/cancel the inbox checks WHO posts:
    a member's message never lands in a turn (§4KJ; member turns have no
    inbox, Slack is left as it is)."""
    return _caller_kind(request.headers)      # §5AO: the one parser (a `probe-` request id is a probe too)


@router.post("/api/turn/inbox", dependencies=[Security(verify_api_key)])
async def turn_inbox(request: Request):
    """A message sent while this conversation's turn is running.

    Body: ``{"session_id": "...", "text": "..."}``. The reply names the path
    (core/queued_messages.py): ``inject`` (read at the turn's next step),
    ``cancel`` (every running turn of this sender was stopped; ``undelivered``
    = messages they never read, ``interrupted`` = the tool calls stopped,
    §4SB), ``status`` (``reply`` = the system's answer) or ``queue`` (send
    it as a normal message — ``reason`` says why)."""
    agent = get_agent(request)
    body = await read_json_object(request, optional=True)
    from ..core import queued_messages as qm
    if not qm.enabled():
        return JSONResponse({"path": qm.PATH_QUEUE, "reason": "queued messages are off"})
    from ..core.turns import get_turn_registry
    reg = get_turn_registry(agent)
    session_id = str(body.get("session_id") or "")
    if is_conversation_key_only(session_id):
        session_id = ""                 # Slack conversations have no inbox (Slack stays as it is)
    text = str(body.get("text") or "").replace("\r", "").strip()   # §4SB: as /api/chat strips it
    kind = _inbox_sender(request)
    turn = reg.find_running(session_id, kind)
    path, reason = qm.route(text, turn, session_id=session_id, kind=kind)
    out = {"path": path}
    interrupted = []
    if session_id:
        # a hold ("wait", "stop", "no") withdraws the yes of EVERY request of
        # this conversation that registered before it — running, finishing,
        # or queued behind the lock — at the moment it is ACCEPTED, whatever
        # the path: the model may confirm before it reads anything, and a
        # cooperative stop does not interrupt a running tool batch. By time,
        # not by which turn the route found (§4RZ r5).
        from ..tools.memory import note_queued_withdrawal
        note_queued_withdrawal(session_id, kind, text)
    if path == qm.PATH_CANCEL:
        # §4SB: EVERY running turn of this sender (a draining tail and a newer
        # turn can both run), oldest first; the oldest cancelled is reported
        stopped, undelivered = [], []
        for t in reg.find_running_all(session_id, kind) or [turn]:
            # §4SB: BEFORE cancel — a running tool batch never reads the
            # cooperative flag, and interrupt_tools refuses a cancelled turn
            interrupted += reg.interrupt_tools(t.req_id)
            res = reg.cancel(t.req_id)
            if not res.get("cancelled"):
                continue                 # unregistered between find and cancel
            stopped.append(t)
            _note_handed_back(t, res)
            undelivered += res.get("undelivered", [])
        if stopped:
            # §4SB r2: the NEWEST is the sender's live turn (the CLI keys its
            # "own turn" branch on it); every cancelled id rides `request_ids`
            out.update(request_id=stopped[-1].req_id, request_ids=[t.req_id for t in stopped],
                       undelivered=undelivered, interrupted=interrupted)
        else:
            path, reason = qm.PATH_QUEUE, "the turn is finishing"   # §4SB: not "cancel"
            out = {"path": path}
            if interrupted:
                out["interrupted"] = interrupted     # r2: the tools WERE stopped — the client must know
    elif path == qm.PATH_STATUS:
        out.update(request_id=turn.req_id, reply=qm.status_reply(turn))
    elif path == qm.PATH_INJECT:
        if reg.post(turn.req_id, text):
            out.update(request_id=turn.req_id)
        else:
            path, reason = qm.PATH_QUEUE, "the turn is finishing"
            out = {"path": path}
    if reason:
        out["reason"] = reason
    pretty_log("Queued Message",
               f"[{str(out.get('request_id') or getattr(turn, 'req_id', '') or '-')[:8]}] {path}"
               + (f" ({reason})" if reason else "")
               + (f" — interrupted: {', '.join(interrupted)}" if interrupted else ""),
               icon=Icons.QUEUED_MSG)
    return JSONResponse(out)


@router.post("/api/turn/interrupt", dependencies=[Security(verify_api_key)])
async def turn_interrupt(request: Request):
    """§4RZ step 5: stop the tool call(s) this conversation's turn is running
    right now; the turn goes on and the model reads that the user stopped
    them. Body: ``{"session_id": "..."}``. The sender is checked like the
    inbox (same conversation, same kind; members and Slack never).
    200 ``{"request_id", "interrupted": [tool names]}``; 404 no running turn
    of this sender; 409 no tool is running, a stop was already sent, or the turn is
    being cancelled."""
    agent = get_agent(request)
    body = await read_json_object(request, optional=True)
    from ..core import queued_messages as qm
    if not qm.enabled():
        return JSONResponse({"interrupted": [], "reason": "queued messages are off"}, status_code=404)
    from ..core.turns import get_turn_registry
    reg = get_turn_registry(agent)
    session_id = str(body.get("session_id") or "")
    if is_conversation_key_only(session_id):
        session_id = ""                 # Slack conversations have no inbox (Slack stays as it is)
    kind = _inbox_sender(request)
    turn = reg.find_running(session_id, kind)
    if not qm.same_sender(turn, session_id=session_id, kind=kind):
        return JSONResponse({"interrupted": [], "reason": "no running turn for this sender"},
                            status_code=404)
    names = []
    for t in reg.find_running_all(session_id, kind) or [turn]:
        names += reg.interrupt_tools(t.req_id)      # §4SB: a draining tail may run a tool too
    pretty_log("Tool Interrupt", f"[{turn.req_id[:8]}] "
               + (", ".join(names) if names else "no tool running"), icon=Icons.STOP)
    if not names:
        return JSONResponse({"request_id": turn.req_id, "interrupted": [],
                             "reason": "no tool is running"}, status_code=409)
    return JSONResponse({"request_id": turn.req_id, "interrupted": names})


@router.post("/api/turn/inbox/leftovers", dependencies=[Security(verify_api_key)])
async def turn_inbox_leftovers(request: Request):
    """Messages the turn accepted but ended before reading — the client
    sends them as normal messages. Body: ``{"session_id": "..."}``."""
    agent = get_agent(request)
    body = await read_json_object(request, optional=True)
    from ..core.turns import get_turn_registry
    sid = str(body.get("session_id") or "")
    kind = _inbox_sender(request)
    items = [] if is_conversation_key_only(sid) else get_turn_registry(agent).take_leftover_items(
        sid, kind=kind)
    from ..tools.memory import note_handed_back
    note_handed_back(sid, kind, items)       # re-sent, they start when accepted (§4RZ r7)
    if items:                                # §4SB: hand-backs were invisible in the agent log
        pretty_log("Queued Message", f"handed back {len(items)} to the client (session {sid[:8]})",
                   icon=Icons.QUEUED_MSG)
    return JSONResponse({"messages": [m["text"] for m in items]})


@router.post("/api/feedback", dependencies=[Security(verify_api_key)])
async def feedback(request: Request):
    """Explicit human outcome label for a completed turn (Track-1a of the
    outcome-supply plan, 2026-08-13).

    Body: ``{"request_id": "chatcmpl-<id>"|"<id>", "signal":
    "positive"|"negative", "note": "...", "source": "slack:U…"|"web"}`` —
    ``note`` and ``source`` optional. Writes the corrections sidecar
    (last-write-wins per trajectory), so a thumbs-up/-down from Slack or
    the web UI resolves a turn's ``outcome=unknown`` the moment the human
    who read the reply judges it. 404 when the request_id has no recorded
    trajectory (still being written → the client may retry once).
    """
    agent = get_agent(request)
    body = await read_json_object(request, optional=True)
    rid = str(body.get("request_id") or "").strip()
    signal = str(body.get("signal") or "").strip().lower()
    from ..core.feedback import apply_human_label, VALID_SIGNALS
    # One body shape on every path ({ok, error, code}) — a client reading
    # `error` must never get None just because the status was a 400.
    if not rid:
        return JSONResponse({"ok": False, "error": "request_id is required",
                             "code": "bad_request"}, status_code=400)
    if signal not in VALID_SIGNALS:
        return JSONResponse(
            {"ok": False, "code": "bad_request",
             "error": f"signal must be one of {list(VALID_SIGNALS)}"},
            status_code=400)
    # The day-partition scan is file I/O — keep it off the event loop.
    result = await asyncio.to_thread(
        apply_human_label, agent, rid, signal,
        str(body.get("note") or "")[:500],
        str(body.get("source") or "")[:80],
    )
    if result.get("ok"):
        if signal == "negative" and not result.get("unchanged"):
            # §4SZ: a thumbs-down no longer feeds a replay; what changes the
            # agent is a rule the owner states — the client shows this once
            from ..core.owner_rules import FEEDBACK_HINT
            result["hint"] = FEEDBACK_HINT
        return JSONResponse(result)
    # Status from the machine-readable code, not the error prose — rewording
    # a message must never reroute a client's retry logic.
    status = {"bad_request": 400, "not_found": 404,
              "member_turn": 403}.get(          # final: a client must not retry it (§4KJ R10)
        str(result.get("code") or ""), 503)
    return JSONResponse(result, status_code=status)


@router.get("/api/notifications/pending", dependencies=[Security(verify_api_key)])
async def notifications_pending(request: Request, consumer: str = "default",
                                limit: int = 50):
    """Undelivered notify-severity autonomous-activity records for an
    external deliverer (e.g. the Slack bot), watermarked per ``consumer``.

    Contract: poll this, deliver the records, then POST the returned
    ``watermark`` to ``/api/notifications/ack`` — records are only
    considered delivered once acked, so a deliverer crash re-serves them.
    A consumer that has never acked is BASELINED to end-of-ledger (no
    historical replay on first contact — mirrors the digest's silent
    first-run baseline)."""
    agent = get_agent(request)
    from ..core.autonomous_activity import (
        get_activity_log, load_consumer_offset, note_consumer_poll, SEVERITY_NOTIFY,
    )
    from pathlib import Path as _Path
    consumers_path = (_Path(str(agent.context.memory_dir)).parent
                      / "notify_consumers.json")
    try:
        offset = load_consumer_offset(consumers_path, consumer)
    except OSError as e:
        # §5AZ: not "first contact" — that would skip everything still waiting for this client. It polls again.
        return JSONResponse({"error": f"the delivery positions cannot be read now ({type(e).__name__}); retry"},
                            status_code=503)
    # §4TB: this poll is the only sign that the consumer is there NOW — the
    # offsets file is not rewritten by an unchanged ack. `notify_operator`
    # reads it to say who will actually get a notification. (A first-contact
    # name that is not a plain token is served like any other, not recorded.)
    note_consumer_poll(agent.context, consumer, acknowledged=offset is not None)
    log = get_activity_log(agent.context)
    if log is None:
        return JSONResponse({"enabled": False, "records": [], "watermark": 0})
    if offset is None:
        # First contact: baseline silently. The caller acks this watermark
        # and subsequent polls return only NEW records.
        return JSONResponse({"enabled": True, "records": [],
                             "watermark": log.current_offset(),
                             "baseline": True})
    # §4LF: quiet hours HOLD notices — nothing served, the watermark stays,
    # so the first poll after the window delivers them (GHOST_QUIET_HOURS)
    from ..core.autonomous_activity import in_quiet_hours, owner_awaits
    if in_quiet_hours():
        # §4LI: a notice the OWNER asked for ("notify me when done", a
        # scheduled reminder, a correction to their answer) is not held, and
        # nothing is held while they are at the console — the window exists
        # for the agent's own overnight noise (self-play pages at 03:41)
        try:
            _peek, _ = await _store_call(log.read_since, offset, limit=200, severity=SEVERITY_NOTIFY)
        except StoreCallTimeout as e:
            return _store_timeout_response(e)
        # §4MI: the OWNER's clock, not the idle-window clock self-play writes
        # r2 review: no fallback to the idle clock — after a restart it is
        # the one self-play writes; "never seen the owner" = not present
        if not owner_awaits(_peek, getattr(agent.context, "last_owner_activity_time", None)):
            # §4ML: how many are held — a client must not say "holding
            # notifications" when nothing is pending
            return JSONResponse({"enabled": True, "records": [], "watermark": offset,
                                 "quiet_hours": True, "held": len(_peek or [])})
    try:
        limit = max(1, min(int(limit), 200))
    except (TypeError, ValueError):
        limit = 50
    # Scan PAST non-notify noise (bounded). ``read_since``'s own limit
    # bounds SCANNED LINES per chunk, not returned records — a single
    # call from a stale watermark into an info-heavy ledger (dream /
    # self-play spam) can scan its whole window without meeting one
    # notify record and return []. Combined with a client that only
    # acks non-empty responses, that WEDGED the slack consumer at its
    # Jul-11 watermark: every 30s poll re-scanned the same 20 info
    # lines forever and nothing was ever delivered again (found
    # 2026-07-13). Loop until we have ``limit`` notify records or EOF,
    # capped at 50×200 = 10k lines per poll so one call can't scan an
    # unbounded ledger. ``limit`` is a SOFT bound (whole chunks are
    # kept): truncating mid-chunk would advance the watermark past
    # records we never returned, silently dropping them.
    records = []
    cursor = offset
    for _ in range(50):
        # §4GJ round 3: the activity log is a file-backed store reached via a
        # helper — the same class as the session store. This loop runs up to
        # 50 times, so parsing on the loop blocked it 50 x a file read.
        # ⚠ …AND THE HANDLER FOR IT (§4GJ round 4). The wrap went in without
        # its `except`, so a wedged ledger (a truncation racing a reader, an
        # NFS stall) came back to the Slack bot as a bare text/plain 500 —
        # which its poll loop cannot tell from "the agent crashed", while
        # every other store-backed route on this API answers a JSON 504.
        try:
            chunk, new_cursor = await _store_call(
                log.read_since, cursor, limit=200, severity=SEVERITY_NOTIFY)
        except StoreCallTimeout as e:
            return _store_timeout_response(e)
        records.extend(chunk)
        if new_cursor <= cursor:  # EOF / no progress
            # A new_cursor BELOW the request cursor is read_since's
            # shrunk-ledger re-baseline (the file was truncated/replaced
            # and this consumer's offset points past the new EOF). Adopt
            # it so the RETURNED watermark heals the consumer: returning
            # the stale offset instead used to rely on the bot blindly
            # re-acking + the ack route's clamp to converge — a loop the
            # bot's idle-identity ack skip (2026-08-01) removed. With the
            # stale value echoed forever, a truncated ledger meant no
            # notification was ever served again for this consumer.
            if new_cursor < cursor:
                cursor = new_cursor
            break
        cursor = new_cursor
        if len(records) >= limit:
            break
    return JSONResponse({
        "enabled": True,
        "records": [r.to_dict() for r in records],
        "watermark": cursor,
    })


_CONSUMER_RE = re.compile(r"[^\x00-\x1f\x7f-\x9f\u2028\u2029]{1,64}")


def _consumer_name(raw) -> str:
    """A notification consumer's name: one short line (it is a key in a stored file and is
    logged). A client may be called "my phone"; a 2 MB name or one with a line break is not
    a name."""
    name = "default" if raw in (None, "") else raw
    if not isinstance(name, str) or not _CONSUMER_RE.fullmatch(name):
        raise BadBody("consumer must be a name of 1 to 64 characters on one line")
    return name


@router.post("/api/notifications/ack", dependencies=[Security(verify_api_key)])
async def notifications_ack(request: Request):
    """Advance a consumer's delivery watermark (see /api/notifications/pending)."""
    agent = get_agent(request)
    body = await read_json_object(request)
    consumer = _consumer_name(body.get("consumer"))
    watermark = body.get("watermark")
    if type(watermark) is not int:
        raise BadBody("watermark must be a whole number")
    from ..core.autonomous_activity import (
        save_consumer_offset, get_activity_log)
    from pathlib import Path as _Path
    # Clamp to [0, EOF]. A watermark past EOF (client bug, or a stale large
    # value replayed after a ledger truncation) permanently wedges the
    # consumer: every /pending then reads nothing and re-returns the huge
    # watermark, so no future record is ever served. Clamp so the consumer
    # can only ever be caught up to real EOF, never beyond it.
    _log = get_activity_log(agent.context)
    if _log is not None:
        watermark = max(0, min(watermark, _log.current_offset()))
    else:
        watermark = max(0, watermark)
    consumers_path = (_Path(str(agent.context.memory_dir)).parent
                      / "notify_consumers.json")
    if not save_consumer_offset(consumers_path, consumer, watermark):
        # §5AO: answered ok with the old position kept
        return JSONResponse({"ok": False, "error": "the position could not be saved; nothing changed"},
                            status_code=503)
    return JSONResponse({"ok": True, "consumer": consumer,
                         "watermark": watermark})


def _resolve_fragment(memory, match: str):
    """The ONE row ``match`` names, by the store's own rule (`VectorMemory.correct_fragment` /
    `delete_fragment`): the exact stored text first, then a case-insensitive part of the text of one
    row that is not a document. ``(True, (id, text, metadata))`` or ``(False, why)``. §5AS (F3, F4):
    the route must know WHICH row a call would change before it changes it."""
    import hashlib
    if not (match or "").strip():
        return False, "match must be non-empty"
    collection = getattr(memory, "collection", None)
    if collection is None or not hasattr(memory, "_get_lock"):
        return True, (None, match, {})          # no store to read (a stub): the store's own rule decides
    with memory._get_lock():
        got = collection.get(ids=[hashlib.md5(match.encode("utf-8")).hexdigest()],
                             include=["documents", "metadatas"])
        if not isinstance(got, dict):
            return True, (None, match, {})
        if got.get("ids"):
            return True, (got["ids"][0], str((got.get("documents") or [""])[0] or ""),
                          dict((got.get("metadatas") or [{}])[0] or {}))
        rows = collection.get(where={"type": {"$ne": "document"}}, include=["documents", "metadatas"])
        needle = match.lower()
        hits = [(i, d, m) for i, d, m in zip(rows.get("ids") or [], rows.get("documents") or [],
                                             rows.get("metadatas") or []) if needle in (d or "").lower()]
        if not hits:
            return False, "no stored fragment matches"
        if len(hits) > 1:
            return False, (f"{len(hits)} fragments match — be more specific. "
                           f"Matches: {[d[:80] for _, d, _ in hits[:5]]}")
        return True, (hits[0][0], str(hits[0][1] or ""), dict(hits[0][2] or {}))


def _profile_copy_refusal(agent, text: str, meta: dict):
    """§5AS (F4): a row that is the search copy of a PROFILE FIELD is not changed here. The profile, the
    graph and the fact history kept the statement, and the next sync of the field wrote the old text
    back: the call answered ok and changed nothing that lasts. The field is the item; changed there,
    every copy follows. The error text, or None for any other row."""
    if str((meta or {}).get("type") or "") != "identity":
        return None
    profile = getattr(getattr(agent, "context", None), "profile_memory", None)
    if profile is None:
        return None
    if getattr(profile, "_degraded", False) is True:
        return ("the profile cannot be read right now, so it is not known whether this row is the copy of a "
                "profile field; nothing was changed")
    from ..tools.memory import profile_mirror_fields
    field = profile_mirror_fields(profile).get(text.strip())
    if not field:
        return None
    return (f"this row is the search copy of the profile field {field}; nothing was changed. Change the field "
            f"itself (the update_profile tool, or knowledge_base forget): the profile, the graph and this "
            f"copy then change together. A change made here would be written back from the profile.")


async def _fragment_for(request: Request, agent, memory, match: str):
    """The row a correct/delete call names, or the response that refuses it."""
    if _caller_kind(request.headers) == _PROBE and _PROBE_ROW_MARK not in match:
        # §5AS (F3): test traffic removed any one row of the owner's by a part of its text
        return None, JSONResponse(
            {"ok": False, "error": f"a probe request removes only the rows the test suite made (their text "
                                   f"holds {_PROBE_ROW_MARK!r}); nothing was changed"}, 403)
    try:
        ok, found = await _store_call(_resolve_fragment, memory, match)
        why = found if not ok else await _store_call(_profile_copy_refusal, agent, found[1], found[2])
    except Exception as exc:  # noqa: BLE001 — §5AS r2 (F2-m5): the store's own errors, answered as before the
        # route looked the row up itself (409 with the reason), not as an unhandled 500
        logger.warning("memory route: the row for %r could not be looked up (%s: %s)", match[:60],
                       type(exc).__name__, exc)
        why = f"store error: {type(exc).__name__}: {exc}; nothing was changed"
    if why:
        return None, JSONResponse({"ok": False, "error": why}, 409)
    return found, None


@router.post("/api/memory/correct", dependencies=[Security(verify_api_key)])
async def memory_correct(request: Request):
    """Surgically rewrite ONE vector-memory fragment's text.

    The safe path for fixing a poisoned auto-memory: Chroma's persist dir
    must only ever be touched by the process that owns it (a second
    PersistentClient risks HNSW corruption), so the correction runs
    in-process via VectorMemory.correct_fragment. Body:
    {"match": <exact text or unique substring>, "replacement": <new text>}.
    The copy of a profile field is refused (§5AS F4: change the field).
    """
    agent = get_agent(request)
    body = await read_json_object(request)
    match = str(body.get("match") or "")
    replacement = str(body.get("replacement") or "")
    memory = getattr(getattr(agent, "context", None), "memory_system", None)
    if memory is None or not hasattr(memory, "correct_fragment"):
        return JSONResponse({"error": "memory system unavailable"}, 503)
    try:
        found, refused = await _fragment_for(request, agent, memory, match)
        if refused is not None:
            return refused
        match = found[1]                    # by its WHOLE text: the row that was judged is the row that changes
        ok, detail = await _store_call(memory.correct_fragment, match, replacement)
        extra = {}
        if ok:
            # §5AS (F4): the first note of a matter keeps being shown under its new wording
            from ..memory import matters as _matters
            if found[2].get("matter") and found[2].get("matter") == _matters.matter_id(found[1]):
                try:
                    extra["matter_rows"] = await _store_call(_matters.follow_first_note, memory, found[1],
                                                             replacement)
                except StoreCallTimeout:
                    raise
                except Exception as e:  # noqa: BLE001 — the text is corrected; the matter is said
                    logger.warning("memory correct: the matter of %r was not carried over (%s: %s)",
                                   found[1][:60], type(e).__name__, e)
                    extra["warning"] = ("the text was corrected, but it was the first note of something going "
                                        "on in the owner's life and that could not be carried over: it is no "
                                        "longer shown as such")
    except StoreCallTimeout as e:
        return _store_timeout_response(e)
    if not ok:
        return JSONResponse({"ok": False, "error": detail}, 409)
    return {"ok": True, **detail, **extra}


@router.post("/api/memory/delete", dependencies=[Security(verify_api_key)])
async def memory_delete(request: Request):
    """Surgically DELETE one vector-memory fragment.

    Companion to /api/memory/correct for a fragment that is WHOLLY false
    (nothing true to rewrite it into). Runs in-process for the same reason
    (a second PersistentClient against the live Chroma dir risks HNSW
    corruption). Body: {"match": <exact text or unique substring>}.
    A probe removes only the suite's own rows (§5AS F3); the copy of a
    profile field is refused (§5AS F4: change the field).
    """
    agent = get_agent(request)
    body = await read_json_object(request)
    match = str(body.get("match") or "")
    memory = getattr(getattr(agent, "context", None), "memory_system", None)
    if memory is None or not hasattr(memory, "delete_fragment"):
        return JSONResponse({"error": "memory system unavailable"}, 503)
    try:
        found, refused = await _fragment_for(request, agent, memory, match)
        if refused is not None:
            return refused
        ok, detail = await _store_call(memory.delete_fragment, found[1])
    except StoreCallTimeout as e:
        return _store_timeout_response(e)
    if not ok:
        return JSONResponse({"ok": False, "error": detail}, 409)
    from ..core.step_memory import forget_all_records
    forget_all_records()                    # §5BL: as the forget tool does; a kept question or query may name it
    return {"ok": True, **detail}


def _session_focus_pid(agent, request) -> "str | None":
    """§4SX B0 review r1: the project an HTTP file call belongs to, from its
    conversation — ``?session_id=`` or the ``X-Ghost-Session`` header → that
    conversation's focus row. Outside a request there is no "current
    project" any more (the focus is per conversation), so a call that names
    no session is unscoped."""
    from ..core.request_scope import conversation_key_for_session
    _qp = getattr(request, "query_params", None)
    _hdrs = getattr(request, "headers", None) or {}
    sid = (_qp.get("session_id") if _qp else None) or _hdrs.get("X-Ghost-Session")
    key = conversation_key_for_session(sid) if isinstance(sid, str) else ""
    store = getattr(getattr(agent, "context", None), "project_store", None)
    if not key or store is None:
        return None
    try:
        pid = store.get_focus(key)
    except Exception:  # noqa: BLE001
        return None
    return pid if isinstance(pid, str) and pid else None


def _free_upload_name(folder: Path, name: str) -> str:
    """`name`, or `stem-2.ext`, `stem-3.ext`… for the first one nothing holds (a dangling link holds its name too;
    `a.tar.gz` → `a-2.tar.gz`). With no free name, or a folder that cannot be asked, the upload is REFUSED: giving
    the name back replaced the file this exists to keep."""
    p = Path(name)
    stem, ext = p.stem, p.suffix
    if stem.lower().endswith(".tar") and len(stem) > 4:
        stem, ext = stem[:-4], stem[-4:] + ext
    for n in range(1, 1000):
        cand = name if n == 1 else str(p.with_name(f"{stem}-{n}{ext}"))
        try:
            target = folder / cand
            if not (target.exists() or target.is_symlink()):
                return cand
        except OSError:
            break
    raise HTTPException(status_code=409, detail="A file with that name is there and no free name was found. Rename the file and upload it again.")


#: a name is chosen and written under this: two uploads of one name each got `name-2` and one was lost
_UPLOAD_NAME_LOCK = asyncio.Lock()


def _transfer_name_ok(name) -> bool:
    """The ONE rule for a client-supplied file name or path on upload and download: a non-empty
    string with no control character (NUL, newline…) and no lone surrogate, no ``..``, not
    absolute, no ``.`` component and a last component that is a name (``.``, ``a/.`` and
    ``a/`` name no file)."""
    import unicodedata
    if not isinstance(name, str) or not name or name.startswith("/"):
        return False
    if any(unicodedata.category(ch) in ("Cc", "Cs") for ch in name):
        return False
    # `..` as a path component (either separator), never as two dots inside a name
    parts = name.replace("\\", "/").split("/")
    return "." not in parts and ".." not in parts and bool(parts[-1])


def _explicit_project_id(request) -> "str | None":
    """``?project_id=`` in its stored form, None when the call names none. An id that is not a
    plain project id (``../x``, ``/abs``) is a 400: it used to be dropped and the call went on
    unscoped."""
    _qp = getattr(request, "query_params", None)
    raw = _qp.get("project_id") if _qp else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    from ..tools.file_system import _safe_project_id
    pid = _safe_project_id(raw)
    if not pid:
        raise HTTPException(status_code=400, detail="Invalid project_id")
    return pid


def _project_exists(agent, pid: str) -> bool:
    """Whether ``pid`` names a project: the store's row, or with no store its folder."""
    ctx = getattr(agent, "context", None)
    store = getattr(ctx, "project_store", None)
    if store is None:
        root = getattr(ctx, "sandbox_dir", None)
        try:
            folder = Path(root) / "projects" / pid
            return root is not None and folder.is_dir() and not folder.is_symlink()
        except OSError:
            return False
    try:
        return bool(store.get_project(pid))
    except Exception:  # noqa: BLE001
        return False


#: §5AT r2 F1/F9: an upload has no request id. Uploads of ONE file by ONE caller inside this window are one
#: change: one kept version (what the file held before the first of them) and one change-log entry.
_UPLOAD_WINDOW_S = 600.0


def _keep_before_upload(agent, file_path: Path, caller: str = "owner"):
    """§5AT W-M3: ``(replaced, kept version ids)`` — the file an upload is about to replace, kept in the
    version store. Never raises. r2 F1: the version rule is `file_versions`' own (one version per file and
    request); the upload route has no request, so its scope is the CALLER for `_UPLOAD_WINDOW_S` — fifty
    uploads of one name spent the file's version slots and the content from before the first was gone."""
    try:
        if not os.path.lexists(file_path):
            return False, []
        from ..tools.file_versions import keep_previous
        kept, skipped = keep_previous([file_path], Path(agent.context.sandbox_dir),
                                      scope=f"upload:{caller}", window_s=_UPLOAD_WINDOW_S)
        if skipped:
            pretty_log("Upload", f"{file_path.name}: replaced, earlier version NOT kept ({'; '.join(skipped[:2])})",
                       level="WARNING", icon=Icons.WARN)
        return True, list(kept)
    except Exception:  # noqa: BLE001
        logger.warning("upload: earlier version not kept", exc_info=True)
        return True, []


def _record_upload_change(agent, file_path: Path, replaced: bool, kept) -> None:
    """§5AT W-M3: the owner's upload into ``projects/<id>/`` is a change of that project — one change-log
    entry naming the file (added, or changed with the kept version). It left no record at all: no change, no
    event. The entry's text is fixed words and the file's name, never a request's text. Never raises."""
    try:
        store = getattr(agent.context, "project_store", None)
        root = getattr(agent.context, "sandbox_dir", None)
        if store is None or root is None or not callable(getattr(store, "add_change", None)):
            return
        rel = file_path.relative_to(Path(root).resolve())
        if len(rel.parts) < 3 or rel.parts[0] != "projects":
            return
        pid, name = rel.parts[1], Path(*rel.parts[2:]).as_posix()
        proj = store.get_project(pid)
        # r2 F9: nor for an ARCHIVED project (put away: an upload there is no work on it)
        if not isinstance(proj, dict) or str(proj.get("status") or "").upper() in ("RELEASED", "ARCHIVED"):
            return
        # r2 F9: the same file uploaded again inside the window is the SAME change (fifty uploads of one
        # name wrote fifty entries) — the newest entry already names it. Uploads of different files are
        # one entry each (merging them needs a store call that edits an entry; there is none).
        try:
            last = (store.list_changes(pid, limit=1, kind="change") or [None])[0]
            if (isinstance(last, dict) and (last.get("meta") or {}).get("upload")
                    and name in (list(last.get("added") or []) + list(last.get("changed") or []))
                    and 0 <= time.time() - float(last.get("ts") or 0) < _UPLOAD_WINDOW_S):
                return
        except Exception:  # noqa: BLE001 — an unreadable log: record the upload
            pass
        store.add_change(pid, ask="(file upload)", added=[] if replaced else [name],
                         changed=[name] if replaced else [],
                         summary=(f"Uploaded {name}" + (f", replacing the file that was there (kept as "
                                                         f"{kept[0]})" if replaced and kept
                                                         else ", replacing the file that was there" if replaced
                                                         else "")),
                         meta={"upload": True})
    except Exception:  # noqa: BLE001
        logger.warning("upload: project change not recorded", exc_info=True)


@router.get("/api/upload", dependencies=[Security(verify_api_key)])
async def upload_place(request: Request):
    """§5BE: where an upload of the owner's in this conversation goes (``project``, "" for the root), and which of
    the ``?name=…`` files lie there now. The Slack bot asks before it sends a file again."""
    agent = get_agent(request)
    from ..tools.file_system import project_scoped_sandbox
    pid = _session_focus_pid(agent, request)
    pid = pid if pid and _project_exists(agent, pid) else None
    folder = project_scoped_sandbox(agent.context, explicit_project_id=pid)[0]

    def _there(name) -> bool:
        path = (folder / name).resolve()
        return _is_within(folder, path) and path.is_file()
    names = [n for n in request.query_params.getlist("name")[:100] if _transfer_name_ok(n)]
    return {"project": pid or "", "there": await asyncio.to_thread(lambda: [n for n in names if _there(n)])}


@router.post("/api/upload", dependencies=[Security(verify_api_key)])
async def upload_file(request: Request, file: UploadFile = File(...)):
    agent = get_agent(request)
    _refuse_during_a_load(agent)
    _qp = getattr(request, "query_params", None)
    # The name is judged first: nothing below (the project scope makes its folder) runs for a
    # refused one.
    if not _transfer_name_ok(file.filename):
        raise HTTPException(status_code=400, detail="Invalid filename")
    # When the uploading conversation focuses a project, land the upload in
    # its scoped dir so it joins the working set the model sees and the
    # (scoped) file_system can read it. ?project_id=<id> names it outright
    # (400 when unsafe, 404 when no such project: no folder is made for it);
    # otherwise the conversation named by ?session_id= / X-Ghost-Session
    # (§4SX B0: the focus is per conversation — no process-global fallback).
    from ..tools.file_system import project_scoped_sandbox
    _explicit_pid = _explicit_project_id(request)
    if _explicit_pid is not None and not _project_exists(agent, _explicit_pid):
        raise HTTPException(status_code=404, detail="project not found")
    if _explicit_pid is None:
        _focus = _session_focus_pid(agent, request)
        _explicit_pid = _focus if _focus and _project_exists(agent, _focus) else None
    _hdrs = getattr(request, "headers", None) or {}
    _member_upload = parse_requester_role(_hdrs.get("X-Ghost-Requester")) == "member"
    if _member_upload:
        # A member's attachment never overwrites the owner's files (R6, CRIT):
        # a fresh name at the sandbox ROOT, registered as a member file. No
        # project scope is built for it.
        import uuid as _uuid
        sandbox_dir = Path(agent.context.sandbox_dir)
        _safe = re.sub(r"[^\w.\-]", "_", Path(file.filename).name)[:120] or "upload"
        stored_name = f"mu_{_uuid.uuid4().hex[:8]}_{_safe}"
    else:
        sandbox_dir = project_scoped_sandbox(agent.context, explicit_project_id=_explicit_pid)[0]
        stored_name = file.filename
        # §4XY: `?on_conflict=rename` (the dashboard) keeps a file that is already there and
        # stores this one beside it as `name-2.ext`; without it an upload replaces, as before
        # §5BE: `?foreign=1` (the Slack bot): another person's file, handed on by the owner
    _rename = str((_qp.get("on_conflict") if _qp else None) or "").strip().lower() == "rename" and not _member_upload
    _foreign = str((_qp.get("foreign") if _qp else None) or "").strip() == "1"
    file_path = (sandbox_dir / stored_name).resolve()
    # ⚠ Containment is checked against the TRUE sandbox root, not against
    # `sandbox_dir`. `sandbox_dir` is DERIVED from the client-supplied
    # `?project_id=`, so checking the file against it validated an
    # already-escaped base and always passed — an absolute project id
    # replaced the root outright and `mkdir(parents=True)` then created the
    # directory. `project_scoped_sandbox` now refuses an unsafe id; this is
    # the second lock, because the caller of a scoping helper must never
    # have to trust that the scope it got back is inside the sandbox.
    _root = getattr(agent.context, "sandbox_dir", None)
    if _root is not None and not _is_within(Path(_root), file_path):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not _is_within(sandbox_dir, file_path):
        raise HTTPException(status_code=400, detail="Invalid filename")
    # §5AT W-M3: a probe writes nothing of the owner's — the one rule of every file writer
    # (`file_system.probe_write_refusal`): a probe's upload into an owner's project is refused
    # before the body is read (it replaced the owner's file). The root stays open to it.
    _probe_upload = _caller_kind(_hdrs) == _PROBE
    if _probe_upload:
        from ..tools.file_system import probe_write_refusal
        _wall = probe_write_refusal(sandbox_dir, file_path, getattr(agent.context, "project_store", None),
                                    probe=True)
        if _wall:
            raise HTTPException(status_code=403, detail=_wall)

    body = await _upload_source(file)

    # §4XY r2: a renamed upload is named AFTER the read (the long step) and written under the same lock: two
    # uploads of one name each got `name-2` and one was lost. The name is one nothing holds, so it is no link.
    async with _UPLOAD_NAME_LOCK:
        if _rename:
            stored_name = _free_upload_name(sandbox_dir, stored_name)
            file_path = (sandbox_dir / stored_name).resolve()
            if not _is_within(sandbox_dir, file_path):
                raise HTTPException(status_code=400, detail="Invalid filename")
        # §4XC r2: never `open(file_path, "wb")` by path — a link planted at the
        # name (or a parent swapped for one after the check above) sent the bytes
        # onto the host. The write is atomic and walked from the OUTER root with
        # O_NOFOLLOW at every folder; a link at the name is replaced, never followed.
        from ..utils.host_paths import write_into_sandbox
        # §5AT W-M3: an upload over a file that is there keeps the earlier version first, as every
        # other overwrite does (`file_versions`; never a reason to refuse the upload)
        _uploader = "probe" if _probe_upload else (f"member:{_member_id_of(request)}" if _member_upload else "owner")
        _replaced, _kept = await asyncio.to_thread(_keep_before_upload, agent, file_path, _uploader)
        try:
            await asyncio.to_thread(write_into_sandbox, sandbox_dir, file_path, body)
            from ..tools.file_versions import note_own_write
            await asyncio.to_thread(note_own_write, file_path, Path(agent.context.sandbox_dir),
                                    f"upload:{_uploader}")                     # §5AT r2 F1
        except (OSError, ValueError) as exc:
            if getattr(exc, "errno", None) in (errno.ENOSPC, errno.EDQUOT):
                raise HTTPException(status_code=507, detail="The disk is full: the file was not stored.") from exc
            raise HTTPException(status_code=400, detail="Invalid filename")
    if not _member_upload and not _probe_upload:
        from ..utils.provenance import note_outside_file, note_owner_upload
        if _foreign:
            await asyncio.to_thread(note_outside_file, file_path, "a message the owner forwarded")
        else:                                                  # §5BA: what is in it is the owner's own
            await asyncio.to_thread(note_owner_upload, Path(agent.context.sandbox_dir), file_path)
        await asyncio.to_thread(_record_upload_change, agent, file_path, _replaced, _kept)
    if _member_upload:
        try:
            agent._note_member_files({stored_name}, member=_member_id_of(request))   # §4QG: the uploader's own
        except Exception:  # noqa: BLE001
            pass
    return {"status": "success", "filename": stored_name}

@router.get("/api/download/{filename:path}", dependencies=[Security(verify_api_key)])
async def download_file(request: Request, filename: str):
    agent = get_agent(request)
    sandbox_dir = agent.context.sandbox_dir
    # A download on behalf of a MEMBER (the client says so, as on chat) may
    # fetch only images generated on members' turns (§4KJ R4) — any member's
    # (§4QH, operator 2026-10-21: a shared thread uses each other's renders;
    # the §4QG per-member rule was removed). The owner's files → 404.
    _hdrs = getattr(request, "headers", None) or {}
    _member = parse_requester_role(_hdrs.get("X-Ghost-Requester")) == "member"
    _mine = set()
    if _member:
        if callable(getattr(agent, "_member_files", None)):
            try:
                _mine = agent._member_files()   # loads the persisted store after a restart (R8)
            except Exception:  # noqa: BLE001
                _mine = set()
        if (not isinstance(_mine, set) or "/" in filename or "\\" in filename
                or filename not in _mine):           # exactly one member file's name (R8)
            raise HTTPException(status_code=404, detail="File not found")
    # The same name rule as /api/upload (no traversal, no control character), then containment.
    if not _transfer_name_ok(filename):
        raise HTTPException(status_code=404, detail="File not found")
    file_path = (sandbox_dir / filename).resolve()
    if _member and not _is_member_file(sandbox_dir, file_path, _mine):
        # the rule holds for the file that would be SERVED: a member file's name that is a
        # link to an owner's file resolves to the owner's file
        raise HTTPException(status_code=404, detail="File not found")
    # Fallback: when a project is active, artefact tools (image_generation,
    # execute-saved plots) write into <sandbox>/projects/<id>/, but the model
    # often emits a BARE link (`/api/download/plot.png`). If the bare path
    # isn't at the root, retry under the active project's scoped dir so the
    # link still resolves. Containment is re-checked below.
    # review 11-05 P-m7: the conversation's PROJECT first — a same-named file at the root (another conversation's,
    # or an old one) was served over the one this conversation's link means
    if ("/" not in filename
            and parse_requester_role(_hdrs.get("X-Ghost-Requester")) != "member"):   # never an owner project for a member (R9)
        # An explicit ?project_id=, else the named conversation's focus
        # (§4SX B0: no process-global project outside a request).
        pid = _explicit_project_id(request) or _session_focus_pid(agent, request)
        if isinstance(pid, str) and pid.strip():
            cand = (sandbox_dir / "projects" / pid.strip().lower() / filename).resolve()
            if _is_within(sandbox_dir, cand) and _path_exists(cand):
                file_path = cand
    # §4OE-5b: a reply streamed live carries the model's BARE link before the
    # reply-side repair (§4OE-5) ran on the record — resolve a bare basename to
    # the ONE file of that name in the sandbox (ambiguous or absent → 404).
    if (not _path_exists(file_path) and "/" not in filename and "\\" not in filename
            and parse_requester_role(_hdrs.get("X-Ghost-Requester")) != "member"):
        _uniq = unique_sandbox_file(sandbox_dir, filename)
        if _uniq is not None:
            pretty_log("Link Repaired", f"download route: {filename} → {os.path.relpath(_uniq, sandbox_dir)}",
                       level="WARNING", icon=Icons.WARN)
            file_path = _uniq
    if not _is_within(sandbox_dir, file_path) or not _path_exists(file_path) \
            or _in_browser_profile(sandbox_dir, file_path):
        raise HTTPException(status_code=404, detail="File not found")
    # §5AT r2 F10: built in a thread — the snapshot read (up to 16 MB, re-read with a short sleep while the
    # file moves) ran on the event loop and stalled every other request
    return await asyncio.to_thread(_pinned_file_response, sandbox_dir, file_path)


def _in_browser_profile(sandbox_dir, file_path: Path) -> bool:
    """§5BD: the browser's own folder (its logins), on a RESOLVED path, in any case of the letters."""
    try:
        top = file_path.relative_to(Path(sandbox_dir).resolve()).parts[:1]
    except ValueError:
        return False
    return bool(top) and top[0].lower() == ".browser_profile"


def _path_exists(path: Path) -> bool:
    """`Path.exists()` that answers False for a name the filesystem cannot hold (ENAMETOOLONG
    raises there)."""
    try:
        return path.exists()
    except (OSError, ValueError):
        return False


def _is_member_file(sandbox_dir, file_path: Path, member_files: set) -> bool:
    """The member-file rule on a RESOLVED path: a file directly in the sandbox root whose own
    name is a member file's."""
    try:
        return (file_path.parent == Path(sandbox_dir).resolve()
                and file_path.name in member_files
                and os.lstat(file_path).st_nlink == 1)       # a second name for an owner's file is not a member's file
    except OSError:
        return False


#: a download up to this size is read whole before the first byte is sent (§5AT)
_DOWNLOAD_SNAPSHOT_MAX = 16 * 1024 * 1024


def _stable_read(fd: int, tries: int = 4):
    """The whole content of ``fd`` as it stood at ONE moment: read, and read again while the file's size or
    mtime moved during the read (an in-place rewrite truncates first). None when it never held still or
    outgrew the snapshot limit — the caller streams it."""
    for _ in range(tries):
        st0 = os.fstat(fd)
        if st0.st_size > _DOWNLOAD_SNAPSHOT_MAX:
            return None
        os.lseek(fd, 0, os.SEEK_SET)
        buf = bytearray()
        while len(buf) <= _DOWNLOAD_SNAPSHOT_MAX:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            buf += b
        st1 = os.fstat(fd)
        if ((st0.st_size, st0.st_mtime_ns) == (st1.st_size, st1.st_mtime_ns) and len(buf) == st1.st_size):
            return bytes(buf)
        time.sleep(0.02)
    os.lseek(fd, 0, os.SEEK_SET)
    return None


def _pinned_file_response(sandbox_dir, file_path: Path):
    """§4XC r2: serve a sandbox file from an fd opened through the pinned walk
    from the OUTER root (O_NOFOLLOW at every folder, a regular file only, a
    FIFO cannot wedge the open) — `FileResponse(path)` re-opened the path
    after the check, so a parent swapped for a link in between served a host
    file. The fd is streamed and closed when the send ends (or never starts)."""
    import mimetypes as _mt
    from urllib.parse import quote as _quote
    from starlette.background import BackgroundTask
    from ..utils.host_paths import open_regular_in_sandbox
    try:
        fd = open_regular_in_sandbox(sandbox_dir, file_path)
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="File not found")
    holder = {"fd": fd}

    def _close():
        f = holder.pop("fd", None)
        if f is not None:
            try:
                os.close(f)
            except OSError:
                pass

    try:
        size = os.fstat(fd).st_size
    except OSError:
        _close()
        raise HTTPException(status_code=404, detail="File not found")
    # §5AT (sweep m8): a file an edit rewrites in place while it is being sent came out SHORT of
    # the content-length already sent (a broken transfer). A file that fits in memory is read
    # whole first, and read again when its stamp moved during the read: the length sent is the
    # length of the bytes sent. A bigger file is streamed as before.
    body = None
    if size <= _DOWNLOAD_SNAPSHOT_MAX:
        try:
            body = _stable_read(fd)
        except OSError:
            _close()
            raise HTTPException(status_code=404, detail="File not found")
        if body is not None:
            size = len(body)
            _close()
        else:
            try:
                size = os.fstat(fd).st_size
            except OSError:
                _close()
                raise HTTPException(status_code=404, detail="File not found")

    def _chunks():
        if body is not None:
            for i in range(0, len(body), 1 << 16):
                yield body[i:i + (1 << 16)]
            return
        left = size                          # never more than the content-length sent
        try:
            while left > 0:
                f = holder.get("fd")
                if f is None:
                    return
                b = os.read(f, min(1 << 16, left))
                if not b:
                    return
                left -= len(b)
                yield b
        finally:
            _close()

    name = file_path.name
    media = _mt.guess_type(name)[0] or "application/octet-stream"
    if _quote(name) != name:
        disp = f"attachment; filename*=utf-8''{_quote(name)}"
    else:
        disp = f'attachment; filename="{name}"'
    resp = StreamingResponse(_chunks(), media_type=media,
                             headers={"content-disposition": disp, "content-length": str(size)},
                             background=BackgroundTask(_close))
    resp.path = str(file_path)              # as FileResponse had it: the file served (opened pinned AT this path)
    return resp


def unique_sandbox_file(sandbox_dir: Path, name: str):
    """§4OE-5b: the one regular file named ``name`` anywhere under the sandbox
    (hidden dirs skipped), or None when there is none or more than one — the
    reply-side repair's uniqueness rule, applied at the route."""
    import glob as _glob
    try:
        base = os.path.basename(str(name or "").strip())
        if not base or base.startswith("."):
            return None
        root = Path(sandbox_dir).resolve()
        found = []
        from ..utils.host_paths import rglob_in_sandbox   # §4XC r2 D: listed pinned (no host names)
        for m in rglob_in_sandbox(root, root, _glob.escape(base)):
            if any(part.startswith(".") for part in m.relative_to(root).parts[:-1]):
                continue
            if m.is_file() and _is_within(root, m.resolve()):
                found.append(m.resolve())
                if len(found) > 1:
                    return None
        return found[0] if len(found) == 1 else None
    except Exception:  # noqa: BLE001
        return None

class _BookedStreamingResponse(StreamingResponse):
    """A streaming response that releases its main-node booking in a
    `finally` around the WHOLE send — including the case where the client is
    already gone when the response starts, so the body generator (and its
    own `finally`) never runs. Without this a pre-iteration disconnect left
    `foreground_tasks` at 1 and parked the biological scheduler as "user
    active" forever (R3 review). `release` must be idempotent
    (`AsyncExitStack.aclose` is). ``sending(True / False)`` is told around every
    send (§5AU r3): a client that takes nothing keeps one send waiting."""

    def __init__(self, *args, release=None, sending=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._release = release
        self._sending = sending

    async def __call__(self, scope, receive, send):
        async def _told(message):
            self._sending(True)
            try:
                await send(message)
            finally:
                self._sending(False)
        try:
            await super().__call__(scope, receive, _told if self._sending is not None else send)
        finally:
            try:
                # §5AU: a client that leaves during a send leaves the body generator
                # suspended at its yield, and only the cyclic collector closed it: until
                # then the turn stayed registered, with no row and nothing stored
                await self.body_iterator.aclose()
            except Exception:  # noqa: BLE001 — never break the close
                _log_internal_error("closing a streamed reply")
            finally:
                if self._release is not None:
                    await self._release()


@router.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"], dependencies=[Security(verify_api_key)])
async def catch_all(request: Request, path: str):
    agent = get_agent(request)
    url = f"/{path}"
    # this API's own key and the hop-by-hop headers never go upstream (§4GI)
    headers = _forwardable_headers(request.headers)

    # Sniff whether this is a streaming/SSE request so we can set the right
    # response media type AND disable buffering on intermediate proxies.
    # Without `X-Accel-Buffering: no`, nginx (and any sane reverse proxy)
    # will buffer SSE chunks — the client sees the stream arrive in one
    # batch at the end instead of in real time.
    body_says_stream = False
    try:
        # Best-effort peek at the JSON body. The body has not been read yet
        # because we forward `request.stream()` straight to the upstream
        # client below; once we call `await request.body()` here the stream
        # is exhausted, so we re-feed it to httpx via `content=...`.
        if request.method in ("POST", "PUT") and "json" in request.headers.get("content-type", "").lower():
            raw = await request.body()
            if raw:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict) and parsed.get("stream") is True:
                        body_says_stream = True
                except (json.JSONDecodeError, ValueError):
                    pass
            forward_content = raw
        else:
            forward_content = request.stream()
    except Exception:
        forward_content = request.stream()

    # Booked against the main node like a streamed turn (in-flight counted,
    # `foreground_tasks` held) for the WHOLE life of the proxied stream: the
    # booking is entered here and released by the generator's `finally`, or
    # right here when the upstream send fails.
    _llm = agent.context.llm_client
    _booking = _contextlib.AsyncExitStack()
    await _booking.enter_async_context(_main_node_request(_llm, hold_lock=False))
    try:
        req = _llm.http_client.build_request(
            request.method, url, headers=headers, content=forward_content
        )
        r = await _llm.http_client.send(req, stream=True)

        upstream_ct = r.headers.get("content-type", "") or ""
        is_event_stream = "text/event-stream" in upstream_ct.lower() or body_says_stream

        async def stream_generator():
            try:
                async for chunk in r.aiter_bytes():
                    yield chunk
            finally:
                try:
                    await r.aclose()
                finally:
                    await _booking.aclose()

        response_headers = {}
        if is_event_stream:
            # Tell nginx / any reverse proxy NOT to buffer this response.
            response_headers["X-Accel-Buffering"] = "no"
            response_headers["Cache-Control"] = "no-cache"

        return _BookedStreamingResponse(
            stream_generator(),
            status_code=r.status_code,
            media_type=("text/event-stream" if is_event_stream else upstream_ct or None),
            headers=response_headers,
            release=_booking.aclose,
        )
    except Exception as e:
        await _booking.aclose()
        pretty_log("Proxy Failed", f"{request.method} /{_log_safe(path)}: {type(e).__name__}: {_log_safe(e, 300)}",
                   icon=Icons.FAIL, level="ERROR")
        return JSONResponse({"error": f"Proxy Error: {e}"}, 502)
    except BaseException:
        # ⚠ `except Exception` IS NOT THE WHOLE EXIT SET HERE (§4GJ round 4).
        # This app raises a BaseException through the RECEIVE channel on
        # purpose: `api/body_limit.BodyTooLarge` is a BaseException so it
        # sails past FastAPI's and these handlers' own `except Exception`
        # and reaches the middleware as a 413. The `forward_content =
        # request.stream()` branch reads the body from inside httpx, so that
        # exception is thrown right here — past the release above, leaving
        # `foreground_tasks` at 1 and the in-flight slot booked for a
        # request that no longer exists. It only ever self-healed when the
        # abandoned async generator was finalised; with anything holding the
        # traceback (a logger, a debugger, an `except` frame) the counter
        # stays at 1 and the biological tick never runs again (confirmed).
        # Release and re-raise: the exception's whole point is to travel.
        await _booking.aclose()
        raise
