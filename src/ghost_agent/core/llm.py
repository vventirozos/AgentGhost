import json
import asyncio
import time
import logging
import copy
import os
import re
import contextlib
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import partial
from typing import List, Dict, Any, Optional
from ..utils.egress_guard import async_client as _egress_async_client   # §4XC: hook sees every request (uvloop-proof)
import httpx
from ..utils.logging import Icons, pretty_log, request_id_context
from ..utils.helpers import get_utc_timestamp, env_positive
from ..utils.aio import parked, wait_for as _wait_for_cancel_safe
from .server_wait import ServerWait, event_as_error, let_go, read_frame, sse_lines

logger = logging.getLogger("GhostAgent")

# --- Upstream streaming idle timeouts ---------------------------------------
# The per-chunk read is guarded so a genuinely hung upstream can't hold the
# event-loop slot forever (keeping foreground_tasks > 0 parks the biological
# watchdog). But the FIRST token of a turn can be legitimately slow: the
# upstream must prefill (prompt-eval) the whole context before emitting any
# bytes, and on a large context (e.g. 120k tokens) or a loaded/CPU node that
# prefill routinely exceeds the old flat 30s — with ZERO bytes during it —
# which tripped a false "stall" and forced a wasteful full re-prefill retry.
# So we split the budget: a generous time-to-FIRST-byte (covers prefill) and
# a tighter inter-token gap (catches a real mid-stream hang). Both env-tunable
# for slow/fast deployments. The httpx client timeout (1200s) bounds the whole
# request above these.
# Embeddings are a single forward pass over short text — seconds, not
# minutes. Unbounded, this call blocks every main completion behind it.
# How long to sit on a failed capacity probe before trying the node again.
_NODE_CAP_RETRY_S = env_positive("GHOST_NODE_CAP_RETRY_S", 300.0)
#: background calls on the main server at once (`_bg_queue_sem`)
_BG_CALLS_AT_ONCE = 3
# The image pool's whole-request ceiling. The node derives its queue wait from
# THIS number (img_gen_server.CLIENT_TIMEOUT_S must equal it):
#   busy-wait 780 s + render limit 750 s + 30 s margin = 1560 s.
# §4VJ (2026-11-23): 1200 → 1560 for 1152×768 renders (edit measured 375 s).
IMAGE_NODE_TIMEOUT_S = 1560.0
_EMBEDDINGS_TIMEOUT_S = env_positive("GHOST_EMBEDDINGS_TIMEOUT", 120.0)
_STREAM_FIRST_BYTE_TIMEOUT = env_positive("GHOST_STREAM_FIRST_BYTE_TIMEOUT", 180.0)
_STREAM_IDLE_TIMEOUT = env_positive("GHOST_STREAM_IDLE_TIMEOUT", 60.0)
# How long we will spend reading the BODY of a >=400 response before giving up
# on it. The body is only used to make an error message better; the stream is
# already doomed. Unbounded (the pre-R7 shape) it inherited the client's 1200s
# default, so a wedged upstream that returns headers-then-nothing parked the
# turn for twenty minutes on the error path (§4BV R7).
_STREAM_ERROR_BODY_TIMEOUT = env_positive(
    "GHOST_STREAM_ERROR_BODY_TIMEOUT", 15.0)


def _bg_during_image_wait_enabled() -> bool:
    """GHOST_BG_DURING_IMAGE_WAIT (default on): may a parked background LLM
    call run while the foreground request is blocked on the image node?"""
    return os.getenv("GHOST_BG_DURING_IMAGE_WAIT", "1").strip().lower() not in (
        "0", "false", "no", "off")


# Ceiling for a `route()` call. It was awaited on the user's CRITICAL PATH
# (query expansion ran before the memory bus hydrated — removed in §4NQ) and
# a route() fallback is free, so it must fail fast.
#
# Sizing (measured 2026-07-12 on the live Gemma-4-E4B worker, an M4 Mini):
# a WARM query-expansion call is ~2.3s uncontended. Two earlier causes are now
# handled elsewhere: COLD START (co-restart) by `warm_up_workers()` at boot, and
# a re-cooling network path by `keepalive_workers()`. What's LEFT is SLOT
# CONTENTION: the worker runs a small `-np` (measured -np 2 — 4 concurrent calls
# returned [2.7, 2.8, 5.3, 5.3]s), so a route() call that queues behind one other
# worker call (query expansion + classifiers/gates fire together at request
# start/finalize) lands at ~5.3s — just over a 5s ceiling, producing the residual
# `Nova: ReadTimeout` lines even on the LAN. 8s absorbed ONE queued call, but a
# call that queues behind TWO (verify fired mid-request alongside the
# start/finalize burst) still died at exactly 8.0s — observed live 2026-07-14:
#     +37.7s  worker compute      verify → Worker Node (Nova)
#     +45.7s  worker node failed  Nova: ReadTimeout — trying next
# 12s clears that double-queued case (~2×5.3s) while still failing fast on a
# genuinely sick node (the circuit breaker trips after 3 strikes). The real fix
# is more worker slots (operator: bump nova's -np); this is the margin that
# keeps the value flowing until then. Losing the expansion only costs a
# slightly cruder retrieval query, never correctness.
# When a POOL call falls back to the main model, the main model gets THIS
# budget — not the caller's node-sized one (too short for a 35B) and not
# httpx's 1200s default (an unbounded foreground occupation). Overridable for
# the rare operator who runs a much slower main model.
def _main_fallback_timeout_s() -> float:
    """Budget for a pool call that has fallen back to the MAIN model.

    ⚠ Clamped, and not merely parsed. `GHOST_MAIN_FALLBACK_TIMEOUT=0` made
    `max(timeout, 0.0)` return the CALLER's node-sized budget — a 6s route
    timeout on the 35B, i.e. the exact 2026-07-11 failure this bound exists
    to prevent. And "<=0 disables" is this codebase's convention elsewhere
    (GHOST_WORKER_KEEPALIVE_S), so the obvious operator reading produced the
    worst outcome (R2 lens A)."""
    raw = os.environ.get("GHOST_MAIN_FALLBACK_TIMEOUT")
    try:
        val = float(raw) if raw not in (None, "") else 300.0
    except (TypeError, ValueError):
        return 300.0
    return val if val > 0 else 300.0


_MAIN_FALLBACK_TIMEOUT_S = _main_fallback_timeout_s()

_ROUTE_TIMEOUT_S = 12.0
#: §4KW: the client timeout under a route() deadline enforced by cancellation —
#: reached only by a node that is genuinely stuck, never by our impatience.
_ROUTE_CLIENT_TIMEOUT_S = 60.0
#: §4KW (second review): a routed request that held a node's permit ALONE
#: this long without an answer when route()'s deadline passed is charged to
#: the node — a routing call is ≤128 tokens, ~0.5 s uncontended.
_ROUTE_HUNG_SILENCE_S = 6.0
#: After cancelling a routed call at its deadline, how long route() waits for
#: the cancellation to land (or a last-moment answer) before returning.
_ROUTE_CANCEL_GRACE_S = 1.0


#: §4MX r1: consecutive keepalive misses excused as "busy" before a node is
#: reported down anyway.
_KEEPALIVE_BUSY_FAILS = 5


class OffMainNodeUnavailable(Exception):
    """Every off-main node for this call failed AND the caller forbade the
    main-model fallback (``off_main_only=True``).

    Raised instead of silently re-running the request on the foreground model
    — see `route()`, whose whole purpose is to keep small sub-tasks OFF the
    single main inference slot.
    """

    #: §4MX: True when every node tried was only SATURATED (our own permit
    #: gate refused; no node was asked). Busy is not down — a caller with
    #: nothing to gain from re-asking the same box can stop here.
    saturated = False
    #: §4UZ: True when a WORKER node tried for this call ran into the call's
    #: time limit (an httpx timeout) — the one failure that says "the request
    #: was too large for the time", which the distill wave learns from. A
    #: refused permit, a reset connection or a 5xx leave it False.
    timed_out = False


def _disable_thinking(node_payload: Dict[str, Any]) -> None:
    """Turn OFF chain-of-thought for a WORKER-routed call (2026-07-11).

    §4ZR: the worker leg itself now calls ``model_profile.set_worker_thinking``
    (the same switch, unless the node's profile names a level for the job);
    this stays for `write_continuation` and as the record of the measurement.

    Worker-pool work is mechanical by definition — rewrite a query, classify a
    task into one word, extract JSON, summarise. Hidden reasoning buys nothing
    and costs everything.

    MEASURED on the live worker (Gemma 4 E4B, a reasoning model with thinking
    ON by default) for the exact query-expansion call ``route`` makes:

        as sent before this fix : 7.0s, 128/128 tokens, 472 chars of hidden
                                  reasoning, and **content == ""**
        enable_thinking=False   : 0.5s, 5 tokens, correct answer

    i.e. the model burned its ENTIRE token budget thinking, returned an EMPTY
    answer, and the caller fell back to its legacy path anyway — so the offload
    was adding ~13.7s to the front of every user request (measured in prod: the
    worker call fires at +0.01s and the memory bus doesn't hydrate until
    +13.8s) in exchange for NOTHING, and periodically tripped the 15s timeout
    (`Nova: ReadTimeout`). A 14x latency regression that also didn't work.

    Applied to ``node_payload`` (a copy), so a fallback to the main model keeps
    the caller's original payload untouched. ``setdefault`` semantics: an
    explicit caller preference always wins. NOTE: ``reasoning_effort="none"``
    was also measured and does NOT suppress thinking on this template — only
    the chat-template kwarg does.
    """
    _mp.set_no_think(node_payload)      # §4VM: the agent's switch; the send words it for the node's model


#: §4QZ: probe arm → the chat template's `reasoning_effort` (Qwen3.8-27B:
#: xhigh / medium / low; a template without the variable ignores it, so the
#: 35B is unaffected). Probes only: production keeps the server's default.
EFFORT_ARMS = {"effort_low": "low", "effort_medium": "medium", "effort_high": "high", "effort_xhigh": "xhigh"}



def _call_priority(is_background: bool, own: bool) -> str:
    """§5BI: how Splash should order a call: background work last; the ``own`` calls of a turn a person waits for (its
    steps, its report) first; everything between — a helper, a check, a look that turn waits for, and the turns no
    person sent — "normal". A turn and its helpers rarely want a place at once; when several turns run, the reply
    somebody reads goes before another turn's helpers, and a helper never stands behind background work."""
    if is_background:
        return _engine.BACKGROUND
    return _engine.FOREGROUND if own and not _nobody_waits_for_it() else _engine.NORMAL


def with_probe_effort(payload: Dict[str, Any]) -> Dict[str, Any]:
    """The payload for the MAIN server: unchanged (the same object) unless
    this request is a probe on an effort arm, then a copy whose
    `chat_template_kwargs` carry that `reasoning_effort` — `setdefault`, so a
    caller's own kwargs win, and a thinking-off turn stays thinking-off."""
    try:
        from ..utils.logging import prompt_arm
        from .effort import parse_override
        level = parse_override(EFFORT_ARMS.get(prompt_arm()))      # §4YK: one name per level of the main model
    except Exception:  # noqa: BLE001
        level = None
    if not level or not isinstance(payload, dict):
        return payload
    kw = payload.get("chat_template_kwargs")
    kw = dict(kw) if isinstance(kw, dict) else {}
    kw.setdefault(_mp.EFFORT_KEY, level)
    return {**payload, "chat_template_kwargs": kw}


def compute_tor_proxy(url: str, tor_proxy: Optional[str]) -> Optional[str]:
    """Decide whether traffic to ``url`` must egress via Tor.

    Returns the socks5h-normalised proxy URL for public destinations, or
    ``None`` when ``url`` is local/LAN infrastructure reached directly.

    The decision is ``utils.egress_guard.host_is_local`` — the ONE
    classifier (§4XC): IP literals inside the local nets (loopback, RFC1918,
    the tailnet's 100.64/10, link-local, ULA), ``localhost``, a bare dotless
    name (``nova``) and names listed in ``GHOST_LAN_HOSTS`` go direct;
    everything else — number-only hosts (``http://134744072/`` is 8.8.8.8 to
    the resolver), 6to4/Teredo/NAT64 wrappers of a public address, every
    dotted name incl. ``.lan``/``.local`` — goes through Tor. Before §4XC
    this function kept its own copy and sent the first three DIRECT. A
    LAN-looking dotted name is logged once with the fix (use its IP).
    """
    if not tor_proxy:
        return None
    from ..utils.egress_guard import host_is_local, note_lan_name, socks5h, url_host
    host = url_host(url)
    if host and host_is_local(host):
        return None
    note_lan_name(host)
    return socks5h(tor_proxy)


def _fleet_key_headers(url: str, node_api_key: Optional[str]):
    """The fleet-key header for an image node, or None. §4XC r2: the key goes only
    where `egress_guard.credential_refusal` allows (a local IP, localhost, a listed
    bare name) — never through Tor over plain http, never to an unlisted name. A
    refused node is sent no key (it answers 401: fail closed), said once at WARNING."""
    if not node_api_key:
        return None
    from ..utils.egress_guard import credential_refusal
    refused = credential_refusal(url)
    if refused:
        logger.warning("image node: %s", refused)
        return None
    return {"X-Ghost-Key": node_api_key}


class BackgroundDeferred(RuntimeError):
    """§4MS: a background main-slot call that waited its whole park while a
    USER request stayed active. It used to run anyway, inside the user's
    turn (44 of 105 parks; one owner call took 500 s instead of ~30 s).
    The caller gets this instead and its job retries in a later window."""


class SummaryNotWritten(RuntimeError):
    """§5AZ r2: the model did not write the diary or the workspace summary (any failure, an empty answer
    included) and an earlier text stands: it is kept, and the idle job tries again soon."""


class LaneDeferred(BackgroundDeferred):
    """§4OT r4: a deferred verdict's main call gave up waiting behind ANOTHER
    verdict (the one-at-a-time lane), not behind a live request."""


class NodeSaturated(Exception):
    """We could not get a permit for this node before the deadline.

    ⚠ THIS IS NOT A NODE FAULT AND MUST NEVER REACH THE CIRCUIT BREAKER. The
    request never left this process — the node was not asked and cannot have
    failed. Before the per-node gate existed the same over-subscription showed
    up as a ReadTimeout from llama-server's queue, which `_is_node_fault()`
    (correctly, for what it could see) counted as illness: our own fan-out
    ejected a healthy node for 60s. Moving the wait from the server's queue
    into our own gate is what makes the distinction PROVABLE rather than
    heuristic — the difference between "we never asked" and "it did not
    answer".
    """


class PictureRefused(Exception):
    """§5BG: the vision node answered a 4xx: it is up, and refused THIS request (a damaged picture, one over its limits).
    The text is the node's own reason. It was reported as "offline", and the reason stayed in the log."""


def _refusal_reason(exc) -> str:
    """The node's own words in a 4xx answer that a second try repeats, else "" (401/403/404: the node is set up wrong;
    408/425/429: come again later)."""
    if not isinstance(exc, httpx.HTTPStatusError):
        return ""
    code = exc.response.status_code
    if not 400 <= code < 500 or code in (401, 403, 404, 408, 425, 429):
        return ""
    try:
        body = exc.response.json()
        err = body.get("error", body)
        text = err.get("message") if isinstance(err, dict) else err
    except Exception:  # noqa: BLE001 — not JSON: the body as it is
        text = ""
    try:
        text = text or exc.response.text
    except Exception:  # noqa: BLE001
        text = ""
    return f"HTTP {code}: " + (" ".join(str(text or "").split())[:300] or "no reason given")


#: §5BA: the longest a call of a batch waits in the line of a chat node (the image node's own bound)
QUEUE_WAIT_MAX_S = 780.0
#: …and what it leaves of the request for its own answer
_QUEUE_LEAVES_S = 60.0


def queue_wait_s(per_round: float, ahead: int, cap: int) -> float:
    """§5BA: how long a call may wait for its turn with ``ahead`` calls already waiting on a node that serves ``cap`` at
    once: one ``per_round`` (the longest one answer may take) for each round in front of it, at most `QUEUE_WAIT_MAX_S`
    and never past what this request has left. 17 pictures at 3 a time: six were dropped after a fixed 90 s although
    the line was moving."""
    wait = min(QUEUE_WAIT_MAX_S, per_round * (1 + max(0, ahead) // max(1, cap)))
    try:
        from ..tools.image_gen import _request_time_left
        left = _request_time_left()
    except Exception:  # noqa: BLE001 — no deadline known
        left = None
    if left is not None:
        wait = min(wait, float(left) - _QUEUE_LEAVES_S)
    return max(_MIN_ACQUIRE, wait)


#: §5BA: how often a call that stands back looks whether it is its turn
_STAND_BACK_LOOK_S = 0.25


def _nobody_waits_for_it() -> bool:
    """§5BA: is this call made for a turn no person sent (a project task, a scheduled run, a sub-agent, a job's
    follow-up, a test)? Such a call lets the calls of live turns go first."""
    try:
        from ..utils.logging import request_origin_label
        return request_origin_label() not in ("owner", "member")
    except Exception:  # noqa: BLE001
        return False


def _err_text(exc) -> str:
    """A non-empty description of an exception, always.

    ⚠ `str(e)` is the EMPTY STRING for httpx's entire timeout family —
    ReadTimeout, ConnectTimeout, PoolTimeout, WriteTimeout — and for
    ReadError/WriteError/RemoteProtocolError/ProxyError. Those are precisely
    the failures a node or the main model produces under load, so the
    operator-visible line degraded to "Upstream Failed: Failed after 2
    attempts: " with no cause at all, and the image path handed the MODEL a
    blank diagnosis to reason about. This module already knew the answer in
    two places (`str(e) or repr(e)` and `_node_error_detail`); the fix had
    been applied at 1 of 11 sites (LLM review 2026-08-18, two lenses)."""
    try:
        text = str(exc)
    except Exception:  # noqa: BLE001 — a __str__ that raises is still a fault
        text = ""
    return text or f"{type(exc).__name__} (no message)"


# Floor for the per-node permit wait. A caller-supplied budget below this
# is treated as this — see the `_slot_wait` comment in `_do_chat_completion`
# for why a 0 here is indistinguishable from "no gate at all".
_MIN_SLOT_WAIT = 5.0

# Reserved out of the pool budget so a caller cannot spend everything queueing
# and then POST with nothing left. Spending a scarce node permit on a request
# that provably cannot finish is worse than never asking for it.
_MIN_HTTP_FLOOR = 3.0

# A permit request is never made for less than this. Zero is not a fast path:
# `asyncio.wait_for(sem.acquire(), 0.0)` rejects even a completely FREE
# semaphore, so a 0 budget means "never ask this node" (R6).
_MIN_ACQUIRE = 0.05

# Sentinel: the caller's total is spent, so no request can complete. Distinct
# from `None`, which means "the caller named no timeout, do not clip".
_BUDGET_BLOWN = object()

# The smallest budget worth giving the 35B on a last-resort fallback. Below
# this a main call is a guaranteed ReadTimeout (2026-07-11), so a caller's
# remaining total is honoured only down to here.
_MAIN_FALLBACK_MIN_S = 60.0


# Canonical definition lives in utils.helpers so the timeout constants in
# agent.py / build_gates.py / verifier.py can share it — R4 lens A found
# THREE of them reproducing both traps this guard exists to close, two of
# them written in the very round that introduced the guard.
_env_positive = env_positive


def _is_node_fault(exc) -> bool:
    """True if ``exc`` indicates the NODE itself is unhealthy (→ count it
    toward the circuit breaker), False for a caller-fault that would repeat
    identically on any node — an HTTP 4xx (bad/oversized payload, unknown
    model). Counting 4xx as node failures trips the breaker on a perfectly
    HEALTHY node for a deterministic caller bug (e.g. a verify payload
    exceeding Nova's n_ctx), taking the node out of rotation for 60s and
    forcing every routed call onto the main slot. Timeouts / connection
    errors / 5xx stay node faults.

    ⚠ AND SATURATION IS OURS, NOT THE NODE'S (2026-08-11). `NodeSaturated`
    means we never sent the request — no permit was free within the wait
    budget. A node cannot fail a request it was never asked. This is the
    second half of the req-0fb69c5f defect: before the per-node gate, that
    same over-subscription arrived as a ReadTimeout from llama-server's own
    queue, which is indistinguishable from real slowness, so our fan-out
    ejected a healthy Nova for 60s. The gate does not merely prevent the
    flood — it relocates the wait to a place where the cause is KNOWN."""
    if isinstance(exc, NodeSaturated):
        return False
    # §4KW (review): our own client closed at shutdown is not the node's
    # illness (3 breaker OPEN lines in the log were shutdown artifacts).
    if isinstance(exc, RuntimeError) and "client has been closed" in str(exc):
        return False
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    if isinstance(code, int) and 400 <= code < 500:
        return False
    return True


def _charge_node_fault(client, node, exc, task_label) -> bool:
    """Should this failure count toward ``node``'s circuit breaker?

    `_is_node_fault` decides the class (not a 4xx, not our saturation); a
    warm-up never counts. §4KW (review): neither does a KEEPALIVE ping that
    failed while OUR OWN gated jobs held every slot of that node — pings
    bypass the permit gate, so a one-token ping waited in llama-server's
    queue behind our critic verdicts and timed out at 30 s. Two live breaker
    trips (09-20 14:24, 09-30 14:33) were three such pings, 150 s apart, and
    nothing else. With a free slot a ping is answered in well under a second,
    so a ping that times out then is still charged."""
    if task_label == "warmup" or not _is_node_fault(exc):
        return False
    if (isinstance(exc, httpx.ReadTimeout) and _engine.is_splash()
            and _same_server((node or {}).get("url") or "", getattr(client, "upstream_url", ""))):
        # §5BI: Splash holds a call back for one that goes first — a late answer is its order, not an illness, and
        # three of them would take the main server's helpers away from the owner's request for a minute
        return False
    if task_label == "keepalive" and _ping_excused(client, (node or {}).get("url") or ""):
        return False
    return True


def _ping_excused(client, url: str) -> bool:
    """A keepalive miss on a node whose EVERY slot our own gated jobs hold.
    Only with a KNOWN capacity (review): an unprobed node with one of our
    jobs may well have a free slot for the ping. One rule for the breaker and
    the "stopped answering" log (§4MX r3: the log excused ≥1 job while the
    breaker charged the miss, so the breaker could open with no log line)."""
    try:
        held = len((getattr(client, "_node_run_tasks", None) or {}).get(url) or {})
        cap = client._known_slots(url)
        return bool(held and cap is not None and held >= cap)
    except Exception:  # noqa: BLE001 — attribution never raises
        return False


def _node_error_detail(exc) -> str:
    """One-line diagnosis for a node-failure log. For an HTTPStatusError the
    bare class name hides the actual cause (a 400 'unsupported image format'
    reads identically to a 500 crash), so include the status code and a
    bounded body snippet; every other exception keeps its class name."""
    if isinstance(exc, NodeSaturated):
        # Do not let this read as node illness in the log either — the node was
        # never contacted. Names the cause so an operator sees over-subscription
        # rather than hunting a node that is fine.
        return f"SATURATED — {exc} (node not contacted; not a node fault)"
    if isinstance(exc, httpx.HTTPStatusError):
        detail = f"HTTP {exc.response.status_code}"
        try:
            body = " ".join((exc.response.text or "").split())[:160]
        except Exception:
            body = ""
        return f"{detail} — {body}" if body else detail
    return type(exc).__name__


# ── §4QG: which image-node failures are worth a second POST ────────────────
# The image node runs ONE sd-cli render at a time on the only GPU. It now
# answers distinct codes (ImgGen/server.py, §4QG): 504 = its own hard render
# limit, 507 = out of memory, 422/400 = a reference it cannot use, 500 with
# "do not retry" = e.g. a model file that failed to load (node marked not
# ready), 503 "GPU busy" = queued past its busy-wait, any other 503 = warming
# up. Re-posting the deterministic ones re-ran the same failure: one stuck
# edit held the GPU ~45 min (3 × the old 900 s limit) and booked 3 breaker
# faults. The text patterns also cover a node that predates §4QG (all 500s).
_IMAGE_DETERMINISTIC_RE = re.compile(
    r"do not retry|timed out|out of (?:gpu )?memory|cannot make enough memory|"
    r"preflight failed|could not load (?:its model|the reference)|"
    r"load image from .* failed", re.I)


def _image_node_failure_kind(exc) -> str:
    """'busy' | 'warmup' | 'deterministic' | 'transient' for one failed POST.

    busy          503 "GPU busy": the node is HEALTHY and serving someone
                  else — not a breaker fault, and not re-posted (each re-post
                  would queue another full busy-wait, ~3 × 851 s before §4QG).
    warmup        any other 503: the preflight is (re)running → backoff retry.
    deterministic 4xx, 504, 507, or a 500 whose body says it would repeat.
    transient     everything else a node fault covers (connect error, a 5xx
                  of unknown cause) → retried as before.
    A read timeout is reported 'deterministic' too: the node is still
    rendering THIS job, a re-post would queue a twin behind it (§4KD)."""
    if isinstance(exc, httpx.TimeoutException) and not isinstance(
            exc, (httpx.ConnectTimeout, httpx.PoolTimeout)):
        return "deterministic"
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    if not isinstance(code, int):
        return "transient"
    try:
        body = resp.text or ""
    except Exception:                                           # noqa: BLE001
        body = ""
    if code == 503:
        return "busy" if "gpu busy" in body.lower() else "warmup"
    if 400 <= code < 500 or code in (504, 507):
        return "deterministic"
    if code == 500 and _IMAGE_DETERMINISTIC_RE.search(body):
        return "deterministic"
    return "transient"


#: §4QG-b: how long an image call waits for the image node's one client
#: permit — the node's own queue window (ImgGen/server.py BUSY_WAIT_TIMEOUT
#: = 780 s since §4VJ, was 690: a render ahead of it, worst case, ends inside it).
#: GHOST_IMAGE_SLOT_WAIT_S overrides it.
IMAGE_NODE_SLOT_WAIT_S = 780.0


def image_node_slot_wait_s(payload=None) -> float:
    """§4QG-b: the image permit wait — IMAGE_NODE_SLOT_WAIT_S (env
    GHOST_IMAGE_SLOT_WAIT_S), but never longer than this request has left
    (request_remaining_s; unknown = no bound) and never below _MIN_ACQUIRE."""
    wait = _env_positive("GHOST_IMAGE_SLOT_WAIT_S", IMAGE_NODE_SLOT_WAIT_S)
    try:
        # §4QG-c: the time left BEFORE the report reserve (the same budget the
        # turn loop's preflight and the collage ladder use) — bounded by the
        # whole remaining time, a 690 s wait (780 s since §4VJ) could run ~110 s into the reserve
        # and the report turn missed the client deadline (r3 review M2)
        from ..tools.image_gen import _request_time_left, _single_render_seconds
        left = _request_time_left()
        # §4QG-d: and leave room for THIS render after the permit — a call
        # granted at the end of its wait still rendered 70-230 s (245-375 s since §4VJ) into the
        # reserve (r4 review). The render's kind is read off the payload the
        # same way the node reads it (a reference = an edit).
        if left is not None:
            _kind = "edit" if (payload or {}).get("reference_images") else "generate"
            left = float(left) - _single_render_seconds(_kind)
    except Exception:  # noqa: BLE001 — no deadline known
        left = None
    if left is not None:
        wait = min(wait, float(left))
    return max(_MIN_ACQUIRE, wait)


#: §4QG: appended to the error the TOOL returns, so the model stops instead
#: of calling image_generation again with the same request.
_IMAGE_NO_RETRY_HINT = {
    "deterministic": (" — this failure would repeat: do NOT call image_generation "
                      "again with the same request (change the reference — the size only "
                      "sets the shape — or tell the user it failed)."),
    "busy": (" — the image node is busy with another render: do NOT retry "
             "now; tell the user and try again in a few minutes."),
}


from .node_throughput import NodeThroughput, DistillPlan
from . import model_profile as _mp
from . import engine as _engine
from .head_saves import server_base as _hs_server_base
from . import call_text as _call_text
from .think_split import repair_message as _repair_think_split, repair_stream as _repair_think_split_stream


def _writes_call_text(llm, leg: str) -> bool:
    """§5BI: a model that answered on ``leg`` ("main" or a pool) writes its calls in the format `call_text` reads."""
    nodes = [] if leg == "main" else list(getattr(llm, f"{leg}_clients", None) or [])
    return any(_call_text.applies(llm.node_profile(n)) for n in nodes) if nodes else _call_text.applies(_mp.main())


def _read_call_text(llm, result, payload, task_label: str = "") -> None:
    """§5BI: a completion's text in the one call format the agent knows. A call that offers no tools gets none
    written into its text (a title, a summary). The rest of a cut file is the file's own text: left alone."""
    if (task_label != "write-continuation"
            and _writes_call_text(llm, served_leg(result).get("served_by") or "main")):
        _call_text.clean_message(result, drop=not payload.get("tools"), messages=payload.get("messages"))


def _reply_stream(llm, payload, use_coding: bool, **kw):
    stream = _repair_think_split_stream(llm._do_stream_chat_completion(payload, use_coding, **kw))
    on = _writes_call_text(llm, "main") or (use_coding and _writes_call_text(llm, "coding"))
    return _call_text.clean_stream(stream, payload.get("messages")) if on else stream


class NodeCircuitBreaker:
    """Circuit breaker for LLM nodes.

    Tracks consecutive failures per node. After ``failure_threshold``
    consecutive failures, the node is marked "open" (unavailable) for
    ``cooldown_seconds``. After cooldown the state becomes half_open, and
    the next recorded outcome decides: a success resets the breaker, a
    failure starts another cooldown.

    ⚠ half_open is not single-flight. Every caller arriving during it is
    admitted (measured: 50/50), so under a fan-out the whole burst reaches a
    node that has just been declared sick — see the note at the half_open
    return in ``is_available``.

    States: CLOSED (healthy) → OPEN (unavailable) → HALF_OPEN (probing)
    """
    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 60.0):
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        # node_url → {"failures": int, "open_since": float|None, "state": str}
        self._states: dict = {}

    def _get_state(self, node_url: str) -> dict:
        if node_url not in self._states:
            self._states[node_url] = {"failures": 0, "open_since": None, "state": "closed"}
        return self._states[node_url]

    def is_available(self, node_url: str) -> bool:
        """Check if a node is available for requests."""
        import time
        state = self._get_state(node_url)
        if state["state"] == "closed":
            return True
        if state["state"] == "open":
            elapsed = time.time() - (state["open_since"] or 0)
            if elapsed >= self.cooldown_seconds:
                state["state"] = "half_open"
                # Durable node-health timeline: the OPEN trip logged but the
                # probe/recovery never did, so the operator saw nodes die and
                # never heal. Probe is diagnostic (grep-log); recovery is
                # operator-facing (pretty stream, below).
                logger.info(
                    "Circuit breaker HALF_OPEN for node %s — probing after "
                    "%.0fs cooldown", node_url, self.cooldown_seconds)
                return True  # Allow probe request
            return False
        # ⚠ half_open admits EVERY caller until the next recorded outcome —
        # it is not a single probe, despite what this comment and the class
        # docstring used to say. There is no counter, token or in-flight
        # flag: R4 lens B put 50 consecutive calls through this branch and
        # got 50 True, with the state still half_open. Under a fan-out (the
        # req-0fb69c5f shape: 9-20 concurrent calls) all of them are admitted
        # to a node the breaker has just decided is sick.
        #
        # Left as-is deliberately. Single-flight here needs a `probing` flag
        # cleared by the next record_success/record_failure, and a probe that
        # is never recorded (a task cancelled mid-flight) would then wedge the
        # node closed forever — a worse failure than the one it fixes, and a
        # shape this codebase has already been bitten by. Fix it with an
        # expiring token, or not at all; do not fix it with a bare bool.
        return True

    def record_success(self, node_url: str):
        """Record a successful request — reset the breaker."""
        import time
        state = self._get_state(node_url)
        prev = state["state"]
        state["failures"] = 0
        state["open_since"] = None
        state["state"] = "closed"
        # §4QJ: a REAL completed call (keepalives never reach here) — the
        # introspection overview says "answering" only on this; a bare
        # lookup (`is_available` → `_get_state`) also leaves "closed, 0"
        state["last_success_at"] = time.time()
        # Surface RECOVERY on the operator's stream, symmetric with the OPEN
        # trip warning — a node healing is exactly as newsworthy as it tripping.
        if prev != "closed":
            pretty_log("Node Recovered",
                       f"{node_url} circuit CLOSED (was {prev})", icon=Icons.OK)

    def record_ping_ok(self, node_url: str):
        """§4VS-4: a heartbeat was answered. It does NOT vouch for the node
        (see `_on_node_success`): the failure count and the state stay as they
        are. It only says WHEN the node last answered at all, so a reading
        taken hours after two failed pings can say the node has answered
        since, in place of "then 2 failed call(s)" for a day and a half."""
        import time
        state = self._states.get(node_url)
        if state is not None:                 # a node with no real traffic keeps having no entry
            state["last_ping_ok_at"] = time.time()

    def record_failure(self, node_url: str):
        """Record a failed request — potentially trip the breaker."""
        import time
        state = self._get_state(node_url)
        _was_open = state["failures"] >= self.failure_threshold
        state["failures"] += 1
        state["last_failure_at"] = time.time()          # §4QJ
        if state["failures"] >= self.failure_threshold:
            state["state"] = "open"
            state["open_since"] = time.time()
            # ⚠ ANNOUNCE THE TRANSITION, not the state. This logged on every
            # failure at or past the threshold, and `failures` is unbounded —
            # so 20 consecutive failures produced 18 WARNINGs and a node that
            # stays down logs forever (46 lines per 46 POSTs, measured).
            # Combined with the keepalive cadence that is ~4 WARNINGs every
            # 45s from one sick node (R2 lens B, NEW-2).
            if not _was_open:
                logger.warning(f"Circuit breaker OPEN for node {node_url} after {state['failures']} consecutive failures (cooldown {self.cooldown_seconds}s)")

    def get_status(self) -> dict:
        """Return the current state of all tracked nodes."""
        return {url: dict(s) for url, s in self._states.items()}




class RoutingTask:
    """Stable string labels for the `route()` calls that USE one.

    ⚠ Not a closed set, and not type-checked. `route()` takes any string —
    `verifier.py` passes a bare `"VERIFY"` — so a call site that invents a
    label is valid by construction. That is fine, and deliberate:
    `_TASK_DISPLAY_LABELS` falls back to the identity, and
    `test_failure_dimension.py` pins that contract. What is NOT fine is a
    docstring claiming otherwise, which the previous one did twice ("so call
    sites are type-checked", "centralised so a future routing-model swap
    lands in one place" — contradicted by the highest-traffic caller).

    Deliberately plain strings, not Enum members: `str(task)` on an Enum
    yields `RoutingTask.CLASSIFY_FAILURE`, which lowercases into the operator
    stream as "routingtask.classify failure".

    §4NQ removed `EXPAND_QUERY` (and the bus's bare "DECOMPOSE_QUERY") with
    the pre-reply query rewriting.

    Members are the labels with a live caller. Four more
    (`VALIDATE_TOOL_ARGS`, `CLASSIFY_INTENT`, `SCORE_RELEVANCE`,
    `REPAIR_JSON`) were removed in R5 after a tree-wide search found zero
    production uses — an aspirational list read as an inventory of what the
    routing layer does.
    """
    CLASSIFY_FAILURE = "CLASSIFY_FAILURE"  # failure_dimension.py


# Human-readable stream labels. The ROUTING label stays the canonical string
# above (tests and docs assert on it, and it is what a timeout logs) — this map
# only changes what the operator reads in the live stream.
#
# Why it exists: `CLASSIFY_FAILURE` mechanically lowercases to "classify
# failure", which renders as
#     🔧  worker compute      classify failure → Worker Node (Nova)
# and reads as "the classify call FAILED" — the operator asked exactly that
# about seven consecutive INFO dispatch lines (2026-08-04). A genuine node
# failure is a different line entirely: "worker node failed  Nova: ReadTimeout
# — trying next", WARNING level, ⚠ icon. Any task label whose words could be
# read as an outcome belongs here; the fallback stays the 2026-07-12 rule of
# echoing the real task rather than a hardcoded guess.
_TASK_DISPLAY_LABELS = {
    "CLASSIFY_FAILURE": "tag failure-dimension",
}


def _task_display_label(task) -> str:
    key = str(task)
    return _TASK_DISPLAY_LABELS.get(key, key.replace("_", " ").lower())



def _stamp_leg(result, leg: str, fell_back_from: str = "",
                requested: str = ""):
    """Record WHICH node actually served a result.

    ⚠ Without this the caller cannot tell a pool answer from a main-model
    fallback: `_do_chat_completion` catches every pool failure (and our own
    NodeSaturated), silently re-runs on the 35B, and returns a dict that is
    byte-identical in shape. The verifier then stamped `route="critic"` on a
    verdict the MAIN model produced, so §4BR's degradation guard — which
    aborts a self-consistency vote when `route in ("main","failed")` — could
    never fire, and every sample piled onto the single foreground slot. The
    same blindness mis-attributes the model in `_maybe_record_call`, which
    feeds the §4BG fixture corpus (three independent lenses, 2026-08-18).

    Non-invasive by construction: a private key on the response dict, ignored
    by every existing consumer."""
    try:
        if isinstance(result, dict):
            result["_ghost_leg"] = {"served_by": leg,
                                    "fell_back_from": fell_back_from,
                                    "requested": requested or leg}
    except Exception:  # noqa: BLE001 — telemetry must never break a reply
        pass
    return result


def served_leg(result) -> dict:
    """`{"served_by": …, "fell_back_from": …}` for a chat_completion result.

    `served_by` is one of: main, worker, critic, vision, coding.
    `fell_back_from` names the pool that was REQUESTED and failed (empty when
    the requested leg served it)."""
    if isinstance(result, dict):
        leg = result.get("_ghost_leg")
        if isinstance(leg, dict):
            return leg
    return {"served_by": "", "fell_back_from": "", "requested": ""}


# ── §4OT: does the single main slot still hold the request head? ─────────
# llama runs one slot. A main-model call whose prompt does not start with the
# head (a verifier call, a sub-agent, a member prompt)
# replaces it, and the next owner call re-reads ~28k tokens (~40 s): every
# big re-read since --cache-ram 0 had one before it (§4OS). The re-warm loop
# reads this mark and re-sends the head as soon as the slot is quiet, instead
# of at its next 180 s tick. A head-shaped call (an owner turn, the re-warm)
# clears it, so a live conversation is never cut back on this account.
def _sys0(payload) -> str:
    msgs = payload.get("messages") or []
    m0 = msgs[0] if msgs else {}
    sys0 = m0.get("content") if isinstance(m0, dict) and m0.get("role") == "system" else ""
    return sys0.replace("\r", "") if isinstance(sys0, str) else ""


def _h(text: str) -> str:
    import hashlib
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:16]


#: §4SC-b: what a `side_main` call is, for the agent's side hook's log line —
#: a ContextVar, not a client attribute: the hook awaits, and two requests'
#: side calls on one client would read each other's name
_side_call_what_ctx: ContextVar[str] = ContextVar("side_call_what", default="")


def side_call_what() -> str:
    """The current task's `side_main` call, named for the side hook ('' when
    the call is not one — the picture look on the vision pool)."""
    return _side_call_what_ctx.get()


def head_shape(payload) -> Optional[tuple]:
    """``(system length, system hash, tool count, tools hash)`` of a head
    payload — the WHOLE warmed system text and tool list (r1: the profile
    sits at the system slot's END, and self-play drops tools past the
    fifth); None when it cannot be read."""
    try:
        sys0 = _sys0(payload)
        tools = payload.get("tools") or []
        return (len(sys0), _h(sys0), len(tools), _h(json.dumps(tools, sort_keys=True)))
    except Exception:  # noqa: BLE001 — a mark must never break a call
        return None


def opens_with_head(payload, ref) -> bool:
    """The call's system slot STARTS with the warmed one (a live turn appends
    its tail) and its tool list IS the warmed list (r2: the template renders
    tools before the system text, so an extra tool breaks the shared prefix)."""
    try:
        n_sys, h_sys, _n_tools, h_tools = ref
        sys0 = _sys0(payload)
        tools = payload.get("tools") or []
        return (len(sys0) >= n_sys and _h(sys0[:n_sys]) == h_sys
                and _h(json.dumps(tools, sort_keys=True)) == h_tools)
    except Exception:  # noqa: BLE001
        return False


def shares_head_tools(payload, ref) -> bool:
    """§4RU-r: the call's tool list IS the warmed one — the template renders
    tools first, so such a call reuses the whole tool block (~22k of the 28k
    head) from a restored head even when its system text differs (the owner
    on Slack: a public profile; live slack-de reused 27.7k from it, slack-be
    re-processed 28.9k without it). §4VX: that reuse needs llama to resume
    inside the head; on a sliding-window model (Inkling 2 Mini, n_swa 1024)
    the head file's checkpoints sit past the parting point and the call is
    read from token 0 (slack-ce: 34k, 171 s) — the owner's public reply gets
    its own head (`agent._public_head_before`) when that file exists."""
    try:
        tools = payload.get("tools") or []
        return bool(tools) and _h(json.dumps(tools, sort_keys=True)) == ref[3]
    except Exception:  # noqa: BLE001
        return False


def head_bind_tag(payload) -> Optional[str]:
    """§4UD (H1; r2: by CONTENT): what a main call's prompt OPENS WITH, as one
    tag — ``<hash of its tool list>:<hash of its system text>``, the two
    hashes `head_shape` already takes of a payload (the template renders the
    tools, then the system text, then the conversation; the per-request state
    block rides in the last messages, never in the system slot, which the
    agent keeps byte-stable). None when the payload cannot be read.

    A saved conversation carries the tag of the call that built its state,
    and a request restores a file only when its own call has the same tag. A
    conversation saved before the head changed (a deploy, a profile edit, a
    disabled tool) parts from the new prompt inside the head, before every
    checkpoint, and llama re-read head and conversation from token 0 (req
    eaf6e7e8, 11-08: 26,193 tokens, 174 s).

    The tag reads only the call's own payload. Round 1 derived it from the
    warm-up's reference (`_head_ref`), which is a tick old: a request sent
    after a profile edit and before the next tick was tagged by its tools
    only, its follow-up after the tick by the whole head, and a file that
    opened with exactly the follow-up's prompt was discarded. The effort level
    is not in the tag: it is in the file's key and its ``effort`` field."""
    shape = head_shape(payload)
    return f"{shape[3]}:{shape[1]}" if shape is not None else None


def note_head_reference(llm, payload) -> None:
    """The re-warm's payload IS the head: remember its shape."""
    shape = head_shape(payload)
    if shape is not None:
        try:
            llm._head_ref = shape
        except Exception:  # noqa: BLE001
            pass


#: §4OT r2: displacements by a REQUEST's own calls (a member's turn, a public
#: reply, a profile change) are left to the 180 s tick — re-warming 10 s after
#: them made the member's follow-up queue behind a 28k prefill. The early
#: re-warm answers only calls nobody was waiting for (background calls; the
#: owner's greeting fast path was one too until it was removed, §4RP-c).


#: §4RQ: the label of a call made by a client outside the agent (Eva's World)
OUTSIDE_CALL_LABEL = "outside call"


def note_main_slot_prompt(llm, payload, label: str = "", background: bool = False,
                          opened_at: Optional[float] = None, usage: Optional[tuple] = None) -> None:
    """A call just ran (or started streaming) on the MAIN slot: mark whether
    the slot still opens with the head. No reference yet → no mark.
    ``usage`` (§4SO): the call's (prompt_tokens, completion_tokens), if known."""
    try:
        if not background and opened_at is not None:
            changed_at = getattr(llm, "_slot_changed_at", None)
            if isinstance(changed_at, (int, float)) and changed_at > opened_at:
                # §4SA review r2: a stream that opened before the slot changed
                # hands (its conversation saved and released, another one
                # restored or taken) says nothing about what the slot holds now
                # — no mark, no owner. (r1 refused only the ownership and still
                # wrote the marks from the stale payload: the new owner's next
                # save then read "a call ran since" and skipped.)
                return
        if not str(label or "").startswith(OUTSIDE_CALL_LABEL):
            # §4RQ: the agent's own call holds the slot now, not the outside one
            llm._outside_slot_dirty = False
        ref = getattr(llm, "_head_ref", None)
        if not isinstance(ref, tuple):
            return
        llm._head_displaced = not opens_with_head(payload, ref)
        llm._head_displaced_early = bool(llm._head_displaced and background)
        llm._head_displaced_by = str(label or "unlabelled")
        llm._last_main_call_end = time.monotonic()
        # §4SA: did the slot move on from the owner's conversation? A call
        # that opens with the head, or shares its tools (the owner on Slack:
        # a public system text over the same tool block), is that
        # conversation's own; a background call, a member's turn, a game move
        # or an outside call is not. `_head_displaced` keeps saying whether
        # the HEAD is in the slot (the re-warm's question); this says whose
        # state it holds (the save's and the switch's question).
        from ..utils.logging import requester_is_member
        llm._slot_moved_on = bool(background or requester_is_member()
                                  or (llm._head_displaced and not shares_head_tools(payload, ref)))
        if not background:
            # §4RP: a request's own call that opens with the head — its
            # conversation owns the slot now. A call without the head (a
            # game move, a truncation continuation, a vision call served on
            # main, a member's turn) leaves the owner as it was (review r2
            # MAJOR: clearing it lost the window to the next tick); one of the
            # owner's own refreshes it.
            # A stream that ends (opened_at: when it opened) after another
            # conversation took the slot does not take it back (review r2
            # MINOR: a final draining after the next turn's first call).
            from ..utils.logging import slot_session_context
            key = slot_session_context.get()
            owner = getattr(llm, "_slot_session", None)
            # §4SA: a call that shares the head's tools (the owner on Slack)
            # takes the slot too — before, that conversation never owned it,
            # was never saved, and re-read its thread on every message. A
            # channel member's never does: `_slot_moved_on` is True for a
            # member's call whatever its tools (the battery showed a second
            # role check here dead). A stream that opened before the slot
            # changed hands returned above.
            if key and (key == owner or not llm._slot_moved_on):
                if key != owner:
                    llm._slot_changed_at = time.monotonic()        # §4SA review: a change of hands
                llm._slot_session = key
                llm._slot_session_used = time.monotonic()
                if not llm._slot_moved_on:
                    # §4UD (H1): what this conversation's state opens with, read
                    # from the call that just built it. A call of the owner
                    # that is not the conversation's own (its picture look:
                    # "moved on") leaves the tag of the state before it.
                    llm._slot_head_tag = head_bind_tag(payload)
                # §4RP-b: and which request of it — its next request re-reads
                # from just past the head (the first message's label changes)
                from ..utils.logging import request_id_context
                rid = str(request_id_context.get() or "")
                # §4SA: how many main calls this request has made on the slot —
                # llama keeps 12 checkpoints and erases the oldest first, so a
                # long request can push out the one its follow-up resumes from
                _same_req = bool(rid) and rid == getattr(llm, "_slot_request", None)
                llm._slot_request_calls = (int(getattr(llm, "_slot_request_calls", 0) or 0) + 1
                                           if _same_req else 1)
                # §4SO: where this request's own part began (its first MEASURED
                # main prompt — r1 MAJOR: a conversation restore names the
                # request before its first call, so "first call" never came)
                # and the largest prompt it sent (checkpoints are made while a
                # prompt is read, never during the completion; the peak, so a
                # compacted request or a small side prompt does not hide it).
                # The follow-up's head-first gate reads the growth between them.
                if not _same_req:
                    llm._slot_request_start = llm._slot_request_end = None
                if usage:
                    # (r2 review MAJOR: only the conversation's OWN call — a
                    # look's or a verify's small prompt after a main stream cut
                    # before its usage became the start, and the gate fired)
                    if not getattr(llm, "_slot_request_start", None) and not llm._slot_moved_on:
                        llm._slot_request_start = usage[0]
                    llm._slot_request_end = max(int(getattr(llm, "_slot_request_end", None) or 0), usage[0])
                llm._slot_request = rid
    except Exception:  # noqa: BLE001
        pass


#: §4RP: how long the slot is kept for the conversation that last used it
SLOT_KEEP_DEFAULT_S = 600.0


def slot_keep_s() -> float:
    """GHOST_SLOT_KEEP_S: seconds a conversation keeps the main slot after its
    last call (default 600; 0 = off, the head comes back at the next tick).
    §4RV (GHOST_CONV_KEEP=1): no keep window — the quiet time after the last
    request before gap work (a missing head file) may displace the slot."""
    raw = (os.getenv("GHOST_SLOT_KEEP_S") or "").strip()
    try:
        return max(0.0, float(raw)) if raw else SLOT_KEEP_DEFAULT_S
    except ValueError:
        return SLOT_KEEP_DEFAULT_S


#: §4RV: the conversation keeps the slot until another call needs it (no
#: timer); before a call displaces it, it is saved to disk and restored before
#: its next request. Off unless GHOST_CONV_KEEP=1 (it also changes the first
#: message, `agent._stable_first_message`).
CONV_KEEP_ENV = "GHOST_CONV_KEEP"


def conv_keep_enabled() -> bool:
    """One gate (review: the parts are useless apart): GHOST_CONV_KEEP=1 with
    the head saves (the files) and the §4RC state anchor (the stable first
    message needs the request's state block kept in place)."""
    from . import engine as _engine      # §4YP: Splash keeps conversations itself (no slot saves)
    return conv_keep_configured() and not _engine.is_splash()


def conv_keep_configured() -> bool:
    """§4YP: the three switches are set, whatever serves the model — what
    the prompt's LAYOUT follows (the stable first message helps any prefix
    cache), where `conv_keep_enabled` is what the slot saves follow."""
    return all((os.getenv(k) or "").strip() == "1"
               for k in (CONV_KEEP_ENV, "GHOST_HEAD_SAVES", "GHOST_STATE_ANCHOR"))


def slot_kept(llm, now: Optional[float] = None) -> bool:
    """§4RP: a known conversation used the main slot less than
    `slot_keep_s()` ago — the re-warm leaves its state alone. §4RV
    (GHOST_CONV_KEEP=1): a known conversation owns the slot, however long
    ago — there is no window; work that must displace it saves it first."""
    try:
        if not getattr(llm, "_slot_session", None) or _engine.is_splash():
            return False                   # §4YP: Splash keeps many conversations — no slot to guard
        if conv_keep_enabled() and callable(getattr(llm, "before_background_dispatch", None)):
            # (review: only while the agent's hook can free it — no hook, and
            # the window applies as before. §4UD: the hook is installed whenever
            # head saves are on, with or without a save plan; without one it
            # asks for a plan before it saves, and says so when it cannot)
            return True
        used = getattr(llm, "_slot_session_used", None)
        if not isinstance(used, (int, float)):
            return False
        now = time.monotonic() if now is None else now
        return now - float(used) < slot_keep_s()
    except Exception:  # noqa: BLE001
        return False


#: an outside call that never said "end" stops counting after this long (§5AO: its
#: caller crashed, and every background call on the head was put off until a restart)
OUTSIDE_CALL_MAX_S = 900.0


def outside_call_live(llm) -> bool:
    """Is an outside call holding the main slot NOW? One reader for every site: a start
    older than `OUTSIDE_CALL_MAX_S` with no end is closed here, as its end would."""
    if getattr(llm, "_outside_call_live", False) is not True:
        return False
    started = getattr(llm, "_outside_call_started", None)
    if isinstance(started, (int, float)) and time.monotonic() - started > OUTSIDE_CALL_MAX_S:
        note_outside_call(llm, "end", "no end received")
        logger.warning("an outside call never ended: closed after %.0f s", OUTSIDE_CALL_MAX_S)
        return False
    return True


def note_outside_call(llm, state: str, label: str = "") -> None:
    """§4RQ: a client outside the agent (Eva's World mind) starts or ends a
    call on the main slot. Its state is worth nothing to the agent: until the
    head is back (or an agent call takes the slot), the next foreground call
    restores the head first and the re-warm restores it without parking."""
    try:
        if state == "start":
            llm._outside_call_live = True
            llm._outside_call_started = time.monotonic()
            llm._outside_slot_dirty = True
            return
        llm._outside_call_live = False
        started = getattr(llm, "_outside_call_started", None)
        last = getattr(llm, "_last_main_call_end", None)
        # review r2 MAJOR: an agent call ran since the start (a request that
        # arrived before the outside call reached llama, which then cancelled
        # behind it) — the slot may hold THAT conversation. The mark would let
        # the head be restored over it, so it is left off; the plain
        # displacement note below follows the normal rules (park, keep window).
        ran_since = (isinstance(started, (int, float)) and isinstance(last, (int, float))
                     and last >= started)
        note_main_slot_prompt(llm, {"messages": []}, label=f"{OUTSIDE_CALL_LABEL}: {label}"[:80],
                              background=True)
        llm._outside_slot_dirty = not ran_since
    except Exception:  # noqa: BLE001
        pass


def outside_slot_dirty(llm) -> bool:
    return getattr(llm, "_outside_slot_dirty", False) is True


#: §4VY review r1: set while `_outside_head_before_background` runs the request
#: hook for a BACKGROUND call — the hook's outside branch then restores only the
#: head (a background task can carry the key of the request that spawned it, and
#: must not pull that conversation's multi-GB file back in for itself)
_BACKGROUND_DISPATCH: ContextVar[bool] = ContextVar("ghost_background_dispatch", default=False)


def background_dispatch() -> bool:
    return _BACKGROUND_DISPATCH.get() is True


def slot_moved_on(llm) -> bool:
    """§4SA: the slot's last call was not the owner conversation's own (see
    `note_main_slot_prompt`) — its record, if any, has outlived its state."""
    return getattr(llm, "_slot_moved_on", False) is True


#: §4SA/§4SO: llama's checkpoint settings (= the llama launcher's
#: --ctx-checkpoints / --checkpoint-min-step; env only if those move).
LLAMA_CTX_CHECKPOINTS_ENV = "GHOST_LLAMA_CTX_CHECKPOINTS"
LLAMA_CHECKPOINT_MIN_STEP_ENV = "GHOST_LLAMA_CHECKPOINT_MIN_STEP"
LLAMA_CTX_CHECKPOINTS_DEFAULT = 12
LLAMA_CHECKPOINT_MIN_STEP_DEFAULT = 1024


def _env_pos_int(name: str, default: int) -> int:
    try:
        v = int((os.getenv(name) or "").strip() or default)
        return v if v > 0 else default
    except ValueError:
        return default


def checkpoint_span_passed(calls, start, end) -> bool:
    """§4SO: did a request push out the checkpoint its follow-up resumes from?

    A same-conversation follow-up shares the slot up to where the previous
    request's own messages began (~ its first main prompt, ``start``) and
    llama resumes there only from a context checkpoint at or below that
    point (``end``: the largest prompt the request sent). llama b11960
    (`create_checkpoint`) keeps --ctx-checkpoints, and
    once the list is full it first drops earlier tasks' checkpoints within
    --checkpoint-min-step of the one before, then the OLDEST. So the low
    checkpoint goes only when the request left (N-1) checkpoints spaced more
    than min-step apart above it: the slot grew by more than (N-1) × min-step
    tokens (``end - start``), over at least N/2 calls (each call keeps ~one
    after thinning, two while it is the current task — r1 review: a call
    whose growth comes in one block keeps ~one, so the call floor errs toward
    an unneeded head restore, ~1k tokens re-read, never toward the 28k+ from
    zero; live 6c7ee05f lost it at its 9th call). Live: 21 calls / +38k
    tokens lost it (req 2ee352dd re-read 28,490 tokens from 0); 31 calls /
    +3k and 17 calls / +1k kept it (§4SA probes). Unknown counts → False
    (resume, as before)."""
    try:
        calls, start, end = int(calls), int(start), int(end)
    except (TypeError, ValueError):
        return False
    n = _env_pos_int(LLAMA_CTX_CHECKPOINTS_ENV, LLAMA_CTX_CHECKPOINTS_DEFAULT)
    step = _env_pos_int(LLAMA_CHECKPOINT_MIN_STEP_ENV, LLAMA_CHECKPOINT_MIN_STEP_DEFAULT)
    return start > 0 and calls >= max(1, n // 2) and end - start > (n - 1) * step


def usage_tokens(obj) -> Optional[tuple]:
    """§4SO: (prompt_tokens, completion_tokens) from a completion or one raw
    SSE line carrying ``usage``; None when absent or unreadable. llama's
    prompt_tokens is the whole prompt, cached part included."""
    try:
        if isinstance(obj, (bytes, bytearray)):
            obj = obj.decode("utf-8", "replace")
        if isinstance(obj, str):
            body = obj.strip()
            if body.startswith("data:"):
                body = body[5:].strip()
            if not body or body == "[DONE]" or '"usage"' not in body:
                return None
            obj = json.loads(body)
        u = obj.get("usage") if isinstance(obj, dict) else None
        if not isinstance(u, dict):
            return None
        p, c = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        return (p, c) if p > 0 else None
    except Exception:  # noqa: BLE001
        return None


def usage_cached(obj) -> Optional[int]:
    """§4UD (H12): how many prompt tokens llama took from its cache for a
    completion or one raw SSE line — ``usage.prompt_tokens_details.cached_tokens``,
    else ``timings.cache_n``; None when the reply does not say."""
    try:
        if isinstance(obj, (bytes, bytearray)):
            obj = obj.decode("utf-8", "replace")
        if isinstance(obj, str):
            body = obj.strip()
            if body.startswith("data:"):
                body = body[5:].strip()
            if not body or body == "[DONE]" or not ('"usage"' in body or '"timings"' in body):
                return None
            obj = json.loads(body)
        if not isinstance(obj, dict):
            return None
        u = obj.get("usage")
        det = u.get("prompt_tokens_details") if isinstance(u, dict) else None
        v = det.get("cached_tokens") if isinstance(det, dict) else None
        if v is None:
            t = obj.get("timings")
            v = t.get("cache_n") if isinstance(t, dict) else None
        return int(v) if v is not None else None
    except Exception:  # noqa: BLE001
        return None


#: §4UD (H12): a restored HEAD that gave less than this share of its tokens
#: to the call it was restored for is said in one line
RESTORE_REUSE_MIN = 0.5
#: §4UD (H12, r3): a restored CONVERSATION was not reused when llama's cached
#: count is at most the head plus this many tokens — nothing past the head.
#: Not a share: a correct resume re-reads its last state block (0.9k–3.3k
#: live), which is most of a small conversation's part past the head, while
#: the wrong file (H1) lands at or below the head
RESTORE_PAST_HEAD_MIN = 256


def expect_restore_reuse(llm, payload, key: str, what: str, n: int, head_n: Optional[int] = None) -> None:
    """§4UD (H12): a file was just restored into the slot for THE CALL that
    sends ``payload`` (the dispatch hook runs right before it) — that call's
    reply will say whether llama reused it. The record is held by the payload
    object itself: no other call can answer for it, a later request with the
    same id cannot inherit it, and it ends with that call (`check_restore_reuse`
    with or without a count, `drop_restore_check` when the call failed).
    ``n``: the restored tokens; for a conversation, ``head_n`` is the head's
    size as the file's meta recorded it at the save."""
    try:
        llm._restore_check = {"payload": payload, "key": str(key), "what": str(what),
                              "n": int(n), "head_n": head_n}
    except Exception:  # noqa: BLE001
        pass


def drop_restore_check(llm, payload) -> None:
    """The call a restore was made for ended without a reply (an error, a
    cancel): its expectation ends with it."""
    try:
        rec = getattr(llm, "_restore_check", None)
        if isinstance(rec, dict) and rec.get("payload") is payload:
            llm._restore_check = None
            logger.info("head disk: reuse of the restored %s (head-%s) not checked — its call did not finish",
                        rec.get("what"), rec.get("key"))
    except Exception:  # noqa: BLE001
        pass


def check_restore_reuse(llm, payload, cached: Optional[int]) -> None:
    """§4UD (H12): called when a main call ends, with llama's cached-token
    count for it (None: not reported). "It resumes at its last message" was
    logged from the restore's token count alone; whether the call REUSED the
    state was never read (in H1 it reused nothing, for 174 s). No network.

    LOG ONLY (r3): it writes one WARNING line and deletes nothing. The wrong
    file is refused before the restore by the bound tag (`head_bind_tag`); a
    file deleted here was written again under the same key at the next
    displacement. Only the call the restore was made for is judged.

    A CONVERSATION: nothing past the head came from the cache —
    ``cached <= head_n + RESTORE_PAST_HEAD_MIN`` (the head alone is most of a
    file, live 24.4k of 28.9k–33.5k, so a share of the whole file says
    nothing). A meta without ``head_n`` (a file saved before this) is not
    judged. A HEAD: under `RESTORE_REUSE_MIN` of its tokens.

    Not seen by this check: a conversation whose history was rewritten AFTER
    its first messages (the 500-message window, a compression summary) reuses
    more than the margin past the head and re-reads the rest — no line. A
    stream reports its count on a chunk that carries ``usage`` or ``timings``;
    one that carries neither is "not checked"."""
    try:
        rec = getattr(llm, "_restore_check", None)
        if not isinstance(rec, dict) or rec.get("payload") is not payload:
            return
        llm._restore_check = None
        what, key, n = rec.get("what"), rec.get("key"), int(rec.get("n") or 0)
        if cached is None:
            logger.info("head disk: reuse of the restored %s (head-%s) not checked — llama's reply "
                        "carried no cached-token count", what, key)
            return
        if what == "conversation":
            head_n = rec.get("head_n")
            if not isinstance(head_n, int) or isinstance(head_n, bool) or head_n <= 0:
                logger.info("head disk: reuse of the restored conversation (head-%s) not judged — its "
                            "file does not record the head's size", key)
                return
            low = cached <= head_n + RESTORE_PAST_HEAD_MIN
            how = f"nothing past the head ({head_n:,} tokens)"
        else:
            low = cached < n * RESTORE_REUSE_MIN
            how = "under half of the head"
        if not low:
            logger.info("head disk: the restored %s was reused (restored %d, reused %d)", what, n, cached)
            return
        pretty_log("Head Disk",
                   f"the restored {what} was not reused: restored {n:,} tokens, reused {cached:,} — {how}; "
                   f"llama re-read the rest (file head-{key} kept)",
                   icon=Icons.HEAD_FAIL, level="WARNING")
    except Exception:  # noqa: BLE001 — a check must never fail a call
        pass


def release_slot_session(llm, stamp: bool = True) -> None:
    """§4RP: the head is back in the slot — no conversation owns it. §4SA
    review: ``stamp`` marks the change of hands, so a stream that opened before
    it never takes the slot back; the re-warm's release passes False — it runs
    with nothing live, and a request whose stream opened during the re-warm's
    own call must still take the slot (review r2)."""
    try:
        llm._slot_session = None
        llm._slot_request = None
        llm._slot_request_calls = 0           # §4SA review: a count never outlives its request
        llm._slot_request_start = llm._slot_request_end = None   # §4SO: nor its growth
        llm._slot_head_tag = None             # §4UD: nor what its state opened with
        if stamp:
            llm._slot_changed_at = time.monotonic()
    except Exception:  # noqa: BLE001
        pass


#: §4RP: the most the session-switch hook may add before a foreground call —
#: above its own HTTP bounds (/slots 3 s + restore 30 s; 10-26: 20 → 40 with the
#: restore's 10 → 30). A bound that fires
#: abandons the wait, not the thread: a restore already posted lands before the
#: call (llama queues tasks in order), and the hook's thread posts nothing
#: past its deadline (review r1)
BEFORE_MAIN_DISPATCH_S = 150.0
#: §4RU-r (review 10-27): 40 → 150 — the switch now WAITS for a busy slot (a
#: reply still draining, a deferred verdict) instead of giving up; the call
#: waits behind that work in llama anyway, so the wait costs nothing, and a
#: give-up meant re-processing the head (~166 s)

#: r2: how long a deferred verdict's main call waits for the one-at-a-time lane
DEFERRED_LANE_WAIT_S = 600.0


def _same_server(a, b) -> bool:
    """§4VM: two URLs name one server — compared by host, port and path, not
    by spelling (scheme or its absence, letter case, a trailing ``/v1`` or
    slash, ``localhost`` for 127.0.0.1). Two paths on one port are two servers
    (a router in front of several models)."""
    def norm(u):
        u = str(u or "").strip()
        if not u:
            return None
        from urllib.parse import urlsplit
        try:
            p = urlsplit(u if "://" in u else "http://" + u)
            host = (p.hostname or "").lower()
            port = p.port or (443 if p.scheme.lower() == "https" else 80)
        except ValueError:
            return None
        if host == "localhost":
            host = "127.0.0.1"
        path = re.sub(r"/v1$", "", p.path.rstrip("/"))
        return (host, port, path) if host else None
    na, nb = norm(a), norm(b)
    return na is not None and na == nb


def _node_key(url) -> str:
    u = str(url or "").strip().rstrip("/")
    return u[:-3] if u.endswith("/v1") else u


def head_rewarm_due(llm, settle_s: float) -> bool:
    """The head was replaced, nothing is live, and the main slot has been
    quiet ``settle_s`` (a verdict makes calls back to back)."""
    try:
        if _engine.is_splash():
            return False        # §5BI: no slot to lose the head from: each background call cost a warm-up for nothing
        if not isinstance(getattr(llm, "_head_ref", None), tuple):
            return False
        if getattr(llm, "_head_displaced", False) is not True:
            return False
        if getattr(llm, "_head_displaced_early", False) is not True:
            return False
        # §4RQ (operator 2026-10-26): an outside call's state stays in the slot
        # until a call needs the head (its next look reuses it); the head
        # comes back in that call's dispatch hook
        if outside_slot_dirty(llm):
            return False
        # r2: a deferred verdict still queued would displace it again at once
        _dv = getattr(llm, "_deferred_verdict_sem_obj", None)
        if _dv is not None and _dv.locked():
            return False
        if int(getattr(llm, "foreground_requests", 0) or 0) > 0:
            return False
        if int(getattr(llm, "foreground_tasks", 0) or 0) > 0:
            return False
        if int(getattr(llm, "_main_streams_open", 0) or 0) > 0:
            return False
        return time.monotonic() - float(getattr(llm, "_last_main_call_end", 0.0) or 0.0) >= settle_s
    except Exception:  # noqa: BLE001
        return False


#: The ONE default for the local inference upstream (§4DF CRIT-1).
#: llama-server listens on 8088; 8080 is the TLS web console. Four
#: files each carried their own default and two of them said 8080 — so
#: the autonomous launcher's minimal argv (correctly no overrides)
#: pointed 3 of 4 optimizer targets at a port that answers TLS to a
#: plaintext client. Every argparse `--upstream-url` default and every
#: in-code fallback imports THIS; the prod launchd exec line still
#: overrides it explicitly (`launcher-flag-drift`: the exec line is the
#: flag truth — this constant only has to agree with it).
DEFAULT_UPSTREAM_URL = "http://127.0.0.1:8088"



def _stream_rec_meta(payload, sent, node) -> Dict[str, Any]:
    """§4XO: what a decision replay needs beyond the recorded payload — the leg that served it, the main model's
    profile, and what shaping changed on the way out (effort words, thinking switches), so a replay under a
    different profile is visible instead of silently re-shaped."""
    meta: Dict[str, Any] = {"served_by": (str((node or {}).get("name") or "node") if node is not None else "main")}
    try:
        from . import model_profile as _mpx
        prof = _mpx.main()
        if prof is not None:
            meta["profile"] = str(getattr(prof, "name", "") or "")
    except Exception:  # noqa: BLE001
        pass
    try:
        if isinstance(sent, dict) and isinstance(payload, dict):
            diff = {k: v for k, v in sent.items() if k != "messages" and payload.get(k) != v}
            gone = [k for k in payload if k != "messages" and k not in sent]
            if diff:
                meta["sent_changed"] = diff
            if gone:
                meta["sent_dropped"] = gone
    except Exception:  # noqa: BLE001
        pass
    return meta

class LLMClient:
    def __init__(self, upstream_url: str, tor_proxy: Optional[str] = None, worker_nodes: Optional[list] = None, visual_nodes: Optional[list] = None, coding_nodes: Optional[list] = None, image_gen_nodes: Optional[list] = None, critic_nodes: Optional[list] = None, node_api_key: Optional[str] = None):
        self.upstream_url = upstream_url
        limits = httpx.Limits(max_keepalive_connections=3, max_connections=15, keepalive_expiry=30.0)

        def get_proxy(url: str) -> Optional[str]:
            return compute_tor_proxy(url, tor_proxy)
        # Determine if we need to route through Tor
        # If upstream is NOT localhost, we force Tor usage
        proxy_url = get_proxy(upstream_url)
        if proxy_url:
            pretty_log("LLM Connection", f"Routing upstream traffic via Tor ({proxy_url})", icon=Icons.SHIELD)

        self.circuit_breaker = NodeCircuitBreaker(failure_threshold=3, cooldown_seconds=60.0)
        # Per-node prefill/decode rates, learned from llama.cpp `timings`.
        # What sizes an off-main request to something the node can FINISH —
        # see node_throughput.py for the 40k-chars-on-a-45s-budget defect
        # this replaced.
        self.node_throughput = NodeThroughput()
        self.foreground_tasks = 0
        #: §4RP: ``async (payload) -> None`` run before a foreground main-slot
        #: call (the agent puts the head back when another conversation owns
        #: the slot)
        self.before_main_dispatch = None
        #: §4RV: the agent's hook before a background main call (saves the
        #: conversation that owns the slot first)
        self.before_background_dispatch = None
        #: §4RW-g: the agent's hook before a foreground call whose pool IS the
        #: main server (the render look on the vision pool) — the request's
        #: conversation goes to disk first
        self.before_side_main_dispatch = None
        # url -> monotonic deadline before which not to re-probe capacity
        self._node_cap_retry_at: Dict[str, float] = {}
        # url -> {task id: [concurrency-seconds, last_settle_ts, start_ts]}
        # for every task currently holding one of that node's permits.
        self._node_run_tasks: Dict[str, Dict[int, list]] = {}
        # url -> the capacity each live semaphore was sized from
        self._node_slot_built_cap: Dict[str, int] = {}
        self._node_waiting: Dict[str, int] = {}             # §5BA: calls waiting in each node's line
        self._node_behind: Dict[str, list] = {}             # …and those that let them go first, in order
        # Per-URL, so one unreachable node cannot stall dispatch
        # to every other node while its capacity is probed.
        self._node_slot_locks: Dict[str, asyncio.Lock] = {}
        # Active USER REQUESTS (handle_chat in flight at the API layer), as
        # opposed to in-flight foreground LLM calls. A user turn spends much
        # of its wall-clock BETWEEN LLM calls (tools, file I/O, browser);
        # `foreground_tasks` drops to 0 in those gaps, a background turn
        # grabs the single llama slot, and the user's NEXT turn queues
        # behind a full background generation — the post-req-70 "no prompt
        # for 12 minutes" starvation. The API layer increments this for the
        # whole life of a user request; background callers wait on BOTH
        # counters. Plain int (not lock-guarded): all writers live on the
        # one event loop and the readers tolerate one-tick staleness.
        self.foreground_requests = 0
        # Windows inside an active user request during which the MAIN slot
        # is provably idle: the foreground is blocked on a NON-LLM node (the
        # image node's ~200 s render). `_wait_for_foreground_clear` admits a
        # parked background call while this is > 0 and no LLM call is in
        # flight (2026-09-24: bg calls sat parked for the whole 200-500 s of
        # every image turn). Kill switch: GHOST_BG_DURING_IMAGE_WAIT=0.
        self.main_slot_idle_windows = 0
        # Guards mutations of `foreground_tasks`. Without this the biological
        # watchdog could observe a stale (negative or stuck) value and either
        # spin forever or fire mid-request. Asyncio.Lock is sufficient because
        # all readers/writers live on the same event loop.
        self._foreground_lock = asyncio.Lock()
        self._bg_queue_sem = asyncio.Semaphore(_BG_CALLS_AT_ONCE)
        # ── PER-NODE CONCURRENCY GATE (2026-08-11) ───────────────────────────
        # One budget per node URL, shared by EVERY caller and every role.
        #
        # WHY IT HAS TO LIVE HERE. Tools capped themselves: `search.py` builds
        # an `asyncio.Semaphore(3)` INSIDE deep_research, so the cap is per
        # CALL. Live on req 0fb69c5f the model issued THREE deep_research calls
        # in one batch — 3 semaphores × 3 permits = **9 concurrent requests at
        # a node advertising 4 slots** (20 worker calls in 74s). The excess
        # queued on llama-server past the route timeout, and every one of those
        # ReadTimeouts counted as a NODE fault, so 3 in a row tripped the
        # breaker and ejected a perfectly healthy Nova for 60s. It "recovered"
        # 20s later because nothing was ever wrong with it.
        #
        # No tool can fix this from where it stands: Nova serves the WORKER and
        # CRITIC roles at once on this deployment, and query-expansion, web
        # summaries, fact distillation and the verifier all reach it by
        # different paths. Keying on URL is what makes the budget authoritative
        # — role-keyed limits would each be individually polite and still
        # collectively flood one box.
        self._node_slots: Dict[str, asyncio.Semaphore] = {}
        self._node_slot_caps: Dict[str, int] = {}
        self._node_slots_lock = asyncio.Lock()
        # Fallback when a node will not tell us its capacity. 3 matches the old
        # per-call value, so an unprobeable node behaves exactly as it did
        # before rather than becoming unbounded — a gate whose failure mode is
        # "no gate" is the shape this whole change exists to remove.
        self._node_slot_default = max(1, int(
            os.getenv("GHOST_NODE_SLOTS_DEFAULT", "3") or 3))
        self._main_node_lock = asyncio.Lock()
        # ── OUR-OWN-TRAFFIC COUNTER (§4BV R7) ──────────────────────────────
        # node url -> number of OUR OWN streamed requests currently on the
        # wire to it. Its ONLY consumer is the stall watchdog's attribution:
        # "No bytes for 180s" is a statement about the UPSTREAM only if we
        # were not the ones queueing in front of ourselves. Measured before
        # this existed: 3 streams + 1 POST at a total_slots=1 llama-server,
        # and 2 of the 3 streams reported "Upstream Stream Stall" for a
        # prefill queue WE created. That is the same diagnosis corruption
        # `NodeSaturated` exists to remove one layer down.
        #
        # Keyed on the CONFIGURED url string (`node["url"]` /
        # `self.upstream_url`), never `str(client.base_url)` — httpx
        # normalises the latter (`http://h:8088/v1` -> `.../v1/`,
        # `http://h:80` -> `http://h`), and `_node_slot_caps` is keyed on the
        # configured string, so a normalised key would silently never match
        # and the whole verdict would be dead code.
        self._inflight_by_url: Dict[str, int] = {}
        self.http_client = _egress_async_client(
            base_url=upstream_url,
            timeout=1200.0,
            limits=limits,
            proxy=proxy_url,
            trust_env=False,
            follow_redirects=True,
            http2=False
        )

        self.worker_clients = []
        self._worker_index = 0

        if worker_nodes:
            for node in worker_nodes:
                client = _egress_async_client(
                    base_url=node["url"],
                    timeout=1200.0,
                    limits=limits,
                    proxy=get_proxy(node["url"]),
                    trust_env=False,
                    follow_redirects=True,
                    http2=False
                )
                self.worker_clients.append({
                    "client": client,
                    "url": node["url"],
                    "model": node["model"]
                })

        self.vision_clients = []
        self._vision_index = 0

        if visual_nodes:
            for node in visual_nodes:
                client = _egress_async_client(
                    base_url=node["url"],
                    timeout=1200.0,
                    limits=limits,
                    proxy=get_proxy(node["url"]),
                    trust_env=False,
                    follow_redirects=True,
                    http2=False
                )
                self.vision_clients.append({
                    "client": client,
                    "url": node["url"],
                    "model": node["model"]
                })

        self.coding_clients = []
        self._coding_index = 0
        if coding_nodes:
            for node in coding_nodes:
                client = _egress_async_client(
                    base_url=node["url"],
                    timeout=1200.0,
                    limits=limits,
                    proxy=get_proxy(node["url"]),
                    trust_env=False,
                    follow_redirects=True,
                    http2=False
                )
                self.coding_clients.append({
                    "client": client,
                    "url": node["url"],
                    "model": node["model"]
                })

        self.image_gen_clients = []
        self._image_gen_index = 0
        if image_gen_nodes:
            for node in image_gen_nodes:
                client = _egress_async_client(
                    base_url=node["url"],
                    timeout=IMAGE_NODE_TIMEOUT_S,
                    limits=limits,
                    proxy=get_proxy(node["url"]),
                    trust_env=False,
                    # §4XC r3: never follow a redirect from a keyed client — httpx strips only
                    # `Authorization` across origins, so `X-Ghost-Key` rode every hop to hosts
                    # the credential rule refuses (169.254.169.254, 0.0.0.0, multicast …).
                    follow_redirects=False,
                    http2=False,
                    # The image node checks the fleet key (it binds 0.0.0.0 on
                    # the LAN); llama.cpp pools don't, so only this pool sends it.
                    headers=_fleet_key_headers(node["url"], node_api_key),
                )
                self.image_gen_clients.append({
                    "client": client,
                    "url": node["url"],
                    "model": node["model"]
                })

        # Dedicated CRITIC pool. A separate node pool (typically a slower,
        # off-host model — e.g. a 9B on a spare Mac Mini) reserved for the
        # self-evaluation verifier. Kept distinct from `worker_clients` on
        # purpose: the worker pool is for fast, latency-sensitive cognitive
        # chores (routing, query expansion, arg validation) that must NOT
        # queue behind a slow critic. Routing the verifier here also keeps
        # its calls off the foreground inference slot, so a verdict never
        # competes with the Studio's main model for the KV-cache.
        self.critic_clients = []
        self._critic_index = 0
        if critic_nodes:
            for node in critic_nodes:
                client = _egress_async_client(
                    base_url=node["url"],
                    timeout=1200.0,
                    limits=limits,
                    proxy=get_proxy(node["url"]),
                    trust_env=False,
                    follow_redirects=True,
                    http2=False
                )
                self.critic_clients.append({
                    "client": client,
                    "url": node["url"],
                    "model": node["model"]
                })

    # ====================================================================
    # ARCHITECTURAL OPTIMISATION #2: TWO-TIER MODEL ROUTING
    # --------------------------------------------------------------------
    # Many cognitive sub-tasks (intent classification, query expansion,
    # tool-arg validation, relevance scoring) don't need the big foreground
    # model. `route()` dispatches them to the worker pool with a tiny
    # canned prompt and a hard token cap, so they stay cheap and never
    # block the foreground inference slot.
    #
    # Use `RoutingTask` enum values (defined in this module) so call sites
    # are type-checked and a future routing-model swap is one place.
    # ====================================================================
    async def route(self,
                    task: str,
                    payload: Dict[str, Any],
                    max_tokens: int = 128,
                    temperature: float = 0.0,
                    fallback: Any = None,
                    timeout: Optional[float] = None,
                    total_budget: Optional[float] = None) -> Any:
        """Route a small cognitive sub-task to the worker pool.

        `task` is a short string label (e.g. ``"CLASSIFY_FAILURE"``) used
        for logging; the actual prompt is in `payload`. `fallback` is
        returned if no worker pool exists or the call fails — callers
        should always pass a sensible default so they degrade silently.

        `timeout` overrides the default `_ROUTE_TIMEOUT_S` ceiling. The
        default is sized for sub-second routing chores (expand/classify);
        a judged call routed through here (VERIFY: 7–11s uncontended on
        the live worker) MUST pass its own budget or any node contention
        kills it at the routing ceiling (observed 2026-07-16: every
        finalize-burst verify died at exactly 12.0s).
        """
        # Worker pool absent → cheap fallback. We do NOT want a router
        # call to ever fall back to the foreground model: that would
        # inflate latency on the very tasks routing was meant to avoid.
        #
        # That intent was only ENFORCED for the no-pool case. When a pool
        # existed but every node FAILED, `_do_chat_completion` fell through to
        # the main upstream — carrying this call's short worker timeout — so
        # the 35B got a 6s budget and died (observed live 2026-07-11):
        #     worker node failed  Nova: ReadTimeout
        #     falling back to main upstream
        #     upstream fatal      ReadTimeout('')
        # `off_main_only=True` below now makes the failure path raise
        # OffMainNodeUnavailable, which we catch → the free fallback.
        if not getattr(self, "worker_clients", None):
            return fallback

        sized_payload = dict(payload)
        sized_payload.setdefault("temperature", temperature)
        sized_payload.setdefault("max_tokens", max_tokens)
        sized_payload["stream"] = False

        # §4KW (review): the deadline a routing caller states is ITS impatience,
        # not evidence about the node. Passed as the client's own timeout, a
        # healthy Nova answering at 12.1 s — busy with our own critic verdict
        # — raised a ReadTimeout that `_is_node_fault` charged to the node
        # (11 live, 6 within 1–2 s of our own critic dispatch; one opened the
        # breaker the critic shares). The total is now enforced from OUTSIDE
        # by cancellation (never counted against the node); the client gets
        # `_ROUTE_CLIENT_TIMEOUT_S`, which only a genuinely stuck node reaches.
        _deadline = (total_budget if total_budget is not None
                     else (_ROUTE_TIMEOUT_S if timeout is None else None))
        _bg = not self._routed_inside_a_request()
        if _deadline is not None:
            _call = asyncio.ensure_future(self.chat_completion(
                sized_payload, use_worker=True, is_background=_bg,
                timeout=max(float(timeout or 0.0), _ROUTE_CLIENT_TIMEOUT_S),
                slot_wait=_ROUTE_TIMEOUT_S, total_budget=None,
                off_main_only=True, require_healthy=True,
                task_label=_task_display_label(task)))
            # a call left running past us (outer cancel, or a swallowed cancel
            # after the grace) must not log "exception was never retrieved"
            _call.add_done_callback(lambda f: f.cancelled() or f.exception())
            try:
                try:
                    done, _pending = await asyncio.wait({_call}, timeout=float(_deadline))
                except asyncio.CancelledError:
                    _call.cancel()
                    raise
                if _call not in done:
                    # review (§4KW): a HUNG node must still trip its breaker —
                    # with the deadline as a pure cancellation, a node that
                    # accepted and never answered was never charged, and every
                    # routed call paid the full deadline. Charged when our
                    # request had been SENT (it held a permit) and no other job
                    # of ours was on that node: then the silence is the node's,
                    # not our own queueing.
                    self._charge_route_deadline_miss(_call)
                    _call.cancel()
                    # Bounded (fresh review): py3.10's `wait_for(sem.acquire())`
                    # can swallow a cancel that lands as the permit frees, and
                    # the call then POSTs with the 60 s client timeout — an
                    # unbounded `await _call` held the user that long. Wait a
                    # grace at most; a caller's own cancel propagates from
                    # `asyncio.wait` (it was swallowed by `except BaseException`).
                    await asyncio.wait({_call}, timeout=_ROUTE_CANCEL_GRACE_S)
                    if not (_call.done() and not _call.cancelled() and _call.exception() is None):
                        logger.debug(f"route({task}): no answer within {_deadline:g}s — using fallback")
                        return fallback
                data = _call.result()
            except OffMainNodeUnavailable:
                logger.debug(f"route({task}): worker pool down — using fallback")
                return fallback
            except Exception as e:
                logger.debug(f"route({task}) worker call failed: {e}")
                return fallback
            return self._route_content(data, fallback)

        try:
            data = await self.chat_completion(
                sized_payload,
                use_worker=True,
                is_background=_bg,
                # A routing call was AWAITED ON THE USER'S CRITICAL PATH (query
                # expansion ran before the memory bus hydrated — removed §4NQ;
                # today's callers are failure tagging and VERIFY) and its
                # fallback is free. So a slow worker
                # must degrade FAST rather than stall the user. The old 15s
                # ceiling meant a thinking-happy worker added ~13.7s to every
                # request and still timed out (`Nova: ReadTimeout`); with
                # thinking disabled the same call takes 0.5s, so 6s is a
                # generous ceiling that bounds the damage if a node is sick.
                # Callers with genuinely slow tasks (VERIFY) override it.
                timeout=(timeout if timeout is not None else _ROUTE_TIMEOUT_S),
                # ⚠ THE ONE CALLER THAT ASKS TO BE QUEUE-DEADLINED, and it
                # asks by name. The permit wait happens BEFORE the HTTP
                # budget applies, so without this a 12s routing call could
                # sit 90s on the user's critical path — the fail-fast
                # contract defeated 7.5x over by a sibling budget nobody
                # sized against it. R2 inferred this from `timeout` for
                # EVERY caller; R4 lens B measured that the two budgets add
                # rather than cap, and that seven other callers were being
                # silently re-deadlined by a number that meant something
                # else. This is that fix, aimed only where it belongs.
                # ⚠ THE QUEUE BOUND IS ROUTE'S, NOT THE CALLER'S. A caller
                # raising `timeout` is asking for a longer GENERATION, not
                # for permission to sit in a queue longer — routing is on
                # the user's critical path either way. Deriving the queue
                # bound from `timeout` let a 45s VERIFY or a 60s
                # DISTILL_PATTERN queue for that long.
                slot_wait=_ROUTE_TIMEOUT_S,
                # ...and a TOTAL only for the default contract. route() is
                # awaited on the user's critical path, so its own 12s must
                # cover queueing AND the request — with only `slot_wait` the
                # two still added (a stated 12s measured 19.95s, R6 lens A).
                #
                # ⚠ But a caller that OVERRODE `timeout` did not ask for a
                # total. R6 forced one anyway, so a VERIFY that queued 20s
                # had its 45s generation clipped to 25s — and `verifier.py`'s
                # own comments still say the two budgets add (R7 lens A,
                # MAJOR-6). Such callers keep an unclipped request unless
                # they state `total_budget` themselves.
                total_budget=(total_budget if total_budget is not None
                              else (_ROUTE_TIMEOUT_S if timeout is None
                                    else None)),
                # NEVER re-run a routing sub-task on the main model.
                off_main_only=True,
                # A sick node costs `route()` its whole slot wait for a value
                # whose fallback is FREE (a string concat). It is the one
                # caller that should refuse a tripped node outright — see the
                # selectors' `require_healthy` note (R2 lens B, item 1).
                require_healthy=True,
                # The log label is the ACTUAL routed task ("decompose query",
                # "expand query", …). A hardcoded "query expansion" here made
                # a DECOMPOSE_QUERY timeout read as the anaphora expander and
                # sent the debugging down the wrong path (2026-07-12).
                task_label=_task_display_label(task),
            )
        except OffMainNodeUnavailable:
            logger.debug(f"route({task}): worker pool down — using fallback")
            return fallback
        except Exception as e:
            logger.debug(f"route({task}) worker call failed: {e}")
            return fallback

        try:
            # ⚠ DO NOT COUNT OR RECORD HERE. `route()` delegates to
            # `chat_completion()`, which already folds the response into the
            # usage ring and writes the recording — so doing it again made
            # every worker-routed call (query expansion, decompose, classify,
            # VERIFY) report exactly 2x its tokens into `Trajectory.tokens_in/
            # out` and into the OpenAI `usage` block returned to API clients,
            # and wrote every §4BG fixture TWICE (once kind="chat_completion",
            # once kind="route") into the mining corpus.
            #
            # The comment that used to sit here asserted the opposite —
            # "counted here too, not just in chat_completion" — and the test
            # that guarded it was an AST check that each of `route` /
            # `chat_completion` / `_do_stream_chat_completion` CONTAINS a
            # `_note_usage` call, which a redundant call satisfies. A
            # structural proxy for a semantic property, and it forced the
            # defect in (LLM review 2026-08-18, two independent lenses).
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
            return content if content else fallback
        except Exception:
            return fallback

    def _routed_inside_a_request(self) -> bool:
        """§5BI: a routed call that a live request waits for, on a worker pool that IS the main server. As background
        work it parked until that very request was over: always its whole time (12 s, or 600 s for a caller with a
        timeout of its own), then the fallback. A deferred verdict is not waited for (`verifier`'s own rule)."""
        if int(getattr(self, "foreground_requests", 0) or 0) <= 0 or not self._pool_is_main_box(True, False, False, False):
            return False
        from .verifier import deferred_verdict_context
        return not deferred_verdict_context.get()

    def _charge_route_deadline_miss(self, call) -> None:
        """§4KW: charge the node a routed call was waiting on when its deadline
        passed — only if the request had been SENT and left unanswered for
        `_ROUTE_HUNG_SILENCE_S` (time spent queueing for the permit is ours,
        not the node's) with no other gated job of ours on that node. Never
        raises."""
        try:
            key = id(call)
            now = time.monotonic()
            for url, held in list((getattr(self, "_node_run_tasks", None) or {}).items()):
                rec = (held or {}).get(key)
                if rec is None or len(held) != 1:
                    continue
                # alone for the WHOLE hold, not just now (fresh review: a
                # critic verdict that slowed the node and ended at 7 s of
                # 12 got the node charged): the hold's concurrency-seconds
                # equal its length only if nobody of ours shared it.
                self._settle_conc(held)
                hold = now - float(rec[2])
                if hold >= _ROUTE_HUNG_SILENCE_S and float(rec[0]) <= hold * 1.02 + 0.01:
                    self.circuit_breaker.record_failure(url)
        except Exception:  # noqa: BLE001 — attribution never raises
            pass

    @staticmethod
    def _route_content(data, fallback):
        """The text of a routed answer, or ``fallback`` (shared by both route() paths)."""
        try:
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
            return content if content else fallback
        except Exception:
            return fallback

    async def warm_up_workers(self) -> None:
        """Fire a tiny throwaway generation at every worker/critic node so its
        model weights + Metal/CUDA state and per-slot KV are hot BEFORE the
        first real (user-critical-path) call (2026-07-12).

        Why: measured on the live worker (Gemma 4 E4B on an M4 Mini) — a warm
        query-expansion call is ~1.9s, but the FIRST call after a (co-)restart
        pays model-load / prefill latency, blowing the short `route()` timeout
        and falling back for no reason. That cold miss happens on EVERY restart
        (and the operator restarts a lot while iterating), which is the bulk of
        the `Nova: ReadTimeout` lines. Paying it here, in the BACKGROUND at
        startup, moves the cost off the user's first request. Best-effort:
        never raises, and each node warms with one request per slot the node
        actually advertises, once per distinct node URL.
        """
        # ⚠ DE-DUPLICATE BY URL ACROSS POOLS. `--worker-nodes` and
        # `--critic-nodes` are byte-identical in the shipping topology, so
        # iterating both pools unconditionally warmed the SAME box twice —
        # six generations at boot against one node, three of them pure waste
        # competing with the three that mattered (R4 lens B, NEW-7).
        _seen_urls = set()
        for pool_attr, label in (("worker_clients", "worker"),
                                  ("critic_clients", "critic")):
            clients = getattr(self, pool_attr, None) or []
            for node in clients:
                _url = node.get("url") or ""
                if _url in _seen_urls:
                    logger.debug("warm_up: %s node %s already warmed via "
                                 "another pool — skipping", label, _url)
                    continue
                _seen_urls.add(_url)
                if _url and _same_server(_url, self.__dict__.get("upstream_url", "")):
                    # §4ZR: a pool on the main server has no path or slot of
                    # its own to warm (the keepalive loop skips it likewise)
                    logger.debug("warm_up: %s node %s is the main server — skipping", label, _url)
                    continue
                payload = {
                    "model": node.get("model", "default"),
                    "messages": [{"role": "user", "content": "ok"}],
                    "max_tokens": 1, "temperature": 0.0,
                    "stream": False,
                    "chat_template_kwargs": _mp.no_think_kwargs(),
                }
                # Fire the -np per-slot warmups CONCURRENTLY. Awaiting them in
                # series (the old loop) just re-grabs the one slot that freed
                # first, leaving the other slots cold — the opposite of the
                # stated "all -np slots get hot" intent. `off_main_only=True` is
                # essential: without it a DOWN node makes each warmup fall back
                # to the main 35B (3 pings × a dead node burned 3 main-slot
                # generations AND could evict the freshly-warmed main prefix
                # cache — the sibling keepalive_workers already passes it).
                # ⚠ THE NODE'S OWN `-np`, not a hardcoded 3. The docstring
                # below promised "a per-slot request so all `-np` slots get
                # hot" and then fired exactly three regardless — over-warming
                # a 1-slot box by 3x and under-warming a 4-slot one (R4 lens
                # B, NEW-7). `_node_capacity` already probes this number.
                _slots = max(1, await self._node_capacity(node))

                def _one():
                    return self.chat_completion(
                        dict(payload), use_worker=(label == "worker"),
                        use_critic=(label == "critic"),
                        is_background=True, timeout=30.0,
                        off_main_only=True, task_label="warmup")

                # ⚠ WARMUP FAILURES DO NOT REACH THE BREAKER (see the
                # `task_label != "warmup"` guard in the pool branches). R5
                # fixed this by narrowing the fan-out to `_slots - 1`, on
                # the reasoning that the default `_slots` of 3 equalled
                # `failure_threshold`. But Nova advertises FOUR slots, so
                # `_slots - 1` is 3 again — the fix restored the exact
                # collision for the only multi-slot node we actually run
                # (R6 lens A). It also never covered the live shape for
                # this box: a node that answers the first ping and then
                # fails the batch under Metal OOM.
                #
                # The real error was treating a boot ping as evidence. A
                # warmup against a node that is still coming up carries no
                # information the breaker should act on, and the cost of
                # acting on it is 60s of degraded query expansion at exactly
                # the moment warmup exists to prevent it. Probing with one
                # first is kept anyway — it stops us firing N doomed
                # requests at a node we already know is down.
                # ⚠ PROBE WITH ONE, THEN FAN OUT. Firing all `_slots` at once
                # is how boot warmup TRIPPED THE BREAKER IT EXISTS TO SERVE:
                # an unprobeable node yields the default 3, and 3 is exactly
                # `NodeCircuitBreaker.failure_threshold`, so a node still
                # coming up recorded three concurrent failures and opened its
                # own breaker — 60s of degraded query expansion on every
                # co-restart, at precisely the moment warmup is supposed to
                # prevent it (R5 lens A). One failure for a down node is
                # information; three is a self-inflicted outage.
                first = await asyncio.gather(_one(), return_exceptions=True)
                results = list(first)
                if not isinstance(first[0], BaseException) and _slots > 1:
                    results += list(await asyncio.gather(
                        *[_one() for _ in range(_slots - 1)],
                        return_exceptions=True))
                elif isinstance(first[0], BaseException):
                    # The node was down when we sized it, so the capacity we
                    # just cached is a guess with a 300s TTL. Boot is the
                    # WORST moment to freeze that guess — a node that comes
                    # up ten seconds later would stay mis-sized for five
                    # minutes. Let the next dispatch re-probe.
                    self._node_cap_retry_at.pop(node.get("url") or "", None)
                ok = sum(1 for r in results if not isinstance(r, BaseException))
                if ok:
                    pretty_log(
                        "Node Warmup",
                        f"{label} node {node.get('model')} pre-warmed "
                        f"({ok}/{len(results)} slots)",
                        icon=Icons.NODE_WORKER,
                    )
                else:
                    # Every warmup failed — log at debug (a dead node at boot is
                    # expected during a co-restart), do NOT claim "pre-warmed".
                    logger.debug("warm_up %s %s: all warmups failed (%s)",
                                 label, node.get("url"),
                                 next((r for r in results
                                       if isinstance(r, BaseException)), "?"))

    async def keepalive_workers(self, interval_s: float = 45.0) -> None:
        """Long-lived loop that keeps each worker/critic node's network path
        warm (2026-07-12). ``warm_up_workers`` only covers the FIRST request
        after boot; a Tailscale/WireGuard peer's direct path re-cools after an
        idle period, so a node that sits idle between requests — OR during a
        long tool-execution phase WITHIN a request — pays path-establishment
        again and trips the short ``route()`` timeout at BOTH ends of a request
        (observed: front-of-request query expansion AND the finalize route both
        ReadTimeout at exactly 5s, on a request whose worker sat idle ~105s
        during sandbox work). A tiny ping every ``interval_s`` keeps the path
        (and one slot) hot so ``route()`` stays on its ~0.6-1.9s warm path.

        Best-effort and self-contained: a per-node failure is logged at debug
        and never escapes the loop; a task cancel (shutdown) ends it cleanly.
        No worker/critic pool ⇒ returns immediately (no idle spin, no main-node
        traffic — this only ever touches off-main nodes). Interval is tunable
        via ``GHOST_WORKER_KEEPALIVE_S`` (≤0 disables; wired in main.py)."""
        if not (getattr(self, "worker_clients", None)
                or getattr(self, "critic_clients", None)):
            return
        # Heartbeats log TRANSITIONS, not ticks (a ping line every 45s was
        # pure spam in the live stream): one WARNING when a node stops
        # answering, one line when it comes back — silence in between.
        down: set = set()
        busy_fails: dict = {}
        while True:
            try:
                await asyncio.sleep(interval_s)
            except asyncio.CancelledError:
                return
            # ⚠ ONE PING PER PHYSICAL NODE. worker and critic are the same
            # box in the shipping topology, so this pinged Nova TWICE every
            # 45s — and both pings bypass the concurrency gate
            # (`_slot_wait = None` for keepalive), so it was two un-gated
            # requests per interval against a node of unknown `-np`
            # (R4 lens B, NEW-7/NEW-8).
            _pinged = set()
            for pool_attr, label in (("worker_clients", "worker"),
                                     ("critic_clients", "critic")):
                for node in getattr(self, pool_attr, None) or []:
                    url = node.get("url")
                    if url in _pinged:
                        continue
                    _pinged.add(url)
                    if url and _same_server(url, self.__dict__.get("upstream_url", "")):
                        # §4ZR: a pool that points at the main server has no
                        # network path to keep warm, and the docstring's "never
                        # the main node" held only while no pool did
                        continue
                    try:
                        payload = {
                            "model": node.get("model", "default"),
                            "messages": [{"role": "user", "content": "ok"}],
                            "max_tokens": 1, "temperature": 0.0,
                            "stream": False,
                            "chat_template_kwargs": _mp.no_think_kwargs(),
                        }
                        await self.chat_completion(
                            payload, use_worker=(label == "worker"),
                            use_critic=(label == "critic"),
                            is_background=True, timeout=30.0,
                            # A failed ping must NEVER burn the single main
                            # slot as a "fallback" — a max_tokens=1 hit on the
                            # 35B every 45s for as long as a node stays down.
                            off_main_only=True,
                            task_label="keepalive",
                        )
                    except Exception as e:  # noqa: BLE001 — best-effort
                        logger.debug("keepalive %s %s failed: %s",
                                     label, url, e)
                        # §4MX: BUSY IS NOT DOWN. The ping skips our permit
                        # gate but queues in llama-server behind our own
                        # requests on a full node, and timed out: "stopped
                        # answering" was logged 21 times in a month while
                        # the node was serving us. A node holding our
                        # requests is answering; if it is really dead those
                        # requests fail, release their permits, and the next
                        # ping reports it.
                        # …bounded: a node that hangs while holding our
                        # requests is down after _KEEPALIVE_BUSY_FAILS
                        # busy-excused misses in a row (~4 min at 45 s).
                        # judged at the MISS, as the breaker judges it (r4)
                        if _ping_excused(self, url or ""):
                            busy_fails[url] = busy_fails.get(url, 0) + 1
                            if busy_fails[url] < _KEEPALIVE_BUSY_FAILS:
                                logger.debug("keepalive %s %s: node busy with "
                                             "our own requests — not down",
                                             label, url)
                                continue
                        if url not in down:
                            down.add(url)
                            pretty_log(
                                "Node Keepalive",
                                f"{label} node {node.get('model')} stopped "
                                f"answering ({type(e).__name__}) — pings "
                                f"continue silently; recovery will be logged",
                                level="WARNING", icon=Icons.WARN,
                            )
                    else:
                        busy_fails.pop(url, None)
                        if url in down:
                            down.discard(url)
                            pretty_log(
                                "Node Keepalive",
                                f"{label} node {node.get('model')} recovered",
                                icon=Icons.NODE_WORKER,
                            )

    async def close(self):
        """Close every client. ⚠ A raise anywhere used to leak the rest:
        `self.http_client.aclose()` was the first statement, so one bad
        upstream socket left all six node pools open (R4 lens B, NEW-10).
        Shutdown is exactly where partial completion is worthless."""
        import contextlib
        with contextlib.suppress(Exception):
            await self.http_client.aclose()
        for attr in ('worker_clients', 'vision_clients',
                     'coding_clients', 'image_gen_clients', 'critic_clients'):
            for node in getattr(self, attr, []) or []:
                client = node.get("client") if isinstance(node, dict) else None
                if client is None:
                    continue
                with contextlib.suppress(Exception):
                    await client.aclose()
        # The gate's state is per-client-instance; leaving it populated makes
        # a reused object account for permits against clients that are gone.
        self._node_slots.clear()
        self._node_slot_caps.clear()
        # Rates and context windows are per-URL, and a reconfigure can point
        # the same URL at a different model — stale rates would size the
        # first calls against hardware that is no longer there.
        self.node_throughput.clear()
        self._node_slot_built_cap.clear()
        self._node_slot_locks.clear()
        self._node_cap_retry_at.clear()

    def get_vision_node(self, target_model: Optional[str] = None, *,
                               require_healthy: bool = False) -> Optional[Dict[str, Any]]:
        vision_clients = getattr(self, 'vision_clients', [])
        if not vision_clients:
            return None

        if target_model:
            target_lower = target_model.lower()
            for node in vision_clients:
                if target_lower in node["model"].lower() and self.circuit_breaker.is_available(node["url"]):
                    return node

        if not hasattr(self, '_vision_index'):
            self._vision_index = 0

        # Round-robin with circuit-breaker filtering. Without this a dead
        # vision node stayed in rotation forever, eating 600 s timeouts on
        # every request before the agent fell back.
        for _ in range(len(vision_clients)):
            node = vision_clients[self._vision_index]
            self._vision_index = (self._vision_index + 1) % len(vision_clients)
            if self.circuit_breaker.is_available(node["url"]):
                return node
        # All nodes tripped — return first anyway (the call will fail and
        # the breaker cooldown will extend).
        # ⚠ WITH ONE NODE PER POOL — the shipping topology — this line is
        # what makes the breaker inert: `is_available()` can say NO for
        # every node and the request still goes out. That is DELIBERATE
        # for callers whose alternative is worse than a sick node:
        # `keepalive` is the most FREQUENT recovery detector, and
        # warmup/verify have expensive fallbacks. (It is not the only
        # one, and refusal is not permanent: `is_available` promotes
        # open -> half_open after the cooldown and then returns True to
        # EVERY caller, `require_healthy` included, and any success
        # re-closes the breaker. R4 lens B measured this — an earlier
        # version of this comment claimed "a pool that refuses can
        # never observe healing", which is false and was repeated
        # verbatim at five sites and in a test docstring. The real cost
        # of refusing is a recovery delayed by at most one cooldown.) Callers with a FREE fallback pass
        # `require_healthy=True` and handle None — they get the
        # fail-fast; nobody else pays for it (LLM review R2 lens B,
        # item 1: refuse-and-degrade globally would turn a sick node
        # into a main-model dogpile).
        if require_healthy:
            return None
        return vision_clients[0]

    def get_worker_node(self, target_model: Optional[str] = None, *,
                               require_healthy: bool = False) -> Optional[Dict[str, Any]]:
        worker_clients = getattr(self, 'worker_clients', [])
        if not worker_clients:
            return None

        if target_model:
            target_lower = target_model.lower()
            for node in worker_clients:
                if target_lower in node["model"].lower() and self.circuit_breaker.is_available(node["url"]):
                    return node

        if not hasattr(self, '_worker_index'):
            self._worker_index = 0

        # Round-robin with circuit breaker filtering
        for _ in range(len(worker_clients)):
            node = worker_clients[self._worker_index]
            self._worker_index = (self._worker_index + 1) % len(worker_clients)
            if self.circuit_breaker.is_available(node["url"]):
                return node
        # All nodes tripped — return first anyway (will fail and extend cooldown)
        # ⚠ WITH ONE NODE PER POOL — the shipping topology — this line is
        # what makes the breaker inert: `is_available()` can say NO for
        # every node and the request still goes out. That is DELIBERATE
        # for callers whose alternative is worse than a sick node:
        # `keepalive` is the most FREQUENT recovery detector, and
        # warmup/verify have expensive fallbacks. (It is not the only
        # one, and refusal is not permanent: `is_available` promotes
        # open -> half_open after the cooldown and then returns True to
        # EVERY caller, `require_healthy` included, and any success
        # re-closes the breaker. R4 lens B measured this — an earlier
        # version of this comment claimed "a pool that refuses can
        # never observe healing", which is false and was repeated
        # verbatim at five sites and in a test docstring. The real cost
        # of refusing is a recovery delayed by at most one cooldown.) Callers with a FREE fallback pass
        # `require_healthy=True` and handle None — they get the
        # fail-fast; nobody else pays for it (LLM review R2 lens B,
        # item 1: refuse-and-degrade globally would turn a sick node
        # into a main-model dogpile).
        if require_healthy:
            return None
        return worker_clients[0]

    def get_coding_node(self, target_model: Optional[str] = None, *,
                               require_healthy: bool = False) -> Optional[Dict[str, Any]]:
        coding_clients = getattr(self, 'coding_clients', [])
        if not coding_clients:
            return None

        if target_model:
            target_lower = target_model.lower()
            for node in coding_clients:
                if target_lower in node["model"].lower() and self.circuit_breaker.is_available(node["url"]):
                    return node

        if not hasattr(self, '_coding_index'):
            self._coding_index = 0

        # Round-robin with circuit-breaker filtering — same rationale as
        # `get_vision_node`. Coding requests are slow; hitting a dead node
        # was burning the user's request budget on guaranteed timeouts.
        for _ in range(len(coding_clients)):
            node = coding_clients[self._coding_index]
            self._coding_index = (self._coding_index + 1) % len(coding_clients)
            if self.circuit_breaker.is_available(node["url"]):
                return node
        # ⚠ WITH ONE NODE PER POOL — the shipping topology — this line is
        # what makes the breaker inert: `is_available()` can say NO for
        # every node and the request still goes out. That is DELIBERATE
        # for callers whose alternative is worse than a sick node:
        # `keepalive` is the most FREQUENT recovery detector, and
        # warmup/verify have expensive fallbacks. (It is not the only
        # one, and refusal is not permanent: `is_available` promotes
        # open -> half_open after the cooldown and then returns True to
        # EVERY caller, `require_healthy` included, and any success
        # re-closes the breaker. R4 lens B measured this — an earlier
        # version of this comment claimed "a pool that refuses can
        # never observe healing", which is false and was repeated
        # verbatim at five sites and in a test docstring. The real cost
        # of refusing is a recovery delayed by at most one cooldown.) Callers with a FREE fallback pass
        # `require_healthy=True` and handle None — they get the
        # fail-fast; nobody else pays for it (LLM review R2 lens B,
        # item 1: refuse-and-degrade globally would turn a sick node
        # into a main-model dogpile).
        if require_healthy:
            return None
        return coding_clients[0]

    def get_critic_node(self, target_model: Optional[str] = None, *,
                               require_healthy: bool = False) -> Optional[Dict[str, Any]]:
        """Round-robin pick from the critic pool, skipping tripped nodes.

        Mirrors `get_coding_node`. Returns None when no critic pool is
        configured so callers fall back to their existing path (worker
        route → foreground) without special-casing.
        """
        critic_clients = getattr(self, 'critic_clients', [])
        if not critic_clients:
            return None

        if target_model:
            target_lower = target_model.lower()
            for node in critic_clients:
                if target_lower in node["model"].lower() and self.circuit_breaker.is_available(node["url"]):
                    return node

        if not hasattr(self, '_critic_index'):
            self._critic_index = 0

        for _ in range(len(critic_clients)):
            node = critic_clients[self._critic_index]
            self._critic_index = (self._critic_index + 1) % len(critic_clients)
            if self.circuit_breaker.is_available(node["url"]):
                return node
        # ⚠ WITH ONE NODE PER POOL — the shipping topology — this line is
        # what makes the breaker inert: `is_available()` can say NO for
        # every node and the request still goes out. That is DELIBERATE
        # for callers whose alternative is worse than a sick node:
        # `keepalive` is the most FREQUENT recovery detector, and
        # warmup/verify have expensive fallbacks. (It is not the only
        # one, and refusal is not permanent: `is_available` promotes
        # open -> half_open after the cooldown and then returns True to
        # EVERY caller, `require_healthy` included, and any success
        # re-closes the breaker. R4 lens B measured this — an earlier
        # version of this comment claimed "a pool that refuses can
        # never observe healing", which is false and was repeated
        # verbatim at five sites and in a test docstring. The real cost
        # of refusing is a recovery delayed by at most one cooldown.) Callers with a FREE fallback pass
        # `require_healthy=True` and handle None — they get the
        # fail-fast; nobody else pays for it (LLM review R2 lens B,
        # item 1: refuse-and-degrade globally would turn a sick node
        # into a main-model dogpile).
        if require_healthy:
            return None
        return critic_clients[0]

    def get_image_gen_node(self, target_model: Optional[str] = None, *,
                                  require_healthy: bool = False) -> Optional[Dict[str, Any]]:
        image_gen_clients = getattr(self, 'image_gen_clients', [])
        if not image_gen_clients:
            return None

        if target_model:
            target_lower = target_model.lower()
            for node in image_gen_clients:
                if target_lower in node["model"].lower() and self.circuit_breaker.is_available(node["url"]):
                    return node

        if not hasattr(self, '_image_gen_index'):
            self._image_gen_index = 0

        for _ in range(len(image_gen_clients)):
            node = image_gen_clients[self._image_gen_index]
            self._image_gen_index = (self._image_gen_index + 1) % len(image_gen_clients)
            if self.circuit_breaker.is_available(node["url"]):
                return node
        # ⚠ WITH ONE NODE PER POOL — the shipping topology — this line is
        # what makes the breaker inert: `is_available()` can say NO for
        # every node and the request still goes out. That is DELIBERATE
        # for callers whose alternative is worse than a sick node:
        # `keepalive` is the most FREQUENT recovery detector, and
        # warmup/verify have expensive fallbacks. (It is not the only
        # one, and refusal is not permanent: `is_available` promotes
        # open -> half_open after the cooldown and then returns True to
        # EVERY caller, `require_healthy` included, and any success
        # re-closes the breaker. R4 lens B measured this — an earlier
        # version of this comment claimed "a pool that refuses can
        # never observe healing", which is false and was repeated
        # verbatim at five sites and in a test docstring. The real cost
        # of refusing is a recovery delayed by at most one cooldown.) Callers with a FREE fallback pass
        # `require_healthy=True` and handle None — they get the
        # fail-fast; nobody else pays for it (LLM review R2 lens B,
        # item 1: refuse-and-degrade globally would turn a sick node
        # into a main-model dogpile).
        if require_healthy:
            return None
        return image_gen_clients[0]

    #: Backoff between image-node attempts when it answers 503. Escalating,
    #: and long enough in total (45 s) to cover a node whose preflight is
    #: re-running — see the comment at the retry site.
    _IMAGE_WARMUP_BACKOFF = (10.0, 35.0)

    async def generate_image(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generates an image by posting to an image generation node.
        """
        image_gen_clients = getattr(self, 'image_gen_clients', [])
        if not image_gen_clients:
            raise Exception("No image generation nodes available")

        node = self.get_image_gen_node(payload.get("model"))
        if not node:
            raise Exception("Could not find a valid image generation node")

        # Image generation is slow by nature; give the permit wait room, but
        # keep it bounded like every other node path.
        # ⚠ A DEADLINE ACROSS ALL THREE ATTEMPTS, not a fresh budget each
        # time. `for attempt in range(3)` each spending the full permit wait
        # meant 3 x 90s plus backoffs — roughly 273 SECONDS of pure queueing
        # for one image request (R5 lens B). Same defect as the pool loop in
        # `_do_chat_completion`, one function over; fixed the same way.
        # §4QG-b: the image node is ONE slot and a render takes 70-230 s (245-375 s since §4VJ), so
        # the 90 s chat-node permit wait failed the second of two image calls
        # in one batch (agent.py gathers them) as SATURATED while it only had
        # to wait its turn. Wait as long as the NODE would queue it
        # (IMAGE_NODE_SLOT_WAIT_S = its BUSY_WAIT_TIMEOUT), bounded by what
        # this request has left.
        _img_budget = image_node_slot_wait_s(payload)
        _img_deadline = time.monotonic() + _img_budget

        def _img_slot_wait_now() -> float:
            # ⚠ `_MIN_ACQUIRE`, NOT 0.0 — and passed as a CALLABLE below.
            # This function never received either half of the R6 `_node_slot`
            # rework, 200 lines above it. Both defects were live here:
            #   * `max(0.0, …)` handed attempts 2 and 3 a hard 0.0 once
            #     attempt 1 had consumed the budget, and
            #     `wait_for(sem.acquire(), 0.0)` REFUSES even a completely
            #     free semaphore — measured a node that became free at t=3.0
            #     still failing at 5.01s. That is the exact defect
            #     `_MIN_ACQUIRE` was created for, one function away from the
            #     constant.
            #   * as an argument expression it was evaluated BEFORE
            #     `_node_slot` ran the `/props` probe, so the probe was spent
            #     outside the budget (stated 4.00s, elapsed 5.01s). The
            #     image-gen node is a Jetson that never answers `/props`, so
            #     that is the live path (R7 lens A).
            return max(_MIN_ACQUIRE, _img_deadline - time.monotonic())

        for attempt in range(3):
            try:
                pretty_log("Image Compute", f"Routing to Image Node ({node['model']})", level="INFO", icon=Icons.IMAGE_GEN)
                with self.main_slot_idle():              # neither the wait for the node nor the render holds an LLM slot
                    async with self._node_slot(node, wait_timeout=_img_slot_wait_now):
                        _t_post = time.monotonic()
                        resp = await node["client"].post("/v1/images/generations", json=payload)
                        _node_s = time.monotonic() - _t_post
                resp.raise_for_status()
                # Record breaker success/failure like every other node path —
                # without it the image-gen breaker never trips, so
                # get_image_gen_node's is_available() filtering was dead code
                # and a dead image node stayed selected across every request.
                if node.get("url"):
                    self.circuit_breaker.record_success(node["url"])
                _out = resp.json()
                # §4QG-c: the node's own time, WITHOUT the permit wait — the
                # tool books it as the render's duration (r3 review M1: a
                # queued call booked wait + render and inflated every later
                # deadline estimate). Private key; image_gen pops it.
                if isinstance(_out, dict):
                    _out["_node_seconds"] = _node_s
                return _out
            except Exception as e:
                _status = getattr(getattr(e, "response", None), "status_code", None)
                # §4QG: what KIND of failure — see `_image_node_failure_kind`.
                _kind = _image_node_failure_kind(e)
                # ⚠ ONLY a NODE fault trips the breaker. This recorded every
                # exception, so one caller-side 400 ("bad prompt") tripped a
                # healthy image node in three attempts — exactly the confusion
                # `_is_node_fault` exists to prevent, applied at 4 of 5 sites
                # and missed here (R2 lens B, item 5). §4QG: nor does "GPU
                # busy" — that is a healthy node serving someone else, and
                # booking it ejected the node for the next caller too.
                # §4QG-c: nor a warm-up 503 — the node ANSWERED (its preflight
                # is re-running, ~20 s+): three of them in the backoff booked
                # three faults and could eject a node that was recovering.
                if node.get("url") and _is_node_fault(e) and _kind not in ("busy", "warmup"):
                    self.circuit_breaker.record_failure(node["url"])
                # §4KD: only a NODE fault is worth a second try. A 4xx repeats
                # identically (a 413 re-sent a 16 MB body three times; a 422
                # cost three round trips), and a read TIMEOUT means the node
                # is still rendering THIS job — re-posting it queues a twin
                # behind it and discards the first. §4QG: neither is a 504
                # (the node's own hard limit), a 507 (OOM), a 500 that says it
                # would repeat, or a busy 503 (each re-post queued another
                # full node busy-wait: 3 × 851 s ≈ 43 min for ONE call).
                # Only warm-up 503s and transient faults go round again.
                #
                # TIMING (§4QG item 5, the node's constants in ImgGen/server.py):
                #   node busy-wait 780 s + node hard limit 750 s + 30 s margin
                #   = 1560 s = IMAGE_NODE_TIMEOUT_S, this pool's httpx read timeout (the node sends
                #   nothing until done), so a request the node accepts is
                #   answered before we give up on it. Warm-up retries cost
                #   10 + 35 s of 503s that return at once, outside that window.
                _retryable = (_is_node_fault(e)
                              and _kind in ("warmup", "transient"))
                if attempt < 2 and _retryable:
                    # A 503 is the node WARMING UP or GPU-busy, and the wait
                    # has to match what the node actually does.
                    # ⚠ The old 8 s x 3 was sized for a "~5-10 s model load"
                    # that no longer exists: readiness is now a REAL 1-step
                    # preflight generation (~13-20 s measured), and a failed
                    # one retries five times with a 20 s delay. Three 8 s
                    # sleeps cannot outlast even the happy path, so a request
                    # arriving during a restart burned all three attempts and
                    # surfaced "generation failed" for a node that was simply
                    # starting. GPU-busy is the other 503 and is worth waiting
                    # on too — a generation runs minutes, so a short backoff
                    # helps nobody.
                    _is_503 = _status == 503
                    _wait = self._IMAGE_WARMUP_BACKOFF[attempt] if _is_503 else 2 ** attempt
                    pretty_log("Image Node Retry",
                               f"Attempt {attempt+1} failed: {type(e).__name__}: {e}"
                               + (f" — 503, waiting {_wait:.0f}s for warmup/GPU" if _is_503 else ""),
                               level="WARNING", icon=Icons.WARN)
                    await asyncio.sleep(_wait)
                    # Try to get next node if possible
                    node = self.get_image_gen_node()
                else:
                    # the node's own `detail` (a 400 "reference image 0 is not
                    # a PNG/JPEG/WEBP") used to be thrown away here; the model
                    # saw only "400 Bad Request" and an MDN link
                    raise Exception(
                        f"Image generation failed"
                        f"{' after 3 attempts' if attempt >= 2 else ''}: {_node_error_detail(e)}"
                        f"{_IMAGE_NO_RETRY_HINT.get(_kind, '')}")

    def _on_node_success(self, node: Dict[str, Any], resp: Any,
                         pool_leg: str, task_label: str = "",
                         concurrency: int = 1) -> Any:
        """The ONE place a healthy pool response is recorded.

        The breaker reset and the throughput sample are two readings of the
        same event, and this used to be five copy-pasted pairs across the
        pool branches — the shape in which one reading drifts out of one
        branch and nobody notices for months.

        ⚠ A HEARTBEAT DOES NOT VOUCH FOR THE NODE, and the asymmetry below is
        deliberate. The 45s keepalive is `max_tokens=1` with the content
        "ok"; it completes in well under a second on a node that is fully
        saturated, so it CANNOT observe the failure mode that trips the
        breaker (a 12k-token prefill overrunning its budget). Live evidence,
        req 08766aa1: the breaker opened on three real timeouts at +101s and
        a keepalive closed it again at **+108s — 7s into a 60s cooldown**,
        while every real request was still failing. A failing heartbeat is
        still admissible in the other direction: it is the cheapest request
        we can make, so if even that fails the node is genuinely unreachable.
        Evidence of sickness, never evidence of health.
        """
        data = _stamp_leg(resp.json(), pool_leg)
        url = node.get("url") or ""
        if task_label not in ("keepalive", "warmup"):
            self.circuit_breaker.record_success(url)
        elif url:
            self.circuit_breaker.record_ping_ok(url)            # §4VS-4: when it last answered, nothing more
        # Learned from every real call regardless of label — the sampling
        # floors in `NodeThroughput.observe` already reject a 1-token ping.
        # The concurrency is what makes the sample comparable across regimes.
        self.node_throughput.observe(url, data, concurrency=concurrency)
        return data

    def plan_distill(self, budget_s: float, *, use_critic: bool = False,
                     **kwargs: Any) -> DistillPlan:
        """Size an off-main distillation to fit ``budget_s`` on this pool.

        Returns a plan whose `feasible=False` means DO NOT POST — the caller
        should take its fallback. That refusal is load-bearing: the original
        defect posted a distillation with 6s of deadline left against a job
        needing 27s, burning a worker slot on a request that could not
        finish (req 08766aa1, the 4th URL).
        """
        pool = (getattr(self, "critic_clients", None) if use_critic
                else getattr(self, "worker_clients", None)) or []
        # A caller that is ABOUT to fan out says so: the whole wave is planned
        # before any of it is in flight, so in-flight is 0 and tells us
        # nothing. This is the first-wave blind spot that survived the slow
        # tracker — every plan in a burst was built from pre-burst rates.
        # ⚠ SIZE FOR A SYNTHETIC NODE NO POOL MEMBER IS WORSE THAN. The first
        # version took `min(plans, key=char_limit)`, which is wrong on a pool
        # that is not dominated: `char_limit` projects the PREFILL rate alone,
        # so the smallest-chars plan is also the LARGEST-tokens plan, and
        # round-robin can hand it to the node that cannot pay for the decode.
        # Review measured the case — A [1000 prefill, 8 decode], B [120, 60]:
        # the chosen plan cost **99.2s against a 42s budget** on A, producing
        # exactly the doomed request, ReadTimeout and node-fault this module
        # exists to remove. `plan_worst_of` takes the pool-wise minimum of
        # EACH rate and the smallest advertised context.
        # ⚠ AND IT MUST NOT UNDER-COUNT. The declared fan-out is what THIS
        # caller is about to create; the node may already be serving other
        # traffic (this deployment points --worker-nodes AND --critic-nodes at
        # the same box, so a turn-gate verify shares these slots). Take the
        # larger of "what I am about to do" and "what is already running,
        # plus me".
        _declared = int(kwargs.pop("concurrency", 1) or 1)
        _busiest = max(
            [self._node_inflight(n.get("url") or "") for n in pool] or [0])
        # §5BI: Splash's gate is wider than what it runs together (`_node_capacity`)
        _cap = max([_engine.RUNS_AT_ONCE if self._on_splash_main(n.get("url") or "")
                    else self._node_slot_built_cap.get(n.get("url") or "", 0) for n in pool] or [0]) or None
        _conc = max(1, _declared, _busiest + 1)
        # The gate itself guarantees no more than `cap` run at once, so a
        # larger number is planning for a node that cannot exist — and it is
        # the over-count that produced blanket refusals.
        kwargs["concurrency"] = min(_conc, _cap) if _cap else _conc
        return self.node_throughput.plan_worst_of(
            [n.get("url") or "" for n in pool], budget_s, **kwargs)

    def note_distill_density(self, prompt_chars: int, response: Any) -> bool:
        """Teach the corpus-wide chars/token from a prompt we actually sent.

        The caller knows how many characters it put in; llama.cpp reports how
        many tokens they became. That ratio was the last hand-tuned constant
        in the sizing path, and it is the one that decides whether a
        CJK/markup-dense page overruns the budget a Latin page fits.
        """
        try:
            # §5AN: the WHOLE prompt. Splash 1.9.2's prompt_n leaves the cached part out.
            return self.node_throughput.observe_density(
                prompt_chars, _engine.prompt_whole(response))
        except Exception:                                       # noqa: BLE001
            return False

    def note_distill_timeout(self, prompt_tokens: float, max_tokens: float,
                             burned_s: float, *, concurrency: int = 1) -> bool:
        """§4UZ: a worker distill ran into its time limit — a timeout carries
        no ``timings``, so the tracker is told what was asked and how long it
        did not fit in (`NodeThroughput.observe_timeout`). The pool member
        that served it is not known here; every worker node is told (the plan
        is made for the worst of them anyway)."""
        learned = False
        try:
            for n in (getattr(self, "worker_clients", None) or []):
                learned = self.node_throughput.observe_timeout(
                    n.get("url") or "", prompt_tokens, max_tokens, burned_s,
                    concurrency=concurrency) or learned
        except Exception:                                       # noqa: BLE001
            return learned
        return learned

    @staticmethod
    def _settle_conc(held: Dict[int, list]) -> None:
        """Charge everyone currently holding for the interval just ended."""
        if not held:
            return
        now = time.monotonic()
        n = len(held)
        for rec in held.values():
            rec[0] += (now - rec[1]) * n
            rec[1] = now

    def _node_inflight(self, url: str) -> int:
        """How many OTHER requests are holding this node's permits right now.

        ⚠ RETURNS 0 FOR AN IDLE NODE. It used to return `max(1, ...)`, which
        made "idle" and "we cannot tell" the same value — and the caller then
        added one on top, so a genuinely idle node could never be planned at
        concurrency 1: every single-shot distill had its decode halved for
        company that was not there.
        """
        try:
            sem = self._node_slots.get(url)
            cap = self._node_slot_built_cap.get(url)
            if sem is None or not cap:
                return 0
            return max(0, min(int(cap), int(cap) - int(sem._value)))
        except Exception:                                       # noqa: BLE001
            return 0

    def _run_concurrency(self, url: str = "") -> int:
        """Average concurrency this request has actually experienced so far.

        ⚠ KEYED BY (task, url). Keying by task alone meant a task holding a
        permit on node A and then acquiring one on node B read A's figure for
        B — and popped A's entry when B's block exited.
        """
        try:
            key = id(asyncio.current_task())
            held = self._node_run_tasks.get(url) or {}
            rec = held.get(key)
            if rec is None:
                return 1
            now = time.monotonic()
            n = len(held)
            acc = rec[0] + (now - rec[1]) * n
            dur = now - rec[2]
            if dur <= 0:
                return max(1, n)
            return max(1, int(round(acc / dur)))
        except Exception:                                       # noqa: BLE001
            return 1

    def _note_node_model(self, url: str, model_path) -> None:
        """§4VM: remember the model file a node's own ``/props`` named."""
        if url and isinstance(model_path, str) and model_path:
            models = self.__dict__.setdefault("_node_models", {})
            if models.get(url) != model_path:
                models[url] = model_path
                self.__dict__.setdefault("_node_profile_memo", {}).pop(url, None)

    def node_profile(self, node) -> Optional["_mp.ModelProfile"]:
        """§4VM: the profile of the model a node runs. A node that IS the
        main server (the vision pool points at it) gets the main profile, so
        one server is never spoken to in two dialects. Otherwise: the model
        file its ``/props`` named; only when that fits no profile (or was
        never read), its configured label; None when neither fits (the node
        is then sent requests as written).

        The file is read once, by the capacity probe at first contact: a node
        restarted on another model keeps its profile until the agent restarts."""
        url = (node or {}).get("url") or ""
        if url and _same_server(url, self.__dict__.get("upstream_url", "")):
            return _mp.main()
        memo = self.__dict__.setdefault("_node_profile_memo", {})
        known = _mp.profiles()
        hit = memo.get(url)
        if hit is not None and hit[0] is known:
            return hit[1]
        prof = (_mp.resolve(known, self.__dict__.get("_node_models", {}).get(url))
                or _mp.resolve(known, (node or {}).get("model")))
        if url:
            memo[url] = (known, prof)
        return prof

    def _for_node(self, node, payload):
        """§4VM: ``payload`` as the model on ``node`` must receive it. §4YP: a
        node that IS the main server gets the main server's engine shaping too."""
        shaped = _mp.shape(payload, self.node_profile(node))
        url = (node or {}).get("url") or ""
        if url and _same_server(url, self.__dict__.get("upstream_url", "")):
            return _engine.shape(shaped)
        return _engine.without_priority(shaped)

    def _on_splash_main(self, url: str) -> bool:
        """§5BI: ``url`` is the main server and Splash runs it. What was learned about its capacity under another
        engine is dropped: a llama's one slot stayed the gate for good after the switch, and the other way round
        the server was not asked for up to five minutes."""
        if not url or not _same_server(url, self.__dict__.get("upstream_url", "")):
            return False
        now = _engine.is_splash()
        seen = self.__dict__.setdefault("_node_cap_engine", {})
        if seen.get(url, now) is not now:
            self._node_slot_caps.pop(url, None)
            self._node_cap_retry_at.pop(url, None)
        seen[url] = now
        return now

    async def _node_capacity(self, node: Dict[str, Any]) -> int:
        """How many requests this node can genuinely serve at once.

        Read from the node's OWN `/props` (`total_slots`) rather than
        configured by hand: the number that matters is llama-server's `-np`,
        and a hand-set copy drifts the moment the operator restarts a node with
        different flags.

        ⚠ A SUCCESSFUL probe is cached forever; a FAILED one is cached only
        briefly. Both used to be permanent, so a node that happened to be down
        at first touch — a co-restart, which happens constantly while
        iterating — was pinned at the default 3 for the entire process
        lifetime. On a `-np 1` node that is 3x over-subscription applied by
        the gate whose only job is to prevent over-subscription: a gate whose
        failure mode is "no gate" (R4 lens B, NEW-6).
        """
        url = node.get("url") or ""
        if self._on_splash_main(url):
            # §5BI: it has no `/props` to ask, and orders its requests itself. The gate leaves room for the calls of
            # a request beside every background call (`_bg_queue_sem`: three): those held all the places, and the
            # owner's check and picture look waited behind them, where no priority could reach
            if time.monotonic() >= self._node_cap_retry_at.get(url, 0.0):
                self._node_cap_retry_at[url] = time.monotonic() + _NODE_CAP_RETRY_S
                try:
                    got = await asyncio.to_thread(_engine.probe_splash, _hs_server_base(url), 5.0)
                    self.node_throughput.note_context(url, got.get("n_ctx"))
                except Exception:  # noqa: BLE001 — the window is a hint for sizing
                    pass
            return self._node_slot_default + _BG_CALLS_AT_ONCE
        cap = self._node_slot_caps.get(url)
        if cap is not None:
            return cap
        # §4QG item 6: an IMAGE node renders one image at a time, full stop
        # (one sd-cli on one GPU). It used to be probed like a llama-server:
        # the Jetson 404'd `/props` before every image call (re-probed every
        # _NODE_CAP_RETRY_S) and the gate fell back to the default 3, so three
        # renders could be posted at once and two only queued on the node,
        # each burning its busy-wait. Known without asking — no probe at all.
        if any(n is node or (url and n.get("url") == url)
               for n in (getattr(self, "image_gen_clients", None) or [])):
            self._node_slot_caps[url] = 1
            self._node_cap_retry_at.pop(url, None)
            return 1
        retry_at = self._node_cap_retry_at.get(url)
        if retry_at is not None and time.monotonic() < retry_at:
            return self._node_slot_default
        cap = self._node_slot_default
        try:
            client = node.get("client")
            if client is not None:
                r = await client.get("/props", timeout=5.0)
                r.raise_for_status()
                data = r.json() or {}
                # ⚠ THE PER-SLOT WINDOW, from the node's OWN /props. The
                # distill sizing used to read `args.max_context` — the MAIN
                # model's 240k — while claiming to size to "the worker's
                # context window", so it never constrained anything. Recorded
                # here because this is the one probe that already runs.
                self.node_throughput.note_context(
                    url, (data.get("default_generation_settings") or {}
                          ).get("n_ctx"))
                # §4VM: and which model the node runs — the send words the
                # thinking switch and the effort level for THAT model.
                self._note_node_model(url, data.get("model_path"))
                raw = data.get("total_slots") or data.get("n_parallel")
                if not (isinstance(raw, int) and raw > 0):
                    # Reached the node but learned nothing — a backend with no
                    # `total_slots`. Retry later rather than pinning the
                    # default forever.
                    self._node_cap_retry_at[url] = (
                        time.monotonic() + _NODE_CAP_RETRY_S)
                    return cap
                cap = raw
                pretty_log("Node Capacity",
                           f"{node.get('model')} advertises {cap} slot(s) "
                           f"— per-node gate sized to match",
                           level="INFO", icon=Icons.NODE_WORKER,
                           durable_only=True)   # §4NV verify: printed mid-turn on first contact
            else:
                # No client to probe — nothing will ever change that.
                self._node_slot_caps[url] = cap
                return cap
        except Exception as e:                                  # noqa: BLE001
            logger.debug("node capacity probe failed for %s (%s) — using "
                         "default %d, re-probing in %ds", url,
                         type(e).__name__, cap, int(_NODE_CAP_RETRY_S))
            self._node_cap_retry_at[url] = time.monotonic() + _NODE_CAP_RETRY_S
            return cap
        self._node_slot_caps[url] = cap
        self._node_cap_retry_at.pop(url, None)
        return cap

    async def _absorb_permits(self, sem: "asyncio.Semaphore",
                              n: int, url: str) -> None:
        """Permanently remove ``n`` permits from ``sem`` (a capacity shrink).

        Acquired and never released — the point is that the node's true `-np`
        is lower than we guessed, so those permits must stop existing. Waiting
        here is correct and unbounded on purpose: the permits become
        unavailable as soon as their current holders finish, and until then
        the node is no more loaded than it already was.
        """
        try:
            for _ in range(max(0, n)):
                await sem.acquire()
        except asyncio.CancelledError:                        # shutdown
            raise
        except Exception as e:                                # noqa: BLE001
            logger.debug("permit absorb failed for %s: %s", url, _err_text(e))

    @asynccontextmanager
    async def _node_slot(self, node: Dict[str, Any],
                         wait_timeout: Optional[float] = None, stand_back: bool = False):
        """Hold one of ``node``'s slots for the duration of a request.

        Raises :class:`NodeSaturated` if no permit arrives within
        ``wait_timeout`` — the caller then knows the node was never asked, so
        nothing about this failure says anything about the node's health.

        ``wait_timeout=None`` BYPASSES the gate (health probes only). It
        deliberately does not mean "wait forever": an unbounded wait here would
        park callers on a wedged node until their own timeouts fired, which is
        the failure mode this gate replaces, not one to reintroduce.

        ``stand_back`` (§5BA): joins the line only when nobody is in it and a slot is free. The line is first come
        first served, and an owner's picture waited behind the seventeen of an unattended task.
        """
        if wait_timeout is None:
            yield
            return
        url = node.get("url") or ""
        # ⚠ A CALLABLE WAIT IS RESOLVED AFTER THE PROBE, not before. R5
        # claimed "a wall-clock deadline absorbs the /props probe for free";
        # false — `wait_timeout=_permit_wait(n)` is an ARGUMENT EXPRESSION,
        # evaluated before this function is even entered, so a 5s probe was
        # still spent entirely outside the attempt's budget (R6 lens A
        # measured a stated 12s budget taking 14.01s). Callers that pass a
        # callable get it evaluated below, once the capacity is known.
        _wait_fn = wait_timeout if callable(wait_timeout) else None
        sem = self._node_slots.get(url)
        # ⚠ FAST PATH ONLY ONCE THE CAPACITY IS AUTHORITATIVE. `_node_slots`
        # is written in exactly one place and never resized, so a semaphore
        # built while the node was unreachable — from the provisional default
        # — used to be permanent. That made the re-probe TTL added alongside
        # this comment INERT: `_node_capacity` was simply never called again.
        # A fix that cannot take effect is the defect class this review keeps
        # finding, so the two halves ship together.
        #
        # `url in self._node_slot_caps` means a probe SUCCEEDED; a failed one
        # records only a retry deadline. So the slow path keeps running —
        # cheaply, without probing, until the deadline elapses — until we
        # have a real number, then never again.
        self._on_splash_main(url)               # §5BI: a cap learned from another engine is not one
        if sem is None or url not in self._node_slot_caps:
            # ⚠ PROBE OUTSIDE ANY LOCK. `_node_capacity` issues a `/props` GET
            # with a 5s timeout; doing that while holding `_node_slots_lock` —
            # ONE lock shared by every node — blocked dispatch to every OTHER
            # node for the duration. R4 made that worse rather than better: it
            # added a 300s re-probe TTL, turning a once-per-process 5s stall
            # into a recurring one, forever, for any node that is unreachable
            # or does not serve `/props`. Measured: a healthy Nova dispatch
            # stalled 5.0s behind the image-gen Jetson's probe, which is not
            # a llama-server and never answers it (R5 lens A).
            cap = await self._node_capacity(node)
            lock = self._node_slot_locks.get(url)
            if lock is None:
                # `setdefault` is atomic here — no await between the miss and
                # the insert, so two coroutines cannot install rival locks.
                lock = self._node_slot_locks.setdefault(url, asyncio.Lock())
            async with lock:
                # ⚠ RE-READ THE AUTHORITY. Probing outside the lock (R5's
                # correct fix for the cross-node stall) means two coroutines
                # racing first touch apply their caps in probe-COMPLETION
                # order, not freshness order: a slow FAILING probe (default 3)
                # could land after a fast SUCCEEDING one (real 1) and win. And
                # because a successful probe populates `_node_slot_caps`, the
                # fast path then locks that wrong value in FOREVER — measured
                # a gate stuck at 3 against a `total_slots=1` node, which
                # live is `--visual-nodes`, i.e. the main 35B's single slot
                # (R6 lens A). A succeeded probe always outranks a default.
                cap = self._node_slot_caps.get(url, cap)
                sem = self._node_slots.get(url)          # re-check under lock
                if sem is None:
                    sem = asyncio.Semaphore(cap)
                    self._node_slots[url] = sem
                    self._node_slot_built_cap[url] = cap
                else:
                    built = self._node_slot_built_cap.get(url, cap)
                    if cap != built:
                        # ⚠ RESIZE, NEVER REPLACE. R4 swapped in a new
                        # Semaphore and claimed the over-subscription window
                        # was "the duration of those requests". False in the
                        # direction that matters: QUEUED WAITERS stay parked
                        # on the old object and keep being admitted through
                        # it, so the window is queue_depth / old_cap x
                        # request_duration — minutes under a fan-out, not
                        # "brief". Measured 4 concurrent in flight against a
                        # total_slots=1 node (R5 lens A).
                        #
                        # Shrinking by permanently acquiring the difference
                        # keeps ONE semaphore, so every waiter — parked or
                        # future — is bounded by the corrected capacity at
                        # every instant. Growing just releases the difference.
                        pretty_log(
                            "Node Capacity",
                            f"{node.get('model') or url}: gate resized "
                            f"{built} -> {cap} (capacity learned after a "
                            f"failed first probe)",
                            level="INFO", icon=Icons.NODE_WORKER)
                        self._node_slot_built_cap[url] = cap
                        if cap > built:
                            for _ in range(cap - built):
                                sem.release()
                        else:
                            # Absorbed in the background: acquiring the
                            # surplus may have to wait for in-flight requests
                            # to finish, and blocking this dispatch on that
                            # would be a self-inflicted stall.
                            asyncio.ensure_future(
                                self._absorb_permits(sem, built - cap, url))
        if _wait_fn is not None:
            wait_timeout = _wait_fn()
            if wait_timeout is None:
                # A callable that resolves to None means "no gate" — the
                # same contract as passing None directly. Without this an
                # `asyncio.wait_for(..., timeout=None)` waits forever, which
                # is the unbounded park this gate exists to replace.
                yield
                return
        _line = self.__dict__.setdefault("_node_waiting", {})
        _until = time.monotonic() + wait_timeout
        _joined, _me = False, object()
        _behind = self.__dict__.setdefault("_node_behind", {}).setdefault(url, [])
        try:
            if stand_back:
                _behind.append(_me)
                while _behind[0] is not _me or _line.get(url) or sem.locked():
                    _left = _until - time.monotonic()
                    if _left <= 0:
                        raise asyncio.TimeoutError()
                    await asyncio.sleep(min(_STAND_BACK_LOOK_S, _left))
            _line[url], _joined = _line.get(url, 0) + 1, True
            await asyncio.wait_for(sem.acquire(), timeout=max(_MIN_ACQUIRE, _until - time.monotonic()))
        except asyncio.TimeoutError:
            # ⚠ Report the capacity the gate is ACTUALLY enforcing.
            # `_node_slot_caps` holds only probes that SUCCEEDED, so after a
            # failed probe this printed "cap None" while the gate was really
            # sized 3 — an operator debugging saturation was shown a number
            # that does not exist (R5 lens A). `:.2f` because sub-second
            # waits rendered as "0s", which reads like a disabled gate.
            raise NodeSaturated(
                f"no free slot on {node.get('model') or url} within "
                f"{wait_timeout:.2f}s "
                f"(cap {self._node_slot_built_cap.get(url, '?')})")
        finally:
            if _joined:
                _line[url] -= 1
            if stand_back:
                _behind.remove(_me)
        # ⚠ RECORD THE CONCURRENCY THIS REQUEST RAN AT. A rate is meaningless
        # without it: on Nova, decode is 31.6 tok/s alone and 12 at 3-way,
        # because a GPU decodes at a roughly FIXED AGGREGATE rate and N
        # requests split it. Learning the loaded number as if it were the
        # node's speed, then planning another loaded request with it, is what
        # left plans 2.6x too large. Normalising by the observed concurrency
        # gives a solo-equivalent rate that can be re-scaled for whatever
        # concurrency the NEXT request will actually see.
        # ⚠ TIME-WEIGHTED, not the value at acquire and not the peak either.
        # A rate is an AVERAGE over the whole request, so the concurrency it
        # must be normalised by is the average concurrency over that same
        # window. Acquire-time UNDER-counts (three distills that start
        # together see 1, 2, 3, so the first records "I ran alone" for a
        # request that spent its life 3-way). Peak OVER-counts symmetrically:
        # a request that ran alone for 95% of its life and had three others
        # join at the end is attributed 4, and since the solo-equivalent is
        # `rate * N^exp`, that inflates the learned rate permanently. Each
        # holder accumulates concurrency-seconds; every acquire and release
        # settles the accumulator for everyone currently holding.
        _task_key = None
        try:
            _task_key = id(asyncio.current_task())
            _held = self._node_run_tasks.setdefault(url, {})
            self._settle_conc(_held)
            _now = time.monotonic()
            _held[_task_key] = [0.0, _now, _now]   # accum, last_ts, start_ts
        except Exception:                                       # noqa: BLE001
            _task_key = None
        try:
            yield
        finally:
            if _task_key is not None:
                try:
                    _held = self._node_run_tasks.get(url) or {}
                    self._settle_conc(_held)
                    _held.pop(_task_key, None)
                    self._settle_conc(_held)
                except Exception:                               # noqa: BLE001
                    pass
            sem.release()

    # ── STALL ATTRIBUTION HELPERS (§4BV R7) ─────────────────────────────
    # ⚠ EVERY ONE OF THESE IS TOTAL. They are reached from the streaming
    # path, and several suites build a client with `LLMClient.__new__(...)`
    # and never run `__init__` — tests/test_stream_idle_timeout.py sets
    # exactly two attributes and then drives `_do_stream_chat_completion`
    # directly. Unguarded instance state reached from the stream path turns
    # a missing attribute into a DEAD USER TURN. This is pure diagnostics;
    # it must never be able to break a stream.
    #
    # (The `BackgroundOnlyLLM` shims in isolation.py / coding_loop.py are NOT a
    # reason: they delegate `stream_chat_completion` to the inner REAL
    # client, so `self` here is never the shim. Checked, not assumed.)
    def _inflight_map(self) -> Dict[str, int]:
        m = getattr(self, "_inflight_by_url", None)
        if m is None:
            m = {}
            self._inflight_by_url = m
        return m

    def _inflight_inc(self, url: str) -> None:
        try:
            m = self._inflight_map()
            m[url] = m.get(url, 0) + 1
        except Exception:  # noqa: BLE001 — diagnostics never break a stream
            pass

    def _inflight_dec(self, url: str) -> None:
        try:
            m = self._inflight_map()
            n = m.get(url, 0) - 1
            if n > 0:
                m[url] = n
            else:
                m.pop(url, None)
        except Exception:  # noqa: BLE001
            pass

    def _own_inflight(self, url: str) -> int:
        """How many requests THIS PROCESS has on the wire to ``url``.

        Streams are counted explicitly. The non-streaming MAIN path and
        `get_embeddings` are both serialised by `_main_node_lock`, so a held
        lock is worth exactly one more in-flight request against the main URL
        and needs no second counter — holding it is what makes that true
        (§5BI: on Splash there is no lock and `_main_call` counts them).

        ⚠ IT CAN ONLY UNDERCOUNT, NEVER OVERCOUNT. Non-streaming POOL traffic
        is not counted here at all. That is the safe direction: the verdict
        below only ACCUSES US when the count provably exceeds a probed
        capacity, so undercounting can lose an accusation but can never
        manufacture one."""
        try:
            n = self._inflight_map().get(url, 0)
        except Exception:  # noqa: BLE001
            return 0
        try:
            if url and url == str(getattr(self, "upstream_url", "") or "") \
                    and self._main_node_lock.locked():
                n += 1
        except Exception:  # noqa: BLE001 — attribution must never raise
            pass
        return n

    @asynccontextmanager
    async def _main_call(self):
        """One non-streamed call to the main server. llama-server: one at a time (`_main_node_lock`). §5BI Splash: no
        lock — it runs several and orders them. The owner's own call (a forced report, a cut reply) waited out a
        background one here, and its timeout began only after the wait. Counted instead, for `_own_inflight`."""
        if not _engine.is_splash():
            async with self._main_node_lock:
                yield
            return
        url = str(getattr(self, "upstream_url", "") or "")
        self._inflight_inc(url)
        try:
            yield
        finally:
            self._inflight_dec(url)

    def _known_slots(self, url: str):
        """The node's advertised `total_slots`, or None if never probed.

        ⚠ ONLY A SUCCESSFUL `/props` PROBE LANDS IN `_node_slot_caps` — a
        failed one records a retry deadline and nothing else — so this is
        never a guess, and "unknown" is never confused with "1". On the
        shipping topology `--visual-nodes` is byte-identical to the upstream
        URL, so main's capacity (1) is populated for free by the first vision
        call: no extra probe, and no verdict at all until a real number
        exists."""
        try:
            return self._node_slot_caps.get(url)
        except Exception:  # noqa: BLE001
            return None

    async def _do_chat_completion(self, payload: Dict[str, Any], use_worker: bool = False, use_vision: bool = False, use_coding: bool = False, use_critic: bool = False, timeout: Optional[float] = None, off_main_only: bool = False, task_label: str = "", require_healthy: bool = False, slot_wait: Optional[float] = None, total_budget: Optional[float] = None, queue_wait: bool = False, is_background: bool = False) -> Dict[str, Any]:
        """
        ``queue_wait`` (§5BA, vision pool): wait in the node's line as long as the line needs (`queue_wait_s`).
        Sends a chat completion request to the upstream LLM with robust retry logic.
        """
        # content the agent read never becomes chat-template control (§4MB)
        from ..utils.prompt_safety import defuse_payload
        payload = defuse_payload(payload)
        # How long a caller will queue for a node permit before giving up.
        # Generous relative to a request, because WAITING is the desired
        # behaviour — the alternative it replaces is not "go faster", it is
        # "flood the node, time out anyway, and take it out of rotation for
        # 60s". Bounded so a wedged node cannot park callers forever.
        _slot_wait = _env_positive("GHOST_NODE_SLOT_WAIT_S", 90.0)
        if slot_wait is not None and task_label != "keepalive":
            # ⚠ EXPLICIT, NOT INFERRED FROM `timeout`. R2 derived the permit
            # budget as `min(_slot_wait, timeout)`, arguing that a caller
            # saying "worthless to me after N seconds" had thereby stated how
            # long it would queue. R4 lens B measured that claim and it is
            # false in both directions:
            #   * the two budgets ADD (timeout=2s, permit freed at 1.9s, HTTP
            #     2.0s -> 3.91s total), so the "total" it described never
            #     existed at any pool size;
            #   * the wait is re-spent PER NODE, because it is computed once
            #     before the retry loop — a 3-node pool spent 3.01s against a
            #     1.0s stated budget, and the overrun grows linearly as nodes
            #     are added.
            # It also silently re-deadlined eight callers to serve one. The
            # mechanism is right for `route()` — whose fallback is a string
            # concat on the user's critical path — so `route()` now asks for
            # it by name, and nobody else is quietly re-timed. The env var
            # stays the CEILING, not the value.
            #
            # ⚠ THE FLOOR IS ON THE TOTAL, and the reserve comes out of the
            # same budget. Flooring at `_MIN_SLOT_WAIT` alone leaves only
            # `5.0 - _MIN_HTTP_FLOOR` = 2.0s of real queueing, which quietly
            # guts the anti-disable guarantee this floor exists to provide
            # (R5 lens B).
            _slot_wait = min(_slot_wait, max(float(slot_wait),
                                             _MIN_SLOT_WAIT + _MIN_HTTP_FLOOR))
        # ⚠ THE HEALTH PROBE MUST NOT QUEUE BEHIND THE TRAFFIC IT IS WATCHING.
        # `keepalive_workers()` is what prints "node X stopped answering"; if
        # its ping waits on the same permits as a research fan-out, a BUSY node
        # reports as a DEAD one — the identical false alarm this change exists
        # to remove, reintroduced one layer down. It skips the gate entirely:
        # one extra in-flight request against a 4-slot node is a rounding
        # error, and an unstarvable probe is the whole point of a probe.
        if task_label == "keepalive":
            _slot_wait = None
        # ⚠ TWO BUDGETS, DELIBERATELY SEPARATE. R5 collapsed them into one
        # and that was a live regression: `_http_cap` clipped EVERY pool
        # caller's generation budget to the queue ceiling, so the verifier's
        # 120s critic budget silently became 30s and dream's 180s became 90s.
        # Measured against the live log (n=39 verdicts): median 24.4s, p90
        # 56.7s, and 28.2% over 30s — so about a quarter of all verdicts
        # would now time out AND be charged to the node as a fault, because
        # a ReadTimeout is a node fault. `GHOST_NODE_SLOT_WAIT_S` documents
        # itself as "how long a caller will queue"; it must not also be the
        # maximum length of a generation (R6 lens A, CRITICAL-2).
        #
        #   _queue_deadline — how long we may spend WAITING for permits,
        #     shared across the whole pool loop. This is R5's genuine fix:
        #     the wait used to be re-spent in full by every node (12/24/36s
        #     at 1/2/3 nodes against a stated 12s).
        #   _total_deadline — queueing AND the request, and ONLY for callers
        #     that opt in with `total_budget`. Those are the callers with an
        #     outer deadline of their own: route() on the critical path, and
        #     the per-URL research distillations, whose `asyncio.wait_for`
        #     cancels fetch+distill and LOSES THE URL if we overrun it.
        _queue_deadline = (None if _slot_wait is None
                           else time.monotonic() + _slot_wait)
        _total_deadline = (None if not total_budget
                           else time.monotonic() + float(total_budget))

        def _permit_wait(untried: int = 1) -> Optional[float]:
            """Share what remains across the attempts still to come.

            ⚠ `untried` INCLUDES the current attempt. It is computed after
            the node is appended to `tried_nodes`, so the caller adds one
            back; without that the final node of every pool was handed
            exactly 0.0s and the gate refused it — even completely idle,
            with every permit free. That is the precise defect the sharing
            exists to prevent, moved from node 2 to node N (R6, both lenses).
            """
            if _queue_deadline is None:
                return None
            remaining = _queue_deadline - time.monotonic()
            if _total_deadline is not None:
                # Never queue into the reserve the request itself needs.
                remaining = min(
                    remaining,
                    _total_deadline - time.monotonic() - _MIN_HTTP_FLOOR)
            return max(_MIN_ACQUIRE, remaining / max(1, untried))

        def _gate_wait(untried: int):
            """The `wait_timeout` to hand the gate for this attempt.

            ⚠ RETURNS A LITERAL `None` FOR KEEPALIVE, not a callable that
            returns None. `_node_slot`'s gate bypass is `if wait_timeout is
            None`, and it is checked BEFORE the callable is resolved — a
            `functools.partial` is truthy, so passing one unconditionally
            defeated the bypass and left the health probe waiting FOREVER on
            a saturated node. That wedges the very detector that reports
            nodes as recovered (caught by the keepalive test hanging).
            """
            if _queue_deadline is None:
                return None
            return partial(_permit_wait, untried)

        _stands_back = queue_wait and _nobody_waits_for_it()

        def _wait_in_line(url: str, since: float) -> float:
            """§5BA: read once the node's size is known; a second node gets what the first one left."""
            ahead = self._node_waiting.get(url, 0) + (len(self._node_behind.get(url, ())) if _stands_back else 0)
            whole = queue_wait_s(max(_slot_wait, float(timeout or 0)), ahead, self._node_slot_built_cap.get(url, 1))
            return max(_MIN_ACQUIRE, whole - (time.monotonic() - since))

        def _main_fallback_budget(t):
            """The budget for the LAST-RESORT main call after the pool failed.

            ⚠ A STATED TOTAL MUST SURVIVE THE FALLBACK. Both fallback arms
            used the caller's raw `timeout` and then raised it to
            `_MAIN_FALLBACK_TIMEOUT_S` (300s), so a caller that stated a 60s
            TOTAL could queue 57s on the pool and then hand the 35B 300s —
            357s for a "60s" budget, on the build's critical path, holding
            the single foreground inference slot (R7 lens A).
            
            The 300s exists because a node-sized budget on the 35B is a
            guaranteed ReadTimeout (2026-07-11), so it cannot simply be
            replaced by what remains — that would reintroduce the very
            regression the comment below documents. Instead: honour the
            remaining total, but never go below a 35B-sized floor.
            """
            floor = max(float(t or 0.0), _MAIN_FALLBACK_MIN_S)
            if _total_deadline is None:
                return max(float(t or 0.0), _MAIN_FALLBACK_TIMEOUT_S)
            remaining = _total_deadline - time.monotonic()
            return max(floor, min(_MAIN_FALLBACK_TIMEOUT_S, remaining))

        def _http_budget(t):
            """The POST budget, or `_BUDGET_BLOWN` if the request cannot finish.

            ⚠ RETURNING THE FLOOR HERE WAS A NODE-FAULT FACTORY. The old
            version clamped to `max(_MIN_HTTP_FLOOR, …)`, so a permit
            acquired with 0.5s left still POSTed — with 3s. That request
            almost always ReadTimeouts, and a ReadTimeout IS a node fault,
            so OUR OWN queueing was charged to the node's breaker. Measured:
            search.py's live parameters, permit freed at 41.5s of a 42s
            window -> POST budget 3.497s -> ReadTimeout -> breaker failure
            recorded (R7 lens A). `deep_research` fans out three at a time,
            which is enough to open it for 60s — the req-0fb69c5f outcome
            through a new door.
            
            `NodeSaturated` exists precisely so "we never asked" is not a
            node fault. When the reserve cannot be met, decline the permit
            and say so, rather than spending it on a doomed request.

            ⚠ EVALUATED AFTER THE PERMIT IS HELD. R5 computed this on the
            line ABOVE the `async with`, i.e. at t=0 before any queueing, so
            it never actually clipped anything: `route()` still measured
            19.95s against its stated 12s, and search.py still lost URLs —
            the very outcome the change was written to prevent.
            """
            if _total_deadline is None:
                return t
            remaining = _total_deadline - time.monotonic()
            if remaining < _MIN_HTTP_FLOOR:
                return _BUDGET_BLOWN
            if t is None:
                # The deadline covers the request too, so a caller that
                # named no timeout still gets one — otherwise the node
                # client's 1200s default applies and the "total" is fiction.
                return remaining
            return min(float(t), remaining)

        # Request prefix-cache reuse on the upstream. llama.cpp's server
        # honours this as an OpenAI-compatible extension; other backends
        # (vLLM, OpenAI-proper) silently ignore unknown fields. Setting
        # it explicitly is insurance: llama.cpp's default is `true` but
        # it can be flipped off globally, and being explicit documents
        # intent for the reader.
        payload.setdefault("cache_prompt", True)
        # True once an off-main pool was tried and every node in it failed.
        # LOCAL, not instance state — concurrent calls must not see each
        # other's fallback status.
        fell_back_from_node = False
        _pool_leg = ""
        _crit_sat = None  # §4MX: see OffMainNodeUnavailable.saturated
        _worker_timed_out = False  # §4UZ: see OffMainNodeUnavailable.timed_out
        # WHICH pool the caller asked for — independent of whether one is
        # configured. `fell_back_from_node` only becomes True when a
        # CONFIGURED pool fails, so a pool that is simply absent skipped every
        # branch: `off_main_only` never raised (silently running on the 35B
        # the caller forbade), and `served_leg` reported `{"served_by":
        # "main", "fell_back_from": ""}` — indistinguishable from a deliberate
        # main call. That is exactly the blindness the stamp was added to
        # remove, and it is why the planner's `use_swarm=True` against an
        # empty pool is invisible today (R2 lenses A and C).
        # ⚠ SET THE FLAG FROM THE REQUEST, not from inside `if node:`. It used
        # to be assigned only after a selector returned a node, so a selector
        # that returns None (which any future "refuse while the breaker is
        # open" change would introduce) left it False — and then
        # `off_main_only` was never consulted and the timeout was stripped to
        # httpx's 1200s default. A trap armed under the next edit (R2 lens B,
        # NEW-4).
        _requested_pool = ("vision" if use_vision else
                           "worker" if use_worker else
                           "critic" if use_critic else
                           "coding" if use_coding else "")
        # Heartbeat traffic logs transitions, not ticks (see keepalive_workers)
        # — its per-ping routing/failure lines stay at debug.
        # Heartbeat-class callers: their whole point is to run constantly, so
        # their failures are a STATE, reported once on transition by
        # `keepalive_workers`, not an event to log per tick. This gated only
        # the WORKER branch — critic, vision, coding and swarm logged
        # unconditionally, so a down Nova emitted a spurious WARNING every 45s
        # forever from the critic leg, and boot warmup produced 15 lines for
        # one unreachable node. The critic branch already special-cased this
        # tuple for its DISPATCH line twenty lines above: the announcement was
        # fixed and the failure was missed (R2 lens B, items 8 + NEW-3).
        _quiet = task_label in ("keepalive", "warmup")
        if use_vision:
            _pool_leg = "vision"
            if getattr(self, 'vision_clients', None):
                target_model = payload.get("model")
                tried_nodes = []
                _busy, _in_line_since = [], time.monotonic()
                _refused, _last_fault = "", ""

                node = self.get_vision_node(target_model, require_healthy=require_healthy)
                if node is None:
                    # Same guard as worker/critic/coding: a pool that yields
                    # nothing must set the fallback flag, or `off_main_only`
                    # is skipped and the timeout is stripped. R2 added this
                    # to three branches and missed the two its explanatory
                    # comment did not sit next to (found independently by R3
                    # lenses A and B).
                    fell_back_from_node = True

                if node:
                    for _ in range(len(self.vision_clients)):
                        if not node:
                            break

                        if node in tried_nodes:
                            target_model = None
                            node = self.get_vision_node(target_model, require_healthy=require_healthy)

                        loop_breaker = 0
                        while node in tried_nodes and loop_breaker < len(self.vision_clients):
                            node = self.get_vision_node(None, require_healthy=require_healthy)
                            loop_breaker += 1

                        # Every vision node has been exhausted — break the
                        # outer retry loop instead of re-appending and
                        # hammering the same dead node again.
                        if node in tried_nodes:
                            break

                        tried_nodes.append(node)

                        pretty_log("Vision Compute", f"Routing request to Vision Node ({node['model']})", level="INFO", icon=Icons.TOOL_DEEP)
                        try:
                            node_payload = payload.copy()
                            node_payload["model"] = node["model"]

                            import json

                            body_bytes = json.dumps(self._for_node(node, node_payload), ensure_ascii=True).encode('ascii', errors='ignore')

                            kwargs = {}
                            _untried = max(1, len(self.vision_clients) - len(tried_nodes) + 1)
                            _line_wait = (partial(_wait_in_line, node.get("url") or "", _in_line_since)
                                          if queue_wait and _slot_wait is not None else _gate_wait(_untried))
                            async with self._node_slot(node, wait_timeout=_line_wait,
                                                       **({"stand_back": True} if _stands_back else {})):
                                _t = _http_budget(timeout)
                                if _t is _BUDGET_BLOWN:
                                    raise NodeSaturated(
                                        f"{node.get('model') or node.get('url')}: "
                                        f"the caller's total budget is spent; "
                                        f"declining the permit rather than "
                                        f"POSTing a request that cannot finish")
                                if _t is not None:
                                    kwargs["timeout"] = _t
                                resp = await self._post_node(node, body_bytes, kwargs, is_background, again=True)
                                # ⚠ READ IT INSIDE THE PERMIT. `_on_node_success`
                                # runs after this block, by which point the gate's
                                # `finally` has already discarded the bookkeeping —
                                # so `observe()` was handed 1 on EVERY call and the
                                # whole normalisation was dead code. Measured: 3
                                # inside the permit, 1 after it.
                                _conc = self._run_concurrency(node.get("url") or "")
                            resp.raise_for_status()
                            return self._on_node_success(node, resp, _pool_leg, task_label, _conc)
                        except Exception as e:
                            if _charge_node_fault(self, node, e, task_label):
                                self.circuit_breaker.record_failure(node["url"])
                            if not _quiet:
                                pretty_log("Vision Node Failed", f"{node['model']}: {_node_error_detail(e)} — trying next", level="WARNING", icon=Icons.WARN)
                            if isinstance(e, NodeSaturated):
                                _busy.append(node)
                            _refused = _refusal_reason(e) or _refused
                            _last_fault = f"{node['model']}: {_node_error_detail(e)}"
                            target_model = None
                            node = self.get_vision_node(target_model, require_healthy=require_healthy)
                            continue

                if _busy and len(_busy) == len(tried_nodes):
                    # §5BA: nobody was asked and nothing is offline; a healthy node had other pictures in front
                    _caps = sum(self._node_slot_built_cap.get(n.get("url") or "", 1) for n in _busy)
                    raise NodeSaturated(
                        f"the vision node is BUSY, not offline: it reads {_caps} picture(s) at a time and this call got no "
                        f"turn in {time.monotonic() - _in_line_since:.0f} s, behind other calls")
                if _refused:
                    raise PictureRefused(_refused)       # §5BG
                pretty_log("Vision Compute Failed", "All vision nodes failed.", level="ERROR", icon=Icons.FAIL)

            # ⚠ Name which of the two it is. This said "the dedicated vision
            # node is offline or returned an error" even when NO vision pool
            # was ever configured — sending the operator to check a node that
            # does not exist (R4 lens B, NEW-13).
            # §5BG: and what the node did; the old text also said the main model cannot see pictures, which is false
            # where the vision node is the main server
            _why = ("no vision nodes are configured" if not getattr(self, "vision_clients", None)
                    else "no vision node gave an answer" + (f" ({_last_fault})" if _last_fault else ""))
            raise Exception(f"Vision analysis failed: {_why}.")

        if use_worker and getattr(self, 'worker_clients', None):
            _pool_leg = "worker"
            target_model = payload.get("model")
            tried_nodes = []

            node = self.get_worker_node(target_model, require_healthy=require_healthy)
            if node is None:
                # ⚠ The pool was REQUESTED and CONFIGURED but yielded
                # nothing (every node sick, and the caller asked for a
                # healthy one). This flag used to be set only inside
                # `if node:`, so a None selector left it False —
                # `off_main_only` was never consulted and the timeout
                # was stripped to httpx's 1200s default. A trap armed
                # under exactly the `require_healthy` change that now
                # makes None reachable (R2 lens B, NEW-4).
                fell_back_from_node = True

            if node:
                for _ in range(len(self.worker_clients)):
                    if not node:
                        break

                    if node in tried_nodes:
                        target_model = None
                        node = self.get_worker_node(target_model, require_healthy=require_healthy)

                    loop_breaker = 0
                    while node in tried_nodes and loop_breaker < len(self.worker_clients):
                        node = self.get_worker_node(None, require_healthy=require_healthy)
                        loop_breaker += 1

                    # Every worker node has been exhausted — break the outer
                    # retry loop instead of re-appending and hammering the
                    # same dead node again (mirrors the vision/coding guard).
                    if node in tried_nodes:
                        break

                    tried_nodes.append(node)

                    if _quiet:
                        logger.debug("keepalive → worker node %s", node.get("model"))
                    else:
                        _wl = task_label or 'background task'
                        # Same rule as the critic line below: a background
                        # worker dispatch (failure-dimension tagging, REM,
                        # self-play) is plumbing nobody reads — 211 of 4000
                        # lines. Request-scoped work stays visible.
                        _bg = request_id_context.get() == "SYSTEM"
                        pretty_log("Worker Compute", f"{_wl} → Worker Node ({node['model']})", level="DEBUG" if _bg else "INFO", icon=Icons.NODE_WORKER,
                                   durable_only=True)   # §4NV verify: routing, like Critic Compute
                    try:
                        node_payload = payload.copy()
                        node_payload["model"] = node["model"]
                        # §4ZR: no reasoning, unless this node's model profile gives the job a level
                        _level = _mp.set_worker_thinking(node_payload, self.node_profile(node), task_label)
                        if _level and not _quiet:
                            # said, or a profile that lost its map turns the level off without a trace
                            pretty_log("Worker Compute", f"{task_label} reasons at '{_level}' on {node['model']}",
                                       level="DEBUG" if request_id_context.get() == "SYSTEM" else "INFO",
                                       icon=Icons.NODE_WORKER, durable_only=True)

                        import json

                        body_bytes = json.dumps(self._for_node(node, node_payload), ensure_ascii=True).encode('ascii', errors='ignore')

                        kwargs = {}
                        _untried = max(1, len(self.worker_clients) - len(tried_nodes) + 1)
                        async with self._node_slot(
                                node, wait_timeout=_gate_wait(_untried)):
                            _t = _http_budget(timeout)
                            if _t is _BUDGET_BLOWN:
                                raise NodeSaturated(
                                f"{node.get('model') or node.get('url')}: "
                                f"the caller's total budget is spent; "
                                f"declining the permit rather than "
                                f"POSTing a request that cannot finish")
                            if _t is not None:
                                kwargs["timeout"] = _t
                            resp = await self._post_node(node, body_bytes, kwargs, is_background)
                            # ⚠ READ IT INSIDE THE PERMIT. `_on_node_success`
                            # runs after this block, by which point the gate's
                            # `finally` has already discarded the bookkeeping —
                            # so `observe()` was handed 1 on EVERY call and the
                            # whole normalisation was dead code. Measured: 3
                            # inside the permit, 1 after it.
                            _conc = self._run_concurrency(node.get("url") or "")
                        resp.raise_for_status()
                        return self._on_node_success(node, resp, _pool_leg, task_label, _conc)
                    except Exception as e:
                        if isinstance(e, (httpx.TimeoutException, asyncio.TimeoutError)):
                            _worker_timed_out = True
                        if _charge_node_fault(self, node, e, task_label):
                            self.circuit_breaker.record_failure(node["url"])
                        if _quiet:
                            logger.debug("keepalive worker %s failed: %s",
                                         node.get("model"), type(e).__name__)
                        else:
                            pretty_log("Worker Node Failed", f"{node['model']}: {_node_error_detail(e)} — trying next", level="WARNING", icon=Icons.WARN)
                        target_model = None
                        node = self.get_worker_node(target_model, require_healthy=require_healthy)
                        continue

                # Say what will ACTUALLY happen. With off_main_only (route()),
                # there is no main-model fallback — the caller degrades to its
                # own cheap fallback. The old unconditional "falling back to
                # main upstream" text was a lie in that case and cost real
                # debugging time when reading the live log.
                if not _quiet:
                    pretty_log(
                        "Worker Compute Failed",
                        "All worker nodes failed — "
                        + ("caller will use its local fallback (no main-model "
                           "retry)" if off_main_only
                           else "falling back to main upstream"),
                        level="WARNING", icon=Icons.WARN,
                    )
                fell_back_from_node = True

        elif use_critic and getattr(self, 'critic_clients', None):
            _pool_leg = "critic"
            target_model = payload.get("model")
            tried_nodes = []

            node = self.get_critic_node(target_model, require_healthy=require_healthy)
            if node is None:
                # ⚠ The pool was REQUESTED and CONFIGURED but yielded
                # nothing (every node sick, and the caller asked for a
                # healthy one). This flag used to be set only inside
                # `if node:`, so a None selector left it False —
                # `off_main_only` was never consulted and the timeout
                # was stripped to httpx's 1200s default. A trap armed
                # under exactly the `require_healthy` change that now
                # makes None reachable (R2 lens B, NEW-4).
                fell_back_from_node = True

            if node:
                for _ in range(len(self.critic_clients)):
                    if not node:
                        break

                    if node in tried_nodes:
                        target_model = None
                        node = self.get_critic_node(target_model, require_healthy=require_healthy)

                    loop_breaker = 0
                    while node in tried_nodes and loop_breaker < len(self.critic_clients):
                        node = self.get_critic_node(None, require_healthy=require_healthy)
                        loop_breaker += 1

                    if node in tried_nodes:
                        break

                    tried_nodes.append(node)

                    # ⚠ LEVEL DEPENDS ON WHO IS ASKING (2026-08-09 log audit).
                    # This line announces an INTENT, and it fired 1648 times
                    # in a 4000-line window — 41% of the operator's log —
                    # while only 6 lines in the same window carried a verdict.
                    # The log was 274:1 announcements-to-outcomes.
                    #
                    # Background callers (self-play, REM, failure-dimension
                    # tagging) route verification constantly while idle and
                    # nobody reads those; a real user turn is exactly what the
                    # operator IS watching. `request_id_context` already
                    # distinguishes them ("SYSTEM" = not request-scoped), so
                    # background plumbing drops to DEBUG and request-scoped
                    # routing stays visible. Failures are untouched — they are
                    # WARNING below and always were.
                    _bg = request_id_context.get() == "SYSTEM"
                    # ⚠ A HEARTBEAT IS NOT A VERIFICATION (2026-08-10). The
                    # keepalive loop (45s) and the node warmup both reach this
                    # branch via `use_critic=(label == "critic")`, so every
                    # ping announced itself as "Routing verification" — a line
                    # describing work that never happened. The WORKER branch
                    # has had `_quiet` for exactly this since the heartbeat was
                    # added; the critic branch never got it, so the mislabel
                    # survived. Found while checking why real verifications
                    # produced no outcome line: they had not run at all, and
                    # these pings were what made it look as if they had.
                    if task_label in ("keepalive", "warmup"):
                        logger.debug("critic %s ping → %s",
                                     task_label, node["model"])
                    else:
                        # §4MU: name the purpose — a correction judge read as
                        # verifier traffic
                        _what = task_label if task_label not in ("", "critic") else "verification"
                        pretty_log("Critic Compute", f"Routing {_what} to Critic Node ({node['model']})", level="DEBUG" if _bg else "INFO", icon=Icons.VERIFIER_LAB,
                                   durable_only=True)   # §4NV: ~2 per turn, no result in it
                    try:
                        import copy as _copy, json
                        node_payload = _copy.deepcopy(payload)
                        node_payload["model"] = node["model"]

                        body_bytes = json.dumps(self._for_node(node, node_payload), ensure_ascii=True).encode('utf-8')

                        kwargs = {}
                        _untried = max(1, len(self.critic_clients) - len(tried_nodes) + 1)
                        async with self._node_slot(
                                node, wait_timeout=_gate_wait(_untried)):
                            _t = _http_budget(timeout)
                            if _t is _BUDGET_BLOWN:
                                raise NodeSaturated(
                                f"{node.get('model') or node.get('url')}: "
                                f"the caller's total budget is spent; "
                                f"declining the permit rather than "
                                f"POSTing a request that cannot finish")
                            if _t is not None:
                                kwargs["timeout"] = _t
                            resp = await self._post_node(node, body_bytes, kwargs, is_background)
                            # ⚠ READ IT INSIDE THE PERMIT. `_on_node_success`
                            # runs after this block, by which point the gate's
                            # `finally` has already discarded the bookkeeping —
                            # so `observe()` was handed 1 on EVERY call and the
                            # whole normalisation was dead code. Measured: 3
                            # inside the permit, 1 after it.
                            _conc = self._run_concurrency(node.get("url") or "")
                        resp.raise_for_status()
                        return self._on_node_success(node, resp, _pool_leg, task_label, _conc)
                    except Exception as e:
                        # None = no failure yet; True only while EVERY
                        # failure so far was our own permit gate.
                        _crit_sat = (isinstance(e, NodeSaturated)
                                     and _crit_sat is not False)
                        if _charge_node_fault(self, node, e, task_label):
                            self.circuit_breaker.record_failure(node["url"])
                        if not _quiet:
                            pretty_log("Critic Node Failed", f"{node['model']}: {_node_error_detail(e)} — trying next", level="WARNING", icon=Icons.WARN)
                        target_model = None
                        node = self.get_critic_node(target_model, require_healthy=require_healthy)
                        continue

                if off_main_only:
                    # ⚠ NOT a fallback: this caller forbids the main model, so
                    # the call raises below and main is never touched. Saying
                    # "falling back to main upstream" here is simply false —
                    # keepalive alone emitted it every 45s, ~2,880 times a day
                    # (LLM review 2026-08-18). The worker branch fixed this;
                    # the other three pools kept the unconditional line.
                    if not _quiet:
                        pretty_log("Critic Nodes Unavailable",
                                   "all critic nodes failed; this caller is "
                                   "off-main-only, so the client runs nothing on "
                                   "the 35B — what happens next is the caller's",
                                   level="WARNING", icon=Icons.WARN)
                elif not _quiet:
                    pretty_log("Critic Compute Failed", "All critic nodes failed, falling back to main upstream", level="WARNING", icon=Icons.WARN)
                fell_back_from_node = True

        elif use_coding and getattr(self, 'coding_clients', None):
            _pool_leg = "coding"
            target_model = payload.get("model")
            tried_nodes = []

            node = self.get_coding_node(target_model, require_healthy=require_healthy)
            if node is None:
                # ⚠ The pool was REQUESTED and CONFIGURED but yielded
                # nothing (every node sick, and the caller asked for a
                # healthy one). This flag used to be set only inside
                # `if node:`, so a None selector left it False —
                # `off_main_only` was never consulted and the timeout
                # was stripped to httpx's 1200s default. A trap armed
                # under exactly the `require_healthy` change that now
                # makes None reachable (R2 lens B, NEW-4).
                fell_back_from_node = True

            if node:
                for _ in range(len(self.coding_clients)):
                    if not node:
                        break

                    if node in tried_nodes:
                        target_model = None
                        node = self.get_coding_node(target_model, require_healthy=require_healthy)

                    loop_breaker = 0
                    while node in tried_nodes and loop_breaker < len(self.coding_clients):
                        node = self.get_coding_node(None, require_healthy=require_healthy)
                        loop_breaker += 1

                    if node in tried_nodes:
                        break

                    tried_nodes.append(node)

                    pretty_log("Coding Compute", f"Routing request to Coding Node ({node['model']})", level="INFO", icon=Icons.TOOL_CODE)
                    try:
                        import copy as _copy, json
                        node_payload = _copy.deepcopy(payload)
                        node_payload["model"] = node["model"]

                        body_bytes = json.dumps(self._for_node(node, node_payload), ensure_ascii=True).encode('utf-8')

                        kwargs = {}
                        _untried = max(1, len(self.coding_clients) - len(tried_nodes) + 1)
                        async with self._node_slot(
                                node, wait_timeout=_gate_wait(_untried)):
                            _t = _http_budget(timeout)
                            if _t is _BUDGET_BLOWN:
                                raise NodeSaturated(
                                f"{node.get('model') or node.get('url')}: "
                                f"the caller's total budget is spent; "
                                f"declining the permit rather than "
                                f"POSTing a request that cannot finish")
                            if _t is not None:
                                kwargs["timeout"] = _t
                            resp = await self._post_node(node, body_bytes, kwargs, is_background)
                            # ⚠ READ IT INSIDE THE PERMIT. `_on_node_success`
                            # runs after this block, by which point the gate's
                            # `finally` has already discarded the bookkeeping —
                            # so `observe()` was handed 1 on EVERY call and the
                            # whole normalisation was dead code. Measured: 3
                            # inside the permit, 1 after it.
                            _conc = self._run_concurrency(node.get("url") or "")
                        resp.raise_for_status()
                        return self._on_node_success(node, resp, _pool_leg, task_label, _conc)
                    except Exception as e:
                        if _charge_node_fault(self, node, e, task_label):
                            self.circuit_breaker.record_failure(node["url"])
                        if not _quiet:
                            pretty_log("Coding Node Failed", f"{node['model']}: {_node_error_detail(e)} — trying next", level="WARNING", icon=Icons.WARN)
                        target_model = None
                        node = self.get_coding_node(target_model, require_healthy=require_healthy)
                        continue

                if off_main_only:
                    # ⚠ NOT a fallback: this caller forbids the main model, so
                    # the call raises below and main is never touched. Saying
                    # "falling back to main upstream" here is simply false —
                    # keepalive alone emitted it every 45s, ~2,880 times a day
                    # (LLM review 2026-08-18). The worker branch fixed this;
                    # the other three pools kept the unconditional line.
                    if not _quiet:
                        pretty_log("Coding Nodes Unavailable",
                                   "all coding nodes failed; this caller is "
                                   "off-main-only, so nothing runs on the 35B",
                                   level="WARNING", icon=Icons.WARN)
                elif not _quiet:
                    pretty_log("Coding Compute Failed", "All coding nodes failed, falling back to main upstream", level="WARNING", icon=Icons.WARN)
                fell_back_from_node = True

        # ---- main-upstream fallback -------------------------------------
        # Reached either because no off-main pool was requested/configured, or
        # because every node in the requested pool FAILED.
        # ⚠ NO RAISE FOR AN UNCONFIGURED POOL. R2 added one here, reasoning
        # that "off_main_only means never run on main". That reading is wrong
        # about WHY the flag exists: §4O A-MAJOR-2 introduced it to relieve
        # QUEUE PRESSURE on the single main slot. With no pool configured
        # there is no queue to relieve and no node that could ever serve the
        # call — main is the only way the subsystem exists at all.
        #
        # Measured blast radius of the raise (R4 lens B, 12 subsystems, none
        # of which guards on the pool and only two of which catch this
        # exception by name): smart-memory consolidation and post-mortems
        # LOSE THEIR JOURNAL ITEM PERMANENTLY (the message does not match
        # `is_upstream_transient`, so it never requeues); a user-triggered
        # dream replies "Dream error: no worker nodes are configured…";
        # lesson graduation reports "0 lessons graduated" — a success-shaped
        # string for a dead subsystem; and both web-summary paths swallow it
        # in a bare `except` with no log at all.
        #
        # The correct handling already exists twenty lines below: the
        # "requested but unconfigured" arm bounds the main call to
        # `_MAIN_FALLBACK_TIMEOUT_S`. The raise merely shadowed it. Zero live
        # impact (production sets --worker-nodes), which is exactly why it
        # went unnoticed — it only breaks a deployment without a worker box.
        if fell_back_from_node:
            if off_main_only:
                # The caller (e.g. `route()`) exists precisely to keep this
                # work OFF the single main slot. Re-running it on the 35B is
                # worse than not doing it at all — the caller has a free
                # fallback. Raise; the caller degrades silently.
                _exc = OffMainNodeUnavailable(
                    "all off-main nodes failed; main-model fallback is "
                    "disabled for this call")
                _exc.saturated = _crit_sat is True
                _exc.timed_out = _worker_timed_out
                raise _exc
            # A node-sized timeout MUST NOT be applied to the main model
            # (2026-07-11). `timeout` here was sized for a small, fast worker
            # (route() uses 12s; measured 0.5s on the worker). The main model is
            # slower BY CONSTRUCTION — a 35B answering a real prompt takes tens
            # of seconds — so handing it the worker's budget guarantees a
            # ReadTimeout. Observed live: a worker hiccup produced
            #   worker node failed  Nova: ReadTimeout      (at the 6s budget)
            #   falling back to main upstream
            #   upstream fatal      ReadTimeout('')        (6s later — the 35B)
            # i.e. one slow worker call turned into a HARD upstream error.
            #
            # ⚠ BUT NOT UNBOUNDED. `timeout = None` handed the call httpx's
            # 1200-SECOND default, on the FOREGROUND path, for callers whose
            # own budget was 45s or 120s — and our OWN saturation gate
            # (NodeSaturated) reaches here too, so a busy worker converts into
            # a twenty-minute main-slot occupation. Give the 35B a budget
            # sized for the 35B, not the caller's node budget and not
            # infinity (three independent lenses, 2026-08-18).
            timeout = _main_fallback_budget(timeout)
        elif use_worker or use_critic or use_coding:
            # ⚠ NO `timeout is not None` GUARD. R4 removed the
            # unconfigured-pool raise on the stated grounds that "the correct
            # handling already exists twenty lines below: this arm bounds the
            # main call to _MAIN_FALLBACK_TIMEOUT_S". That claim was FALSE
            # for every caller that passes no timeout — this arm was gated on
            # `timeout is not None`, so those callers fell through to httpx's
            # 1200s client default. R5 lens A measured three of them
            # (tools/memory.py smart-memory x2, agent.py perfect-it) running
            # on MAIN with no bound. That traded "smart-memory loses its
            # journal item" for "smart-memory occupies the single main
            # inference slot for twenty minutes" — a worse bug than the one
            # R4 set out to fix, hidden behind a comment asserting the
            # opposite. `max(float(timeout or 0.0), ...)` already handles
            # None, so the guard bought nothing.
            # A pool was REQUESTED but none is configured, so the pool branch
            # was skipped entirely (fell_back_from_node stayed False) and we
            # are about to run on the MAIN model carrying a timeout that was
            # sized for a small, fast off-main node. Same hazard as the
            # fell_back_from_node reset above — a 6s route budget on the 35B is
            # a guaranteed ReadTimeout — so it must not be applied.
            #
            # ⚠ …and this arm must be bounded exactly like its sibling. The
            # comment above already claimed "same hazard as the
            # fell_back_from_node reset", but that reset was bounded to
            # _MAIN_FALLBACK_TIMEOUT_S while this one still said `None`, i.e.
            # httpx's 1200s default — so the parity the comment asserted was
            # false, in the direction that costs a foreground slot (R2 lens A).
            timeout = _main_fallback_budget(timeout)

        # §5BI: a server that is away is waited for (`server_wait`), never past this call's own deadline
        _limits = [d for d in (_total_deadline, None if timeout is None else time.monotonic() + float(timeout))
                   if d is not None]
        _away = ServerWait(self, request_id_context.get() or "", background=is_background,
                           deadline=min(_limits) if _limits else None)

        async def _wait_for_server(exc) -> bool:
            nonlocal timeout
            pause = _away.pause(exc)
            if pause is None:
                return False
            await _away.sleep(pause, task_label)
            if timeout is not None and _away.deadline is not None:
                timeout = max(_MIN_HTTP_FLOOR, min(float(timeout), _away.deadline - time.monotonic()))
            return True

        try:
            return await self._ask_main(payload, lambda: timeout, _wait_for_server, _away, task_label,
                                        fell_back_from=(_pool_leg if fell_back_from_node else ""),
                                        requested=_requested_pool or "main")
        finally:
            _away.close()

    async def _post_node(self, node, body: bytes, kwargs: Dict[str, Any], is_background: bool, again: bool = False):
        """One request to a helper node. Where the node is the main server (§5BI), its silence while it restarts is
        waited for and counted as the request's own calls do; ``again``: so is a refusal. A picture look asks for that:
        it is a step of the request, not a helper with a fallback."""
        def post():
            return node["client"].post("/v1/chat/completions", content=body, headers={"Content-Type": "application/json", "Connection": "close"}, **kwargs)
        if _node_key(node.get("url")) != _node_key(getattr(self, "upstream_url", "")):
            return await post()
        timeout = kwargs.get("timeout")
        away = ServerWait(self, request_id_context.get() or "", background=is_background,
                          deadline=None if timeout is None else time.monotonic() + float(timeout))
        try:
            while True:
                try:
                    resp = await away.answer(post())
                    if resp.status_code == 503 and again:
                        resp.raise_for_status()
                    if away.tries and resp.status_code < 400:
                        away.answered()
                    return resp
                except (httpx.TransportError, httpx.HTTPStatusError) as e:
                    pause = away.pause(e) if again else None
                    if pause is None:
                        raise
                    await away.sleep(pause, "look")
        finally:
            away.close()

    async def _ask_main(self, payload, timeout, wait_for_server, away, task_label, *, fell_back_from, requested):
        """The main server's leg of `_do_chat_completion`: one answer, a second try after a glitch, and as many as
        ``wait_for_server`` allows while the server is away (§5BI)."""
        attempt = 0
        while True:
            try:
                kwargs = {}
                if timeout() is not None:
                    kwargs["timeout"] = timeout()
                async with self._main_call():
                    resp = await away.answer(self.http_client.post("/v1/chat/completions", json=_mp.shape_main(with_probe_effort(payload)), **kwargs))
                resp.raise_for_status()
                # A 200 with an empty / non-JSON body crashed here as
                # `json.JSONDecodeError: Expecting value: line 1 column 1 (char
                # 0)` → "Upstream Fatal", turning a recoverable state into a hard
                # failure (observed right after a context overflow: the server
                # returned 0 bytes while the emergency-prune retry was in flight).
                # Treat it as a transient upstream glitch: retry once, then raise
                # a clean, explanatory error instead of a bare decoder traceback.
                try:
                    _answer = _stamp_leg(resp.json(), "main", fell_back_from=fell_back_from, requested=requested)
                    away.answered()
                    return _answer
                except ValueError as je:   # JSONDecodeError subclasses ValueError
                    body_len = len(resp.text or "")
                    if attempt < 1:
                        # A LARGE non-JSON 200 body that starts with "data:"
                        # is SSE — the caller passed a payload that still
                        # carries the main loop's `stream: true` into this
                        # NON-streaming API (observed 2026-07-18: the
                        # context-overflow recovery reused the turn payload
                        # and got 102 KB of SSE frames, read as "empty/
                        # non-JSON" → fatal). Strip the flag for the retry;
                        # harmless when the body was genuinely empty.
                        _note = ""
                        if payload.get("stream"):
                            payload["stream"] = False
                            if (resp.text or "").lstrip().startswith("data:"):
                                _note = " (SSE body on a non-streaming call — stripped stream flag)"
                        pretty_log("Upstream Empty Body",
                                   f"HTTP {resp.status_code} with non-JSON body ({body_len} B) — retrying{_note}",
                                   level="WARNING", icon=Icons.RETRY)
                        await asyncio.sleep(2)
                        attempt += 1
                        continue
                    raise RuntimeError(
                        f"Upstream returned an empty/non-JSON response "
                        f"(HTTP {resp.status_code}, {body_len} bytes) after retry. "
                        f"This typically follows a context overflow or an upstream "
                        f"restart; the request did not complete."
                    ) from je
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError,
                    httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as e:
                # ConnectTimeout / PoolTimeout mean the request was NEVER put on
                # the wire (connection or pool-slot acquisition failed before
                # send), so retrying is idempotent and worth it right after a
                # llama-server restart. ReadTimeout is deliberately NOT here —
                # the request may already be executing upstream, so a retry
                # could double-run a non-idempotent generation.
                if await wait_for_server(e):
                    continue
                if isinstance(e, httpx.PoolTimeout) and attempt < 1:      # our own connections are all in use
                    wait_time = 2
                    pretty_log("Upstream Retry", f"[{attempt+1}/2] {type(e).__name__}. Retrying in {wait_time}s...", icon=Icons.RETRY)
                    await asyncio.sleep(wait_time)
                    attempt += 1
                else:
                    pretty_log("Upstream Failed", f"no answer from the main server: {_err_text(e)}", level="ERROR", icon=Icons.FAIL)
                    raise
            except httpx.HTTPStatusError as e:
                if await wait_for_server(e) or await away.refused_the_name(e, e.response.text):
                    continue
                if e.response.status_code >= 500 or "parse input" in e.response.text.lower():
                    if attempt < 1 and e.response.status_code != 503:      # a 503 has had its waiting
                        wait_time = 2
                        pretty_log("Upstream Retry", f"[{attempt+1}/2] HTTP {e.response.status_code} Server Glitch. Retrying in {wait_time}s...", icon=Icons.RETRY)
                        await asyncio.sleep(wait_time)
                        attempt += 1
                        continue
                    else:
                        pretty_log("Upstream Failed", f"no answer from the main server: {_err_text(e)}", level="ERROR", icon=Icons.FAIL)
                        raise
                pretty_log("Upstream Error", f"HTTP {e.response.status_code}: {e.response.text}", level="ERROR", icon=Icons.FAIL)
                raise
            except Exception as e:
                err_str = str(e) or type(e).__name__
                # §4NV: say WHICH server and for what ("ReadTimeout('')" alone)
                pretty_log("Upstream Fatal",
                           f"main model server: {type(e).__name__}"
                           + (f": {err_str}" if err_str != type(e).__name__ else "")
                           + (f" (task: {task_label})" if task_label else ""),
                           level="ERROR", icon=Icons.FAIL)
                raise

    @contextlib.contextmanager
    def main_slot_idle(self):
        """Mark a window in which the foreground request holds no LLM slot
        (it is waiting on the image node). Counter, not flag: nested or
        concurrent windows must not un-mark each other."""
        self.main_slot_idle_windows = getattr(self, "main_slot_idle_windows", 0) + 1
        self._idle_window_admits = 1
        try:
            yield
        finally:
            self.main_slot_idle_windows = max(0, self.main_slot_idle_windows - 1)
            if self.main_slot_idle_windows == 0:
                self._idle_window_admits = 0

    _POOL_ATTR = {"worker": "worker_clients", "critic": "critic_clients", "vision": "vision_clients",
                  "coding": "coding_clients"}

    def _served_on_main_box(self, served: str) -> bool:
        """§4OT r1: the leg that served a call ran on the single MAIN slot —
        "main", or a pool whose every node IS the main URL (live, the vision
        pool is http://127.0.0.1:8088: compare URLs, not pool labels)."""
        if served == "main":
            return True
        attr = self._POOL_ATTR.get(served or "")
        nodes = getattr(self, attr, None) if attr else None
        main = _node_key(getattr(self, "upstream_url", "") or "")
        if not nodes or not main:
            return False
        try:
            return all(_node_key(n.get("url", "")) == main for n in nodes)
        except Exception:  # noqa: BLE001
            return False

    async def _take_deferred_verdict_lane(self, stack) -> None:
        """r2: the one-at-a-time lane is bounded like the park itself — a
        verdict never waits without end, and the wait gives up the same way."""
        sem = self._deferred_verdict_sem()
        fut = asyncio.ensure_future(sem.acquire())
        try:
            done, _ = await asyncio.wait({fut}, timeout=DEFERRED_LANE_WAIT_S)
        except BaseException:
            # a permit won in the same step as our cancel is handed back
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                sem.release()
            else:
                fut.cancel()
            raise
        if fut not in done:
            fut.add_done_callback(lambda f: sem.release()
                                  if not f.cancelled() and f.exception() is None else None)
            fut.cancel()
            pretty_log("BG Queue Wait",
                       f"A deferred verdict's main-model call gave up after {DEFERRED_LANE_WAIT_S:.0f}s "
                       "waiting behind another verdict — the verdict goes without it",
                       icon=Icons.BOOT_AWAKE)
            raise LaneDeferred("background call deferred: deferred-verdict lane")
        stack.callback(sem.release)

    def _deferred_verdict_sem(self) -> "asyncio.Semaphore":
        sem = getattr(self, "_deferred_verdict_sem_obj", None)
        if sem is None:
            sem = self._deferred_verdict_sem_obj = asyncio.Semaphore(1)
        return sem

    async def _wait_for_foreground_clear(self, task_label: str = ""):
        with parked():
            await self._park_until_clear(task_label)

    async def _park_until_clear(self, task_label: str = ""):
        """Park a background caller until the foreground is idle.

        Two signals, two budgets:
        - ``foreground_tasks`` (an LLM call in flight): wait up to 30s,
          then proceed — a slightly stale background result beats no
          result, and the in-flight call may be long.
        - ``foreground_requests`` (a USER REQUEST anywhere in its
          handle_chat lifecycle): wait essentially as long as it takes
          (10-minute hard ceiling against a leaked counter). While a user
          is actively being served, background work has NO claim on the
          single inference slot — letting it sneak in between the user
          turn's tool calls is exactly what starved the prompt for ~12
          minutes after req 70.
        """
        waited = 0.0
        request_active = False
        while waited < 600.0:
            async with self._foreground_lock:
                request_active = self.foreground_requests > 0
                if self.foreground_tasks <= 0 and not request_active:
                    return
            if not request_active and waited >= 30.0:
                return
            # The request is active but blocked on a non-LLM node and no LLM
            # call is in flight: the main slot is idle, let ONE caller in per
            # render window. The residual is that one background generation,
            # which the next foreground call may queue behind.
            if (request_active
                    # §4MU: never the head re-warm — its head matches the live
                    # conversation's slot exactly and cuts it back (r1 review:
                    # the loop's own check races a request arriving mid-tick)
                    and not str(task_label or "").startswith("main-prefix")
                    # §4OT r1: nor a deferred verdict — admitted into the
                    # owner's render it replaced the live conversation
                    and str(task_label or "") != "deferred-verdict"
                    and self.foreground_tasks <= 0
                    # every active request must be inside a render window —
                    # the window is process-global, and request B's gap
                    # between its own tool calls is not idle time (R4 pins
                    # review: the req-70 starvation pattern)
                    # exactly ONE active request, and it is inside a render
                    # (R6: counting windows against requests let request A's
                    # two renders open request B's gaps)
                    and self.foreground_requests == 1
                    and getattr(self, "main_slot_idle_windows", 0) > 0
                    and _bg_during_image_wait_enabled()):
                async with self._foreground_lock:
                    # ONE admission per render window (R4 review: every
                    # parked caller polled the same flag and all of them
                    # passed in the same tick — a backlog then kept
                    # dispatching after the render ended).
                    if getattr(self, "_idle_window_admits", 0) > 0:
                        self._idle_window_admits -= 1
                        return
            # One visibility line per long park: a background call waiting
            # minutes for the slot is normal under load, but the operator
            # watching the stream should be able to SEE it — a silent
            # multi-minute gap is indistinguishable from a hang.
            if waited == 120.0:
                pretty_log(
                    "BG Queue Wait",
                    f"Background LLM call ({task_label or 'unlabelled'}) parked 120s waiting for "
                    "the foreground to clear (user request active). Will keep waiting up to 600s.",
                    icon=Icons.RETRY,
                )
            await asyncio.sleep(1.0)
            waited += 1.0
        if request_active:
            # §4MS: never released INTO a live user request — it used to run
            # anyway at 600 s and slowed the user's own calls by minutes
            if str(task_label or "") == "deferred-verdict":
                # §4OT: expected under steady use — the verdict goes without it
                pretty_log("BG Queue Wait",
                           "A deferred verdict's main-model call gave up after 600s — requests stayed "
                           "active the whole time; the verdict goes without it", icon=Icons.BOOT_AWAKE)
            else:
                pretty_log("BG Queue Wait",
                           f"Background LLM call ({task_label or 'unlabelled'}) DEFERRED after 600s — a user "
                           "request is still active; the job will retry later", level="WARNING", icon=Icons.WARN)
            raise BackgroundDeferred(f"background call deferred: {task_label or 'unlabelled'}")

    async def _outside_head_before_background(self, payload, task_label: str) -> None:
        """§4RQ: no re-warm puts the head back after an outside call (Eva's
        World), so a background main call or stream that opens with the head
        gets it restored first, through the request hook. Review (2026-10-26):
        the outside call still live → defer (it aborts only for a request; the
        hook would wait ~8 s and re-process the head behind it); a request that
        started while the hook ran → defer (it must not queue behind this)."""
        if (str(task_label or "").startswith("main-prefix")
                or not outside_slot_dirty(self)
                or not opens_with_head(payload, getattr(self, "_head_ref", None))):
            return
        if outside_call_live(self):
            raise BackgroundDeferred(f"background call deferred: {task_label or 'unlabelled'} "
                                     "(an outside call is on the main slot)")
        _tok = _BACKGROUND_DISPATCH.set(True)          # §4VY review r1
        try:
            await self._before_main_dispatch(payload)
        finally:
            _BACKGROUND_DISPATCH.reset(_tok)
        if int(getattr(self, "foreground_requests", 0) or 0) > 0:
            raise BackgroundDeferred(f"background call deferred: {task_label or 'unlabelled'} "
                                     "(a request started)")

    async def _before_background_main(self, payload, task_label: str) -> None:
        """§4RV: a background call is about to run on the main slot — the
        agent's hook saves the conversation that owns it first (bounded; never
        fails the call). Not for the head's own warm-ups, which decide that
        themselves (`main-prefix*`)."""
        hook = getattr(self, "before_background_dispatch", None)
        if not callable(hook) or str(task_label or "").startswith("main-prefix") or _engine.is_splash():
            return                         # §4YP: on Splash nothing is saved or restored around a call
        worked = False                     # (the hook works only with no request live)
        try:
            from ..utils.aio import wait_for as _wait_for
            worked = bool(await _wait_for(hook(payload, task_label), BEFORE_MAIN_DISPATCH_S))  # pylint: disable=not-callable
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.info("before-background hook skipped: %s: %s", type(e).__name__, e)
        # review: a save can take a minute — a request that started meanwhile
        # goes first (the conversation is on disk; deferring loses nothing).
        # Review r2: only then — a call let in on purpose while one request
        # waits on the image node (`_wait_for_foreground_clear`) passes
        if worked and int(getattr(self, "foreground_requests", 0) or 0) > 0:
            raise BackgroundDeferred(f"background call deferred: {task_label or 'unlabelled'} "
                                     "(a request started during the conversation save)")

    def _pool_is_main_box(self, use_worker, use_vision, use_coding, use_critic) -> bool:
        """§4RW-g: the requested pool's every node is the main server (live:
        the vision pool, http://127.0.0.1:8088)."""
        flags = (("worker", use_worker), ("vision", use_vision),
                 ("coding", use_coding), ("critic", use_critic))
        pool = next((name for name, on in flags if on), None)
        return bool(pool) and self._served_on_main_box(pool)

    async def _before_side_main_dispatch(self, payload) -> None:
        """§4RW-g: the agent's hook, bounded; it never fails the call."""
        hook = getattr(self, "before_side_main_dispatch", None)
        if _engine.is_splash():
            return                         # §4YP: Splash keeps the conversation itself
        if not callable(hook):
            if conv_keep_enabled():
                # §4TJ: req c6751cb9 lost 80k tokens here without one log line
                what = side_call_what() or "this request's picture look"
                pretty_log("Conversation", f"not saved before {what} — no save hook (head saves off, or no "
                           "warm-up yet); a conversation too big to park is re-read from token 0",
                           icon=Icons.HEAD_FAIL)
            return
        try:
            from ..utils.aio import wait_for as _wait_for
            await _wait_for(hook(payload), BEFORE_MAIN_DISPATCH_S)  # pylint: disable=not-callable
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.info("before-side-main-dispatch hook skipped: %s: %s", type(e).__name__, e)

    async def _before_main_dispatch(self, payload) -> None:
        """§4RP: the agent's hook, bounded; it never fails the call."""
        hook = getattr(self, "before_main_dispatch", None)
        if not callable(hook) or _engine.is_splash():
            return                         # §4YP: Splash has no slot to restore a head into
        try:
            from ..utils.aio import wait_for as _wait_for
            # pylint infers the __init__ None; callable() checked just above
            await _wait_for(hook(payload), BEFORE_MAIN_DISPATCH_S)  # pylint: disable=not-callable
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.info("before-main-dispatch hook skipped: %s: %s", type(e).__name__, e)

    async def chat_completion(self, payload: Dict[str, Any], use_worker: bool = False, use_vision: bool = False, use_coding: bool = False, use_critic: bool = False, is_background: bool = False, timeout: Optional[float] = None, off_main_only: bool = False, task_label: str = "", require_healthy: bool = False, slot_wait: Optional[float] = None, total_budget: Optional[float] = None, before_dispatch=None, side_main: bool = False, queue_wait: bool = False) -> Dict[str, Any]:
        # ``side_main`` (§4SC): a foreground call of the request's own that does
        # NOT open with the head (the §4OB cut-write continuation) displaces the
        # conversation in the slot exactly as a picture look does — llama cannot
        # park a >31k-token state (prompt state 3.4 GB > --cache-ram 2 GB; req
        # 72c2f05d re-prefilled 41,742 tokens, 282 s). It takes the side path:
        # the conversation is saved first, the request's next head call restores.
        payload = _engine.with_priority(payload, _call_priority(
            is_background, own=not (side_main or off_main_only or use_worker or use_vision or use_coding or use_critic)))
        if is_background:
            # The foreground wait protects exactly one resource: the MAIN
            # inference slot. A call that will be served by an off-main
            # pool (worker/critic/vision/coding) doesn't contend for it, so
            # parking it behind an active user request is pure added
            # latency — and for calls awaited inline it was a deadlock-
            # shaped self-stall (the request waits on a call that waits on
            # the request). Only fall back to the wait when the call will
            # actually land on the main node. (If every off-main node
            # fails, _do_chat_completion may still fall back to main — a
            # rare edge; §4O A-MAJOR-2 makes background pool callers pass
            # off_main_only=True so that fallback RAISES instead of
            # dogpiling the main slot, since §4O A-MAJOR-1 means this
            # off-main branch no longer holds the _bg_queue_sem.)
            # ⚠ COMPARE URLS, not pool membership. This asked "is a pool
            # configured?" — but `--visual-nodes` is byte-identical to
            # `--upstream-url` in production (both http://127.0.0.1:8088), so
            # a background VISION call answered "not main", skipped both the
            # foreground wait and the 3-permit background semaphore, and
            # landed on the single main slot mid-turn. That is the post-req-70
            # starvation `foreground_requests` exists to prevent (R2 lens B,
            # NEW-1). A pool whose node IS the main box does not stop being
            # the main box because it has a different label.
            _main_url = str(getattr(self, "upstream_url", "") or "").rstrip("/")

            def _pool_is_off_main(clients) -> bool:
                if not clients:
                    return False
                if not _main_url:
                    # Unknown main URL (a client built without __init__, as
                    # several tests do): fall back to the old membership
                    # answer rather than guessing.
                    return True
                # §4OT r3: one notion of "the main box" (`_node_key`, as
                # `_served_on_main_box` uses): `/v1` and a trailing `/` ignored
                return any(_node_key(n.get("url", "")) != _node_key(_main_url)
                           for n in clients)

            targets_main_node = not (
                (use_worker and _pool_is_off_main(getattr(self, "worker_clients", None)))
                or (use_critic and _pool_is_off_main(getattr(self, "critic_clients", None)))
                or (use_vision and _pool_is_off_main(getattr(self, "vision_clients", None)))
                or (use_coding and _pool_is_off_main(getattr(self, "coding_clients", None)))
            )
            # §4O A-MAJOR-1: only MAIN-targeted background calls contend for
            # the single foreground slot, so only they wait for the
            # foreground-clear AND queue on the 3-permit `_bg_queue_sem`. An
            # OFF-main background call (worker/critic/…) does neither — the
            # old code acquired the sem unconditionally, so a critical-path
            # off-main route() (query-expansion/decompose/verify, run before
            # hydration) could park behind up to 3 long background STREAM
            # holders with NO timeout, defeating route()'s documented
            # fail-fast (which bounds only the HTTP call, not the sem).
            import contextlib as _ctxlib
            async with _ctxlib.AsyncExitStack() as _bg_stack:
                if targets_main_node:
                    if str(task_label or "") == "deferred-verdict":
                        # §4OT r1: one deferred verdict call at a time on the main
                        # slot — released together at a turn's end, three of them
                        # queued the owner's next message behind up to 90 s each
                        await self._take_deferred_verdict_lane(_bg_stack)
                    await self._wait_for_foreground_clear(task_label)
                    with parked():
                        await _bg_stack.enter_async_context(self._bg_queue_sem)
                    # §4MU r2: the head re-warm re-checks after the queue permit —
                    # an owner request that started while it queued would have the
                    # re-warm cut its live conversation back to the head
                    if (str(task_label or "").startswith("main-prefix")
                            and int(getattr(self, "foreground_requests", 0) or 0) > 0):
                        raise BackgroundDeferred(f"background call deferred: {task_label}")
                    # §4OT r1: a re-warm for a DISPLACED head re-checks the mark —
                    # a request that started and ended while it waited put its own
                    # conversation in the slot (and cleared the mark); re-warming
                    # now would cut that conversation back to the head
                    # (r2: and while a deferred verdict holds the lane it would
                    # displace the head again right after)
                    _dv = getattr(self, "_deferred_verdict_sem_obj", None)
                    if (str(task_label or "") == "main-prefix-redisplaced"
                            and (getattr(self, "_head_displaced", False) is not True
                                 or (_dv is not None and _dv.locked()))):
                        raise BackgroundDeferred(f"background call deferred: {task_label}")
                    # §4RV: the conversation that owns the slot goes to disk first
                    await self._before_background_main(payload, task_label)
                    # §4RP rule 5: a background call that opens with the head
                    # would leave the slot as head + itself — the kept
                    # conversation's follow-up then matches only the head and
                    # re-reads everything past it. It waits out the window.
                    # (A call that does not open with the head makes llama park
                    # the conversation in its RAM cache and load it back.)
                    if (not str(task_label or "").startswith("main-prefix")
                            and slot_kept(self)
                            and opens_with_head(payload, getattr(self, "_head_ref", None))):
                        logger.info("background call %s deferred: the main slot holds a conversation "
                                    "%s", task_label or "unlabelled",
                                    "(its save did not happen)" if conv_keep_enabled()
                                    else f"inside its {slot_keep_s():.0f}s window")
                        raise BackgroundDeferred(f"background call deferred: {task_label} (slot kept)")
                    await self._outside_head_before_background(payload, task_label)
                    # §4RO: the head warm-up restores the saved head here — past
                    # every re-check above, so it never lands on a live request
                    if before_dispatch is not None:
                        await before_dispatch()
                        # r1: llama defers a restore while the slot is busy — a
                        # request that started meanwhile must not get the
                        # warm-up cutting its conversation back to the head
                        if (str(task_label or "").startswith("main-prefix")
                                and int(getattr(self, "foreground_requests", 0) or 0) > 0):
                            raise BackgroundDeferred(f"background call deferred: {task_label}")
                _result = await self._do_chat_completion(payload, use_worker, use_vision, use_coding, use_critic, timeout, off_main_only, task_label, require_healthy, slot_wait, total_budget, is_background=True)
                _repair_think_split(_result)     # §4KP: a mentioned </think> is not the close
                _read_call_text(self, _result, payload, task_label)
                self._note_usage(_result)
                _leg = served_leg(_result)
                _served = _leg.get("served_by") or ""
                if self._served_on_main_box(_served):
                    note_main_slot_prompt(self, payload, task_label, background=True)   # §4OT
                self._maybe_record_call(payload, _result,
                                        use_worker=(_served == "worker"),
                                        use_vision=(_served == "vision"),
                                        use_critic=(_served == "critic"),
                                        served_by=_served,
                                        requested_pool=_leg.get("requested") or "",
                                        task_label=task_label,
                                        background=True)
                return _result
        else:
            async with self._foreground_lock:
                self.foreground_tasks += 1
            try:
                _side = False
                if side_main and not off_main_only and not (use_worker or use_vision
                                                            or use_coding or use_critic):
                    _side = True                                   # §4SC: the cut-write continuation
                    # §4SC-b: named by its label (fact-check verify, probe,
                    # research summary); the unlabelled one is the continuation
                    _what_tok = _side_call_what_ctx.set(
                        "this request's cut-write continuation"
                        if str(task_label or "") in ("", "write-continuation")
                        else f"this request's {task_label} call")
                    try:
                        await self._before_side_main_dispatch(payload)
                    finally:
                        _side_call_what_ctx.reset(_what_tok)
                elif not (use_worker or use_vision or use_coding or use_critic or off_main_only):
                    await self._before_main_dispatch(payload)
                elif self._pool_is_main_box(use_worker, use_vision, use_coding, use_critic):
                    # §4SC-d: `off_main_only` governs the FALLBACK, not where the
                    # pool lives — a pool that IS the main box displaces the
                    # conversation either way; `_side` so a failed prefill is
                    # counted as displaced too
                    _side = True
                    await self._before_side_main_dispatch(payload)
                try:
                    # §5BA: the line only for a call of the request itself; one in the background keeps the fixed wait
                    _result = await self._do_chat_completion(payload, use_worker, use_vision, use_coding, use_critic, timeout, off_main_only, task_label, require_healthy, slot_wait, total_budget,
                                                             **({"queue_wait": True} if queue_wait else {}))
                except BaseException:
                    drop_restore_check(self, payload)        # §4UD (H12): ends with its call
                    if _side:
                        # §4RW-g review: a look that timed out mid-prefill left
                        # its own tokens in the slot — counted as displaced, so
                        # the request's next call restores what was just saved
                        note_main_slot_prompt(self, payload, task_label)
                    raise
                _repair_think_split(_result)     # §4KP: a mentioned </think> is not the close
                _read_call_text(self, _result, payload, task_label)
                self._note_usage(_result)
                # ⚠ Record WHICH LEG SERVED IT, not which was requested. The
                # meta used to carry the caller's flags verbatim, so a
                # main-served critic call was filed in the §4BG corpus as
                # `use_critic=True` — wrong model provenance on exactly the
                # degraded turns worth studying. `_stamp_leg`'s docstring
                # already named this; the fix had landed only in the verifier
                # (R2 lenses A and C).
                _leg = served_leg(_result)
                _served = _leg.get("served_by") or ""
                _on_main_box = self._served_on_main_box(_served)
                if _on_main_box:
                    note_main_slot_prompt(self, payload, task_label, usage=usage_tokens(_result))   # §4OT, §4SO
                # §4UD (H12): the call a restore was made for has ended (a reply
                # another node served says nothing about the slot: no count)
                check_restore_reuse(self, payload, usage_cached(_result) if _on_main_box else None)
                self._maybe_record_call(payload, _result,
                                        use_worker=(_served == "worker"),
                                        use_vision=(_served == "vision"),
                                        use_critic=(_served == "critic"),
                                        served_by=_served,
                                        requested_pool=_leg.get("requested") or "",
                                        task_label=task_label)
                return _result
            finally:
                async with self._foreground_lock:
                    self.foreground_tasks -= 1
                    if self.foreground_tasks < 0:
                        self.foreground_tasks = 0

    # ---- Upstream token accounting -----------------------------------
    # `Trajectory.tokens_in/out` and `eval.TaskResult.tokens_used` both
    # existed as fields for months and read 0 on every record, because
    # nothing ever read the upstream's `usage` block. A turn makes MANY
    # calls (each tool round-trip, plus the verifier), so the per-turn
    # number is a SUM — keyed on request id, not stored on the client,
    # because concurrent requests interleave here.
    #
    # Same ring discipline as `core/turn_facts.py`: bounded, best-effort,
    # never raises. A failure to count tokens must never break a turn.
    _USAGE_RING_MAX = 32

    def _usage_ring(self):
        ring = getattr(self, "_usage_by_req", None)
        if ring is None:
            from collections import OrderedDict
            ring = OrderedDict()
            self._usage_by_req = ring
        return ring

    def _usage_slot(self, req_id: str) -> Dict[str, int]:
        """The running-total slot for one request (created on first use)."""
        ring = self._usage_ring()
        slot = ring.get(req_id)
        if slot is None:
            slot = {"tokens_in": 0, "tokens_out": 0,
                    "cached_tokens": 0, "calls": 0}
            ring[req_id] = slot
            while len(ring) > self._USAGE_RING_MAX:
                ring.popitem(last=False)
        ring.move_to_end(req_id)
        return slot

    def _note_unmetered_stream(self, req_id: str, delta_chunks: int) -> None:
        """§4KV: count a stream that ended WITHOUT its usage frame.

        The usage block rides the stream's final chunk, so a stream the
        consumer walks away from — every thinking-loop / tool-flood kill —
        was never counted at all: req slack-124c85b8 made four model calls
        and generated ~5,200 tokens, and its record said `llm_calls: 2`,
        `tokens_out: 220`, because the two killed calls (3,765 and 1,284
        tokens) had no final chunk. Such a stream is one call; its output is
        ESTIMATED as its delta-chunk count (the upstream streams a token per
        chunk) and kept apart in `tokens_out_estimated`, and its prompt is
        unknown — `unmetered_calls` says how many prompts `tokens_in` lacks.
        Takes the request id explicitly: this runs from the generator's
        `finally`, possibly at finalisation, outside the request's context."""
        try:
            if not req_id or delta_chunks <= 0:
                return
            slot = self._usage_slot(req_id)
            slot["calls"] += 1
            slot["tokens_out"] += int(delta_chunks)
            slot["unmetered_calls"] = int(slot.get("unmetered_calls") or 0) + 1
            slot["tokens_out_estimated"] = (
                int(slot.get("tokens_out_estimated") or 0) + int(delta_chunks))
        except Exception:  # noqa: BLE001 — accounting must never break a turn
            pass

    def _note_usage(self, result: Any) -> bool:
        """Fold one response's `usage` into the current request's running
        total; True when a usage block was counted. Tolerant by contract —
        `result` may be a str (the `route` path), None, or a dict with no
        usage at all."""
        try:
            if not isinstance(result, dict):
                return False
            usage = result.get("usage")
            if not isinstance(usage, dict):
                return False
            from ..utils.logging import request_id_context
            req_id = request_id_context.get()
            if not req_id:
                return False
            # Read everything BEFORE touching the slot (§4KV review): a frame
            # with one unreadable number used to add its prompt tokens, raise,
            # and — now that an uncounted stream is filed as unmetered — be
            # counted a second time as an estimate.
            _in = int(usage.get("prompt_tokens") or 0)
            _out = int(usage.get("completion_tokens") or 0)
            details = usage.get("prompt_tokens_details")
            # Prefill-cache hits. The log reports the system prompt's
            # CHARACTER count today; this is the first real measure of
            # whether that cache is actually being hit.
            try:    # optional detail: an unreadable one must not cost the call
                _cached = (int(details.get("cached_tokens") or 0)
                           if isinstance(details, dict) else 0)
            except (TypeError, ValueError, OverflowError):
                _cached = 0
            slot = self._usage_slot(req_id)
            slot["tokens_in"] += _in
            slot["tokens_out"] += _out
            slot["cached_tokens"] += _cached
            slot["calls"] += 1
            return True
        except Exception:  # noqa: BLE001 — accounting must never break a turn
            return False

    def _note_usage_from_sse(self, line: str) -> bool:
        """Fold the usage block out of one raw SSE line; True when one was
        counted. Separate from `_stream_rec_accumulate` because that one is
        gated on the opt-in recorder; token accounting has to run on every
        stream."""
        try:
            if isinstance(line, (bytes, bytearray)):
                line = line.decode("utf-8", "replace")
            if not line or not line.startswith("data:"):
                return False
            body = line[5:].strip()
            if not body or body == "[DONE]":
                return False
            chunk = json.loads(body)
            if isinstance(chunk, dict) and isinstance(chunk.get("usage"), dict):
                return self._note_usage(chunk)
        except Exception:  # noqa: BLE001 — a malformed chunk is not fatal
            pass
        return False

    def usage_for(self, req_id: str) -> Dict[str, int]:
        """Running token totals for one request. Empty dict when unknown —
        an absent entry and a zero-token turn are different, and callers
        must be able to tell them apart."""
        try:
            if not req_id:
                return {}
            return dict(self._usage_ring().get(req_id) or {})
        except Exception:  # noqa: BLE001
            return {}

    @staticmethod
    def _maybe_record_call(payload, result, kind: str = "chat_completion",
                          **meta) -> None:
        """LLM-boundary recording hook (GHOST_LLM_RECORD=1; off by
        default — payloads carry unredacted memory/profile text). Best-
        effort by contract; see core/llm_recording.py."""
        try:
            # §4FM: the periodic head re-warm is ~110 KB of byte-stable
            # prompt per tick (≈53 MB/day at the default period) and carries
            # no tool call — it would outweigh real traffic ~20:1 in the
            # corpus the miner scans. Never recorded.
            if str(meta.get("task_label") or "").startswith("main-prefix-"):
                return
            from .llm_recording import maybe_record
            maybe_record(kind, payload, result, **meta)
        except Exception:
            pass

    @staticmethod
    def _stream_rec_accumulate(line: str, acc: Dict[str, Any]) -> None:
        """Fold one SSE line into the stream-recording accumulator
        (§4F Phase 2b: the main tool loop STREAMS, so without this the
        recorder never saw a tool-bearing call — 7 fixtures in 21 h).
        Tolerant by contract: any unparseable line is ignored.

        ⚠ INCLUDING THE TYPE GUARD, which sat OUTSIDE the `try` and so
        made that contract false: `bytes.startswith("data:")` raises
        `TypeError`, and its only production caller is the streaming chunk
        loop, whose surrounding `except Exception` re-raises — i.e. with
        `GHOST_LLM_RECORD=1` a bytes chunk killed the user's turn outright.
        Latent for the same reason as the repr bug next to its call site
        (httpx yields str), and its documented sibling `_note_usage_from_sse`
        has always decoded first (§4BV R7)."""
        if isinstance(line, (bytes, bytearray)):
            line = line.decode("utf-8", "replace")
        if not isinstance(line, str) or not line.startswith("data:"):
            return
        body = line[5:].strip()
        if not body or body == "[DONE]":
            return
        try:
            chunk = json.loads(body)
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if delta.get("content"):
                acc["content"].append(str(delta["content"]))
            if delta.get("reasoning_content"):
                acc["reasoning"].append(str(delta["reasoning_content"]))
            # Native-tools streaming: llama-server emits the PARSED call as
            # indexed delta.tool_calls fragments (name once, arguments in
            # pieces) with finish_reason "tool_calls" — content stays empty,
            # so without this branch tool-choice fixtures record blank.
            for tc in (delta.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                idx = int(tc.get("index") or 0)
                slot = acc["tool_calls"].setdefault(
                    idx, {"id": "", "name": "", "arguments": []})
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] = str(fn["name"])
                if fn.get("arguments"):
                    slot["arguments"].append(str(fn["arguments"]))
            if choice.get("finish_reason"):
                acc["finish"] = choice["finish_reason"]
        except Exception:
            pass

    @staticmethod
    def _stream_rec_response(acc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Reassemble the accumulator into an OpenAI-shaped response dict,
        or None when nothing was captured (error/empty streams are not
        recorded — fixture mining wants complete generations)."""
        if (not acc["content"] and not acc["reasoning"]
                and not acc["tool_calls"]):
            return None
        msg: Dict[str, Any] = {"role": "assistant",
                               "content": "".join(acc["content"])}
        if acc["reasoning"]:
            msg["reasoning_content"] = "".join(acc["reasoning"])
        if acc["tool_calls"]:
            msg["tool_calls"] = [
                {"id": slot["id"], "type": "function",
                 "function": {"name": slot["name"],
                              "arguments": "".join(slot["arguments"])}}
                for _, slot in sorted(acc["tool_calls"].items())]
        return {"object": "chat.completion.stream-reassembled",
                "choices": [{"message": msg,
                             "finish_reason": acc.get("finish")}]}

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Fetches embeddings from the upstream LLM with robust retry logic.
        """
        # Empty input short-circuit. Without this the function fires a
        # network call with `{"input": []}` which wastes a round-trip and
        # some upstreams reject the payload with a 400.
        if not texts:
            return []
        payload = {"input": texts, "model": "default"}
        for attempt in range(2):
            try:
                # ⚠ THIS HOLDS THE SAME MUTEX AS EVERY MAIN CHAT CALL, and it
                # is the sibling `_do_chat_completion` on that lock that got
                # four rounds of hardening while this one got none (R4 lens B,
                # NEW-2). Two consequences, both measured:
                #   * no `timeout` meant httpx's 1200s default, so ONE wedged
                #     embeddings call blocked every main completion for up to
                #     twenty minutes;
                #   * `foreground_tasks` was never incremented, so through the
                #     whole block `_wait_for_foreground_clear` read an idle
                #     agent and waved background work straight into the mutex,
                #     and the biological watchdog saw an idle slot.
                # The counter is what makes this call VISIBLE; the timeout is
                # what makes it BOUNDED. Neither substitutes for the other.
                async with self._foreground_lock:
                    self.foreground_tasks += 1
                try:
                    async with self._main_call():
                        resp = await self.http_client.post(
                            "/v1/embeddings", json=payload,
                            timeout=_EMBEDDINGS_TIMEOUT_S)
                finally:
                    async with self._foreground_lock:
                        self.foreground_tasks -= 1
                        if self.foreground_tasks < 0:
                            self.foreground_tasks = 0
                resp.raise_for_status()
                data = resp.json()
                return [item["embedding"] for item in data["data"]]
            # ⚠ `httpx.TimeoutException` covers Read/Connect/Pool/Write and
            # was NOT retried here, so a single slow response was fatal on
            # attempt 1 while every other main-node caller retried it. It is
            # also the family whose `str(e)` is the EMPTY STRING — hence
            # `_err_text`, without which this logged "Failed after 2
            # attempts: " and the operator learned nothing.
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError,
                    httpx.ConnectError, httpx.TimeoutException) as e:
                if attempt < 1:
                    wait_time = 2
                    await asyncio.sleep(wait_time)
                else:
                    pretty_log("Embedding Failed", f"Failed after 2 attempts: {_err_text(e)}", level="ERROR", icon=Icons.FAIL)
                    raise
            except Exception as e:
                pretty_log("Embedding Fatal", _err_text(e), level="ERROR", icon=Icons.FAIL)
                raise

    # ⚠ OPEN, DELIBERATELY NOT FIXED (LLM review R2, decision recorded
    # 2026-08-18). This path holds NEITHER `_main_node_lock` (which
    # `_do_chat_completion` and `get_embeddings` take) NOR a `_node_slot`, and
    # it is the DOMINANT main-node caller — every user turn and every
    # sub-agent turn. Measured peak against the 1-slot llama-server: 5
    # simultaneous in-flight requests (3 streams + embeddings + vision). The
    # excess queues inside llama-server, invisible to our gate.
    #
    # Two fixes were tried and rejected here:
    #   * Taking the lock around `send()` only SERIALISES THE HANDSHAKE, not
    #     the generation — llama.cpp returns headers immediately and generates
    #     during body streaming. It looks like a fix and is worth ~nothing.
    #   * Holding it across the whole generator is the correct shape, but it
    #     means a mutex held across `yield`s on a live inference path: a
    #     consumer that abandons the generator without closing it wedges every
    #     main-node caller until GC. That trade needs an operator's eyes, not
    #     a reviewer's inference.
    #
    # The clean end state is to make the main URL an ordinary node in
    # `_node_slots` (its capacity is already probed — `/props` says 1) so all
    # three entry points share one budget, which would also subsume the
    # vision-pool-is-the-main-URL overlap. That is a structural change with
    # its own review.
    def _stall_frame(self, base: str, conc_at_send: int, phase: str, timeout: float) -> bytes:
        """The error frame of a stream that stayed silent too long, and its log line."""
        # ⚠ ATTRIBUTE THE WAIT BEFORE BLAMING THE
        # UPSTREAM. Measured: 3 streams + 1 POST at a
        # 1-slot node put 2 of the 3 streams over the
        # first-byte budget waiting in the SERVER's
        # queue behind OUR OWN traffic, and both
        # printed "Upstream Stream Stall" — our
        # over-subscription misattributed to the
        # upstream, which is the diagnosis corruption
        # the node gate exists to remove.
        #
        # A SELF-QUEUED VERDICT IS ISSUED ONLY ON
        # PROOF: a `/props` probe must have SUCCEEDED
        # (so the capacity is a real advertised
        # number, never a default or a guess) and our
        # own in-flight count must provably exceed it.
        # Otherwise the line states the concurrency as
        # a FACT and leaves the diagnosis open — an
        # unknown capacity is not evidence of
        # innocence either. `conc_at_send` is kept
        # because a stall that ended alone but had
        # company for most of the wait is still ours.
        # `:g` not `:.0f`: sub-second budgets rendered
        # as "0s", which reads like a disabled guard.
        _conc = max(conc_at_send,
                    self._own_inflight(base))
        _cap = self._known_slots(base)
        if isinstance(_cap, int) and _cap > 0 and _conc > _cap:
            pretty_log("Stream Stall (Queued)",
                       f"No bytes for {timeout:g}s ({phase}) — "
                       f"{_conc} of OUR OWN requests were in flight "
                       f"against a {_cap}-slot node; self-inflicted "
                       f"queueing, not an upstream fault — aborting",
                       level="WARNING", icon=Icons.WARN)
            error_data = {"error": f"Stream aborted after {timeout:g}s without data "
                                   f"({phase}); {_conc} concurrent requests from this "
                                   f"process against a {_cap}-slot node."}
        elif _conc > 1:
            # ⚠ "capacity unknown" ONLY WHEN IT IS.
            # A first draft printed it whenever the
            # verdict did not fire, so 3 requests
            # against a PROBED 4-slot node — the case
            # that exonerates us — was reported as if
            # we had never asked. The two reasons the
            # verdict did not fire are opposites and
            # must not share a sentence.
            _capnote = (f"a {_cap}-slot node, within capacity"
                        if isinstance(_cap, int) and _cap > 0
                        else "capacity unknown")
            pretty_log("Upstream Stream Stall",
                       f"No bytes for {timeout:g}s ({phase}) — aborting "
                       f"({_conc} concurrent requests from this process "
                       f"against {base or 'upstream'}; {_capnote})",
                       level="WARNING", icon=Icons.WARN)
            error_data = {"error": f"Upstream stalled ({phase}, {timeout:g}s without data, "
                                   f"{_conc} concurrent requests in flight)."}
        else:
            pretty_log("Upstream Stream Stall",
                       f"No bytes for {timeout:g}s ({phase}) — aborting "
                       f"(sole in-flight request)",
                       level="WARNING", icon=Icons.WARN)
            error_data = {"error": f"Upstream stalled ({phase}, {timeout:g}s without data)."}
        return f"data: {json.dumps(error_data)}\n\n".encode('utf-8')

    async def _do_stream_chat_completion(self, payload: Dict[str, Any], use_coding: bool = False, is_background: bool = False):
        """
        Streams a chat completion request from the upstream LLM directly to the client.
        """
        import contextlib as _contextlib
        import copy as _copy
        payload = _copy.deepcopy(payload)
        # content the agent read never becomes chat-template control (§4MB)
        from ..utils.prompt_safety import defuse_payload
        payload = defuse_payload(payload)
        payload["stream"] = True
        # Mirror the non-streaming path: ask llama.cpp to reuse any
        # matching prefix in its KV cache. See _do_chat_completion for
        # rationale.
        payload.setdefault("cache_prompt", True)

        # ── CODING-POOL ROUTING (§4BV R7) ────────────────────────────────
        # ⚠ THE NODE IS SELECTED PER ATTEMPT. Until R7 it was picked ONCE,
        # above the retry loop, with no gate, no breaker bookkeeping and no
        # fallback. Measured on a 2-node pool, node0 dead / node1 healthy,
        # 3 calls (§4BV R7 harness, `measure_coding.py`):
        #
        #                    nodes contacted        permits  breaker(dead)   main
        #   non-streaming    DEAD,GOOD x3           6        failures=3 open  n/a
        #   streaming        DEAD,DEAD,GOOD,DEAD,   0        failures=0 CLOSED never
        #                    DEAD  (2 of 3 calls raised ConnectError)
        #
        # Four consequences, every one of which the non-streaming sibling
        # had already been fixed for:
        #   * the breaker never learns, which makes `get_coding_node`'s
        #     `is_available()` filtering PROVABLY dead code on this path —
        #     verbatim the defect this file records as fixed at
        #     `generate_image`;
        #   * `client_to_use` was bound once, so the retry re-hit the SAME
        #     dead node (the DEAD,DEAD pairs above);
        #   * the pool sat outside the per-node concurrency gate, so a
        #     stream fan-out floods the node the gate exists to protect;
        #   * there was no main fallback, so one dead coding node is a hard
        #     failure for EVERY coding stream, forever.
        # Latent in production only because `--coding-nodes` is empty. With
        # an empty pool this block is a no-op and the loop below is
        # byte-equivalent to the pre-R7 two-attempt main-model retry.
        _coding_pool = (list(getattr(self, "coding_clients", None) or [])
                        if use_coding else [])
        _orig_model = payload.get("model")
        _has_model = "model" in payload
        _tried: List[Dict[str, Any]] = []
        _pool_done = not _coding_pool
        _fallback_logged = False
        # ⚠ ONE WALL-CLOCK QUEUE DEADLINE FOR THE WHOLE POOL, shared across
        # attempts — `_do_chat_completion`'s `_queue_deadline`, minus the
        # `_total_deadline`/`_http_budget` half.
        #
        # That omission is deliberate and re-derived here, not inherited: a
        # STREAM HAS NO MEANINGFUL TOTAL BUDGET. `_total_deadline` exists for
        # callers under an outer `asyncio.wait_for` that would lose work on
        # overrun (route(), the per-URL research distillations); it clips the
        # POST so queueing cannot eat the request. Nothing can pass a budget
        # here — `stream_chat_completion` takes no `timeout` — and a long
        # answer is not a fault, so clipping generation would be a
        # self-inflicted truncation. The stream's real bound is the per-chunk
        # watchdog below (`_STREAM_FIRST_BYTE_TIMEOUT` / `_STREAM_IDLE_TIMEOUT`).
        # `_MIN_HTTP_FLOOR` is likewise NOT reserved out of the wait, for the
        # same reason `_permit_wait` does not reserve it when no total budget
        # was stated: the reserve exists so a permit is never spent on a POST
        # that provably cannot finish, and here the POST is never clipped.
        _slot_wait = (_env_positive("GHOST_NODE_SLOT_WAIT_S", 90.0)
                      if _coding_pool else None)
        _queue_deadline = (None if _slot_wait is None
                           else time.monotonic() + _slot_wait)

        def _permit_wait(untried: int = 1) -> Optional[float]:
            """Share what remains of the queue budget across the attempts
            still to come.

            ⚠ FLOORED AT `_MIN_ACQUIRE`, and ⚠ `untried` INCLUDES THE CURRENT
            ATTEMPT — both of these are the non-streaming path's hard-won
            shape, and both were absent from the R6 draft of this function.
            `asyncio.wait_for(sem.acquire(), 0.0)` refuses a COMPLETELY FREE
            semaphore, so a 0 budget means "never ask this node": without the
            floor plus the +1, node 1 of a 2-node pool took the entire 90s
            and node 2 was handed exactly 0.0s and refused while idle. That
            is the precise defect `_MIN_ACQUIRE` was created for, reproduced
            inside the fix for it."""
            if _queue_deadline is None:
                return None
            remaining = _queue_deadline - time.monotonic()
            return max(_MIN_ACQUIRE, remaining / max(1, untried))

        def _gate_wait(untried: int):
            """The `wait_timeout` to hand the gate.

            ⚠ A CALLABLE, NOT A NUMBER. `_node_slot` resolves a callable
            AFTER its `/props` capacity probe; an argument EXPRESSION is
            evaluated before the context manager is even entered, so a 5s
            probe would be spent entirely outside the budget it is supposed
            to be inside. `_node_slot`'s own comment records this being
            measured (a stated 12s budget taking 14.01s) — and the R6 draft
            of this function passed a plain float anyway."""
            if _queue_deadline is None:
                return None
            return partial(_permit_wait, untried)

        def _pick_coding_node():
            """Next untried, breaker-permitted coding node, or None.

            Same loop-breaker shape as the non-streaming branch: with the
            breaker filtering, the selector can hand back an already-tried
            node, and re-appending it is what made the old code hammer one
            dead box."""
            n = self.get_coding_node(_orig_model if not _tried else None)
            guard = 0
            while n is not None and n in _tried and guard < len(_coding_pool):
                n = self.get_coding_node(None)
                guard += 1
            if n is None or n in _tried:
                return None
            return n

        # A failure before any part of the answer is asked again; after one, the
        # break is said (a second generation would follow the first half).
        # Keep-alives and the opening role chunk are no part of an answer (§5BI).
        generated = False
        # §4KV: the request this stream belongs to, read while the caller's
        # context is certainly current (the accounting in `finally` may run
        # at generator finalisation).
        try:
            from ..utils.logging import request_id_context as _rid_ctx
            _usage_req_id = _rid_ctx.get() or ""
        except Exception:  # noqa: BLE001
            _usage_req_id = ""
        # Stream-side recording (§4F Phase 2b): checked ONCE per call so the
        # off path costs one import + one getenv. When on, deltas are folded
        # into `_rec_acc` as they pass through and ONE reassembled record is
        # written on clean completion; §4XO: an aborted/stalled stream is recorded too (meta.ended), an HTTP error is not.
        try:
            from .llm_recording import recording_enabled as _rec_enabled
            _rec_on = _rec_enabled()
        except Exception:
            _rec_on = False
        _rec_acc: Dict[str, Any] = {"content": [], "reasoning": [],
                                    "tool_calls": {}, "finish": None}
        _rec_meta: Dict[str, Any] = {}
        _rec_done = _rec_http_error = _rec_clean = False
        # Token accounting is NOT gated on `_rec_on` — recording is an opt-in
        # fixture-mining feature, while usage is needed on every turn. An
        # OpenAI-compatible server only emits the usage block on a stream when
        # asked, and it arrives in a FINAL chunk whose `choices` is empty.
        try:
            _so = payload.get("stream_options")
            if not isinstance(_so, dict):
                _so = {}
            _so.setdefault("include_usage", True)
            payload["stream_options"] = _so
        except Exception:  # noqa: BLE001 — a payload that rejects the key
            pass
        # One attempt per coding node, then the main model's usual two. The
        # last two attempts are therefore ALWAYS main (a node attempt appends
        # to `_tried`, and `_pick_coding_node` returns None once the pool is
        # exhausted). Waiting for a server that is away costs no attempt (§5BI).
        _max_attempts = (len(_coding_pool) + 2) if _coding_pool else 2
        _away = ServerWait(self, _usage_req_id, background=is_background)
        attempt = -1
        while True:
            attempt += 1
            node = None
            if _coding_pool and not _pool_done:
                node = _pick_coding_node()
                if node is None:
                    _pool_done = True
            client_to_use = self.http_client
            if node is not None:
                _tried.append(node)
                payload["model"] = node["model"]
                client_to_use = node["client"]
                pretty_log("Coding Compute", f"Routing request to Coding Node ({node['model']})", level="INFO", icon=Icons.TOOL_CODE)
            else:
                # ⚠ RESTORE THE CALLER'S MODEL BEFORE TOUCHING MAIN. The
                # payload is rewritten in place per node, so falling back
                # with `model` still naming a coding node is a 404 on the 35B.
                if _has_model:
                    payload["model"] = _orig_model
                else:
                    payload.pop("model", None)
                if _coding_pool and not _fallback_logged:
                    pretty_log("Coding Compute Failed", "All coding nodes failed, falling back to main upstream", level="WARNING", icon=Icons.WARN)
                    _fallback_logged = True
            # ⚠ THE CONFIGURED URL, NOT `str(client.base_url)`. `_node_slot_caps`
            # — the only source of a real capacity — is keyed on the configured
            # string, and httpx normalises its `base_url` (`.../v1` gains a
            # trailing slash, `:80` disappears, the host lowercases). Keying the
            # verdict on the normalised form would make it silently never match
            # on exactly those topologies: a guard that cannot fire.
            _base = (node["url"] if node is not None
                     else str(getattr(self, "upstream_url", "") or ""))
            # Whether the >=400 body was actually read. Both reads below are
            # bounded; this stops the SECOND one from re-paying the same
            # timeout for a body that has already proven it will not arrive.
            _body_read_ok = True
            # §4KV: per attempt — did the usage frame arrive, and how many
            # delta chunks went by (see `_note_unmetered_stream`).
            _usage_seen = False
            _delta_chunks = 0
            _again = False                 # §5BI: the server was away and is asked again
            _ended = _error_said = False   # §5BI: the server said that the answer is over / that it failed
            try:
                # ⚠ THE PERMIT IS HELD ACROSS `yield`s, AND THAT IS THE POINT.
                # A node slot is occupied for the whole GENERATION, not the
                # handshake — releasing after `send()` returns is the
                # "serialise the handshake" non-fix already rejected for
                # `_main_node_lock` in the comment above this function. The
                # trade differs from that rejected one in the two ways that
                # decide it:
                #   * ACQUISITION IS BOUNDED (`wait_timeout` -> NodeSaturated),
                #     so a holder can never park anyone indefinitely;
                #   * a LEAKED permit costs one of that node's `-np` slots,
                #     where a leaked `_main_node_lock` — a 1-permit mutex
                #     shared with every non-streaming call and every embedding
                #     — wedges the whole process.
                # And the reliance on cross-`yield` finalisation is NOT NEW:
                # `resp.aclose()` below has always been in a `finally` on the
                # far side of these same yields. If an abandoned generator did
                # not finalise, this function would already be leaking httpx
                # connections. The permit rides the mechanism the stream
                # already depends on. (Measured through the real four-wrapper
                # consumer chain with a consumer `break` and no `gc.collect()`:
                # permit, `foreground_tasks` and `aclose()` all released.)
                async with _contextlib.AsyncExitStack() as _stack:
                    if node is not None:
                        _untried = max(1, len(_coding_pool) - len(_tried) + 1)
                        await _stack.enter_async_context(
                            self._node_slot(node,
                                            wait_timeout=_gate_wait(_untried)))
                    # We use stream() to keep the connection open and read chunks.
                    _sent_body = (self._for_node(node, payload) if node is not None
                                  else _mp.shape_main(with_probe_effort(payload)))   # §4QZ: the arm is main only
                    if _rec_on:
                        # review r1: per ATTEMPT — a retry's record must not inherit the last attempt's state
                        _rec_done, _rec_http_error, _rec_clean = False, False, False
                        _rec_acc = {"content": [], "reasoning": [], "tool_calls": {}, "finish": None}
                        _rec_meta = _stream_rec_meta(payload, _sent_body, node)
                        if _usage_req_id:
                            _rec_meta["request_id_hint"] = _usage_req_id
                    req = client_to_use.build_request(
                        "POST", "/v1/chat/completions", json=_sent_body)
                    self._inflight_inc(_base)
                    _stack.callback(self._inflight_dec, _base)
                    _conc_at_send = self._own_inflight(_base)
                    # §5BI: the wait for the headers is part of the wait for the first byte — on Splash, which
                    # sends them (and a keep-alive) 2 s after it took the request. llama-server sends them when it
                    # BEGINS to read the prompt, and that is after every answer queued before it, minutes: there the
                    # client's own timeout stays the limit. A server that answers nothing at all is away: `answers`.
                    _first_by = time.monotonic() + _STREAM_FIRST_BYTE_TIMEOUT if node is None and _engine.is_splash() else None
                    resp, _sent = None, asyncio.ensure_future(client_to_use.send(req, stream=True))
                    try:
                        if node is None:
                            async with _contextlib.aclosing(_away.answers(
                                    _sent, None if _first_by is None else _STREAM_FIRST_BYTE_TIMEOUT)) as _lines:
                                async for _line in _lines:
                                    yield _line
                        resp = await _sent
                    except asyncio.TimeoutError:
                        yield self._stall_frame(_base, _conc_at_send, "no response headers", _STREAM_FIRST_BYTE_TIMEOUT)
                        yield b"data: [DONE]\n\n"
                        return
                    finally:
                        if resp is None:
                            let_go(_sent)
                    # The aclose() MUST cover raise_for_status() too — otherwise a
                    # 4xx/5xx leaks the streamed connection (the `except` handlers
                    # never closed it), and repeated upstream errors exhaust the
                    # httpx pool (max_connections=15).
                    try:
                        _sc = getattr(resp, "status_code", None)
                        if isinstance(_sc, int) and _sc >= 400:
                            _rec_http_error = True    # review r1: nothing generated — not a step to replay
                            # Read the error body NOW (stream still open) so the
                            # HTTPStatusError handler's heuristic has content; httpx
                            # caches it, so the handler's aread() returns it again.
                            #
                            # ⚠ BOUNDED. This inherited the client's 1200s
                            # timeout, so an upstream that answers with
                            # headers and then nothing parked the turn for
                            # twenty minutes to decorate an error message.
                            # Losing the body only costs the "parse input"
                            # heuristic below; `raise_for_status()` still
                            # raises on the status alone.
                            try:
                                await asyncio.wait_for(
                                    resp.aread(),
                                    timeout=_STREAM_ERROR_BODY_TIMEOUT)
                            except asyncio.TimeoutError:
                                _body_read_ok = False
                                pretty_log("Upstream Stream Error",
                                           f"HTTP {_sc}: error body did not "
                                           f"arrive within "
                                           f"{_STREAM_ERROR_BODY_TIMEOUT:g}s "
                                           f"— continuing without it",
                                           level="WARNING", icon=Icons.WARN)
                        resp.raise_for_status()

                        # Per-chunk read guard (see module-level constants). The
                        # FIRST byte gets a generous budget to cover prompt prefill
                        # on large contexts / slow nodes; subsequent bytes get a
                        # tighter gap so a real mid-stream hang is still caught.
                        chunk_iter = sse_lines(resp).__aiter__()
                        awaiting_first_byte = True
                        while True:
                            _timeout = _STREAM_FIRST_BYTE_TIMEOUT if awaiting_first_byte else _STREAM_IDLE_TIMEOUT
                            if awaiting_first_byte and _first_by is not None:
                                _timeout = max(0.05, _first_by - time.monotonic())
                            try:
                                # §4JS: NOT `asyncio.wait_for` — on 3.10 it
                                # drops the caller's cancellation when the
                                # chunk lands in the same loop iteration
                                # (bpo-42130), and a chunk lands every few ms:
                                # a cancelled turn kept streaming, the
                                # watchdog that owned it never died, and a
                                # SIGTERM shutdown hung 15 min (2026-09-22).
                                chunk = await _wait_for_cancel_safe(chunk_iter.__anext__(), timeout=_timeout)
                            except StopAsyncIteration:
                                break
                            except httpx.TransportError:
                                if _ended:
                                    break          # lost after its regular end: nothing of the answer is missing
                                raise
                            except asyncio.TimeoutError:
                                if _ended:
                                    break
                                _phase = "prefill/first token" if awaiting_first_byte else "mid-stream"
                                yield self._stall_frame(_base, _conc_at_send, _phase,
                                                        _STREAM_FIRST_BYTE_TIMEOUT if awaiting_first_byte else _timeout)
                                yield b"data: [DONE]\n\n"
                                return
                            # Any line received — including SSE keepalive/blank
                            # lines — counts as activity and ends the prefill wait.
                            awaiting_first_byte = False
                            if chunk:
                                _part, _end, _err = read_frame(chunk)
                                if _err is not None and not generated:
                                    # §5BI: a refusal said as an event is handled as the HTTP error it is
                                    _refused = event_as_error(_err, req)
                                    if _refused is not None:
                                        raise _refused
                                generated = generated or _part
                                _ended, _error_said = _ended or _end, _error_said or _err is not None
                                _line = _away.hide()
                                if _line:
                                    yield _line
                                if _rec_on:
                                    self._stream_rec_accumulate(chunk, _rec_acc)
                                # Cheap pre-filter: only the final chunk carries
                                # usage, so the common chunk costs one substring
                                # test rather than a JSON parse. `chunk` is str on
                                # the real `aiter_lines` path but bytes on others,
                                # so the test must not assume either.
                                if b'"usage"' in chunk if isinstance(chunk, (bytes, bytearray)) \
                                        else '"usage"' in str(chunk):
                                    if self._note_usage_from_sse(chunk):
                                        _usage_seen = True
                                if b'"delta"' in chunk if isinstance(chunk, (bytes, bytearray)) \
                                        else '"delta"' in str(chunk):
                                    _delta_chunks += 1
                                # ⚠ NOT `f"{chunk}"` WHEN `chunk` IS BYTES. The
                                # pre-filter two lines up already says a chunk
                                # "is str on the real `aiter_lines` path but
                                # bytes on others", and then this line
                                # interpolated the bytes object into an
                                # f-string — emitting its Python REPR,
                                # `b'data: {...}'`, a frame no SSE parser
                                # accepts. Latent in production (httpx yields
                                # str) and invisible in tests, because a repr
                                # still CONTAINS the substring they assert on.
                                if isinstance(chunk, (bytes, bytearray)):
                                    yield bytes(chunk) + b"\n\n"
                                else:
                                    yield f"{chunk}\n\n".encode('utf-8')
                        if not _ended:
                            # §5BI: a server that is killed closes a stream without length or chunks (Splash) like
                            # one that has finished; only the end it SAYS (`read_frame`) is the end of an answer
                            raise httpx.RemoteProtocolError("the model server closed the connection before the end "
                                                            "of its answer")
                        if _rec_on and not _error_said:
                            _rec_clean = True
                            _rec_resp = self._stream_rec_response(_rec_acc)
                            if _rec_resp is not None:
                                _rec_done = True
                                self._maybe_record_call(
                                    payload, _rec_resp,
                                    kind="chat_completion_stream", **_rec_meta)
                    finally:
                        if _rec_on and not _rec_done and not _rec_http_error:
                            # §4XO: a stream that did not end cleanly (a loop abort, a cancel, a stall) is often the
                            # step most worth replaying — and a replay needs only the request. Recorded with what
                            # arrived and how it ended ("empty" = a clean end with nothing generated); sync and
                            # never raises. An HTTP error generated nothing and its retry carries the same payload.
                            _rec_done = True
                            self._maybe_record_call(
                                payload, self._stream_rec_response(_rec_acc) or {},
                                kind="chat_completion_stream", ended=("empty" if _rec_clean else "aborted"),
                                **_rec_meta)
                        # Before the close: a close that raises must not cost
                        # the count. Sync, and it never raises.
                        if not _usage_seen:
                            self._note_unmetered_stream(_usage_req_id, _delta_chunks)
                        await resp.aclose()
                if node is not None:
                    self.circuit_breaker.record_success(node["url"])
                elif not _error_said:
                    _away.answered()
                return
            except NodeSaturated as e:
                # ⚠ NEVER THE NODE'S FAULT — the request never left this
                # process, so the breaker is not touched (see
                # `_is_node_fault`). Straight on to the next node, or main.
                pretty_log("Coding Node Saturated", f"{_err_text(e)} — trying next",
                           level="WARNING", icon=Icons.WARN)
                continue
            # ⚠ THE TIMEOUT FAMILY BELONGS HERE TOO. This was the only one
            # of three retry sites that omitted it — `_do_chat_completion`
            # retries `ConnectTimeout`/`PoolTimeout` with a written
            # rationale, and `get_embeddings` catches the whole
            # `TimeoutException` family. Here they fell through to the
            # generic `except Exception`, which re-raises WITHOUT emitting
            # `data: [DONE]`: measured one attempt instead of two, and a
            # truncated SSE stream (R6 lens B, MAJOR-1). This is the path
            # every user turn streams through.
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError,
                    httpx.ConnectError, httpx.ConnectTimeout,
                    httpx.PoolTimeout) as e:
                if node is not None and _is_node_fault(e):
                    self.circuit_breaker.record_failure(node["url"])
                if generated:
                    # Bytes already reached the client — retrying would
                    # replay the ENTIRE completion after the partial one
                    # (duplicated/garbled text in the UI). Surface the
                    # break instead, honoring the contract in the comment
                    # above the loop.
                    pretty_log("Upstream Stream Broke", f"Mid-stream {type(e).__name__} after output started — not retrying", level="WARNING", icon=Icons.WARN)
                    error_data = {"error": f"Stream broke mid-response: {_err_text(e)}", "server_gone": True}
                    yield f"data: {json.dumps(error_data)}\n\n".encode('utf-8')
                    yield b"data: [DONE]\n\n"
                    return
                _pause = _away.pause(e) if node is None else None
                if _pause is not None:
                    attempt -= 1
                    _line = _away.take_line()
                    if _line:
                        yield _line
                    await _away.sleep(_pause, "stream")
                    _again = True
                    continue
                _line = _away.hide()
                if _line:
                    yield _line
                if attempt < _max_attempts - 1 and (node is not None or isinstance(e, httpx.PoolTimeout)):
                    if node is not None:
                        # Moving to a DIFFERENT box — a backoff buys nothing
                        # and burns the caller's latency (the non-streaming
                        # branch does not sleep between nodes either).
                        pretty_log("Coding Node Failed", f"{node['model']}: {_node_error_detail(e)} — trying next", level="WARNING", icon=Icons.WARN)
                    else:
                        wait_time = 2
                        pretty_log("Upstream Stream Retry", f"[{attempt+1}/{_max_attempts}] {type(e).__name__}. Retrying in {wait_time}s...", icon=Icons.RETRY)
                        await asyncio.sleep(wait_time)
                else:
                    pretty_log("Upstream Stream Failed", f"no answer from the main server: {_err_text(e)}", level="ERROR", icon=Icons.FAIL)
                    # Yield an error event to the client if the stream failed to connect
                    error_data = {"error": f"Stream failed, the model server gave no answer: {_err_text(e)}"}
                    yield f"data: {json.dumps(error_data)}\n\n".encode('utf-8')
                    yield b"data: [DONE]\n\n"
                    raise
            except httpx.HTTPStatusError as e:
                # ⚠ BOUNDED HERE TOO, AND SKIPPED IF THE FIRST READ ALREADY
                # TIMED OUT. Bounding only the read above left this one
                # inheriting the client's 1200s default, so the fix moved the
                # twenty-minute park four lines down instead of removing it —
                # caught by the very test written for the first half.
                # `except Exception`, not a bare `except`: the bare form also
                # swallowed `CancelledError`, so a cancelled turn kept going.
                err_text = ""
                if _body_read_ok:
                    try:
                        err_text = (await asyncio.wait_for(
                            e.response.aread(),
                            timeout=_STREAM_ERROR_BODY_TIMEOUT)
                        ).decode('utf-8').lower()
                    except Exception:  # noqa: BLE001 — a better message, not a fault
                        pass
                if node is not None and _is_node_fault(e):
                    self.circuit_breaker.record_failure(node["url"])
                _pause = _away.pause(e) if node is None else None
                if _pause is not None:
                    attempt -= 1
                    _line = _away.take_line()
                    if _line:
                        yield _line
                    await _away.sleep(_pause, "stream")
                    _again = True
                    continue
                _line = _away.hide()
                if _line:
                    yield _line
                if node is None and await _away.refused_the_name(e, err_text):
                    attempt -= 1
                    _again = True
                    continue
                _transient = e.response.status_code >= 500 or "parse input" in err_text
                # A 4xx is a CALLER fault on the MAIN model and repeats
                # identically, so it still raises there — `handle_chat`'s
                # internal drain catches `HTTPStatusError` and runs an
                # emergency context prune on 400/"context", which only works
                # because this raises. On a POOL node a 4xx says nothing
                # about the next box: `payload["model"]` is rewritten per
                # node, so a 404 "unknown model" from one is not a verdict on
                # another — which is exactly why the non-streaming branch
                # advances on ANY node exception.
                if node is not None or _transient:
                    if attempt < _max_attempts - 1 and (node is not None or e.response.status_code != 503):
                        if node is not None:
                            pretty_log("Coding Node Failed", f"{node['model']}: {_node_error_detail(e)} — trying next", level="WARNING", icon=Icons.WARN)
                        else:
                            wait_time = 2
                            pretty_log("Upstream Stream Retry", f"[{attempt+1}/{_max_attempts}] HTTP {e.response.status_code} Server Glitch. Retrying in {wait_time}s...", icon=Icons.RETRY)
                            await asyncio.sleep(wait_time)
                        continue
                    pretty_log("Upstream Stream Failed", f"no answer from the main server: {_err_text(e)}", level="ERROR", icon=Icons.FAIL)
                    raise
                pretty_log("Upstream Stream Error", f"HTTP {e.response.status_code}: {err_text}", level="ERROR", icon=Icons.FAIL)
                raise
            except Exception as e:
                if node is not None and _is_node_fault(e):
                    self.circuit_breaker.record_failure(node["url"])
                pretty_log("Upstream Stream Fatal", _err_text(e), level="ERROR", icon=Icons.FAIL)
                raise
            finally:
                if not _again:
                    _away.close()

    async def stream_chat_completion(self, payload: Dict[str, Any], use_coding: bool = False, is_background: bool = False,
                                     side_main: bool = False, task_label: str = ""):
        # §4OT: a stream lands on the main slot unless a coding pool serves it.
        # ``side_main`` (§4SD): a foreground stream that does not open with the
        # head (the coding executor's spec and file calls) takes the §4SC side
        # path, as `chat_completion(side_main=True)` does.
        # Counted from dispatch (after any park), marked only once the server
        # answered (r1: a parked or refused stream never touched the slot)
        _on_main = not (use_coding and getattr(self, "coding_clients", None))
        payload = _engine.with_priority(payload, _call_priority(is_background, own=not side_main))
        _state = {"open": False, "answered": False}

        def _opened():
            if _on_main and not _state["open"]:
                _state["open"] = True
                _state["opened_at"] = time.monotonic()
                self._main_streams_open = int(getattr(self, "_main_streams_open", 0) or 0) + 1
        try:
            if is_background:
                await self._wait_for_foreground_clear("stream")
                async with self._bg_queue_sem:
                    if _on_main:
                        await self._before_background_main(payload, "stream")   # §4RV
                        await self._outside_head_before_background(payload, "stream")
                    _opened()
                    # §4KP: a mentioned </think> is not the close
                    async for chunk in _reply_stream(self, payload, use_coding, is_background=True):
                        _state["answered"] = True
                        yield chunk
            else:
                async with self._foreground_lock:
                    self.foreground_tasks += 1
                try:
                    if _on_main and side_main:
                        _what_tok = _side_call_what_ctx.set(f"this request's {task_label or 'side'} call")
                        try:
                            await self._before_side_main_dispatch(payload)
                        finally:
                            _side_call_what_ctx.reset(_what_tok)
                    elif _on_main:
                        await self._before_main_dispatch(payload)
                    _opened()
                    async for chunk in _reply_stream(self, payload, use_coding):
                        _state["answered"] = True
                        if _on_main and ('"usage"' in chunk if isinstance(chunk, str) else
                                         isinstance(chunk, (bytes, bytearray)) and b'"usage"' in chunk):
                            _state["usage"] = usage_tokens(chunk) or _state.get("usage")   # §4SO
                        if _on_main and isinstance(getattr(self, "_restore_check", None), dict):
                            # §4UD (H12): only while a restore waits for its verdict —
                            # the count rides on a chunk with `usage` or `timings`
                            _c = usage_cached(chunk)
                            _state["cached"] = _c if _c is not None else _state.get("cached")
                        yield chunk
                finally:
                    async with self._foreground_lock:
                        self.foreground_tasks -= 1
                        if self.foreground_tasks < 0:
                            self.foreground_tasks = 0
        finally:
            if _state["open"]:
                self._main_streams_open = max(0, int(getattr(self, "_main_streams_open", 1) or 1) - 1)
            # §4UD (H12): the stream ended — with its cached count, or (cut,
            # failed, never opened) without one: either way the expectation
            # armed for THIS payload ends here (no other call's is touched)
            check_restore_reuse(self, payload, _state.get("cached"))
            # §4SD: a side stream that failed mid-prefill left its own tokens
            # in the slot — counted as displaced (as `chat_completion`'s side path)
            if _on_main and (_state["answered"] or (side_main and not is_background and _state["open"])):
                note_main_slot_prompt(self, payload, "stream", background=is_background,
                                      opened_at=_state.get("opened_at"), usage=_state.get("usage"))

    async def stream_openai(self, model: str, content: str, created_time: int, req_id: str,
                            extra: Optional[Dict[str, Any]] = None):
        """SSE-wrap a finished string as OpenAI chat.completion.chunk frames.

        ``extra`` (2026-09-05): top-level fields merged into EVERY JSON
        frame — the route uses it to mark a system-answered reply
        ``{"ghost": {"labelable": false}}`` (no trajectory behind it, so no
        thumbs). None/empty leaves the frames byte-identical to before."""
        chunk_id = f"chatcmpl-{req_id}"
        extra = dict(extra) if extra else {}
        start_chunk = {
            "id": chunk_id, "object": "chat.completion.chunk", "created": created_time,
            "model": model, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            **extra,
        }
        yield f"data: {json.dumps(start_chunk)}\n\n".encode('utf-8')

        for i in range(0, len(content), 15):
            slice_str = content[i:i+15]
            content_chunk = {
                "id": chunk_id, "object": "chat.completion.chunk", "created": created_time,
                "model": model, "choices": [{"index": 0, "delta": {"content": slice_str}, "finish_reason": None}],
                **extra,
            }
            yield f"data: {json.dumps(content_chunk)}\n\n".encode('utf-8')
            # NOTE: previously this slept 10ms per chunk, adding ~1 second of
            # artificial latency to a 1500-char finished response
            # (100 chunks × 10ms). The sleep was never load-bearing — there is
            # no upstream backpressure here, we're just chunking an already-
            # complete string for SSE delivery — so it's been removed.

        stop_chunk = {
            "id": chunk_id, "object": "chat.completion.chunk", "created": created_time,
            "model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            **extra,
        }
        yield f"data: {json.dumps(stop_chunk)}\n\n".encode('utf-8')
        yield b"data: [DONE]\n\n"