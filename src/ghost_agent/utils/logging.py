import asyncio
import datetime
import json
import logging
import math
import os
import re
import shutil
import sys
import textwrap
import threading
import time
import unicodedata
import contextvars
from typing import Any, Optional

request_id_context = contextvars.ContextVar("request_id", default="SYSTEM")

# §4EZ (2026-09-06): WHICH POPULATION the current request belongs to —
# "user", "sim" (self-play / dream / sub-agent on a read-only store) or
# "bench" (bank runs). Set by `handle_chat` beside the request id, from the
# SAME `turn_origin` derivation the BEGIN frame stamps, and reset in the
# same finally. Read ONLY by the colour resolver in `pretty_log`: every line
# of a turn (including the ones logged before its BEGIN frame and the
# background writes that outlive its END frame, which inherit the context)
# renders in the origin's colour FAMILY. Empty = not classified; the frame
# text itself still comes from the explicit `origin=` argument, so the
# liveness `origin=` stamp readers see nothing new.
request_origin_context = contextvars.ContextVar("request_origin", default="")

# The conversation this request belongs to (`projects.conversation_fingerprint`:
# a hash of its first user message — the chat API carries no conversation id).
# Lets a preview → confirm flow find the conversation's pending preview when
# the user's "yes" arrives without the token (§4LU).
conversation_key_context = contextvars.ContextVar("conversation_key", default="")
#: §4PF: WHO is doing the work, for the ledgers — "" = derive from the request
#: kind; the project advancer pins "autopilot" for an unattended tick
event_origin_context = contextvars.ContextVar("event_origin", default="")
#: §4JP: how many seconds the CLIENT will wait for this request before it
#: closes the connection (the web interface's GHOST_CHAT_TIMEOUT, sent as
#: `X-Ghost-Client-Timeout`); 0.0 = unknown / no deadline. The turn loop
#: reserves the last minutes for a state report (`request_remaining_s`).
client_deadline_context = contextvars.ContextVar("client_deadline_s", default=0.0)
#: §4MV: an EXPERIMENT arm for a labelled probe (`X-Ghost-Arm`, honoured only
#: with `X-Ghost-Origin: probe`). Production requests always read "".
prompt_arm_context = contextvars.ContextVar("prompt_arm", default="")
#: §4RB: the operator's reasoning-effort override for this request (web UI,
#: `X-Ghost-Effort`: low / medium / high / xhigh; "" = auto). Read only while
#: GHOST_REASONING_EFFORT=1.
effort_override_context = contextvars.ContextVar("effort_override", default="")
#: §4NG: the request's server-side session id ("" when none) — `recall` keeps
#: the ACTIVE conversation out of its "past conversations" hits.
active_session_context = contextvars.ContextVar("active_session_id", default="")
#: §4RP: which conversation owns the main llama slot after this request's calls
#: — the session id (web; ``slack:<thread>:<user>`` from the bot), else
#: ``fp:`` + the first-user-message fingerprint; "" outside a request
slot_session_context = contextvars.ContextVar("slot_session", default="")
#: §4MV measured `hyd_tail` (not adopted) and `tools_trim` (baked into the
#: tool sources). §4NA: `no_lessons` — the compliance control arm: no owner
#: rule is shown (probes only; the lessons it also withheld are gone, §4TD).
#: §4NH measured a `presend` arm (claim check + repair before shipping) and
#: removed it: worse on the pilot (2 of 4 turns), about twice the latency.
#: §4NI measured `temp_low` (temperature 0.3) and `read_first` (open a page
#: before answering from snippets) and removed both: neither moved the
#: unsupported specifics, and grade differences sat inside run-to-run noise.
#: §4OJ: `quote_bound` — the quote-bound answer pilot (core/quote_bound.py; probes only).
#: §4QL: `experience` — the human-graded experience tier (memory/experience.py)
#: ON for a probe, so the paired replay can measure it before the switch flips.
#: §4QM: `fact_history` — the owner's fact ledger lines (memory/fact_ledger.py) on a probe.
#: §4QT: `look_critic` — the render look asked of the critic pool (nova) instead of the
#: main server's vision pool; implies the look.
#: §4QX: `look_owned` — the system shows the look line; the model writes only what is missing.
#: §4QZ: `effort_low` / `effort_medium` / `effort_high` / `effort_xhigh` — the main server's chat-template
#: `reasoning_effort` for this request (core/llm.py `with_probe_effort`).
#: §4UE: `no_self_image` — the character's self-image section is left out of this probe's state block
#: (core/agent.py `self_image_is_heard_on_this_request`), so paired probes can measure whether the
#: section is audible in a reply. The prompt, the tools and the mood line are what an owner's probe
#: gets; like every arm, its name is in the turn record (`extra.prompt_arm`) and the prefill log line.
#: §4YH: `plain` — the model benchmark's arm: what belongs to this machine's owner or wiring stays out of the
#: prompt (profile, owner rules, mood, pitch, self-image, the tools in `PLAIN_ARM_DROPS`, acquired skills), so
#: two hosts give two models the same words.
PLAIN_ARM = "plain"
PROMPT_ARMS: frozenset = frozenset({"no_lessons", "quote_bound", "experience", "fact_history", "render_look",
                                    "look_critic", "check_critic", "look_owned",
                                    "effort_low", "effort_medium", "effort_high", "effort_xhigh", "no_self_image", PLAIN_ARM})


#: §4MW: a candidate RULE under test, sent by an operator probe
#: (`X-Ghost-Probe-Rule`, honoured only with `X-Ghost-Origin: probe`) — the
#: replay-the-real-failure loop tests a fix on a replay before anything ships.
probe_rule_context = contextvars.ContextVar("probe_rule", default="")


def probe_rule() -> str:
    """The rule under test for THIS request — "" unless it is a probe."""
    rule = str(probe_rule_context.get() or "")
    if not rule:
        return ""
    try:
        if not is_probe_request_id(request_id_context.get()):
            return ""
    except Exception:  # noqa: BLE001
        return ""
    return rule[:800]


#: §4UF: a candidate SELF-IMAGE under test, sent by an operator probe — `X-Ghost-Probe-Self-Image` is the
#: sentence, `X-Ghost-Probe-Self-Image-Rule` (optional) the rule text under it; both percent-encoded
#: UTF-8, honoured only with `X-Ghost-Origin: probe`. The probe hears them in the place of the character's
#: sentence and rule (core/agent.py `_self_image_block`), so paired probes can tell whether a character
#: line is audible at all, and which wording makes it so. (sentence, rule).
probe_self_image_context = contextvars.ContextVar("probe_self_image", default=("", ""))
PROBE_SELF_IMAGE_MAX = 300          # one sentence (the removed Mirror's SENTENCE_MAX_CHARS)
PROBE_SELF_IMAGE_RULE_MAX = 900


def _probe_text(value, cap: int) -> str:
    """A probe header's text: percent-decoded, on one line, no guillemets or chat-template tokens."""
    try:
        from urllib.parse import unquote
        text = unquote(str(value or ""), errors="replace")
    except Exception:  # noqa: BLE001
        return ""
    # review r1: guillemets and control characters go FIRST (a token wrapped in them survived the token
    # pass), and the token pass repeats until nothing is left (a token nested in a token left one behind)
    text = "".join(ch for ch in text.replace("«", "").replace("»", "")
                   if ch.isprintable() or ch.isspace())
    for _ in range(8):
        cleaned = re.sub(r"<\|[^|>]{0,40}\|>", "", text)
        if cleaned == text:
            break
        text = cleaned
    else:
        return ""                      # still a token after eight passes: not a sentence anybody wrote
    return " ".join(text.split())[:cap]


def parse_probe_self_image(sentence, rule) -> tuple:
    """(sentence, rule) from the two headers; a rule without a sentence is nothing."""
    s = _probe_text(sentence, PROBE_SELF_IMAGE_MAX)
    return (s, _probe_text(rule, PROBE_SELF_IMAGE_RULE_MAX)) if s else ("", "")


def probe_self_image() -> tuple:
    """The self-image under test for THIS request as (sentence, rule) — ("", "") unless it is a probe."""
    try:
        got = probe_self_image_context.get()
        if not (isinstance(got, tuple) and len(got) == 2 and got[0]):
            return "", ""
        if not is_probe_request_id(request_id_context.get()):
            return "", ""
        return str(got[0])[:PROBE_SELF_IMAGE_MAX], str(got[1] or "")[:PROBE_SELF_IMAGE_RULE_MAX]
    except Exception:  # noqa: BLE001
        return "", ""


def parse_prompt_arm(value) -> str:
    v = str(value or "").strip().lower()
    return v if v in PROMPT_ARMS else ""


def prompt_arm() -> str:
    """The arm of the CURRENT request — "" unless it is a probe (checked
    again here: an arm can never reach a production turn)."""
    arm = str(prompt_arm_context.get() or "")
    if not arm:
        return ""
    try:
        if not is_probe_request_id(request_id_context.get()):
            return ""
    except Exception:  # noqa: BLE001
        return ""
    return arm


def plain_arm() -> bool:
    """§4YH: is this request a benchmark probe that asked for the machine-neutral prompt? Never an owner's."""
    return prompt_arm() == PLAIN_ARM

# §4FB (2026-09-06): a DIAGNOSTIC request — an operator/Claude probe sent
# through the live user path to exercise it. It must run exactly like a user
# turn and must never TEACH: no lesson mint, no reflection, no calibration
# booking, no retrieval credit, no selfhood capture. A probe that taught
# once: playbook lesson [49] ("Use deep_research ONCE on the query: llama.cpp
# prompt prefill speed apple silicon … do not read files", minted by
# reflection from five repeats of a perf-audit probe, then surfaced 37 times
# into unrelated requests). Marked by the `X-Ghost-Origin: probe` request
# header and carried as a request-id PREFIX, so every reader that derives the
# population from the request id — `core/agent.turn_origin`, the trajectory
# stamp, the stream frame — agrees without a second channel.
PROBE_REQUEST_PREFIX = "probe-"
ORIGIN_PROBE = "probe"

#: §4KD (2026-09-24): a request that arrived through the Slack bot. The bot
#: mints its request ids with this prefix (and keeps using the same id for
#: feedback correlation, so nothing server-side rewrites it). Slack is REAL
#: traffic — `turn_origin` still says "user" — but it must never TEACH: the
#: open-channel mode feeds strangers' prompts into a single-tenant playbook
#: (4 of 257 lessons on 2026-09-23 had a stranger's Slack message as their
#: task). One predicate, read by every playbook writer.


# Who is asking, on a surface that more than one person can use. The API
# sets it from the `X-Ghost-Requester` header ("owner" | "member") in the
# request's context; "" everywhere else (CLI, web, bench, idle phases). The
# agent knows nothing about WHICH client sends it: a client that serves
# people other than the owner must send "member" per request (the Slack bot
# is the template); no header means the owner, because the API key is the
# owner's credential (2026-09-24, the tenant-bleed cut; de-Slacked the same
# evening — no request-id prefix carries meaning in the agent).
requester_role_context = contextvars.ContextVar("requester_role", default="")
REQUESTER_OWNER = "owner"
REQUESTER_MEMBER = "member"


def parse_requester_role(raw) -> str:
    """Normalise a client's requester header: "owner" | "member" | "" (not sent).
    §5AO: a value that is not the word "owner" is a member. A client that marks its
    request and misspells the mark ("members", "guest") was read as the owner."""
    try:
        v = str(raw or "").strip().lower()
    except Exception:  # noqa: BLE001
        return REQUESTER_MEMBER
    if not v:
        return ""
    return REQUESTER_OWNER if v == REQUESTER_OWNER else REQUESTER_MEMBER


# WHERE the reply goes (§4KY): "public" when a client posts it somewhere other
# people read (a Slack channel thread), "" otherwise (DM, web, CLI). Set from
# the `X-Ghost-Surface` header. An OWNER turn on a public surface does not
# pull the owner's private profile and memory into the prompt (review: "what
# should I cook tonight?" in a channel could weave in family and health).
reply_surface_context = contextvars.ContextVar("reply_surface", default="")
#: §4YN: the request carries pictures of the owner's screen (`X-Ghost-Screen: 1`, never a member's)
screen_turn_context = contextvars.ContextVar("screen_turn", default=False)


def is_screen_turn() -> bool:
    return screen_turn_context.get() is True


SURFACE_PUBLIC = "public"

#: The labels the Slack bot puts on OTHER people's thread messages. A line
#: carrying one was not written by the requester: it never feeds the
#: requester's memory (§4KY review: a member's "I have type 1 diabetes" in the
#: owner's thread reached the owner's smart-memory extraction).
FOREIGN_MESSAGE_LABELS = ("[message from another channel member", "[message from the owner of this assistant")


def parse_reply_surface(raw) -> str:
    try:
        return SURFACE_PUBLIC if str(raw or "").strip().lower() in ("public", "channel") else ""
    except Exception:  # noqa: BLE001
        return ""


def reply_is_public() -> bool:
    try:
        return reply_surface_context.get() == SURFACE_PUBLIC
    except Exception:  # noqa: BLE001
        return False


def requester_is_member() -> bool:
    """True iff the request being served declared itself a MEMBER's — the
    one multi-user signal. No declaration is the owner (the API key is the
    owner's credential); the client that serves others must say so."""
    try:
        return str(requester_role_context.get() or "").strip().lower() == REQUESTER_MEMBER
    except Exception:  # noqa: BLE001
        return False


# §4QG: WHICH member is asking. The member file allowlist was one flat set
# shared by every member, so one member could download (or caption) another
# member's image — a DM's included — by its name. A client that serves members
# sends `X-Ghost-Member: <its own stable id for the person>` (the Slack bot:
# the Slack user id) beside `X-Ghost-Requester: member`; the API sets it here
# for a MEMBER request only. "" = unknown, and an unknown member owns no file
# (fail closed). Opaque to the agent: it only keys member files by it.
requester_member_context = contextvars.ContextVar("requester_member", default="")
_MEMBER_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:\-]{0,63}")


def parse_requester_member(raw) -> str:
    """Normalise a client's `X-Ghost-Member` header: a short opaque id, or ""."""
    try:
        v = str(raw or "").strip()
    except Exception:  # noqa: BLE001
        return ""
    return v if _MEMBER_ID_RE.fullmatch(v) else ""


def requester_member_id() -> str:
    """The member id of the request being served — "" unless it is a MEMBER
    request that named its member (§4QG)."""
    try:
        if not requester_is_member():
            return ""
        return parse_requester_member(requester_member_context.get())
    except Exception:  # noqa: BLE001
        return ""


#: §5AT r2 F4: the PROBE turn this work was started under ("" = none). A turn a probe starts — a sub-agent
#: or coding leaf (`sub-…`), a task turn — runs `handle_chat` again under its own id, and the id's prefix
#: then read as background / job: the turn wrote into the owner's project. The root is inherited through
#: the context and counts only WHILE that probe turn is running (`_live_probe_turns`): a timer or loop that
#: was first started inside a probe's context keeps the variable for good, and must not stay a probe.
#: Read by the walls only (`file_system.probe_write_refusal`, `tools.projects._probe_turn_now`), where it can
#: only REFUSE more: `request_kind` itself still classes the nested turn by its id (a `sub-` turn under a
#: probe must not gain what a probe may do and a background turn may not, e.g. the quarantine).
#: Work left for LATER: a probe (nested or not) adds no scheduled task (`tools.tasks._schedule_refusal`), and a
#: job it started is never woken (`main._resume_after_job`: the host's launch record names the probe root).
probe_root_context = contextvars.ContextVar("probe_root", default="")
_live_probe_turns: "dict[str, int]" = {}


def enter_probe_turn(req_id):
    """`handle_chat`, right after it set the request id: a probe turn registers itself as running and becomes
    the probe root of everything it starts. Returns the handle for `leave_probe_turn` (None: not a probe)."""
    try:
        rid = str(req_id or "")
        if not is_probe_request_id(rid):
            if not under_live_probe():
                return None
            rid = str(probe_root_context.get())          # a turn the probe started: the root lives until it ends
        _live_probe_turns[rid] = _live_probe_turns.get(rid, 0) + 1
        return rid, probe_root_context.set(rid)
    except Exception:  # noqa: BLE001
        return None


def leave_probe_turn(handle) -> None:
    if not handle:
        return
    rid, tok = handle
    try:
        n = _live_probe_turns.get(rid, 0) - 1
        if n > 0:
            _live_probe_turns[rid] = n
        else:
            _live_probe_turns.pop(rid, None)
    finally:
        try:
            probe_root_context.reset(tok)
        except Exception:  # noqa: BLE001 — cross-context reset; never break the caller's finally
            pass


def under_live_probe() -> bool:
    """True while this work runs inside a probe turn that is still running (see `probe_root_context`)."""
    try:
        r = str(probe_root_context.get() or "")
        return bool(r) and r in _live_probe_turns
    except Exception:  # noqa: BLE001
        return False


def request_kind(rid=None) -> str:
    """THE classification of the current request (§4LZ A-F5: seven checks
    written separately disagreed — `job-` was background for projects and
    the owner for macros; self-play's random id read as the owner).

    'probe'      a probe- id or X-Ghost-Origin: probe  (a turn a probe turn STARTED has its own id and is
                 classed by it here; the walls that keep a probe off the owner's things also ask
                 `under_live_probe()` — §5AT r2 F4)
    'member'     a Slack member's turn
    'background' sched- (scheduled task), sub- (sub-agent), sim- (self-play)
    'job'        job- (the wake-up of a job the OWNER started)
    'test'       bench- / replay-
    'system'     no request (internal code)
    'owner'      everything else — a real owner turn
    """
    r = str(request_id_context.get() if rid is None else rid or "")
    if is_probe_request_id(r) or str(request_origin_context.get() or "") == ORIGIN_PROBE:
        return "probe"
    try:
        if requester_is_member():
            return "member"
    except Exception:  # noqa: BLE001
        pass
    if r.startswith(("sched-", "sub-", "sim-")):
        return "background"
    if r.startswith("job-"):
        return "job"
    if r.startswith(("bench-", "replay-")):
        return "test"
    if not r or r == "SYSTEM":
        return "system"
    return "owner"


def request_origin_label(rid=None) -> str:
    """§4PF: the label a ledger row carries for who did it — owner | autopilot |
    scheduled | sub-agent | self-play | job | probe | test | system. A pinned
    origin (the advancer's tick) wins over the request-id prefix."""
    pinned = str(event_origin_context.get() or "")
    if pinned:
        return pinned
    kind = request_kind(rid)
    r = str(request_id_context.get() if rid is None else rid or "")
    if kind == "background":
        return "scheduled" if r.startswith("sched-") else ("self-play" if r.startswith("sim-") else "sub-agent")
    return kind


def is_probe_request_id(req_id) -> bool:
    """True iff ``req_id`` carries the diagnostic-probe prefix."""
    return str(req_id or "").startswith(PROBE_REQUEST_PREFIX)

# WHY a verify call is being routed ("turn gate", "reflection plan-verify",
# …). Read by the llm-routing log lines so a burst of otherwise-identical
# "Routing verification …" entries says which subsystem is asking. A
# contextvar (not an argument) because the log site sits several call
# layers below the code that knows the purpose, and it must survive
# awaits on the async path. Empty string = untagged, renders unchanged.
verify_purpose_context = contextvars.ContextVar("verify_purpose", default="")


from contextlib import contextmanager


@contextmanager
def verify_purpose(label: str):
    """Tag verifier LLM calls made inside this block with ``label``."""
    token = verify_purpose_context.set(str(label or ""))
    try:
        yield
    finally:
        try:
            verify_purpose_context.reset(token)
        except Exception:  # noqa: BLE001 — cross-context reset; never break a caller
            pass
LOG_TRUNCATE_LIMIT = 140   # §4NV: was 60 — the RESULT after the first words was always cut
DEBUG_MODE = False
VERBOSE_MODE = False  # When True, raw streamed thinking tokens are printed.

# File-only logger that receives pretty_log's FULL untruncated content, so the
# durable log becomes a complete plain-text record (see pretty_log / _mirror /
# setup_logging). None until setup_logging wires it; _mirror no-ops meanwhile.
_MIRROR_LOGGER: Optional[logging.Logger] = None

# level-name -> numeric, for the durable mirror (getLevelName is unreliable
# for the short "WARN" form across versions).
_LEVELNO = {
    "DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARN": logging.WARNING,
    "WARNING": logging.WARNING, "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def spawn_task(coro):
    """Spawn an asyncio task that inherits the CURRENT contextvars.

    On Python 3.11+ this passes an explicit ``context=`` to
    ``loop.create_task``. On 3.10 (which doesn't accept the ``context``
    kwarg) we fall back to plain ``create_task`` — which already
    snapshots the current context at task-construction time — so the
    behaviour is the same in either case. Use this helper instead of
    ``asyncio.create_task(...)`` for any background work that should
    log under the spawning request's id.

    NOTE: prefer :func:`spawn_bg` for real fire-and-forget work — it adds
    the strong-ref + exception-logging guarantees this bare helper lacks.
    """
    ctx = contextvars.copy_context()
    loop = asyncio.get_event_loop()
    try:
        return loop.create_task(coro, context=ctx)
    except TypeError:
        # Python <3.11: create_task doesn't accept `context`. The default
        # Task constructor still copies the current context, so calling
        # this from inside the spawning coroutine yields equivalent
        # propagation. (We can't easily reapply an arbitrary `ctx` to a
        # coroutine on 3.10 without subclassing Task.)
        return loop.create_task(coro)


# Process-wide strong-ref registry for fire-and-forget tasks. asyncio keeps
# only a WEAK ref to a bare create_task, so an un-stored task can be garbage-
# collected mid-flight and the work silently never lands. Every spawn_bg task
# is held here until it finishes; the lifespan shutdown drains this set.
_BG_TASKS: set = set()
#: §4UY image-5 (review r2 #4): the SERVICE tasks among them — loops and
#: watchers that write no record (keepalives, warmups, watches, the narrator).
#: The shutdown drain cancels these first and waits only for the writers.
_BG_SERVICE: set = set()


def _without_tool_stop(coro):
    """§4RZ step 5: background work spawned inside a tool call never inherits
    that call's stop (s5-r2: a sibling's stop killed a delegate's later
    sandbox jobs and browser calls). Only when a stop is bound."""
    try:
        from .tool_stop import bind_call, current
        if current() is None or not asyncio.iscoroutine(coro):
            return coro
    except Exception:  # noqa: BLE001
        return coro

    async def _run():
        bind_call(None, None)               # this task's own context copy
        return await coro
    return _run()


def spawn_bg(coro, *, name: str = "bg", service: bool = False):
    """The one fire-and-forget primitive. Composes the three guarantees the
    four ad-hoc conventions each had only some of:

    1. contextvars propagation — the task logs under the spawning request id
       (same as :func:`spawn_task`).
    2. a strong reference held in a module registry until the task completes,
       so it can't be GC'd mid-flight and CAN be drained at shutdown.
    3. a done-callback that logs any non-Cancelled exception via
       ``logger.warning`` (auto-renders on the operator's live stream) —
       instead of the error vanishing into a swallowed background coroutine.

    Use this for background memory writes, retractions, reflections, PRM
    updates, graph extraction — anything that must not block a turn but whose
    silent death would be a real loss. Returns the Task.
    """
    task = spawn_task(_without_tool_stop(coro))
    if not hasattr(task, "add_done_callback"):
        # NOT `is None` — duck-typed on the one method the registry needs.
        # A `spawn_task` that ran the coroutine INLINE, or a test double
        # patched to `asyncio.run`, returns the coroutine's VALUE, which is
        # whatever the coroutine returned: None, a str, anything. Adding a
        # non-Task to the registry poisons it: the
        # `add_done_callback` below raises, so the discard in `_done` never
        # runs and the None stays FOREVER — and every later reader that
        # calls `t.done()` / `t.cancel()` over the set crashes.
        #
        # That is a real, pre-existing cross-file failure: three test files
        # read this set and are currently rescued only by two incidental
        # `clear()` calls in alphabetically-earlier files (found by the
        # 2026-08-17 feedback-channel review). The work is already done when
        # we get None, so there is nothing to register.
        return None
    _BG_TASKS.add(task)
    if service:
        _BG_SERVICE.add(task)
    try:
        task.set_name(name)      # the shutdown drain names what it leaves unwritten
    except Exception:  # noqa: BLE001 — a test double without set_name
        pass

    def _done(t: "asyncio.Task"):
        _BG_TASKS.discard(t)
        _BG_SERVICE.discard(t)
        if t.cancelled():
            return
        exc = t.exception()
        if exc is not None:
            logger.warning("background task %r failed: %s: %s",
                           name, type(exc).__name__, exc)

    task.add_done_callback(_done)
    return task


async def drain_background_tasks(timeout: float = 5.0):
    """Await outstanding spawn_bg tasks at shutdown (best-effort, bounded).
    Called from the lifespan finally-block so in-flight memory writes get a
    chance to land before the process exits. Service tasks (``spawn_bg(...,
    service=True)``: loops and watchers that write nothing) are cancelled
    first — a keepalive would otherwise hold the whole window and be named as
    an unwritten entry (§4UY image-5, review r2 #4)."""
    for t in [t for t in list(_BG_SERVICE) if not t.done()]:
        t.cancel()
    pending = [t for t in list(_BG_TASKS) if not t.done() and t not in _BG_SERVICE]
    if not pending:
        return
    try:
        # `asyncio.wait`: each task is awaited on its own, none is cancelled — one
        # hung write does not hide which others landed (§4UY image-5, review m2)
        _done, left = await asyncio.wait(pending, timeout=timeout)
    except Exception:  # noqa: BLE001
        return
    if left:
        try:
            names = sorted(t.get_name() for t in left)
            pretty_log("Shutdown Drain",
                       f"{len(left)} background task(s) still running after {timeout:g}s — "
                       f"not written before exit: {', '.join(names)}",
                       level="WARNING", icon=Icons.WARN)
        except Exception:  # noqa: BLE001
            pass

# Serializes stdout writes so concurrent requests can never interleave a line.
# Without this, two requests streaming `print(token, end="")` will splice into
# the same physical line and produce unparseable logs.
_STDOUT_LOCK = threading.Lock()


def atomic_print(line: str) -> None:
    """Print one complete log line atomically. Always appends a newline."""
    with _STDOUT_LOCK:
        try:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        except (OSError, ValueError):
            # stdout IS the log file under launchd: a full disk (ENOSPC) or a
            # closed stream must not turn the line that REPORTS a failure into
            # a crash of the code reporting it (§4MD M5)
            pass


# ---------------------------------------------------------------------------
# Color & per-request state
# ---------------------------------------------------------------------------

# Honor the NO_COLOR convention (https://no-color.org/) and FORCE_COLOR.
# Auto-disable when stdout is not a TTY so file logs and piped output stay
# clean (no escape codes leaking into grep/sed/jq).
def _color_enabled() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


_USE_COLOR = _color_enabled()


def _ansi(code: str) -> str:
    return f"\033[{code}m" if _USE_COLOR else ""


RESET = _ansi("0")
DIM = _ansi("2")
BOLD = _ansi("1")

# Level colors. Maps both short and full forms.
_LEVEL_COLOR = {
    "INFO": _ansi("36"),       # cyan
    "WARN": _ansi("33"),       # yellow
    "WARNING": _ansi("33"),
    "ERROR": _ansi("31"),      # red
    "CRITICAL": _ansi("1;31"), # bold red
    "DEBUG": _ansi("2"),       # dim
}

# §4EZ (2026-09-06): ORIGIN COLOUR FAMILIES. The tag/frame colour used to be
# one hash over twelve codes, so a self-play turn, a bench attempt and the
# operator's own request drew from the same palette and only the frame's
# trailing "· sim" told them apart. Now the HUE says which population a
# line belongs to before the eye reads a word of it, and the shade within
# the family keeps concurrent same-population requests separable (the
# original per-request grouping). One table; tune it here and nowhere else.
#
#   user   blues / cyans      — the operator's own traffic (the old cool set)
#   sim    violets / magentas — self-play, dream, sub-agents on read-only stores
#   bench  ambers / oranges   — bank runs (externally graded)
#   probe  reds / pinks       — diagnostics sent through the user path; they
#                               run like user turns and never teach (§4FB)
#   SYSTEM green (one shade)  — not request-scoped: boot, the biological tick's
#                               idle phases, watchdogs, the stream drain
#   (none) greys              — a request that declared no origin. Grey on
#                               purpose: laundering it into the user family
#                               would hide exactly the defect worth seeing.
_ORIGIN_PALETTES: dict = {
    "user":  (39, 45, 51, 81, 117, 159),
    "sim":   (141, 171, 177, 183, 213, 219),
    "bench": (172, 178, 208, 214, 220, 222),
    "probe": (196, 203, 204, 210, 211, 217),
}
_UNCLASSIFIED_PALETTE = (245, 248, 251)
_SYSTEM_COLOR = 34


def _line_origin(req_id: str) -> str:
    """The population a request-scoped line belongs to, for colour only.

    ONE resolver, two sources in a fixed order: the origin the BEGIN frame
    was stamped with (so a line always wears the family of the frame the
    operator saw open), else the turn's `request_origin_context` (lines
    logged before BEGIN, and background work that inherits the context and
    keeps logging after END popped the frame state). "" = unclassified."""
    with _REQ_STATE_LOCK:
        st = _REQ_STATE.get(req_id)
    stashed = (st or {}).get("origin")
    if stashed:
        return str(stashed)
    return str(request_origin_context.get() or "")


def _req_color(req_id: str, origin: Optional[str] = None) -> str:
    """ANSI colour for a line's tag and frame edge, by origin FAMILY.

    ``origin`` may be passed explicitly (the BEGIN frame knows it before the
    state is stashed); ``None`` resolves it through :func:`_line_origin`."""
    if not _USE_COLOR:
        return ""
    if req_id == "SYSTEM":
        return f"\033[38;5;{_SYSTEM_COLOR}m"
    fam = _ORIGIN_PALETTES.get(
        origin if origin is not None else _line_origin(req_id),
        _UNCLASSIFIED_PALETTE)
    h = sum(ord(c) for c in req_id) % len(fam)
    return f"\033[38;5;{fam[h]}m"


_HEX_WORD_RE = re.compile(r"^[0-9a-fA-F]+$")
#: A dash-separated part that is a minted hex id: six or more hex characters
#: with at least one letter (an epoch stamp and an attempt suffix are not).
_HEX_ID_PART_RE = re.compile(r"^(?=.*[a-fA-F])[0-9a-fA-F]{6,}$")


def _req_tag(req_id: str) -> str:
    """Two-char visual tag derived from the request id.

    §4KS: a PREFIXED id that carries a hex id (``bench-39ab…``,
    ``slack-b4c3…``, ``job-job-7f3a…``, ``sub-leaf-<sha8>-a1``) takes its
    tag from the LAST such part. The first two characters of the id made
    every bench request ``BE`` and every Slack request ``SL``, so a LATE
    verdict line could not be matched to its request when two benches ran
    an hour apart. What the prefix named is still on the line — the colour
    family and the frame's origin suffix. A plain hex id, a uuid, and a
    prefixed id with no hex-id part (``sched-task_…``, ``kg-live``,
    ``probe-imggen-<epoch>``) keep the first two characters."""
    if req_id == "SYSTEM":
        return "**"
    rid = req_id or ""
    parts = rid.split("-")
    if len(parts) > 1 and not _HEX_WORD_RE.match(parts[0]):
        for part in reversed(parts[1:]):
            if _HEX_ID_PART_RE.match(part):
                return part[:2].upper()
    return rid[:2].upper()


# Per-request lifecycle state (start time, monotonic). Lives only between
# BEGIN and END markers so we don't leak memory across long-running daemons.
_REQ_STATE_LOCK = threading.Lock()
_REQ_STATE: dict = {}  # req_id -> {"started": float}

# Console repeat-collapse state (see pretty_log). One pending run at a
# time, guarded by its own lock — atomic_print takes _STDOUT_LOCK
# internally, so nesting that here would deadlock.
_COLLAPSE_LOCK = threading.Lock()
_COLLAPSE_STATE: dict | None = None


def _collapse_enabled() -> bool:
    return os.getenv("GHOST_LOG_COLLAPSE", "1").strip().lower() not in (
        "0", "false", "no")


def _print_collapse_summary(run: dict) -> None:
    """One dim console line closing a swallowed repeat-run. Console only
    (every occurrence already hit the mirror); never raises."""
    try:
        req_id, icon, title_str, _full, _lvl = run["key"]
        n = run["count"]
        span = max(0.0, run["last"] - run["first"])
        tag = _req_tag(req_id)
        rcol = _req_color(req_id)
        line = (
            f"{rcol}│{RESET}  {rcol}{tag}{RESET}  {DIM}{_clock()}{RESET}  {_icon_cell(icon)}  "
            f"{DIM}{_format_delta(req_id)}{RESET}  "
            f"{DIM}{_fit_title(title_str)}  ⤷ repeated ×{n} in {span:.0f}s{RESET}"
        )
        atomic_print(line)
    except Exception:  # noqa: BLE001 — a summary must never break logging
        pass


def _req_started(req_id: str) -> Optional[float]:
    with _REQ_STATE_LOCK:
        s = _REQ_STATE.get(req_id)
        return s["started"] if s else None


def request_remaining_s(req_id: str) -> Optional[float]:
    """Seconds until the client's deadline for this request, or ``None``
    when no deadline is known (no header, or the request isn't tracked)."""
    deadline = request_deadline_s(req_id)
    if deadline <= 0:
        return None
    elapsed = request_elapsed_s(req_id)
    if elapsed is None:
        return None
    return deadline - elapsed


def _client_deadline() -> float:
    """The client's timeout; ``inf`` = it waits as long as the request runs
    (§4SD: the web interface and the CLI send ``inf``)."""
    try:
        d = float(client_deadline_context.get() or 0.0)
    except Exception:  # noqa: BLE001
        d = 0.0
    return d if d > 0 else 0.0


def base_deadline_s(req_id: str = "") -> float:
    """The deadline before any extension (0 = none): the server cap, never past
    the client's own timeout. §4RA: the lower of the two — the client used to
    win outright, which was the same number while both were 1800 s; with the
    web interface's timeout raised to the extension ceiling, its header would
    otherwise have made the ceiling the normal budget."""
    client, cap = _client_deadline(), server_request_cap_s(req_id)
    if client > 0 and cap > 0:
        return min(client, cap)
    if math.isinf(client):
        return 0.0          # §4SD: no server cap and a client that waits forever = no deadline
    return client or cap


def _extended_ceiling_env() -> float:
    """``GHOST_MAX_REQUEST_EXTENDED_S``: seconds, 0 = no extensions, or
    ``inf`` = no ceiling (§4SD, operator 10-29: a dense model may build all
    night — only a stall, or the owner's cancel, ends a request that keeps
    writing code)."""
    raw = str(os.environ.get("GHOST_MAX_REQUEST_EXTENDED_S", "0") or "0").strip().lower()
    if raw in ("inf", "none", "unlimited"):
        return math.inf
    try:
        v = float(raw)
    except ValueError:
        return 0.0
    return v if v > 0 else 0.0


def extension_ceiling_s(req_id: str = "") -> float:
    """§4RA: the longest a request may run with extensions —
    ``GHOST_MAX_REQUEST_EXTENDED_S`` (default 0 = no extensions; ``inf`` = none), never past
    the client's own timeout, never below the base. Only a client that SENT
    its timeout is extended (review m4: a client that says nothing may hang
    up first — the CLI, scripts, the Slack bot); background kinds (no server
    cap) never are."""
    base = base_deadline_s(req_id)
    ceil = _extended_ceiling_env()
    client = _client_deadline()
    if base <= 0 or ceil <= 0 or client <= 0 or server_request_cap_s(req_id) <= 0:
        return base
    return max(base, min(ceil, client))


#: §4RA: one extension step, and how close to the deadline a request must be
#: before it takes one (the 27B spends up to ~1000 s on one write turn)
EXTENSION_STEP_S = 900.0
#: §4RA: progress this recent earns a step — two steps, so a write that took
#: a whole long turn to generate still counts once it lands. §4SD: at least
#: the request's longest turn plus one step, so a longer think never reads as
#: a stall (review: 2× let one slow non-progress turn double the window)
PROGRESS_WINDOW_S = 1800.0


def note_turn_seconds(req_id: str, seconds: float) -> None:
    """§4SD: a model turn's wall time; the longest widens the stall window."""
    try:
        sec = max(0.0, float(seconds or 0.0))
    except (TypeError, ValueError):
        return
    with _REQ_STATE_LOCK:
        s = _REQ_STATE.get(req_id)
        if s is not None:
            s["longest_turn_s"] = max(float(s.get("longest_turn_s") or 0.0), sec)


def _progress_window_s(s: dict) -> float:
    # one whole turn without progress, plus a step — review: 2x the longest
    # turn let 64k turns at ~15 tok/s run ~3.6 h past the last progress
    return max(PROGRESS_WINDOW_S, float(s.get("longest_turn_s") or 0.0) + EXTENSION_STEP_S)


def note_report_floor(req_id: str, floor_s: float) -> None:
    """§4RA r2 M-A: the report reserve last computed for this request
    (`core.agent.effective_report_floor`). A slow model's reserve (up to a
    quarter of the deadline) is larger than one step; earning only inside the
    last step forced the report before a second step could be earned."""
    try:
        f = max(0.0, float(floor_s or 0.0))
    except (TypeError, ValueError):
        return
    with _REQ_STATE_LOCK:
        s = _REQ_STATE.get(req_id)
        if s is not None:
            s["floor_s"] = f


#: §4SD: whole-file rewrites of ONE file that count as progress per request —
#: a loop rewriting a file with different text every time earned extensions
#: forever (no time ceiling on web/CLI); appends, edits and runs still count
MAX_COUNTED_REWRITES = 5


#: §4UY P3: request -> the request it runs inside (a project task's turn inside the batch's request). Coding
#: progress in the inner turn is progress of the outer one too: credited to the inner id only, the outer
#: request never earned an extension while a long task turn wrote code, and its batch stopped at "deadline"
_PROGRESS_PARENTS: dict = {}
_PROGRESS_PARENTS_MAX = 256


def set_progress_parent(child: str, parent: str) -> None:
    """§4UY P3: ``child`` runs inside ``parent`` — its coding progress counts for ``parent`` as well."""
    child, parent = str(child or ""), str(parent or "")
    if not child or not parent or child == parent or parent == "SYSTEM":
        return
    with _REQ_STATE_LOCK:
        _PROGRESS_PARENTS[child] = parent
        while len(_PROGRESS_PARENTS) > _PROGRESS_PARENTS_MAX:
            _PROGRESS_PARENTS.pop(next(iter(_PROGRESS_PARENTS)))


def request_recent_progress(req_id: str) -> bool:
    """§4UY P3: the request made coding progress inside its progress window (it is earning extensions)."""
    with _REQ_STATE_LOCK:
        s = _REQ_STATE.get(req_id)
        pt = (s or {}).get("progress_t")
        return bool(s is not None and pt is not None and time.monotonic() - float(pt) <= _progress_window_s(s))


def note_code_progress(req_id: str, what: str = "", key: str = "",
                       rewrite_of: str = "") -> bool:
    """§4RA: this request just made coding progress (the turn loop decides
    what counts — `core.agent.is_code_progress`). §4SD review: with no time
    ceiling a loop that writes the SAME content again never stalled — a
    ``key`` (the write's operation, target and arguments) counts once per
    request. §4SD: ``rewrite_of`` names the file a whole-file write replaced;
    past `MAX_COUNTED_REWRITES` of it, a rewrite is not progress. Returns
    whether it counted."""
    with _REQ_STATE_LOCK:
        s = _REQ_STATE.get(req_id)
        # §4UY P3: an inner turn that is not tracked itself counts on the request it runs inside
        _up, _hops = _PROGRESS_PARENTS.get(req_id), 0
        while s is None and _up and _hops < 4:
            s, req_id = _REQ_STATE.get(_up), _up
            _up, _hops = _PROGRESS_PARENTS.get(_up), _hops + 1
        if s is None:
            return False
        seen = s.setdefault("progress_keys", set())
        if key and key in seen:
            return False
        if rewrite_of:
            rewrites = s.setdefault("rewrites", {})
            if rewrites.get(rewrite_of, 0) >= MAX_COUNTED_REWRITES:
                return False
            rewrites[rewrite_of] = rewrites.get(rewrite_of, 0) + 1
        if key:
            seen.add(key)
        s["progress_t"] = time.monotonic()
        s["progress_what"] = str(what or "")
        # §4UY P3: and every request it runs inside (≤4 hops)
        cur, hops = _PROGRESS_PARENTS.get(req_id), 0
        while cur and hops < 4:
            ps = _REQ_STATE.get(cur)
            if ps is not None:
                ps["progress_t"] = s["progress_t"]
                ps["progress_what"] = s["progress_what"]
            cur, hops = _PROGRESS_PARENTS.get(cur), hops + 1
        return True


def request_progress_what(req_id: str) -> str:
    """What the request's last coding progress was ("" = none yet)."""
    with _REQ_STATE_LOCK:
        return str((_REQ_STATE.get(req_id) or {}).get("progress_what") or "")


def request_extension_s(req_id: str) -> float:
    """Seconds this request's deadline has moved out so far."""
    with _REQ_STATE_LOCK:
        s = _REQ_STATE.get(req_id)
        return float((s or {}).get("extended_s") or 0.0)


def _earn_extension(req_id: str, base: float, ceil: float) -> float:
    """§4RA: the request's extension after earning what it can NOW: while it
    is within `EXTENSION_STEP_S` of its deadline — beyond its report reserve
    (r2 M-A) — and made coding progress in the last `PROGRESS_WINDOW_S`, the
    deadline moves out a step at a time, up to the ceiling. Earned on READ, so every check — the turn-start report
    check, the preflight wait refusal, image waits, the write continuation —
    sees the same extended deadline (review M2/M3: a grant made only at a
    turn start, once the reserve was reached, came too late for a long turn
    and was invisible inside one)."""
    with _REQ_STATE_LOCK:
        s = _REQ_STATE.get(req_id)
        if s is None:
            return 0.0
        have = float(s.get("extended_s") or 0.0)
        pt = s.get("progress_t")
        if ceil <= base or pt is None:
            return have
        now = time.monotonic()
        if now - float(pt) > _progress_window_s(s):
            return have
        elapsed = now - float(s["started"])
        room = ceil - base
        window = EXTENSION_STEP_S + float(s.get("floor_s") or 0.0)
        # whole steps until the deadline is `window` ahead, computed rather
        # than looped (§4SD: `room` is infinite without a ceiling); exact at
        # a finite ceiling (r2 M-D)
        short = window - (base + have - elapsed)
        if short > 0:
            have = min(room, have + math.ceil(short / EXTENSION_STEP_S) * EXTENSION_STEP_S)
        s["extended_s"] = have
        return have


def request_deadline_s(req_id: str = "") -> float:
    """The deadline in force (0 = none): `base_deadline_s`, plus what the
    request earned by coding progress (§4RA), never past the ceiling."""
    base = base_deadline_s(req_id)
    if base <= 0:
        return 0.0
    ceil = extension_ceiling_s(req_id)
    return min(base + _earn_extension(req_id, base, ceil), max(base, ceil))


def server_request_cap_s(req_id: str = "") -> float:
    """§4MF: the SERVER's time budget for a conversation request when the
    client sent no deadline (Slack, CLI, probes): 10–37-minute requests ended
    as stitched working notes because nothing told the loop to report.
    ``GHOST_MAX_REQUEST_S`` (default 1800; 0 = none). Background work
    (scheduled, sub-agent, job, self-play, bench) keeps its own budgets."""
    try:
        cap = float(os.environ.get("GHOST_MAX_REQUEST_S", "1800"))
    except ValueError:
        cap = 1800.0
    if cap <= 0:
        return 0.0
    try:
        if request_kind(req_id or None) in ("background", "job", "test", "system"):
            return 0.0
    except Exception:  # noqa: BLE001
        return 0.0
    return cap


def request_elapsed_s(req_id: str) -> Optional[float]:
    """Seconds since the request's BEGIN marker, or ``None`` when the
    request isn't being tracked (already closed, or never opened —
    e.g. sim/ablation contexts). Public twin of the pretty-log delta
    so end-of-turn writers (trajectory corpus) can stamp the same
    wall-clock the operator sees in the stream."""
    started = _req_started(req_id)
    if started is None:
        return None
    return time.monotonic() - started


def _fmt_secs(delta: float) -> str:
    if delta < 10:
        return f"+{delta:4.2f}s"
    if delta < 100:
        return f"+{delta:4.1f}s"
    return f"+{int(delta):4d}s"


# Anchor for SYSTEM-scoped ("**") lines. Those carry no request, so they had
# no delta at all — six blank spaces — which meant post-turn and idle work
# (metacog, hippocampus, dream, reaping, the stream drain) was the only part
# of the agent whose cost was invisible in the stream the operator actually
# watches. The reading is time SINCE THE PREVIOUS ** LINE, i.e. how long the
# step that just finished took; there is no request start to measure from,
# and "since process boot" would be useless on a daemon that runs for weeks.
_SYSTEM_ANCHOR_LOCK = threading.Lock()
_SYSTEM_ANCHOR: dict = {"t": None}


def _delta_from(prev: Optional[float], now: float) -> str:
    """Rendered gap between two anchors, or blanks when there is no previous
    one. PURE — split out from the stateful reader below so the semantics can
    be tested deterministically: the anchor is process-global and any
    background thread that logs (a watchdog, a scheduler, `spawn_bg` work)
    can advance it between two statements, which made a test asserting on the
    global pass alone and fail in a full run."""
    if prev is None:
        return "      "
    return _fmt_secs(max(0.0, now - prev))


def _system_delta() -> str:
    """`+12.3s` since the previous SYSTEM line; 6 spaces for the first one
    (nothing to measure against yet). Advances the anchor."""
    now = time.monotonic()
    with _SYSTEM_ANCHOR_LOCK:
        prev = _SYSTEM_ANCHOR["t"]
        _SYSTEM_ANCHOR["t"] = now
    return _delta_from(prev, now)


def reset_system_delta_anchor() -> None:
    """Drop the anchor so the next SYSTEM line starts a fresh measurement.

    Called when a request OPENS: the gap across a whole user turn is not the
    duration of any background step, and reporting it as one would be the
    same category error the request frame made."""
    with _SYSTEM_ANCHOR_LOCK:
        _SYSTEM_ANCHOR["t"] = None


def _format_delta(req_id: str) -> str:
    """`+12.3s` since the request began, or 6 spaces if not tracked."""
    started = _req_started(req_id)
    if started is None:
        return _system_delta() if req_id == "SYSTEM" else "      "
    return _fmt_secs(time.monotonic() - started)


def _state_delta(req_id: str, state: dict) -> str:
    """The delta of a request whose state was just popped (END, STREAMING)."""
    started = (state or {}).get("started")
    if started is None:
        return _format_delta(req_id).strip()
    return _fmt_secs(time.monotonic() - float(started)).strip()


# ---------------------------------------------------------------------------
# Icons
# ---------------------------------------------------------------------------

class Icons:
    # --- Lifecycle ---
    SYSTEM_BOOT  = "⚡"
    SYSTEM_READY = "🚀"
    SYSTEM_SHUT  = "💤"
    SELF_DEPLOY  = "🪪"   # §4WU: the deploy manifest — this boot's code version and what changed

    # --- Request Flow ---
    REQ_START    = "🎬"
    REQ_DONE     = "🏁"
    REQ_WAIT     = "⏳"
    STREAM_OUT   = "📤"   # §4VV: the final answer starts streaming (request still open)

    # --- Brain ---
    BRAIN_THINK  = "💭"   # live streaming thought
    BRAIN_SUM    = "🧠"   # post-stream thought summary
    BRAIN_PLAN   = "📋"
    BRAIN_CTX    = "🧩"
    BRAIN_ROUTE  = "🧭"   # semantic routing / skill selection
    FINAL_STEER  = "🪧"   # §4XP: a final-reply steer fired (kind + turn) — the arbiter's baseline line
    BRAIN_AIM    = "🎯"   # self-play frontier targeting
    # §4RB reasoning effort: one icon per level (operator 10-27); `effort_icon()`
    EFFORT_LOW    = "🪫"
    EFFORT_MEDIUM = "🔋"
    EFFORT_HIGH   = "🔌"
    EFFORT_XHIGH  = "🔥"
    LLM_ASK      = "💬"   # LLM request (wide-base; was 🗣️, a narrow-base+VS16 glyph)
    LLM_REPLY    = "🤖"

    # --- Specialized Tools ---
    TOOL_SEARCH  = "🌐"
    TOOL_DEEP    = "🔬"
    TOOL_CODE    = "🐍"
    TOOL_SHELL   = "🐚"
    TOOL_DISPATCH = "🧰"  # a tool being INVOKED (distinct from REQ_START 🎬)
    TOOL_SLOW    = "🐢"   # §5AU C-13: a call that has been running for minutes (nothing is cut)
    TOOL_FILE_W  = "💾"
    TOOL_FILE_R  = "📖"
    TOOL_FILE_M  = "📙"   # MULTI-path batch read (distinct from the single 📖)
    TOOL_FILE_O  = "🔖"   # code OUTLINE / symbol map — an INDEX into a file
                          # (distinct from 📖 read and 🔍 search: a map, not
                          # bytes). NOT 📐 — that is METACOG_CALIB.
    VCS_GIT      = "🌿"   # local version control (branch); distinct from 💾 write
                          # and 🐚 shell — git is neither a file write nor a shell
    TOOL_FILE_S  = "🔍"
    TOOL_FILE_I  = "👀"
    TOOL_DOWN    = "📥"   # download / incoming (wide-base; was ⬇️)
    TOOL_PAGE_READ = "📃"  # §4UN-read: web_search opened a result page itself (one line per page)
    QUEUED_MSG   = "📨"   # a message the user sent while a turn runs (§4RZ)
    REQUEST_TEXT = "📩"   # the message a request was sent: one line per request, its title in bin/ghost.log.parser
    TOOL_BROWSER = "🌎"   # headless browser automation (distinct from shell 🐚)
    TOOL_DARKWEB = "🧅"   # dark-web (.onion) search over Tor (onion = 🧅, distinct from clearnet 🌐)
    IMAGE_GEN    = "🎨"
    REPORT_PDF   = "📄"
    CHART        = "📉"   # §4XZ: one chart from a data file, shown in the reply
    NODE_WORKER  = "🔧"   # background / edge worker-node compute (wide-base; was ⚙️)

    # --- Memory & Identity ---
    MEM_SAVE     = "📝"
    MEM_READ     = "🔎"
    MEM_MATCH    = "📍"
    MEM_INGEST   = "📚"
    MEM_SPLIT    = "📑"   # chunk split (distinct from CUT 🔻)
    MEM_EMBED    = "🧬"
    MEM_WIPE     = "🧹"
    CLEANUP      = "🚮"   # §4NY: the agent moved its own check files (screenshots, test scripts) to the host trash
    MEM_SCRATCH  = "📔"   # scratchpad memory (wide-base; was 🗒️)
    MEM_REINFORCE = "💪"  # an existing memory/skill strengthened or merged (NOT 🔄 RETRY)
    USER_ID      = "👤"
    SELF_STATE   = "🪞"   # selfhood state / mood transition
    SENTIMENT    = "💗"   # §4TW: the sentiment service's rating of an owner message (shadow)
    MIRROR       = "🎭"   # §4UG/§4UH: the character, its day records and the owner's `mirror` command
    DREAM        = "🌙"   # REM / dream consolidation cycle (NOT 💤 — that's SYSTEM_SHUT)
    SKIP         = "⏩"   # a step/cycle deliberately skipped
    PROGRESS     = "👣"   # §4UT: a live step's sentence (was a stray narrow ℹ️ — shifted the columns)
    ACTIVITY     = "📡"   # autonomous-activity ledger / background digest surfaced
    NOTIFY_OUT   = "📣"   # outbound push notification to the operator

    # --- Status ---
    OK           = "✅"
    FAIL         = "❌"
    VERDICT_NOTE = "📌"   # §4OK: a verifier verdict against a reply — information, not an error (nothing to act on)
    WARN         = "🔶"   # warning / caution — amber (wide-base; was ⚠️, a narrow-base+VS16 glyph)
    STOP         = "🛑"
    RETRY        = "🔄"
    IDEA         = "💡"
    BUG          = "🐛"
    SHIELD       = "🔒"   # security / guard / fail-closed (wide-base; was 🛡️)
    CUT          = "🔻"   # context compaction / trim (wide-base; was ✂️)
    CONSTRAINT   = "🔗"   # explicit-user-constraint capture/steer/gate (wide-base; was ⛓️)
    GAME_MOVE    = "🎮"   # participant-mode game turn (/api/game/move) (wide-base; was ♟️)
    OUTSIDE_CALL = "📞"   # §4RQ: an outside client's call on the main slot (/api/slot/outside-call)
    FEEDBACK_POS = "👍"   # human outcome label, positive (/api/feedback → corrections sidecar)
    FEEDBACK_NEG = "👎"   # human outcome label, negative (same channel; distinct so the
                          # stream shows the label's direction at a glance)

    # --- Custom Modes ---
    MODE_GHOST   = "🫥"
    POSTGRES     = "🐘"

    # --- Metacognition (§LOG-7, 2026-08-20) ---
    # Registered here (were literals in core/metacog_log.py, a registry
    # bypass): three of the old glyphs COLLIDED with registry meanings —
    # 🧮 arbiter vs VECTOR_EMBED, 🔀 replan vs EVENT_BUS, 🧠 default vs
    # BRAIN_SUM — and the unregistered seven were invisible to the client
    # ICON_CLASS maps (every metacog line degraded to the "think" floor).
    METACOG          = "🫧"   # generic metacog uplift (was 🧠)
    METACOG_BOOT     = "🌱"   # lifecycle: enable / disable / shutdown
    METACOG_SUMMARY  = "📊"   # shutdown / periodic rollup
    METACOG_CONF     = "📈"   # composite confidence reading
    METACOG_CALIB    = "📐"   # calibration spine: Brier / ECE / refit
    METACOG_ARBITER  = "🥇"   # dual-solver arbiter decision (was 🧮)
    METACOG_VALID    = "🚧"   # pre-execution validator verdict
    METACOG_HOST     = "💻"   # host telemetry signal
    METACOG_REPLAN   = "🚦"   # replan bridge attempt (was 🔀)
    METACOG_GATE     = "🚪"   # gate skip reasons (debug only)

    # --- Boot-phase icons ---
    # Each startup component gets a distinct glyph so the first page of
    # the log is scannable and each subsystem's state jumps out. These
    # supplement (do not replace) the generic lifecycle icons above —
    # SYSTEM_BOOT / SYSTEM_READY stay 🌅-style brackets around the whole
    # boot sequence, while the specific lines in between use these.
    BOOT_AWAKE       = "🌅"   # process spark — the very first line
    # §4RO/§4RV head saves (operator 10-27: one icon per event, not one for all)
    HEAD_SAVE        = "💽"   # the head (owner or members) written to disk
    HEAD_RESTORE     = "📀"   # the head read back from disk into the slot
    HEAD_DEFER       = "🕒"   # a head restore put off to the next re-warm tick
    HEAD_FAIL        = "📛"   # a head / conversation save or restore that did not happen
    CONV_SAVE        = "📼"   # §4RV: a conversation written to disk before another call
    CONV_RESTORE     = "🔙"   # §4RV: a conversation read back — it resumes where it stopped
    CONV_LEFT        = "🧳"   # §4RW-f: a saved conversation left on disk (made at another effort level)
    SANDBOX_BOX      = "📦"   # sandbox container mount
    GRAPH_WEB        = "🪢"   # triplet / knowledge-graph store (wide-base; was 🕸️)
    VECTOR_EMBED     = "🧮"   # vector DB + sentence embeddings (was 🧬, colliding with MEM_EMBED)
    MEM_INDEX        = "📇"   # memory system fully loaded with items (wide-base; was 🗃️)
    MEM_LIBRARY      = "📓"   # indexed fragments ready for recall (distinct from MEM_INGEST 📚)
    THRESHOLD_TUNE   = "📶"   # adaptive recall threshold (wide-base; was 🎚️)
    EPISODE_REEL     = "🎥"   # episodic memory (sessions = frames) (wide-base; was 🎞️)
    EVENT_BUS        = "🔀"   # memory-bus pub/sub fan-out (was 📡, colliding with ACTIVITY)
    VERIFIER_LAB     = "🧪"   # self-evaluation gate
    HEARTBEAT        = "🫀"   # idle scheduler (§4NN; was "biological watchdog") heartbeat
    JOB_PROMOTE      = "🏃"   # a sandbox command outran its budget and was
                              # DETACHED as a supervised job instead of killed
                              # (sandbox/jobs.py). Kills/expiries use STOP 🛑.
    # --- IDE: Dream (§4CM) ---
    GEPA_AUTONOMY    = "🚜"   # §4DC/§4DF autonomous GEPA loop (supply watch / live judge / optimizer launcher / epoch swap)
    DREAM_REPLAY     = "🌀"   # replay of a recorded episode (isolation)
    # --- labs (§4SX B): machines on the labs host ---
    LAB_CREATE       = "🏭"   # a lab was created (origin, owner, template)
    LAB_DESTROY      = "🪓"   # a lab was destroyed
    LAB_EXEC         = "📟"   # a command ran on a lab member


def effort_icon(level: str) -> str:
    """§4RB: the icon of a reasoning-effort level (low / medium / high / xhigh)."""
    return {"low": Icons.EFFORT_LOW, "medium": Icons.EFFORT_MEDIUM,
            "high": Icons.EFFORT_HIGH, "xhigh": Icons.EFFORT_XHIGH}.get(str(level or "").lower(), Icons.EFFORT_MEDIUM)


logger = logging.getLogger("GhostAgent")


# Every first-party logger in the codebase. Only "GhostAgent" used to be
# configured; the others (selfhood/workspace/optim/distill/reflection) had
# NO handlers, so their debug/info was dropped and their warning/error
# leaked to bare stderr — never the log file, never the monitored stream.
_GHOST_LOGGERS = (
    "GhostAgent", "GhostSelfhood", "GhostWorkspace",
    "GhostOptim", "GhostDistill", "GhostReflect",
)


class _PrettyLogHandler(logging.Handler):
    """Render stdlib WARNING+ records into the pretty_log console stream so
    failures show up in the SAME aligned/iconed channel the operator watches
    — instead of as bare, unframed plain lines interleaved with it.
    WARNING → 🔶, ERROR/CRITICAL → ❌. INFO/DEBUG are NOT rendered here (they
    still reach the file handler); skipping them also prevents recursion with
    pretty_log's own DEBUG mirror.
    """
    def emit(self, record):
        if record.levelno < logging.WARNING:
            return
        try:
            name = record.name
            # "GhostSelfhood" → "Selfhood", "GhostAgent" → "Agent".
            subsystem = name[5:] if name.startswith("Ghost") else name
            icon = Icons.FAIL if record.levelno >= logging.ERROR else Icons.WARN
            # §LOG-7 (2026-08-20): include the emitting MODULE — 230 live
            # warnings rendered under the bare title "agent" (21% of all
            # WARNINGs, incl. spawn_bg background-task deaths), giving the
            # operator level+text but no greppable event family.
            _mod = getattr(record, "module", "") or ""
            _title = (f"{subsystem or 'log'}·{_mod}"
                      if _mod and _mod.lower() != (subsystem or "").lower()
                      else (subsystem or "log"))
            pretty_log(_title, record.getMessage(),
                       icon=icon, level=record.levelname)
        except Exception:
            self.handleError(record)


def setup_logging(log_file: str, debug: bool = False, daemon: bool = False, verbose: bool = False):
    global DEBUG_MODE, LOG_TRUNCATE_LIMIT, VERBOSE_MODE
    DEBUG_MODE = debug
    VERBOSE_MODE = verbose
    if verbose:
        LOG_TRUNCATE_LIMIT = 1000000
    level = logging.DEBUG if debug else logging.INFO
    # File log keeps a plain, grep-friendly format — now WITH the logger name
    # so subsystem lines (GhostSelfhood vs GhostAgent) are distinguishable.
    # DATE INCLUDED. The durable log is the instrument several §4F watch
    # readings are taken from, and a time-only stamp made every window label
    # a guess — the journal records one reading whose window was wrong for
    # exactly this reason, across a log that had also rotated mid-window.
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # A bare filename has no dirname and os.makedirs("") raises even with
    # exist_ok=True — only create the directory when there is one.
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    # ROTATED (§4MC MAJOR 1): a plain FileHandler grew 1-1.5 MB/day forever
    # (82 MB at review). 50 MB × 5 generations ≈ 35 days per file at today's
    # rate; GHOST_LOG_MAX_MB / GHOST_LOG_BACKUPS override.
    from logging.handlers import RotatingFileHandler
    try:
        _max_mb = float(os.environ.get("GHOST_LOG_MAX_MB", "50"))
        _backups = int(os.environ.get("GHOST_LOG_BACKUPS", "5"))
    except ValueError:
        _max_mb, _backups = 50.0, 5
    fh = RotatingFileHandler(log_file, maxBytes=int(_max_mb * 1024 * 1024), backupCount=max(1, _backups))
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)

    # Console handler: route WARNING+ through pretty_log (only when not daemon).
    pretty_handler = _PrettyLogHandler()
    pretty_handler.setLevel(logging.WARNING)

    # Configure GhostAgent AND every subsystem logger with the SAME handlers.
    # Clearing first keeps repeat calls (hot reload, restart, test fixtures)
    # from accumulating handlers / leaking file descriptors.
    for name in _GHOST_LOGGERS:
        lg = logging.getLogger(name)
        for old in list(lg.handlers):
            try:
                old.close()
            except Exception:
                pass
            lg.removeHandler(old)
        lg.setLevel(level)
        # NB: leave propagate=True (the default). Now that every Ghost*
        # logger HAS handlers, Python's `lastResort` stderr fallback never
        # fires (it only triggers when zero handlers are found in the
        # chain), so there's no double-emit — and propagation keeps pytest's
        # caplog (a root-level handler) working.
        lg.addHandler(fh)
        if not daemon:
            lg.addHandler(pretty_handler)

    for lib in ["httpx", "uvicorn", "docker", "chromadb", "urllib3", "pypdf"]:
        logging.getLogger(lib).setLevel(logging.WARNING)

    # Durable-mirror logger: pretty_log writes its FULL untruncated content
    # here so the on-disk log is a COMPLETE plain-text, restart-surviving
    # record of what the agent did (the stdout pretty stream is truncated and
    # wiped each boot). File-only — it carries ONLY the shared file handler and
    # propagate=False, so a mirror line NEVER double-prints to the operator's
    # stdout stream (the pretty_handler is not attached here).
    global _MIRROR_LOGGER
    _MIRROR_LOGGER = logging.getLogger("GhostStream")
    for old in list(_MIRROR_LOGGER.handlers):
        try:
            old.close()
        except Exception:
            pass
        _MIRROR_LOGGER.removeHandler(old)
    _MIRROR_LOGGER.setLevel(logging.DEBUG)
    _MIRROR_LOGGER.addHandler(fh)
    _MIRROR_LOGGER.propagate = False

    # Surface third-party WARNING+ that used to escape only to raw stderr —
    # notably transformers' "Token indices sequence length is longer than the
    # specified maximum" (a real context-overflow → silent truncation risk)
    # and any warnings.warn(...) deprecations. Route them to BOTH the durable
    # file and the operator's pretty stream so they can't hide.
    logging.captureWarnings(True)
    for extra in ("transformers", "py.warnings"):
        lg = logging.getLogger(extra)
        for old in list(lg.handlers):
            try:
                old.close()
            except Exception:
                pass
            lg.removeHandler(old)
        lg.setLevel(logging.WARNING)
        lg.addHandler(fh)
        if not daemon:
            lg.addHandler(pretty_handler)
        lg.propagate = False


# ---------------------------------------------------------------------------
# pretty_log — the new layout
# ---------------------------------------------------------------------------
#
# Output anatomy for a normal log line:
#
#   │  R7  11:02:41  💭  +0.42s  thinking          128 tokens · 0.9s
#   ^   ^     ^      ^   ^         ^                  ^
#   │   │     │      │   │         │                  └── content (one line, truncated)
#   │   │     │      │   │         └── title (lowercased, bold, level-colored)
#   │   │     │      │   └── delta from request start
#   │   │     │      └── icon (emoji, picks itself)
#   │   │     └── wall clock (every line, background ones too)
#   │   └── 2-char request tag — colour FAMILY = origin (blue user · violet
#   │       sim · amber bench · green SYSTEM · grey unclassified), shade
#   │       within the family = deterministic per request (§4EZ)
#   └── left frame edge (matches BEGIN/END box; same colour as the tag)
#
# BEGIN frame:
#   ┌─ R7 a8a93a27  request started  11:02:33 ─────────────────────────
# END frame:
#   └─ R7  request finished  +12.3s  11:02:45 ────────────────────────
#
# A STREAMED final answer (§4VV): `handle_chat` returns when the answer
# STARTS streaming; that point prints a line inside the frame
#   │  R7  11:02:40  📤  +7.10s  answer streaming   handed to the client · the request is still running
# and the END frame is printed when the stream drains, with the true total.
#
# Concurrent requests still interleave line-by-line, but each line carries
# the colored 2-char tag so the eye can group them by stream — and the hue
# of that tag says which population the stream belongs to.


def _truncate(content_str: str, limit: int) -> str:
    if len(content_str) <= limit:
        return content_str
    cut = content_str[:limit]
    last_space = cut.rfind(" ")
    if last_space > limit * 0.6:
        cut = cut[:last_space]
    return cut + "…"


# --- Icon-column normalization ------------------------------------------
# The whole layout assumes the icon occupies a FIXED 2-cell field. Whether a
# glyph actually renders as 2 cells is decided by its BASE codepoint's
# East-Asian width: a Wide/Fullwidth base (💬 🔶 🐍 …) renders as 2 on every
# terminal; a NARROW base — even with a VS16 (U+FE0F) emoji-presentation
# selector, e.g. ⚠️ 🗣️ 🛡️ — is genuinely ambiguous (2 cells on some
# terminals, 1 on others), which shifted the columns after it on exactly
# those lines. So the Icons registry is kept entirely wide-base (enforced by
# test_every_registry_icon_is_wide_base), and this helper pads any *stray*
# narrow glyph up to 2 cells as a best-effort backstop. Measuring by base
# width — NOT assuming VS16 ⇒ 2 — is what makes that measurement correct.
ICON_CELLS = 2


def _clock() -> str:
    """Wall-clock time for the CLOCK column (10-26, operator: every line,
    background ones too — the "+Ns" delta alone could not be placed in the
    day). It sits between the tag and the icon: the uConsole and web-client
    tickers split on 2+ spaces and need the tag second and the delta right
    after the icon."""
    return datetime.datetime.now().strftime("%H:%M:%S")


def _icon_display_width(icon: str) -> int:
    """Display width of ``icon`` in terminal cells, by base codepoint width.
    VS16 selectors, ZWJ, and combining marks are zero-advance."""
    w = 0
    for ch in icon:
        if unicodedata.combining(ch) or ord(ch) in (0x200D, 0xFE0F):
            continue
        w += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return w


def _icon_cell(icon: str) -> str:
    """Pad an icon out to the fixed 2-cell icon column."""
    pad = ICON_CELLS - _icon_display_width(icon)
    return icon + " " * pad if pad > 0 else icon


# The column where content begins (and where wrapped continuation lines are
# indented to). Derived from ONE formula so the layout can't silently drift:
#   │ ·· TG ·· 08:54:12 ·· <icon> ·· +12.3s ·· <title>·· <content>
#   1  2  2  2     8     2   2     2    6     2    24    2   →  content starts at col 55
TITLE_WIDTH = 24   # §4NV: was 18 — 70 titles lost their last word ("upstream stream f…")
_CONTENT_COL = (
    1            # left frame edge │
    + 2 + 2      # 2 spaces + 2-char request tag
    + 2 + 8      # 2 spaces + HH:MM:SS clock
    + 2 + ICON_CELLS  # 2 spaces + icon field
    + 2 + 6      # 2 spaces + fixed 6-char delta
    + 2 + TITLE_WIDTH  # 2 spaces + padded title
    + 2          # separator before content
)
_CONTINUATION_INDENT = " " * _CONTENT_COL


def _term_cols() -> int:
    try:
        return shutil.get_terminal_size((120, 24)).columns
    except Exception:
        return 120


def _fill_rule(visible_len: int, cap: int = 120) -> str:
    """A ``─`` rule that fills the rest of the terminal line after a frame's
    visible prefix, so each request's BEGIN/END spans the full console width
    — a much stronger visual separator than the old fixed 40 dashes."""
    cols = min(_term_cols(), cap)
    return "─" * max(4, cols - visible_len)


def _fit_title(title_str: str) -> str:
    if len(title_str) > TITLE_WIDTH:
        title_str = title_str[: TITLE_WIDTH - 1] + "…"
    return f"{title_str:<{TITLE_WIDTH}}"


def _wrap_content(content_str: str) -> str:
    """Wrap content to terminal width, indenting continuation lines to the
    content column so long details never spill back to column 0."""
    if not content_str:
        return content_str
    try:
        cols = shutil.get_terminal_size((120, 24)).columns
    except Exception:
        cols = 120
    width = max(40, cols - _CONTENT_COL)
    if len(content_str) <= width:
        return content_str
    lines = textwrap.wrap(
        content_str,
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
        drop_whitespace=True,
    )
    if not lines:
        return content_str
    return ("\n" + _CONTINUATION_INDENT).join(lines)


# Operator-stream redaction. The operator MONITORS the live log stream,
# which historically was the single largest cleartext sink in the system:
# secrets, .onion addresses, full URLs, and absolute home paths flowed to
# the console verbatim (redaction was applied ONLY at the JSONL trajectory
# boundary, never at the log boundary). On by default (fail-safe toward
# privacy); flip via set_log_redaction() / --no-redact-logs. redact_text
# only rewrites known sensitive patterns, so ordinary log lines are
# untouched and stay readable.
_REDACT_LOGS = True


def set_log_redaction(enabled: bool) -> None:
    global _REDACT_LOGS
    _REDACT_LOGS = bool(enabled)


def _redact_log(s: str) -> str:
    if not _REDACT_LOGS or not s:
        return s
    try:
        from ..distill.redact import redact_text
        return redact_text(s)
    except Exception:
        # Never let a redaction failure break the monitored stream.
        return s


def _mirror(req_id: str, title: str, content: str, level: str = "INFO",
            delta: Optional[str] = None) -> None:
    """Write pretty_log's FULL (untruncated) content to the durable file sink.

    This is what makes ``$GHOST_HOME/system/ghost-agent.log`` a COMPLETE,
    plain-text, restart-surviving record of everything the agent did — the log
    you can grep or hand to another reader to reconstruct a turn. File-only
    (the GhostStream logger carries no stdout handler; see setup_logging), so a
    mirror line never double-prints on the operator's monitored stream. Never
    raises — logging must not break the app.

    ``delta`` MUST be the delta the console line already computed. §LOG-2
    (2026-08-20): this function used to call ``_format_delta`` a second
    time — for SYSTEM lines that second STATEFUL read advanced the anchor,
    so the durable record's SYSTEM deltas were all ~+0.00s (the real idle
    step-durations existed only on the transient console). Recomputing
    here is only a fallback for direct callers.
    """
    lg = _MIRROR_LOGGER
    if lg is None:
        return
    try:
        delta = (delta if delta is not None
                 else _format_delta(req_id)).strip()
        prefix = f"{req_id[:8]} {delta}".strip()
        sep = " — " if content else ""
        lg.log(_LEVELNO.get(level.upper(), logging.INFO),
               "[%s] %s%s%s", prefix, title, sep, content)
    except Exception:
        pass


#: §4VV: requests whose answer is streaming — BEGIN's state, kept for the
#: close the drain prints (`close_streamed_request`). Bounded: a stream that
#: never closes (a client that never read it) must not grow this.
_STREAMING: dict = {}
_STREAMING_MAX = 64


def _print_request_end(req_id: str, tag: str, rcol: str, delta: str,
                       origin: Optional[str]) -> None:
    """The END frame and its mirror line (`request finished — +Ns`): the
    Slack status tailer and scripts/ghostlog.py read it."""
    _osfx = f" · {origin}" if origin else ""
    # delta already carries its leading "+" (e.g. "+22.3s") — don't double it.
    _mirror(req_id, "request finished",
            delta + (f" origin={origin}" if origin else ""),
            "INFO", delta=delta)
    _at = _clock()
    visible = len(f"└─ {tag}  request finished  {delta}  {_at} ")
    rule = _fill_rule(visible + len(_osfx))
    atomic_print(
        f"{rcol}└─ {BOLD}{tag}{RESET}  "
        f"{DIM}request finished  {delta}  {_at}{RESET} "
        f"{rcol}{rule}{RESET}"
        + (f" {DIM}·{RESET} {rcol}{BOLD}{origin}{RESET}" if origin else ""))


def close_streamed_request(req_id: str) -> bool:
    """§4VV: print the END frame of a streamed request when its answer has
    finished streaming, with the time from BEGIN to now. Once per request:
    False (nothing printed) when it was never handed off or is already
    closed."""
    req_id = str(req_id or "")
    with _REQ_STATE_LOCK:
        st = _STREAMING.pop(req_id, None)
    if not st or st.get("started") is None:
        return False
    try:
        origin = st.get("origin")
        _print_request_end(req_id, _req_tag(req_id),
                           _req_color(req_id, origin=origin or None),
                           _fmt_secs(time.monotonic() - float(st["started"])).strip(),
                           origin)
    except Exception:  # noqa: BLE001 — a log line must never break a drain
        return False
    return True


def pretty_log(title: str, content: Any = None, icon: str = "🔹", level: str = "INFO", special_marker: str = None, no_truncate: bool = False, origin: str = None, durable_only: bool = False):
    req_id = request_id_context.get()
    tag = _req_tag(req_id)
    # §4EZ: an explicit `origin=` (the BEGIN frame) picks the family
    # directly; every other line resolves it (stash, then contextvar).
    rcol = _req_color(req_id, origin=(origin or None))

    # ---- Lifecycle frames ------------------------------------------------
    if special_marker == "BEGIN":
        with _REQ_STATE_LOCK:
            _REQ_STATE[req_id] = {"started": time.monotonic(),
                                  "origin": origin}
        reset_system_delta_anchor()
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        # Measure the plain (ANSI-free) prefix, then fill the rest of the
        # line so the frame spans the full console width.
        # §LOG-4 (2026-08-20): the origin marker now ALSO lands on the
        # console frame — 45 of one week's 87 turns were self-play wearing
        # a user turn's clothes, indistinguishable on the watched stream.
        # END-OF-LINE placement only: the uConsole/Slack/web clients parse
        # the head fields and the "request started" substring, so the
        # suffix must never move them.
        _osfx = f" · {origin}" if origin else ""
        visible = len(f"┌─ {tag} {req_id[:8]}  request started  {ts} ")
        rule = _fill_rule(visible + len(_osfx))
        line = (
            f"{rcol}┌─ {BOLD}{tag}{RESET}{rcol} {req_id[:8]}{RESET}  "
            f"{DIM}request started  {ts}{RESET} "
            f"{rcol}{rule}{RESET}"
            + (f" {DIM}·{RESET} {rcol}{BOLD}{origin}{RESET}" if origin else "")
        )
        # ORIGIN STAMP (2026-08-11). Self-play/dream turns enter through the
        # SAME handle_chat as a human request, so the durable log could not
        # tell them apart — and `liveness._count_user_turns` counted all of
        # them as user turns. On 08-11 that made 28 self-play turns read as
        # 28 user turns while the true count was ZERO, which inverts the
        # meaning of every turn-driven silence below it. Stamped on the
        # MIRROR line only: the console frame is parsed by the uConsole
        # turnstatus + Slack owner-lock clients, and this is not worth a
        # cross-client sync. Absent `origin` emits the pre-08-11 shape, and
        # the probe reports that as UNCLASSIFIED rather than guessing.
        suffix = f" origin={origin}" if origin else ""
        if suffix and requester_is_member():
            # §4KJ R10: a member's turn is real traffic but not the owner's —
            # the liveness denominator must not count it (the owner-only
            # stores it interprets are gated for members).
            suffix += " role=member"
        _mirror(req_id, "request started", f"{req_id[:8]} at {ts}{suffix}",
                "INFO", delta="+0.00s")
        atomic_print(line)
        return

    if special_marker == "END":
        with _REQ_STATE_LOCK:
            _state = _REQ_STATE.pop(req_id, None) or {}
        _print_request_end(req_id, tag, rcol, _state_delta(req_id, _state),
                           _state.get("origin"))
        return

    if special_marker == "STREAMING":
        # §4VV: a streamed turn hands its final answer to the client here —
        # `handle_chat` returns, but the request is NOT finished: the answer's
        # model call starts when the client first reads (no token exists yet). The frame stays open; the drain closes it
        # with the true total (`close_streamed_request`). Until 12-01 this
        # point printed "request finished +4836s" while the request ran on to
        # 5499 s (req 06f7f76a). Same bookkeeping as END (the request's state
        # is released here, as before), so nothing that reads it changes.
        with _REQ_STATE_LOCK:
            _state = _REQ_STATE.pop(req_id, None) or {}
            if _state:
                _STREAMING[req_id] = {"started": _state.get("started"),
                                      "origin": _state.get("origin")}
                while len(_STREAMING) > _STREAMING_MAX:
                    _STREAMING.pop(next(iter(_STREAMING)))
        delta = _state_delta(req_id, _state)
        _mirror(req_id, "answer streaming",
                f"handed to the client at {delta} — the request is still running",
                "INFO", delta=delta)
        atomic_print(
            f"{rcol}│{RESET}  {rcol}{tag}{RESET}  {DIM}{_clock()}{RESET}  "
            f"{_icon_cell(Icons.STREAM_OUT)}  {DIM}{delta}{RESET}  "
            f"{BOLD}{_fit_title('answer streaming')}{RESET}  "
            f"handed to the client · the request is still running")
        return

    if special_marker == "SECTION_START":
        delta = _format_delta(req_id)
        title_str = title.lower().replace("_", " ")
        line = (
            f"{rcol}│{RESET}  {rcol}{tag}{RESET}  {DIM}{_clock()}{RESET}  {_icon_cell(icon)}  "
            f"{DIM}{delta}{RESET}  "
            f"{BOLD}▼ {title_str}{RESET}"
        )
        _mirror(req_id, f"section start: {title_str}", "", "INFO",
                delta=delta)
        atomic_print(line)
        return

    if special_marker == "SECTION_END":
        delta = _format_delta(req_id)
        title_str = title.lower().replace("_", " ")
        line = (
            f"{rcol}│{RESET}  {rcol}{tag}{RESET}  {DIM}{_clock()}{RESET}  {_icon_cell(icon)}  "
            f"{DIM}{delta}{RESET}  "
            f"{BOLD}▲ {title_str}{RESET}"
        )
        _mirror(req_id, f"section end: {title_str}", "", "INFO",
                delta=delta)
        atomic_print(line)
        return

    # ---- Normal log line -------------------------------------------------
    delta = _format_delta(req_id)
    title_str = title.lower().replace("_", " ")
    if durable_only and not DEBUG_MODE:
        # §4NV: bookkeeping — the durable record only (prefill hashes,
        # routing, digests, liveness probes filled the watched stream);
        # `--debug` shows them again
        _dbg = content if isinstance(content, str) else ("" if content is None else str(content))
        _mirror(req_id, title_str, _redact_log(_dbg.replace("\n", " ").replace("\r", "")), level,
                delta=delta)
        return

    if content is None:
        raw = ""
    elif isinstance(content, (dict, list)):
        try:
            raw = repr(content) if len(content) > 50 else json.dumps(content, default=str)
        except Exception:
            raw = str(content)
    else:
        raw = str(content)

    # Flatten + redact ONCE to the full content, then derive two views:
    #   • FULL → the durable file mirror (_mirror): the complete, untruncated,
    #     restart-surviving record used to reconstruct what the agent did.
    #   • truncated + column-wrapped → the operator's scannable stdout stream.
    # Failures get a larger stream budget (240) so the *why* survives the live
    # view; the mirror always has the whole thing. ``no_truncate`` exempts the
    # stream line from the budget (💭 thinking blocks); the mirror is unaffected.
    full = _redact_log(raw.replace("\n", " ").replace("\r", ""))
    _mirror(req_id, title_str, full, level, delta=delta)

    # ── Console repeat-collapse (2026-08-05). Consecutive IDENTICAL lines
    # (same request, icon, title, content, level) print once; when a
    # DIFFERENT line arrives, the swallowed run is summarised in one dim
    # "repeated ×N" line. Motivating burst: 33 identical "Routing
    # verification to Critic Node (Nova)" lines during one idle cycle.
    # CONSOLE ONLY — the `_mirror` call above already recorded every
    # occurrence, because several instruments COUNT mirror lines (the
    # escalation-overturn double-count lesson: one logger, complete).
    # Known small imperfection: a pending summary flushes on the next
    # normal line, so it can appear after an intervening frame marker.
    # GHOST_LOG_COLLAPSE=0 disables.
    if _collapse_enabled():
        _ck = (req_id, icon, title_str, full, level.upper())
        _pending = None
        with _COLLAPSE_LOCK:
            global _COLLAPSE_STATE
            st = _COLLAPSE_STATE
            if st is not None and st["key"] == _ck:
                st["count"] += 1
                st["last"] = time.monotonic()
                return
            if st is not None and st["count"] > 1:
                _pending = st
            _COLLAPSE_STATE = {"key": _ck, "count": 1,
                               "first": time.monotonic(),
                               "last": time.monotonic()}
        if _pending is not None:
            _print_collapse_summary(_pending)

    stream_content = full
    if not no_truncate:
        _limit = LOG_TRUNCATE_LIMIT
        if level.upper() in ("WARNING", "WARN", "ERROR", "CRITICAL"):
            _limit = max(LOG_TRUNCATE_LIMIT, 240)
        stream_content = _truncate(stream_content, _limit)
    stream_content = _wrap_content(stream_content)

    lvl_col = _LEVEL_COLOR.get(level.upper(), "")
    sep = "  " if stream_content else ""
    line = (
        f"{rcol}│{RESET}  {rcol}{tag}{RESET}  {DIM}{_clock()}{RESET}  {_icon_cell(icon)}  "
        f"{DIM}{delta}{RESET}  "
        f"{lvl_col}{BOLD}{_fit_title(title_str)}{RESET}{sep}{stream_content}"
    )
    atomic_print(line)
