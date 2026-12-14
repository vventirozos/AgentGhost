"""§4XP: the final-reply steers as pure functions behind one arbiter — the ONLY place they are decided.

When a generation ends with text and no tool call, the turn loop (`GhostAgent._run_internal_turn`, branch
`if not tool_calls:`) asks `agent._final_reply_steer`, which builds the facts and calls `arbitrate`; the first of
seven checks that fires adds its steer text and the model generates again. The spec of each — trigger, gates, latch,
whether the draft is kept — is docs/reference/reliability/final_steers.html. This module reproduces the old inline
blocks EXACTLY, quirks included (tests/data/4xp_old_blocks_golden.json is their record); changing a gate is a
policy change (§4XP P7), not a refactor.

Shape:
  * `TurnFacts` — everything a steer reads, built once per final reply by the turn loop.
  * `Latch` — the per-request once-flags, one object per request (the loop's `_steer_latch`, §4XP P4).
  * one `_steer_<kind>(facts, latch)` per kind → `Proposal` or None; each holds its own gates (`GATES` lists them
    as data so the gaps are visible in one place).
  * `arbitrate(facts, latch, stage)` — tries the stage's kinds in `FINAL_STEER_KINDS` order, returns the first
    proposal. Two stages, because `meta_task` runs AFTER the empty-reply recovery block in the loop: moving it before
    would let it fire on an empty reply recovery should handle, and skip the upstream-empty counter reset.

Helpers (`_announced_work_without_acting`, `_image_markdown_alert`, …) stay in core/agent.py and are read from it
at call time: this module is imported lazily by agent.py and never imports it at module load.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

from ..utils.logging import Icons

FINAL_STEER_KINDS = ("announced_work", "notify", "image_markdown", "filler", "promise", "look", "meta_task")
STAGE_REPLY = FINAL_STEER_KINDS[:6]          # before the empty-reply recovery block
STAGE_AFTER_RECOVERY = ("meta_task",)        # after it

LOOK_STEER_MIN_S = 600.0                     # mirrors agent.LOOK_STEER_MIN_S (pinned equal by a test)
META_TASK_MAX_TURN = 4                       # absolute, not tied to the turn cap (spec row 7)

_VALID_FINAL_RE = re.compile(r'\b(SUCCESS|DONE|COMPLETE|ERROR)\b')
_IMG_MD_RE = re.compile(r'!\[.*?\]\(.*?\)')
IMAGE_CAPABLE_TOOLS = ("image_generation", "execute", "file_system", "browser")
META_RECORD_TOOLS = ("update_profile", "create_skill", "manage_skills")
META_READ_TOOLS = ("recall", "manage_skills")
LOOK_TOOLS = frozenset({"browser", "vision_analysis", "run"})

NOTIFY_STEER_TEXT = (
    "SYSTEM ALERT: The user explicitly asked to "
    "be NOTIFIED when this task is done, but you "
    "are ending the turn without having called "
    "`notify_operator`. Call `notify_operator` "
    "NOW with one short line summarising the "
    "outcome, then give your final response."
)
FILLER_STEER_TAIL = ("`, but you DID NOT output the actual XML `<tool_call>` block! Do not narrate your actions. "
                     "Output the XML `<tool_call>` immediately.")
META_RULE_CLAUSE = (" — or, for a standing instruction on how you should work, tell the user to "
                    "send \"learn this rule: <the rule>\": only that command saves one")


def meta_task_text(rule_clause: str) -> str:
    return ("REMINDER: the user's request appears to ask you to RECORD "
            "something (a fact about them or a preference) and no "
            "recording tool has run this turn. If that reading is right, "
            f"call 'update_profile' now{rule_clause}. If it is NOT — "
            "the user only mentioned it in passing, or asked "
            "you to show or define something — say so in your reply and finish "
            "normally; do NOT invent a fact to satisfy this reminder.")


def _A():
    from . import agent
    return agent


@dataclass(frozen=True)
class TurnFacts:
    """What the steers read. Names say their REAL scope: the loop's `tools_run_this_turn` and `raw_tools_called`
    are per REQUEST (set once, never reset between generations)."""
    clean_ui: str
    ui_content: str
    request: Any                              # the loop's `last_user_content`, as is (may be None)
    turn: int
    max_turns: int                            # effective_max_turns
    is_final: bool
    forced: bool                              # force_final_response
    stop: bool                                # force_stop
    member: bool
    owner_request: bool                       # request_kind() == "owner"
    public_reply: bool
    task_turn: bool
    tool_rows_request: Tuple[Any, ...]        # tools_run_this_turn (result rows, synthetic included)
    called_names_request: frozenset           # raw_tools_called (names as written, refused included)
    available_tools: Tuple[str, ...]          # in the agent's order (the filler match reads them in order)
    messages: Tuple[Any, ...]                 # the conversation so far (the image/filler latches scan it)
    sandbox_dir: Optional[str]                # the image check's workspace root (None for a member)
    suppress_meta: bool
    # LAZY, called only when the look gate is open (as the loop): the report floor writes `note_report_floor`, and
    # the scoped sandbox lookup may create folders. look_time_left() → None (no deadline) or the seconds left above
    # the report floor; raising skips the look steer.
    look_time_left: Optional[Callable[[], Optional[float]]] = None
    look_roots: Optional[Callable[[], Tuple[Any, Any]]] = None   # (project-scoped root, sandbox root)

    def __post_init__(self):
        # SHALLOW snapshots (row dicts stay shared): the loop appends to `messages` and the tool rows as it acts —
        # the facts are the situation at the moment the arbiter was asked (r1 review M3)
        object.__setattr__(self, "messages", tuple(self.messages or ()))
        object.__setattr__(self, "tool_rows_request", tuple(self.tool_rows_request or ()))
        object.__setattr__(self, "called_names_request", frozenset(self.called_names_request or ()))
        object.__setattr__(self, "available_tools", tuple(self.available_tools or ()))


@dataclass
class Latch:
    """Per-request once-flags. Filler and image latch by scanning `messages` (as today), not here."""
    work_nudge_used: bool = False             # announced_work
    notify_fired: bool = False
    promise_fired: bool = False
    look_fired: bool = False
    meta_fired: bool = False

    def mark(self, kind: str) -> None:
        attr = _LATCH_OF.get(kind)
        if attr:
            setattr(self, attr, True)


_LATCH_OF = {"announced_work": "work_nudge_used", "notify": "notify_fired", "promise": "promise_fired",
             "look": "look_fired", "meta_task": "meta_fired"}


@dataclass(frozen=True)
class Proposal:
    kind: str
    text: str                                 # the user message to append (exactly)
    keep_draft: bool = True                   # append the model's draft (msg) first — False only for meta_task
    carry: Optional[str] = None               # announced_work tail: the answer part carried into the final text
    log_title: str = ""
    log_text: str = ""
    log_level: str = "WARNING"
    log_icon: str = Icons.WARN
    detail: dict = field(default_factory=dict)   # e.g. look: the drawn file


@dataclass(frozen=True)
class Gate:
    """The shared preconditions, as data (spec table, "Gates" column). Detector-specific conditions (trigger,
    member-filtered tool names, the confirm wait, the time/tools check of `look`) live in the steer function."""
    needs_reply: bool = True                  # clean_ui non-empty
    final: bool = True                        # blocked on the final generation
    forced: bool = True                       # blocked on a forced final
    stop: bool = True                         # blocked on force_stop
    turns_left: int = 0                       # turn < max_turns - turns_left (0 = no check)
    not_member: bool = False
    blocked_by: Tuple[str, ...] = ()          # latch attributes that block it (its own included)


GATES = {
    "announced_work": Gate(turns_left=1, blocked_by=("promise_fired", "work_nudge_used")),
    # §4XP P7 (operator 12-14, proposals 1+2): every steer is blocked on a final / forced / stopped generation (a
    # steer there bought a generation past the end the loop chose — image, filler and meta_task were not), and
    # notify + promise need a turn left, as announced_work
    "notify": Gate(turns_left=1, not_member=True, blocked_by=("notify_fired",)),
    "image_markdown": Gate(needs_reply=False),
    "filler": Gate(),
    "promise": Gate(turns_left=1, blocked_by=("promise_fired", "work_nudge_used")),
    "look": Gate(turns_left=5, blocked_by=("promise_fired", "work_nudge_used", "look_fired")),
    "meta_task": Gate(needs_reply=False, not_member=True, blocked_by=("meta_fired",)),
}


def _gate_open(kind: str, f: TurnFacts, latch: Latch) -> bool:
    g = GATES[kind]
    if g.needs_reply and not f.clean_ui:
        return False
    if (g.final and f.is_final) or (g.forced and f.forced) or (g.stop and f.stop):
        return False
    if g.turns_left and not f.turn < f.max_turns - g.turns_left:
        return False
    if g.not_member and f.member:
        return False
    return not any(getattr(latch, a) for a in g.blocked_by)


def _is_valid_final(clean_ui: str) -> bool:
    return "```" in clean_ui or bool(_VALID_FINAL_RE.search(clean_ui.upper()))


def _req_str(f: TurnFacts) -> str:
    return str(f.request or "")


# --- the seven steers, in order ----------------------------------------------------------------------------

def _steer_announced_work(f: TurnFacts, latch: Latch) -> Optional[Proposal]:
    A = _A()
    tools_ran = bool(A._count_real_tools_safe(list(f.tool_rows_request)))
    whole = bool(f.clean_ui) and A._announced_work_without_acting(f.clean_ui, request=_req_str(f))
    tail = (not whole and not tools_ran and bool(f.clean_ui)
            and A._ends_on_announced_work(f.clean_ui, request=_req_str(f)))
    if not _gate_open("announced_work", f, latch) or not (whole or tail):
        return None
    log = (("the reply answers, then ends by announcing work it did not do — one "
            if tail else "the reply ends by announcing work it did not do — one ")
           + "continuation with the do-it-or-answer directive (reply shape"
           f"{', tools ran' if tools_ran else ', no tool ran'})")
    carry = None
    if tail:
        tail_s = A._announced_tail(f.clean_ui, request=_req_str(f))
        kept = A._answer_without_tail((f.ui_content or "").replace("\r", ""), tail_s)
        if kept:
            carry = kept
            text = A._TRAILING_ANNOUNCED_DIRECTIVE % repr(tail_s[:160])
        else:
            text = A._TRAILING_ANNOUNCED_STANDALONE % repr(tail_s[:160])
    else:
        text = A._ANNOUNCED_WORK_DIRECTIVE
    return Proposal("announced_work", text, carry=carry, log_title="Turn Budget", log_text=log)


def _steer_notify(f: TurnFacts, latch: Latch) -> Optional[Proposal]:
    A = _A()
    if not _gate_open("notify", f, latch) or "notify_operator" in f.called_names_request:
        return None
    if A._launched_background_jobs(list(f.tool_rows_request)) or not A._user_asked_for_notification(f.request):
        return None
    return Proposal("notify", NOTIFY_STEER_TEXT, log_title="Notify Guard",
                    log_text="Turn ending without the notification the user explicitly asked for — steering to "
                             "notify_operator (once).")


def _steer_image_markdown(f: TurnFacts, latch: Latch) -> Optional[Proposal]:
    A = _A()
    if not _gate_open("image_markdown", f, latch):
        return None
    if not _IMG_MD_RE.search(f.clean_ui) or any(t in f.called_names_request for t in IMAGE_CAPABLE_TOOLS):
        return None
    if _is_valid_final(f.clean_ui):
        return None
    # §4XP P7 (proposal 3): the alert's once-check scanned the WHOLE conversation, so a steer sent in an earlier
    # request silenced a real one now. Earlier requests' alerts are dropped (they are steer text, not evidence);
    # this request's stay, so it still fires once per request.
    rows = list(f.messages)
    req_i = max((i for i, m in enumerate(rows) if isinstance(m, dict) and m.get("role") == "user"
                 and m.get("_request")), default=-1)
    rows = [m for i, m in enumerate(rows) if i > req_i or not (
        isinstance(m, dict) and m.get("role") == "user"
        and A._msg_text(m).startswith(A._UNBACKED_IMAGE_ALERT_HEAD))]
    alert = A._image_markdown_alert(f.clean_ui, rows, None if f.member else f.sandbox_dir)
    if not alert:
        return None
    return Proposal("image_markdown", alert, log_title="Agent Parser",
                    log_text="Caught image markdown without tool call.")


def _steer_filler(f: TurnFacts, latch: Latch) -> Optional[Proposal]:
    A = _A()
    if not _gate_open("filler", f, latch):
        return None
    names = list(f.available_tools)
    if f.member:
        names = [t for t in names if t in A._MEMBER_ALLOWED_TOOLS]
    promised = A._filler_promised_tool(f.clean_ui, names)
    rows = [m for m in f.messages if isinstance(m, dict)]
    req_i = max((i for i, m in enumerate(rows) if m.get("role") == "user" and m.get("_request")), default=-1)
    nudged = any(str(m.get("content") or "").startswith(A._FILLER_ALERT_HEAD)
                 for m in rows[req_i + 1:] if m.get("role") == "user")
    if not promised or f.tool_rows_request or nudged:
        return None
    if _is_valid_final(f.clean_ui) or len(f.clean_ui.split()) >= 100:
        return None
    return Proposal("filler", A.model_wording(f"{A._FILLER_ALERT_HEAD} `{promised}{FILLER_STEER_TAIL}"),
                    log_title="Agent Parser", log_text=f"Caught conversational filler without XML ({promised}).")


def _steer_promise(f: TurnFacts, latch: Latch) -> Optional[Proposal]:
    A = _A()
    if not _gate_open("promise", f, latch) or not f.tool_rows_request:
        return None
    if A._awaits_new_message_confirm(list(f.tool_rows_request)):
        return None
    last = A._ends_with_action_promise(f.clean_ui)
    if not last:
        return None
    return Proposal("promise", A._promise_alert_text(last, list(f.tool_rows_request), task_turn=f.task_turn),
                    log_title="Pending-Promise Guard",
                    log_text=f"Final reply ends promising an action ({last[:80]!r}) — steering to act-or-admit (once).")


def _look_ready(f: TurnFacts, latch: Latch):
    """The look steer's part ON THE EVENT LOOP, as the turn loop did it: its gates, the time left, the tools, and the
    two sandbox roots — resolved here, not in the worker thread (P3 review: the scoped root reads the shared
    current project, which a concurrent request may switch while a thread waits). (scoped, root) or None; an
    exception skips the steer, as the loop's own try."""
    A = _A()
    if not _gate_open("look", f, latch) or not f.tool_rows_request or f.task_turn:
        return None
    try:
        left = f.look_time_left() if f.look_time_left is not None else None
        time_ok = left is None or left >= LOOK_STEER_MIN_S
        av = set(f.available_tools)
        if f.member:
            av &= set(A._MEMBER_ALLOWED_TOOLS)
        if not (time_ok and LOOK_TOOLS <= av and f.look_roots is not None):
            return None
        return tuple(f.look_roots())
    except Exception:  # noqa: BLE001 — advice never breaks a reply (as the loop's own block)
        import logging
        logging.getLogger(__name__).debug("look steer skipped", exc_info=True)
        return None


def _look_draw(f: TurnFacts, roots) -> Optional[Proposal]:
    """The look steer's file reading — the part the turn loop ran in `asyncio.to_thread`."""
    A = _A()
    try:
        from .project_turns import LOOK_STEER, unlooked_drawing
        drawn = unlooked_drawing(list(f.tool_rows_request), roots[0], roots[1])
        text = LOOK_STEER.format(file=drawn) if drawn else ""
    except Exception:  # noqa: BLE001 — advice never breaks a reply (as the loop's own block)
        import logging
        logging.getLogger(__name__).debug("look steer skipped", exc_info=True)
        return None
    if not (drawn and text):
        return None
    return Proposal("look", A.model_wording(text), log_title="Look Steer", log_level="INFO",
                    log_icon=Icons.VERIFIER_LAB,
                    log_text=f"'{drawn}' draws and the turn never looked — asking for one look before the final "
                             f"reply (once)", detail={"file": drawn})


def _steer_look(f: TurnFacts, latch: Latch) -> Optional[Proposal]:
    roots = _look_ready(f, latch)
    return None if roots is None else _look_draw(f, roots)


def _steer_meta_task(f: TurnFacts, latch: Latch) -> Optional[Proposal]:
    A = _A()
    intent = A._has_meta_task_directive(f.request.lower())   # BEFORE the gate, as the loop (same exceptions)
    if not _gate_open("meta_task", f, latch) or f.suppress_meta or not intent:
        return None
    called = any(t in f.called_names_request for t in META_RECORD_TOOLS + META_READ_TOOLS)
    available = any(t in f.available_tools for t in META_RECORD_TOOLS)
    if called or not available or not f.turn < META_TASK_MAX_TURN:
        return None
    clause = META_RULE_CLAUSE if (f.owner_request and not f.public_reply) else ""
    return Proposal("meta_task", meta_task_text(clause), keep_draft=False, log_title="Checklist Nudge",
                    log_text="Enforcing meta-task compliance", log_level="INFO", log_icon=Icons.SHIELD)


STEERS = {
    "announced_work": _steer_announced_work, "notify": _steer_notify, "image_markdown": _steer_image_markdown,
    "filler": _steer_filler, "promise": _steer_promise, "look": _steer_look, "meta_task": _steer_meta_task,
}


OFF_LOOP = frozenset({"look"})   # reads files: run in a worker thread, as the loop's `asyncio.to_thread`


async def arbitrate(facts: TurnFacts, latch: Latch, stage: Tuple[str, ...] = STAGE_REPLY) -> Optional[Proposal]:
    """The first proposal in `FINAL_STEER_KINDS` order among `stage`'s kinds, or None. Pure: it does not mark the
    latch (the caller applies the proposal and calls `latch.mark(kind)`)."""
    for kind in FINAL_STEER_KINDS:
        if kind in stage:
            if kind in OFF_LOOP and STEERS[kind] is _steer_look:
                # gates, time, tools and roots on the loop; only the file reading in a worker thread — as the loop
                roots = _look_ready(facts, latch)
                if roots is None:
                    continue
                p = await asyncio.to_thread(_look_draw, facts, roots)
            elif kind in OFF_LOOP:
                p = await asyncio.to_thread(STEERS[kind], facts, latch)   # a replaced steer (tests)
            else:
                p = STEERS[kind](facts, latch)
            if p is not None:
                return p
    return None
