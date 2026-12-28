"""§4XP: the final-reply steers as pure functions behind one arbiter — the ONLY place they are decided.

When a generation ends with text and no tool call, the turn loop (`GhostAgent._turn_final_reply`) asks
`agent._final_reply_steer`, which builds the facts and calls `arbitrate`; the first of four checks that fires adds
its steer text and the model generates again. The spec of each — trigger, gates, latch — is
docs/reference/reliability/final_steers.html.

§5AU removed three of the seven: `notify` and `meta_task` (word lists that misread the request, and each cost a
model call) and `image_markdown` (an extra call over an image line; a link to a missing file is dropped at finalize).

Shape:
  * `TurnFacts` — everything a steer reads, built once per final reply by the turn loop.
  * `Latch` — the per-request once-flags, one object per request (the loop's `_steer_latch`, §4XP P4).
  * one `_steer_<kind>(facts, latch)` per kind → `Proposal` or None; each holds its own gates (`GATES` lists them
    as data so the gaps are visible in one place).
  * `arbitrate(facts, latch)` — tries the kinds in `FINAL_STEER_KINDS` order, returns the first proposal.
  * `merge_carried` — the reply a steer interrupted and the text that came after it, as one answer (§5AU D-4).

Helpers (`_announced_work_without_acting`, `_filler_promised_tool`, …) stay in core/agent.py and are read from it
at call time: this module is imported lazily by agent.py and never imports it at module load.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

from ..distill.outcome_heuristics import STEP_NOT_TAKEN
from ..utils.logging import Icons

FINAL_STEER_KINDS = ("announced_work", "filler", "promise", "look")

LOOK_STEER_MIN_S = 600.0                     # mirrors agent.LOOK_STEER_MIN_S (pinned equal by a test)

_VALID_FINAL_RE = re.compile(r'\b(SUCCESS|DONE|COMPLETE|ERROR)\b')
LOOK_TOOLS = frozenset({"browser", "vision_analysis", "run"})

FILLER_STEER_TAIL = ("`, but you DID NOT output the actual XML `<tool_call>` block! Do not narrate your actions. "
                     "Output the XML `<tool_call>` immediately.")


def _A():
    from . import agent
    return agent


@dataclass(frozen=True)
class TurnFacts:
    """What the steers read. Names say their REAL scope: the loop's `tools_run_this_turn` is per REQUEST
    (set once, never reset between generations)."""
    clean_ui: str
    ui_content: str
    request: Any                              # the loop's `last_user_content`, as is (may be None)
    turn: int
    max_turns: int                            # effective_max_turns
    is_final: bool
    forced: bool                              # force_final_response
    stop: bool                                # force_stop
    member: bool
    task_turn: bool
    tool_rows_request: Tuple[Any, ...]        # tools_run_this_turn (result rows, synthetic included)
    available_tools: Tuple[str, ...]          # in the agent's order (the filler match reads them in order)
    messages: Tuple[Any, ...]                 # the conversation so far (the filler latch scans it)
    # LAZY, called only when the look gate is open (as the loop): the report floor writes `note_report_floor`, and
    # the scoped sandbox lookup may create folders. look_time_left() → None (no deadline) or the seconds left above
    # the report floor; raising skips the look steer.
    look_time_left: Optional[Callable[[], Optional[float]]] = None
    look_roots: Optional[Callable[[], Tuple[Any, Any]]] = None   # (project-scoped root, sandbox root)
    joke: bool = False                        # the message this reply answers was read as a joke (§4VE register)

    def __post_init__(self):
        # SHALLOW snapshots (row dicts stay shared): the loop appends to `messages` and the tool rows as it acts —
        # the facts are the situation at the moment the arbiter was asked (r1 review M3)
        object.__setattr__(self, "messages", tuple(self.messages or ()))
        object.__setattr__(self, "tool_rows_request", tuple(self.tool_rows_request or ()))
        object.__setattr__(self, "available_tools", tuple(self.available_tools or ()))


@dataclass
class Latch:
    """Per-request once-flags. Filler latches by scanning `messages` (as today), not here."""
    work_nudge_used: bool = False             # announced_work
    promise_fired: bool = False
    look_fired: bool = False
    #: §5AU D-4: a steer carried the reply it interrupted — its last sentence when the steer called that a promise
    #: ("" = the carried text already lacks it) and how many tool rows the request had then; None = nothing carried
    carried_tail: Optional[str] = None
    carried_rows: int = 0

    def mark(self, kind: str) -> None:
        attr = _LATCH_OF.get(kind)
        if attr:
            setattr(self, attr, True)


_LATCH_OF = {"announced_work": "work_nudge_used", "promise": "promise_fired", "look": "look_fired"}


@dataclass(frozen=True)
class Proposal:
    kind: str
    text: str                                 # the user message to append (exactly)
    carry: Optional[str] = None               # the answer (or its part) carried into the final text
    carry_tail: str = ""                      # the carried text's last sentence, replaced if the step was then taken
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
    blocked_by: Tuple[str, ...] = ()          # latch attributes that block it (its own included)


GATES = {
    "announced_work": Gate(turns_left=1, blocked_by=("promise_fired", "work_nudge_used")),
    # §4XP P7 (operator 12-14): every steer is blocked on a final / forced / stopped generation (a steer there bought
    # a generation past the end the loop chose), and promise needs a turn left, as announced_work
    "filler": Gate(),
    "promise": Gate(turns_left=1, blocked_by=("promise_fired", "work_nudge_used")),
    "look": Gate(turns_left=5, blocked_by=("promise_fired", "work_nudge_used", "look_fired")),
}


def _gate_open(kind: str, f: TurnFacts, latch: Latch) -> bool:
    g = GATES[kind]
    if g.needs_reply and not f.clean_ui:
        return False
    if (g.final and f.is_final) or (g.forced and f.forced) or (g.stop and f.stop):
        return False
    if g.turns_left and not f.turn < f.max_turns - g.turns_left:
        return False
    return not any(getattr(latch, a) for a in g.blocked_by)


def _is_valid_final(clean_ui: str) -> bool:
    return "```" in clean_ui or bool(_VALID_FINAL_RE.search(clean_ui.upper()))


def _req_str(f: TurnFacts) -> str:
    return str(f.request or "")


def _tool_names(f: TurnFacts) -> list:
    """The tools this requester has (a member's are filtered), in the agent's order."""
    allowed = _A()._MEMBER_ALLOWED_TOOLS
    return [t for t in f.available_tools if not f.member or t in allowed]


# --- the four steers, in order ----------------------------------------------------------------------------

def _steer_announced_work(f: TurnFacts, latch: Latch) -> Optional[Proposal]:
    A = _A()
    tools_ran = bool(A._count_real_tools_safe(list(f.tool_rows_request)))
    whole = bool(f.clean_ui) and A._announced_work_without_acting(f.clean_ui, request=_req_str(f))
    # §5AX: an answer to a joke may close on a playful "I'll save the questions for…" (req 542da5df). Only the tail:
    # a reply that is nothing but an announcement leaves the owner without an answer, joking or not. A tail that
    # names a tool is a promise: left alone it would go to `filler`, which does not keep the answer.
    playful = f.joke and not A._filler_promised_tool(f.clean_ui, _tool_names(f))
    tail = (not whole and not tools_ran and not playful and bool(f.clean_ui)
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


def _steer_filler(f: TurnFacts, latch: Latch) -> Optional[Proposal]:
    A = _A()
    if not _gate_open("filler", f, latch):
        return None
    promised = A._filler_promised_tool(f.clean_ui, _tool_names(f))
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
    # §5AU D-4: the reply is carried whole — it used to live only in the conversation, and a short second reply
    # ("I did not run it.") reached the owner in place of the answer
    kept = (f.ui_content or "").replace("\r", "").strip()
    return Proposal("promise", A._promise_alert_text(last, list(f.tool_rows_request), task_turn=f.task_turn),
                    carry=kept, carry_tail=last,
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


STEERS = {"announced_work": _steer_announced_work, "filler": _steer_filler, "promise": _steer_promise,
          "look": _steer_look}


OFF_LOOP = frozenset({"look"})   # reads files: run in a worker thread, as the loop's `asyncio.to_thread`


async def arbitrate(facts: TurnFacts, latch: Latch) -> Optional[Proposal]:
    """The first proposal in `FINAL_STEER_KINDS` order, or None. Pure: it does not mark the latch (the caller applies
    the proposal and calls `latch.mark(kind)`)."""
    for kind in FINAL_STEER_KINDS:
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


# --- one answer out of the carried reply and the next one (§5AU D-4) ----------------------------------------

#: what the promise steer asks for when the reply was complete as it stood; harmless words if they ever show
NOTHING_TO_ADD = "Nothing to add."


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[*_`]+", "", str(text or "").lower()).split()).rstrip(".!?:; ")


def _sentences(text: str) -> list:
    out = [_norm(x) for x in re.split(r"(?<=[.!?:;])\s+|\n+", str(text or ""))]
    return [x for x in out if x]


def merge_carried(final_text: str, carried: str, tail: str, reply: str, acted: bool, stopped: bool = False) -> str:
    """The text the owner gets when ``reply`` follows a reply a steer interrupted — the ONE rule, for a streaming client
    too (a generation after a steer is never streamed raw, `_turn_generation`). ``final_text`` is the text so far (it
    holds ``carried``), ``tail`` the carried text's promise.

    A tool ran since the promise (``acted``): the new reply is the answer and the draft goes — it was written before the work ("the
    test fails", "I have not run it yet"). No tool ran: the draft stays whole and only what the reply adds follows it.
    ``stopped``: ``reply`` is the system's own note, no answer came — it follows the draft, whose promise goes."""
    final_text, reply = str(final_text or ""), str(reply or "").replace("\r", "").strip()
    at = final_text.rfind(carried) if carried else -1
    if at < 0:
        return "\n\n".join(x for x in (final_text.rstrip(), reply) if x)
    if _norm(reply) == _norm(NOTHING_TO_ADD):
        reply = ""
    before, between = final_text[:at].rstrip(), final_text[at + len(carried):].strip()
    rest = _A()._answer_without_tail(carried, tail) if tail else carried
    if tail and not rest and carried.strip("` \n") != tail:
        rest = carried                        # the promise is not at its end: nothing is cut
    if stopped:
        return "\n\n".join(x for x in (before, rest, between, reply) if x)
    if not reply:
        return "\n\n".join(x for x in (before, (rest or carried) if acted else carried, between) if x)
    again = _A()._ends_with_action_promise(reply)
    only_again = bool(tail and again and not _A()._answer_without_tail(reply, again))
    if acted and only_again:                  # §5AU R3D-2: it only promises again — the draft is the only answer there is
        return "\n\n".join(x for x in (before, carried, between, STEP_NOT_TAKEN) if x)
    if acted and tail:                        # (`announced_work` carries an answer without its tail: that one stays)
        return "\n\n".join(x for x in (before, between, reply) if x)
    if only_again:
        reply = STEP_NOT_TAKEN                # the second reply only promises again: say what is true
    said = set(_sentences(carried))
    if rest and set(_sentences(rest)) <= set(_sentences(reply)):
        return "\n\n".join(x for x in (before, between, reply) if x)
    paras = [reply] if "```" in reply else re.split(r"\n\s*\n", reply)
    fresh = [p for p in paras if _sentences(p) and not set(_sentences(p)) <= said]
    new = [reply] if len(fresh) == len(paras) else fresh
    kept = carried if rest else ("" if new else carried)
    return "\n\n".join(x for x in (before, kept, between, *new) if x)
