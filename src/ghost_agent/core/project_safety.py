"""Safety rails for long-term projects.

Four concerns live here:
  1. Budget enforcement (runtime + tool-call caps on top of the
     step-count cap already implemented in ``project_advancer``).
  2. Human-gate postconditions — since §4UK (no confirmations) a
     ``HUMAN_GATE:`` line is a note: never a park, never graded as text
     (``is_human_gate_text``).
  3. Contradiction detection — when a new artifact for a task disagrees
     with a DONE sibling's result, the advancer records a
     ``contradiction_detected`` project event (§4NN: the separate
     belief-versioning ledger was removed).
  4. Suggestion heuristics — decide whether to *suggest* (never
     auto-promote) a free-chat session into a project.

Every helper is pure (no I/O beyond the explicit store it is passed),
which keeps the rails independently testable and lets the scheduler
decide whether to wire them in.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger("GhostAgent")


# ------------------------------------------------------------------ budgets

@dataclass
class BudgetDecision:
    allowed: bool
    reason: str
    remaining: Dict[str, Any]


def check_budget(proj_metadata: Dict[str, Any]) -> BudgetDecision:
    """Evaluate whether a project has any remaining budget across all
    configured knobs.

    Configurable keys (all optional):
      - ``steps_cap`` / ``steps_used``      — per-tick step counter.
      - ``runtime_cap_seconds`` / ``runtime_used_seconds`` — cumulative
        wall-clock spent inside autoadvance ticks.
      - ``tool_call_cap`` / ``tool_call_used`` — total tool invocations.

    Missing knobs are treated as unbounded. A DENY from any single
    dimension is enough to block the tick — we deliberately avoid
    "most restrictive wins" fallbacks so a forgotten knob can't
    silently re-enable spend.
    """
    meta = proj_metadata or {}
    remaining: Dict[str, Any] = {}

    for used_key, cap_key, label in [
        ("steps_used", "steps_cap", "steps"),
        ("runtime_used_seconds", "runtime_cap_seconds", "runtime"),
        ("tool_call_used", "tool_call_cap", "tool_calls"),
    ]:
        cap = meta.get(cap_key)
        if cap is None:
            continue
        used = float(meta.get(used_key, 0) or 0)
        if used >= float(cap):
            return BudgetDecision(
                allowed=False,
                reason=f"{label} budget exhausted ({used}/{cap})",
                remaining={"kind": label, "used": used, "cap": cap},
            )
        remaining[label] = {"used": used, "cap": cap}

    return BudgetDecision(True, "within budget", remaining)


def record_runtime(
    store, project_id: str, seconds: float,
    tool_calls: int = 0,
) -> None:
    """Merge a tick's runtime + tool-call usage into the project metadata."""
    if store is None or seconds < 0 or tool_calls < 0:
        return
    proj = store.get_project(project_id)
    if not proj:
        return
    if callable(getattr(store, "_atomic_metadata_update", None)):
        # counters in ONE atomic read-modify-write (§4LZ C2: two 10 s + 5 s
        # ticks left runtime 5.0 — the budget caps undercounted)
        def _add(meta):
            meta["runtime_used_seconds"] = float(meta.get("runtime_used_seconds", 0) or 0) + float(seconds)
            if tool_calls:
                meta["tool_call_used"] = int(meta.get("tool_call_used", 0) or 0) + int(tool_calls)
            return meta
        store._atomic_metadata_update(project_id, _add)
        return
    meta = dict(proj.get("metadata") or {})
    meta["runtime_used_seconds"] = float(
        meta.get("runtime_used_seconds", 0) or 0
    ) + float(seconds)
    if tool_calls:
        meta["tool_call_used"] = int(
            meta.get("tool_call_used", 0) or 0
        ) + int(tool_calls)
    store.update_project(project_id, metadata=meta)


# ------------------------------------------------------------------ human gates

HUMAN_GATE_PREFIX = "HUMAN_GATE:"

#: §4UK (operator 11-12: "i want all confirmations, everywhere to be removed. i don't wanna be asked for
#: anything. that's why everything is sandboxed"): a HUMAN_GATE postcondition no longer parks a task for the
#: owner's approval (`enforce_human_gate` is gone) — it is a note, never graded as text, and the task closes
#: like any other.


def is_human_gate_text(pc: Any) -> bool:
    """The postcondition is a ``HUMAN_GATE:`` line (kept out of text grading whether or not gates park)."""
    return str(pc or "").strip().upper().startswith(HUMAN_GATE_PREFIX)


# ------------------------------------------------------------------ contradictions

_CONFLICT_MARKERS = [
    ("true", "false"),
    ("yes", "no"),
    ("supported", "not supported"),
    ("confirmed", "denied"),
    ("succeeded", "failed"),
    ("safe", "unsafe"),
    ("compatible", "incompatible"),
]


def _marker_re(marker: str):
    # Word-bounded so a marker never fires from inside a larger word —
    # "unsafe" must not read as "safe", "nothing" as "no".
    return re.compile(rf"(?<![a-z0-9]){re.escape(marker)}(?![a-z0-9])")


_COMPILED_MARKERS = [
    (a, b, _marker_re(a), _marker_re(b)) for a, b in _CONFLICT_MARKERS
]


def detect_contradiction(new_summary: str, prior_summary: str) -> Optional[str]:
    """Lightweight textual check: does a new result contradict a prior
    result on the same underlying claim?

    Heuristic only — it catches obvious flips like "confirmed" vs
    "denied". For nuanced disagreement we'd need an LLM judge, and the
    caller can upgrade to one by wrapping this function.
    """
    if not new_summary or not prior_summary:
        return None
    ns = str(new_summary).lower()
    ps = str(prior_summary).lower()
    for a, b, a_re, b_re in _COMPILED_MARKERS:
        # The negated/longer marker claims its text first: "supported"
        # only counts where it is NOT part of "not supported", so two
        # summaries that both negate are agreement, not contradiction.
        new_b = bool(b_re.search(ns))
        prior_b = bool(b_re.search(ps))
        new_a = bool(a_re.search(b_re.sub(" ", ns)))
        prior_a = bool(a_re.search(b_re.sub(" ", ps)))
        if new_a and prior_b:
            return f"new says '{a}', prior says '{b}'"
        if new_b and prior_a:
            return f"new says '{b}', prior says '{a}'"
    return None


