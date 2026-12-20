"""Trajectory schema.

The shape captured here is deliberately richer than the eval harness's
TaskResult — eval cares about outcome-only summaries, while distill
needs the full trace (system prompt, plan, every tool call) so a later
SFT pipeline can train on the actual decision sequence.

Kept as plain dataclasses (no pydantic) so (a) it's a zero-cost
dependency in tests and (b) the JSONL format is just
`json.dumps(asdict(traj))` — easy to diff, easy to migrate.
"""

from __future__ import annotations

import datetime
import enum
import json
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


class Outcome(str, enum.Enum):
    """Final label for a trajectory.

    Pass/fail come from the validator when available. `UNKNOWN` is
    legitimate for real user turns where no automated verifier applies
    — those trajectories still count for analysis (tool-selection
    patterns, embedding clustering) even if they can't feed RL.
    """

    PASSED = "passed"
    FAILED = "failed"
    UNKNOWN = "unknown"

    def __format__(self, spec):  # the value, on every Python (3.12+ printed "Outcome.X" in an f-string)
        return str.__format__(self.value, spec)


@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    result: str = ""
    error: str = ""
    duration_s: float = 0.0
    #: §4LH: the untruncated result, in memory only — never serialized into
    #: the row; ``TrajectoryCollector.append_full_results`` writes it beside.
    full_result: str = field(default="", repr=False, compare=False)


@dataclass
class Trajectory:
    """One turn's worth of agent activity.

    Fields are ordered by write-time: metadata first, then prompt, then
    tool sequence, then outcome. That's the order a reader naturally
    scans and also keeps `final_response` last in the JSONL line so
    `tail` is useful for debugging.
    """

    # --- Metadata ---
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = field(default_factory=lambda: datetime.datetime.utcnow().isoformat() + "Z")
    session_id: str = ""             # groups turns from the same conversation
    task_kind: str = "user_request"  # user_request | challenge_template | self_play | reflection | bench (§4BF) | probe (§4FB: a diagnostic that must never teach)
    cluster: Optional[str] = None
    tier: Optional[str] = None
    model: str = ""
    temperature: float = 0.0
    # Integer sample index when this trajectory is part of an N-sample
    # self-consistency batch; None for one-shot turns.
    sample_index: Optional[int] = None
    # Shared identifier across all samples in a self-consistency batch;
    # lets downstream tooling group them without re-deriving from ids.
    batch_id: Optional[str] = None

    # --- Prompt / request ---
    system_prompt: str = ""
    user_request: str = ""
    planning_output: Optional[str] = None

    # --- Execution trace ---
    tool_calls: List[ToolCall] = field(default_factory=list)
    n_steps: int = 0

    # --- Cost ---
    tokens_in: int = 0
    tokens_out: int = 0
    duration_s: float = 0.0

    # --- Outcome ---
    outcome: str = Outcome.UNKNOWN.value  # stored as string for JSON friendliness
    failure_reason: str = ""
    validator_signal: Dict[str, Any] = field(default_factory=dict)

    # --- Final response (last so `tail` is readable) ---
    final_response: str = ""

    # Free-form; stays out of the core schema.
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for tc in d.get("tool_calls") or []:
            tc.pop("full_result", None)      # §4LH: never part of the row
        return d

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=False, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Trajectory":
        # Filter unknown keys on BOTH the tool calls and the trajectory, so a
        # record written by a NEWER schema (an added field) isn't rejected by
        # a bare `**` TypeError — which iter_trajectories silently swallows as
        # "schema drift → skip", dropping EVERY such record from the training
        # corpus on any version skew / rollback.
        _tc_fields = ToolCall.__dataclass_fields__
        tc_list = [
            t if isinstance(t, ToolCall)
            else ToolCall(**{k: v for k, v in t.items() if k in _tc_fields})
            for t in (d.get("tool_calls") or [])
            if isinstance(t, (ToolCall, dict))
        ]
        known = {k: v for k, v in d.items()
                 if k in cls.__dataclass_fields__ and k != "tool_calls"}
        # A record with NO recognized fields is genuinely malformed (not mere
        # schema drift) — raise so iter_trajectories skips it, rather than
        # materializing a hollow all-default Trajectory. A drift record still
        # carries its real fields alongside the unknown one, so `known` is
        # non-empty and it loads (with the extra field dropped).
        if not known and not tc_list:
            raise ValueError("trajectory record has no recognized fields")
        return cls(tool_calls=tc_list, **known)
