"""Async-critic mode (GHOST_CRITIC_ASYNC=1).

As of 2026-07-07 (#18) async mode AWAITS the verdict at loop-exit for a bounded
budget and REPAIRS a REFUTED answer in-loop — instead of shipping it with only a next-turn
note. With the LLM judge off (production, §4OW) the verdict is the mechanical
checks' and the budget is GHOST_MECHANICAL_REPAIR_BUDGET (default 15s, §4OX);
the integration tests below feed it with a request's own word limit
(tests/live_verdicts.py). On timeout (or budget 0) it falls back to the old behaviour: ship, then
the late verdict (a) scrubs the turn's lessons and (b) queues a correction
surfaced at the top of the NEXT turn.

These tests cover the knobs, the in-loop repair, the disabled-repair defer
path, the late-verdict recorder, and the next-turn surfacing.
"""

import asyncio
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from ghost_agent.core.agent import GhostAgent, GhostContext
from ghost_agent.core.verifier import VerifyResult, VerifyVerdict
from tests.live_verdicts import CAP, live_verifier, record_verdicts


# --------------------------------------------------------------------------
# Fixtures / helpers (mirror test_verifier_auto_repair's harness)
# --------------------------------------------------------------------------


@pytest.fixture
def agent():
    ctx = MagicMock(spec=GhostContext)
    ctx.args = MagicMock()
    ctx.args.temperature = 0.7
    ctx.args.max_context = 8000
    ctx.args.smart_memory = 0.0
    ctx.args.model = "Qwen-Test"
    ctx.llm_client = MagicMock()
    ctx.profile_memory = MagicMock()
    ctx.profile_memory.get_context_string.return_value = ""
    ctx.memory_system = MagicMock()
    ctx.memory_system.search = MagicMock(return_value="")
    ctx.cached_sandbox_state = None
    ctx.sandbox_dir = "/tmp/sandbox"
    ctx.verifier = None
    return GhostAgent(ctx)


def _verdict(v, conf=0.95, issues=None, reasoning="reason"):
    return VerifyResult(verdict=v, confidence=conf, reasoning=reasoning, issues=issues or [])


def _tool_call(name="execute", args='{"content": "print(40+2)"}', tid="t1"):
    return {"choices": [{"message": {"content": "working", "tool_calls": [
        {"id": tid, "function": {"name": name, "arguments": args}}]}}]}


def _final(text):
    return {"choices": [{"message": {"content": text, "tool_calls": []}}]}


async def _run(agent, user, llm_side_effects, history=()):
    agent.context.llm_client.chat_completion = AsyncMock(side_effect=list(llm_side_effects))
    body = {"messages": [*history, {"role": "user", "content": user}], "model": "Qwen-Test"}
    with patch("ghost_agent.core.agent.pretty_log"):
        result, _, _ = await agent.handle_chat(body, background_tasks=MagicMock())
    return result


# --------------------------------------------------------------------------
# Knobs
# --------------------------------------------------------------------------

def test_async_flag_off_by_default(agent, monkeypatch):
    monkeypatch.delenv("GHOST_CRITIC_ASYNC", raising=False)
    assert agent._critic_async_enabled() is False


def test_async_flag_on(agent, monkeypatch):
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    assert agent._critic_async_enabled() is True


def test_async_forces_pure_async_gate(agent, monkeypatch):
    # Even a positive explicit gate budget is overridden to 0 in async mode.
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    monkeypatch.setenv("GHOST_CRITIC_GATE_TIMEOUT", "30")
    assert agent._critic_gate_timeout() == 0.0


# --------------------------------------------------------------------------
# _record_late_verdict
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Late-verdict → trajectory-corpus backfill (the skills-auto producer fix:
# in async mode the verdict lands after the trajectory was recorded
# UNKNOWN, so without this the corpus NEVER contains a passed-with-tools
# chat turn and graduation has zero input — 2058 UNKNOWN / 0 eligible in
# production on 2026-07-05)
# --------------------------------------------------------------------------

def _traj(tid="t1", outcome="unknown"):
    from ghost_agent.distill.schema import Trajectory
    return Trajectory(id=tid, user_request="do the thing",
                      final_response="done", outcome=outcome)


def _wire_corpus(agent, traj):
    """Attach a mock collector + the correction cache holding `traj`."""
    from collections import OrderedDict
    collector = MagicMock()
    # EXPLICIT: a bare MagicMock answers `has_human_label` with a truthy
    # Mock, which the human-authority guard (`_human_label_locked`) reads as
    # "a human already labelled this" and withholds the whole late verdict —
    # silently blinding the very corpus write these tests pin. State the
    # intent instead of inheriting whatever Mock returns.
    collector.has_human_label.return_value = False
    agent.context.trajectory_collector = collector
    agent.context._recent_trajectories_for_correction = OrderedDict(
        [("fp", traj)] if traj is not None else [])
    return collector


def _run_sync(agent, verdict, tid="t1"):
    """Drive _record_late_verdict with spawn_task executing inline so the
    sidecar write can be asserted synchronously."""
    with patch("ghost_agent.core.agent.pretty_log"), \
         patch("ghost_agent.core.agent._glog.spawn_task",
               new=lambda coro: asyncio.run(coro)):
        agent._record_late_verdict(verdict, trajectory_id=tid)


def test_late_confirmed_backfills_passed_outcome(agent, monkeypatch):
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    traj = _traj()
    collector = _wire_corpus(agent, traj)
    _run_sync(agent, _verdict(VerifyVerdict.CONFIRMED, conf=0.95))
    collector.update_outcome.assert_called_once_with(
        "t1", "passed", reason="", source="verifier_late",
        # 2026-08-13 (§4BF R1): machine verdicts yield to a standing
        # human_feedback record at the writer.
        yield_to_human=True)
    assert traj.outcome == "passed"   # in-process cache updated too


def test_late_confirmed_never_upgrades_failed(agent, monkeypatch):
    # A shape-heuristic / structural FAILED must not be upgraded by a
    # late text CONFIRMED — mirrors resolve_turn_outcome's priorities.
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    traj = _traj(outcome="failed")
    collector = _wire_corpus(agent, traj)
    _run_sync(agent, _verdict(VerifyVerdict.CONFIRMED, conf=0.95))
    collector.update_outcome.assert_not_called()
    assert traj.outcome == "failed"


def test_late_confirmed_cache_miss_skips_promotion(agent, monkeypatch):
    # Can't prove the recorded outcome was UNKNOWN → conservative skip.
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    collector = _wire_corpus(agent, None)
    _run_sync(agent, _verdict(VerifyVerdict.CONFIRMED, conf=0.95))
    collector.update_outcome.assert_not_called()


def test_late_refuted_backfills_failed_even_on_cache_miss(agent, monkeypatch):
    # Failure direction is fail-safe: lands regardless of cache state,
    # so the Reflector / PRM get their negative.
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    collector = _wire_corpus(agent, None)
    _run_sync(agent, _verdict(VerifyVerdict.REFUTED, conf=0.9, issues=["wrong"]))
    collector.update_outcome.assert_called_once()
    args, kwargs = collector.update_outcome.call_args
    assert args == ("t1", "failed")
    assert "verifier refuted (late)" in kwargs["reason"]
    assert kwargs["source"] == "verifier_late"


def test_late_low_confidence_no_backfill(agent, monkeypatch):
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    traj = _traj()
    collector = _wire_corpus(agent, traj)
    _run_sync(agent, _verdict(VerifyVerdict.CONFIRMED, conf=0.6))
    _run_sync(agent, _verdict(VerifyVerdict.REFUTED, conf=0.5, issues=["maybe"]))
    collector.update_outcome.assert_not_called()
    assert traj.outcome == "unknown"


# --------------------------------------------------------------------------
# Integration: async mode skips the in-loop repair, ships the answer,
# and queues a correction from the post-response verdict.
# --------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_async_mode_repairs_refuted_in_loop(agent, monkeypatch):
    """IMPROVEMENTS.md #18: with a repair budget, async mode now AWAITS the
    verdict at loop-exit and REPAIRS a REFUTED answer in-loop instead
    of shipping it with only a next-turn note. The launcher's
    GHOST_CRITIC_REPAIR_BUDGET=0 does not switch this off (§4OX: it bounds
    the judge's wait, and the judge is off)."""
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    monkeypatch.setenv("GHOST_CRITIC_REPAIR_BUDGET", "0")
    monkeypatch.setenv("GHOST_MECHANICAL_REPAIR_BUDGET", "10")  # explicit, fast
    agent.available_tools["execute"] = AsyncMock(return_value="OUTPUT: 7")
    agent.context.verifier = live_verifier()

    # THREE turns now: tool call, refuted final, repaired final.
    result = await _run(agent, f"compute the answer and report it. {CAP}", [
        _tool_call(),
        _final("The answer is 7, which the run above printed."),
        _final("Corrected: the answer is 42."),
    ])

    # The repaired answer shipped; the refuted one was replaced, not appended.
    assert "42" in result
    assert "The answer is 7." not in result


async def test_async_repair_disabled_ships_the_reply(agent, monkeypatch):
    """With the repair budget at 0 (production), async mode ships the reply
    and records the late verdict off the critical path."""
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    monkeypatch.setenv("GHOST_MECHANICAL_REPAIR_BUDGET", "0")
    agent.available_tools["execute"] = AsyncMock(return_value="OUTPUT: 7")
    agent.context.verifier = live_verifier()
    verdicts = record_verdicts(monkeypatch)

    # Only two turns — no repair should be demanded.
    result = await _run(agent, f"compute the answer and report it. {CAP}", [
        _tool_call(),
        _final("The answer is 7, which the run above printed."),
    ])

    assert "The answer is 7, which the run above printed." in result
    for _ in range(50):
        await asyncio.sleep(0.01)
        if verdicts:
            break
    assert [v.verdict for _t, v in verdicts] == [VerifyVerdict.REFUTED]  # one verdict, off the critical path


@pytest.mark.asyncio
async def test_sync_mode_still_repairs(agent, monkeypatch):
    """Control: with async OFF, the same REFUTED verdict DOES trigger the
    in-loop repair (a third llm turn), proving the flag is what gates it."""
    monkeypatch.delenv("GHOST_CRITIC_ASYNC", raising=False)
    agent.available_tools["execute"] = AsyncMock(return_value="OUTPUT: 7")
    agent.context.verifier = live_verifier()

    result = await _run(agent, f"compute the answer and report it. {CAP}", [
        _tool_call(),
        _final("The answer is 7, which the run above printed."),   # refuted
        _final("Corrected: the answer is 42."),  # repaired
    ])
    assert "42" in result
    assert "The answer is 7." not in result


def test_a_late_confirm_wears_the_confirm_icon(agent, monkeypatch):
    """§4NV: fails where the "late verdict … reply already sent" line wore the
    lab icon for every verdict, so a confirm read like a refute."""
    from ghost_agent.utils.logging import Icons
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    with patch("ghost_agent.core.agent.pretty_log") as plog:
        agent._record_late_verdict(_verdict(VerifyVerdict.CONFIRMED), trajectory_id="t")
    lines = [c for c in plog.call_args_list if "late verdict" in str(c.args[1:2])]
    assert lines and lines[0].kwargs.get("icon") == Icons.OK, plog.call_args_list
