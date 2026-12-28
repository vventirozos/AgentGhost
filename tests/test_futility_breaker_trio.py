"""Struggle-mitigation trio (2026-07-18, xrick coding-session postmortem).

Request 5b9fcc8f rewrote extract_data.py 5x and reran it 5x (every run
exit 0, goal counts never met), failed FOUR consecutive repairs of the
same `if c == '\\':` unterminated-string bug, and finally died when an
n-gram thinking kill landed ON turn 40 — the grounding retry had no next
iteration and working narration shipped as the "answer".

Covers:
  * edit-run futility breaker (3 writes + 2 runs of one script → one
    strategy-shift steer per request)
  * error-keyed fix recipes on the write-time syntax gate
  * turn-budget exhaustion banner (for/else on the turn loop)
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

import ast
import inspect
import json

import pytest
from unittest.mock import AsyncMock, MagicMock

from ghost_agent.core.agent import GhostAgent, TurnState
from ghost_agent.core.strikes import StrikeLedger


def _make_agent(tools):
    ctx = MagicMock()
    ctx.llm_client.chat_completion = AsyncMock()
    ctx.args.smart_memory = 0.0
    agent = GhostAgent(ctx)
    agent.available_tools = tools
    agent.disabled_tools = set()
    agent.context.current_project_id = None
    agent.context._script_iter = {}
    return agent


def _ts(tool_calls):
    fields = dict(
        _constraint_steer_pending=None, _proj_task_closed_this_req=False,
        _request_sys3_fired_once=False, _request_sys3_prev_justification="",
        consecutive_parse_errors=0,        execution_failure_count=0, final_ai_content="", fname="",
        force_final_response=False, force_stop=False, forget_was_called=False,
        last_was_failure=True, preflight_blocks_this_request=0,
        request_sandbox_state="", transient_failure_count=0,
        tool_calls=tool_calls,
        msg={"role": "assistant", "content": ""}, ui_content="",
        parse_failure_reason="", model="test-model",
        last_user_content="fix the extractor", char_budget=4000,
        strikes=StrikeLedger(),
        _user_batch_intent=None, _request_constraints=[],
        repeated_action_steered=set(), messages=[], seen_tools=set(),
        executed_idempotent=set(), raw_tools_called=set(), tool_usage={},
        tools_run_this_turn=[], request_state=MagicMock(),
    )
    return TurnState(**fields)


def _write_call(cid, path):
    return {"id": cid, "type": "function",
            "function": {"name": "file_system",
                         "arguments": json.dumps(
                             {"operation": "write", "path": path,
                              "content": "print(1)"})}}


def _run_call(cid, path):
    return {"id": cid, "type": "function",
            "function": {"name": "execute",
                         "arguments": json.dumps(
                             {"command": f"python3 {path}"})}}


def _steers(ts):
    return [m for m in ts.messages
            if m.get("role") == "user"
            and "SYSTEM ALERT (futility breaker)" in str(m.get("content"))]


# ── futility breaker: REMOVED (§4UY C5) ──────────────────────────────
# An old-model compensation: its one live firing since 11-12 was false (an owner build booked every write part
# as a rewrite and `node --check` as a rerun, and was told to shrink a web app to "one record/sprite/tile").
# The pin: the founding cycle (3 writes + 2 runs of one script, exit 0) and far past it draw NO steer.

@pytest.mark.asyncio
async def test_the_write_run_cycle_draws_no_futility_steer():
    async def fs(**kw):
        return "SUCCESS: wrote"

    async def ex(**kw):
        return "EXIT CODE: 0\nran fine"

    agent = _make_agent({"file_system": fs, "execute": ex})
    for i in range(6):
        for calls in ([_write_call(f"w{i}", "extract_data.py")], [_run_call(f"r{i}", "extract_data.py")]):
            ts = _ts(calls)
            await agent._dispatch_and_process_tool_batch(ts)
            assert _steers(ts) == []
            assert not any("futility" in str(m.get("content")).lower() for m in ts.messages if m.get("role") == "user")
    # the counters the §4RA earn / §4RB stuck reading use are still kept
    assert agent.context._script_iter["extract_data.py"]["writes"] == 6
    assert agent.context._script_iter["extract_data.py"]["runs"] == 6


# ── syntax-gate recipes ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_backslash_trap_gets_recipe(tmp_path):
    from ghost_agent.tools.file_system import _syntax_feedback
    bad = tmp_path / "parser.py"
    bad.write_text("def f(text, i):\n    if text[i] == '\\':\n        return 1\n")
    out = await _syntax_feedback(bad, "parser.py")
    assert "SYNTAX CHECK FAILED" in out
    assert "RECIPE:" in out
    assert "chr(92)" in out


@pytest.mark.asyncio
async def test_clean_file_no_feedback(tmp_path):
    from ghost_agent.tools.file_system import _syntax_feedback
    ok = tmp_path / "fine.py"
    ok.write_text("def f():\n    return 1\n")
    assert await _syntax_feedback(ok, "fine.py") == ""


@pytest.mark.asyncio
async def test_unrelated_syntax_error_gets_no_recipe(tmp_path):
    from ghost_agent.tools.file_system import _syntax_feedback
    bad = tmp_path / "b.py"
    bad.write_text("def f(:\n    pass\n")
    out = await _syntax_feedback(bad, "b.py")
    assert "SYNTAX CHECK FAILED" in out
    assert "RECIPE:" not in out


# ── turn-budget exhaustion banner ────────────────────────────────────

def test_turn_loop_has_else_clause_with_banner():
    import ghost_agent.core.agent as agent_mod
    src = inspect.getsource(agent_mod)
    tree = ast.parse(src)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):      # §4OG-1 (k): the loop is a `while` (the budget can extend once)
            # ast.unparse, not get_source_segment: the latter re-splits the
            # whole 28k-line module on every call (53 s for this one pin)
            it = ast.unparse(node.iter if isinstance(node, ast.For) else node.test)
            if "effective_max_turns" in it:
                assert node.orelse, "turn loop lost its else clause"
                # §4IC: the banner text moved into `budget_exhausted_note`;
                # the else clause must route through it, and the helper
                # must still say what this pin always demanded.
                calls = [c for n in node.orelse for c in ast.walk(n)
                         if isinstance(c, ast.Call)
                         and getattr(c.func, "id", "") == "budget_exhausted_note"]
                assert calls, "turn loop's else clause no longer builds the budget banner"
                note = agent_mod.budget_exhausted_note(
                    40, report_forced=False, project_active=False)
                assert "[TURN BUDGET EXHAUSTED]" in note
                assert "NOT a finished result" in note
                found = True
    assert found


# ── System-3 pivot timeout pin (2026-07-18, round 2) ─────────────────

def test_system3_pivot_makes_no_llm_call():
    """§4RI: the pivot used to be two bounded side calls (this pin counted
    their `timeout=120.0`); it is now a steer appended to the conversation —
    the batch, from the trigger to its end, calls no LLM (§5AU D-2: the Failure Cap left this method)."""
    import ghost_agent.core.agent as agent_mod
    src = inspect.getsource(agent_mod.GhostAgent._dispatch_and_process_tool_batch)
    region = src[src.index("Recovery Plan #{pivot_num}"):]
    assert "chat_completion(" not in region
    # §4WN r8: the recovery hint was cut — the steer goes out without it
    assert "pivot_steer_message(" in region and "_recovery_episodes_hint(" not in region
