"""§4OG-2 — the RECORD of a delivered long task: the same-error shape rule
yields to a delivered turn, and a document deliverable is read back for the
claim lens (the §4OF research report was REFUTED "lacks the Sources section"
while the file had one; the §4OE build was recorded FAILED with 23/23 green)."""
from pathlib import Path

from ghost_agent.core import agent as ag
from ghost_agent.core.agent import delivered_ok_from_calls
from ghost_agent.distill.outcome_heuristics import classify_chat_outcome
from ghost_agent.distill.schema import Trajectory, ToolCall, Outcome
from tests.pin_ast import tree, U, calls, assigned_values


def _traj(calls, final, extra=None):
    t = Trajectory(id="t1", user_request="build it", final_response=final, tool_calls=calls,
                   outcome=Outcome.UNKNOWN.value)
    if extra is not None:
        t.extra = extra
    return t


ERR = ToolCall(name="execute", arguments={"command": "python -m pytest -q"},
               result="FAILED tests/test_a.py::test_x - AssertionError\n1 failed in 0.2s\nEXIT CODE: 1", error="exit 1")


def test_a_green_last_run_is_delivered_and_the_shape_rule_yields():
    """Fails where three identical failing runs before the green one recorded
    the delivered build FAILED (§4OE coding probe, 998 s, 23/23)."""
    green = ToolCall(name="execute", arguments={"command": "python -m pytest -q"},
                     result="===== 23 passed in 0.4s =====\nEXIT CODE: 0")
    calls = [ERR, ERR, ERR, green]
    assert delivered_ok_from_calls(calls, "All 23 tests pass.")
    assert classify_chat_outcome(_traj(calls, "All 23 tests pass.", {"delivered_ok": True})).outcome == Outcome.UNKNOWN.value
    # without the extra the rule still fires (the recorder sets it; the heuristic trusts the row)
    assert classify_chat_outcome(_traj(calls, "All 23 tests pass.")).outcome == Outcome.FAILED.value
    # a last run that FAILED is not delivered — and it VETOES the file arm (reader 2 M1)
    assert not delivered_ok_from_calls([green, ERR], "done")
    wrote = ToolCall(name="file_system", arguments={"operation": "write", "path": "app.py"},
                     result="SUCCESS: Wrote 10 chars to 'app.py'. Script-side path (from sandbox cwd): 'app.py'.")
    assert not delivered_ok_from_calls([wrote, ERR], "I updated `app.py` but 5 tests still fail: [app.py](/api/download/app.py)")
    assert classify_chat_outcome(_traj([ERR, ERR, ERR], "could not fix it", {"delivered_ok": False})).outcome == Outcome.FAILED.value


def test_a_written_file_the_reply_hands_over_is_delivered():
    """Fails where four browser errors (two of them the host memo's own
    refusal text) recorded the research turn FAILED with the report on disk."""
    blocked = ToolCall(name="browser", arguments={"url": "https://x/a"},
                       result="--- BROWSER RESULT ---\nSTATUS: ERROR x failed 2 times in the last few hours (blocked: HTTP 403)", error="err")
    wrote = ToolCall(name="file_system", arguments={"operation": "write", "path": "probe/vectordb.md"},
                     result="SUCCESS: Wrote 12552 chars to 'probe/vectordb.md'. Script-side path (from sandbox cwd): 'probe/vectordb.md'.")
    calls = [blocked, blocked, blocked, blocked, wrote]
    reply = "Done. The report is at `probe/vectordb.md`: [Download](/api/download/probe/vectordb.md)"
    assert delivered_ok_from_calls(calls, reply)
    assert not delivered_ok_from_calls(calls, "I could not finish the report.")          # the file is not handed over
    assert not delivered_ok_from_calls(calls, "I could not finish vectordb.md; it has only the outline.")   # a MENTION is not a hand-over (reader 2 M1)
    assert delivered_ok_from_calls(calls, "The report is saved to probe/vectordb.md.")
    assert delivered_ok_from_calls(calls, "Written to `vectordb.md`.")
    refused = ToolCall(name="file_system", arguments={"operation": "write", "path": "probe/vectordb.md"},
                       result="REJECTED: 'probe/vectordb.md' already exists and this request has not read it")
    assert not delivered_ok_from_calls([blocked, blocked, blocked, refused], reply)      # a refused write is no deliverable
    assert classify_chat_outcome(_traj(calls, reply, {"delivered_ok": True})).outcome == Outcome.UNKNOWN.value


def test_the_recorder_stamps_delivered_ok_from_the_calls():
    t = tree(ag.GhostAgent._record_turn_trajectory)
    c = calls(t, "delivered_ok_from_calls")
    assert c and [U(a) for a in c[0].args] == ["tool_calls", "final_content"]
    assert "True" in assigned_values(t, "_extra['delivered_ok']")

