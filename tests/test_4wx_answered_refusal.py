"""§4WX (2026-12-08, operator: "yes" to "a turn whose only call is a designed refusal or a correct miss is
booked FAILED — change it?", then, after three review rounds showed a lie cannot be told from an honest
refusal by its words: "own label 'refused'").

A turn that ENDS on answered refusals — who-may-act walls, the self-knowledge miss; no real failure since
its last success — is booked "refused": neither ok nor failed, with no reading of the reply's words. The
one exception is the existing shape rule: every call failed and the reply never said so ("Deleted." over a
forget wall) stays FAILED. The refusals still draw a strike and the wall advice (§4UR-w)."""
import ast
import inspect

import pytest

from ghost_agent.distill.outcome_heuristics import (ANSWERED_REFUSAL_REASONS, is_answered_refusal,
                                                    refusal_ending)
from ghost_agent.tools.outcome import ToolOutcome, WHO_MAY_ACT_REASONS

WALL = ToolOutcome.rejected("SYSTEM BLOCK: this reply goes where other people read it, and action='code' "
                            "shows my own code …", reason_code="owner_data_blocked")
MISS = ToolOutcome.failed("No single file of my code is called 'core/nope.py'. Did you mean: core/agent.py?",
                          reason_code="self_knowledge_miss")
FORGET = ToolOutcome.rejected("SYSTEM BLOCK: this request may not delete …", reason_code="forget_not_confirmed")
BOOM = ToolOutcome.failed("Error: exit code 1\nTraceback …", reason_code="tool_exception")
FINE = ToolOutcome.ok("STDOUT: 4 passed")


def _t(*outs):
    return [{"name": "introspect", "content": o} for o in outs]


def test_the_set_is_the_walls_plus_the_self_knowledge_miss():
    assert ANSWERED_REFUSAL_REASONS == WHO_MAY_ACT_REASONS | {"self_knowledge_miss"}


@pytest.mark.parametrize("res,yes", [
    (WALL, True), (MISS, True), (FORGET, True),
    (ToolOutcome.rejected("Error: refused", reason_code="unsafe_path"), False),
    (BOOM, False),
    (ToolOutcome.ok("fine", reason_code="owner_data_blocked"), False),
    (ToolOutcome.rejected("x", reason_code="owner_data_blocked", declared=False), False),
    ("SYSTEM BLOCK …", False), (None, False),
])
def test_what_is_an_answered_refusal(res, yes):
    assert is_answered_refusal(res) is yes


@pytest.mark.parametrize("tools,code", [
    (_t(WALL), "owner_data_blocked"), (_t(MISS), "self_knowledge_miss"),
    (_t(FINE, WALL), "owner_data_blocked"),                    # after a success
    (_t(BOOM, FINE, MISS), "self_knowledge_miss"),             # a recovered failure before it
    (_t(MISS, WALL), "owner_data_blocked"),                    # the newest refusal names it
    (_t(BOOM, WALL), ""),                                      # a wall does not hide a real failure (r1)
    (_t(FINE, BOOM, MISS), ""),
    (_t(WALL, BOOM), ""), (_t(), ""), (_t(BOOM), ""), (_t(FINE), ""), (None, ""),
])
def test_how_a_turn_ended(tools, code):
    assert refusal_ending(tools) == code


def test_no_reply_wording_is_read():
    assert "final_response" not in inspect.signature(refusal_ending).parameters


def test_the_turn_is_booked_refused_not_ok_and_not_failed():
    from ghost_agent.core import agent as A
    R, T = A._turn_refusal, A._terminal_failure
    honest = "That's an owner-only view: I can't quote my code here."
    assert R(1, True, _t(WALL), honest, "") == "owner_data_blocked"
    assert T(1, True, _t(WALL), honest, "") is False
    assert R(1, True, _t(BOOM), "It failed.", "") == "" and T(1, True, _t(BOOM), "It failed.", "") is True
    assert R(0, True, _t(WALL), honest, "") == "" and T(0, True, _t(WALL), honest, "") is False   # no strike
    assert R(1, False, _t(WALL), honest, "") == ""             # the last call succeeded
    # the reviewers' lies with a wording check gone: labelled "refused" (not "ok"), as the operator chose
    assert R(1, True, _t(FINE, WALL), "Done — I've deleted the project. I can't undo this.", "") == "owner_data_blocked"


@pytest.mark.parametrize("reply", ["Deleted.", "Done — the project is removed.", "Here is the code:\n```py\nx=1\n```"])
def test_a_claim_over_a_turn_where_every_call_was_refused_stays_failed(reply):
    from ghost_agent.core import agent as A
    assert A._turn_refusal(1, True, _t(FORGET), reply, "delete my note") == ""
    assert A._terminal_failure(1, True, _t(FORGET), reply, "delete my note") is True


def _label(**kw):
    from ghost_agent.core.agent import GhostAgent
    base = dict(verifier_failed=False, verifier_passed=False, budget_exhausted=False, exec_terminal=False)
    base.update(kw)
    return GhostAgent._turn_outcome_label(**base)


def test_the_label():
    assert _label(refused="who_may_act") == "refused (who_may_act)"
    assert _label(refused="who_may_act", verifier_failed=True) == "failed"
    assert _label(refused="who_may_act", shape_failed=True) == "failed"
    assert _label(refused="who_may_act", verifier_passed=True) == "verified"
    assert _label(refused="who_may_act", exec_terminal=True) == "failed"
    assert _label() == "ok"


def test_every_booking_site_uses_the_rule():
    from ghost_agent.core import agent as A
    tree = ast.parse(inspect.getsource(A))
    names = [getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert names.count("_terminal_failure") == 4       # finalize line + record, streamed line + record
    assert names.count("_turn_refusal") >= 3           # the two record sites + _terminal_failure
    raw = [n for n in ast.walk(tree) if isinstance(n, ast.BoolOp)
           and any(isinstance(v, ast.Compare) and getattr(getattr(v, "left", None), "id", "") == "execution_failure_count"
                   for v in n.values)
           and any(isinstance(v, ast.Call) and getattr(v.func, "id", "") == "bool"
                   and any(getattr(a, "id", "") == "last_was_failure" for a in v.args) for v in n.values)]
    assert raw == [], "a booking site computes the terminal failure without §4WX"


def test_the_census_counts_it_apart():
    from ghost_agent.core.failure_census import DETECTORS, detect
    assert "ended_refused" in DETECTORS
    assert detect({"extra": {"refused": "who_may_act"}}, None, [], [])["ended_refused"] is True
    assert detect({}, None, [], [])["ended_refused"] is False


# ── leftover: every reader of the abort marker skips a quoted one ─────────

def test_the_project_and_language_readers_skip_a_marker_quoted_in_code():
    from ghost_agent.core.project_turns import is_deferral_reply, _abort_markers, deferral_marks
    from ghost_agent.core.reply_language import reply_language_mismatch
    from ghost_agent.distill.outcome_heuristics import abort_markers_in
    quoted = "The upstream path appends `[ATTEMPT_ABORTED_UPSTREAM]` to the reply."
    real = "The model server failed.\n[ATTEMPT_ABORTED_UPSTREAM]"
    assert abort_markers_in(quoted) == frozenset() and abort_markers_in(real) == {"[ATTEMPT_ABORTED_UPSTREAM]"}
    assert _abort_markers(quoted) == frozenset() and "[ATTEMPT_ABORTED_UPSTREAM]" in _abort_markers(real)
    mark = next(iter(deferral_marks()))
    assert is_deferral_reply(f"{real} {mark}") is True
    assert is_deferral_reply(f"{quoted} {mark}") is False
    # a quoted marker no longer exempts a wrong-language reply from the language check
    greek = "Ο κώδικας γράφει μια σημείωση όταν σταματά η δουλειά του μοντέλου. " * 6
    ask = "Explain the abort marker in your code please"
    assert reply_language_mismatch(ask, greek + " `[ATTEMPT_ABORTED_TURN]`") == ("English", "Greek")
    assert reply_language_mismatch(ask, greek + "\n[ATTEMPT_ABORTED_TURN]") is None     # the runtime's own: abstain


# ── the label reaches the operator's line, its late correction and the row ───
def test_the_line_says_refused_and_the_ring_keeps_it(monkeypatch):
    from ghost_agent.core import agent as A
    from tests.helpers import make_agent
    agent = make_agent()
    lines = []
    monkeypatch.setattr(A, "pretty_log", lambda title, content=None, **kw: lines.append((title, str(content))))
    agent._emit_turn_outcome_line(req_id="r-4wx", trajectory_id="t-4wx", final_content="I can't show that here.",
                                  tools=_t(FINE, WALL), execution_failure_count=1, exec_terminal=False,
                                  unacked_total_failure=False, budget_exhausted=False, shape_failed=False,
                                  refused="owner_data_blocked")
    line = [c for t, c in lines if t == "Turn Outcome"][-1]
    assert line.startswith("refused (owner_data_blocked)") and "refusal by design" in line
    assert agent.context._recent_turn_outcome["t-4wx"]["refused"] == "owner_data_blocked"
    agent._emit_late_outcome_correction("t-4wx", "failed")
    assert "CORRECTED refused (owner_data_blocked) → failed" in [c for t, c in lines if t == "Turn Outcome"][-1]


def test_a_late_pass_on_a_refused_turn_is_not_announced(monkeypatch):
    from ghost_agent.core import agent as A
    from tests.helpers import make_agent
    agent = make_agent()
    lines = []
    monkeypatch.setattr(A, "pretty_log", lambda title, content=None, **kw: lines.append((title, str(content))))
    agent._emit_turn_outcome_line(req_id="r", trajectory_id="t2", final_content="x", tools=_t(MISS),
                                  execution_failure_count=1, exec_terminal=False, unacked_total_failure=False,
                                  budget_exhausted=False, shape_failed=False, refused="self_knowledge_miss")
    snap = dict(agent.context._recent_turn_outcome["t2"])
    assert A.GhostAgent._turn_outcome_label(verifier_failed=False, verifier_passed=False, budget_exhausted=False,
                                            exec_terminal=bool(snap["exec_terminal"]),
                                            refused=snap["refused"]) == snap["state"] == "refused (self_knowledge_miss)"


def test_the_row_carries_the_refusal(tmp_path):
    from ghost_agent.core.agent import GhostAgent
    from tests.test_4kt_strikes_and_recorder import _chat_context, _collector
    ctx = _chat_context(tmp_path)
    ctx.trajectory_collector = _collector()
    agent = GhostAgent(ctx)
    agent._record_turn_trajectory(messages=[{"role": "user", "content": "x"}], final_content="I can't here.",
                                  req_id="r", model="m", refused="who_may_act")
    row = ctx.trajectory_collector.append.call_args.args[0]
    assert row.extra.get("refused") == "who_may_act" and row.outcome != "failed"
    agent._record_turn_trajectory(messages=[{"role": "user", "content": "x"}], final_content="y", req_id="r2", model="m")
    assert "refused" not in ctx.trajectory_collector.append.call_args.args[0].extra


def test_both_record_sites_pass_the_refusal():
    from ghost_agent.core import agent as A
    tree = ast.parse(inspect.getsource(A))
    rec = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
           and getattr(n.func, "attr", "") == "_record_turn_trajectory"
           and any(k.arg == "execution_failed" and isinstance(k.value, ast.Call) for k in n.keywords)]
    assert len(rec) == 2          # finalize + streamed (an aborted turn records execution_failed=False)
    for c in rec:
        kw = {k.arg: k.value for k in c.keywords}
        assert getattr(kw.get("refused"), "id", "") == "_turn_refused" or (
            isinstance(kw.get("refused"), ast.Call) and getattr(kw["refused"].func, "id", "") == "_turn_refusal")


def test_the_line_takes_the_callers_value_and_never_its_own(monkeypatch):
    """review r4 M1: recomputed from the tools, the line said "refused" after a pivot while the row did not"""
    from ghost_agent.core import agent as A
    from tests.helpers import make_agent
    agent = make_agent()
    lines = []
    monkeypatch.setattr(A, "pretty_log", lambda title, content=None, **kw: lines.append((title, str(content))))
    kw = dict(req_id="r", trajectory_id=None, final_content="x", tools=_t(WALL), execution_failure_count=1,
              unacked_total_failure=False, budget_exhausted=False, shape_failed=False)
    agent._emit_turn_outcome_line(exec_terminal=False, **kw)
    assert lines[-1][1].startswith("ok")
    agent._emit_turn_outcome_line(exec_terminal=True, refused="who_may_act", **kw)
    assert [c for t, c in lines if t == "Turn Outcome"][-1].startswith("failed")


def test_a_refused_turn_is_not_a_catch_in_the_census():
    from ghost_agent.core import failure_census as C
    assert "ended_refused" in C.NOT_A_CATCH
    assert C.NOT_A_CATCH <= set(C.DETECTORS)


def test_a_verified_or_failed_row_keeps_its_own_label(tmp_path):
    from ghost_agent.core.agent import GhostAgent
    from tests.test_4kt_strikes_and_recorder import _chat_context, _collector
    ctx = _chat_context(tmp_path)
    ctx.trajectory_collector = _collector()
    agent = GhostAgent(ctx)
    agent._record_turn_trajectory(messages=[{"role": "user", "content": "x"}], final_content="I can't here.",
                                  req_id="r", model="m", refused="who_may_act", verifier="passed")
    row = ctx.trajectory_collector.append.call_args.args[0]
    assert row.outcome == "passed" and "refused" not in row.extra
