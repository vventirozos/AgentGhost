"""§4WE — pacing when the plan call leaves go_ahead out, and the plan-only refusal as a designed stop.

Request 3af76bb9 (2026-12-04): "redo every single task, throw away all existing results" → `replan` without
go_ahead → `autoadvance go_ahead=true` refused ("plan-only … only after a NEW message"), the owner had to send
"proceed", and the turn that correctly showed the plan was labelled failed.

Every test fails in the world before the fix. People are fictional (Elena, Markos, Kosmas)."""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from ghost_agent.memory.projects import ProjectStore
from ghost_agent.tools import projects as P
from ghost_agent.utils.logging import request_id_context

CODE = "plan_only_request"


@pytest.fixture
def store(tmp_path):
    return ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")


@pytest.fixture
def ran(monkeypatch):
    from ghost_agent.core import project_advancer as PA
    calls = []

    async def fake_many(*a, **k):
        calls.append(1)
        return PA.AdvanceManyResult([], "count_reached", None)
    monkeypatch.setattr(PA, "advance_many", fake_many)
    return calls


def _ctx(store, pid=None):
    return SimpleNamespace(project_store=store, scratchpad=None, graph_memory=None, workspace_model=None,
                           current_project_id=pid, last_user_content="", sandbox_manager=None,
                           conversation_key="conv-elena")


class _rid:
    def __init__(self, rid):
        self.rid = rid

    def __enter__(self):
        self.tok = request_id_context.set(self.rid)

    def __exit__(self, *a):
        request_id_context.reset(self.tok)


def _code(out):
    return getattr(out, "reason_code", None)


async def _call(ctx, action, **kw):
    return await P.tool_manage_projects_for_model(ctx, action=action, **kw)


def _project(store):
    pid = store.create_project("Elena study", kind="CODING", goal="g")
    store.add_task(pid, "Old review → review.md")
    return pid


SUBS = ["Review → review.md", "Report → report.md"]


# ── the incident ─────────────────────────────────────────────────────────────

async def test_replan_without_go_ahead_then_autoadvance_go_ahead_true_runs(store, ran):
    """3af76bb9: the model decided "go", left the flag off the replan, and said it on autoadvance."""
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-incident"):
        await _call(ctx, "replan", subtasks=SUBS)
        out = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert _code(out) != CODE and len(ran) == 1, str(out)[:300]


async def test_an_omitted_plan_then_a_bare_autoadvance_is_refused_and_says_how_to_go_on(store, ran):
    """fb249da8's shape stays refused: neither call said the user asked for the work. The refusal names the
    one call that runs it, and that call runs it."""
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-bare"):
        await _call(ctx, "task_decompose", subtasks=SUBS)
        first = await _call(ctx, "autoadvance", count="all")
        assert _code(first) == CODE and not ran
        assert "go_ahead=true" in str(first) and "NEW message" not in str(first)
        out = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert _code(out) != CODE and len(ran) == 1


async def test_a_stated_plan_only_is_not_lifted_by_go_ahead_true(store, ran):
    """The explicit decision keeps §4UY's strict rule, and its refusal asks for the user's new message."""
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-stated"):
        await _call(ctx, "replan", subtasks=SUBS, go_ahead=False)
        out = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert _code(out) == CODE and not ran
    assert "NEW message" in str(out)


async def test_a_false_after_an_omitted_plan_call_states_it(store, ran):
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-then-false"):
        await _call(ctx, "replan", subtasks=SUBS)
        await _call(ctx, "task_decompose", subtasks=["Appendix → appendix.md", "Index → index.md"], go_ahead=False)
        out = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert _code(out) == CODE and not ran


async def test_an_omitted_plan_call_after_a_stated_plan_only_keeps_it_stated(store, ran):
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-false-then-omitted"):
        await _call(ctx, "replan", subtasks=SUBS, go_ahead=False)
        await _call(ctx, "task_decompose", subtasks=["Appendix → appendix.md", "Index → index.md"])
        out = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert _code(out) == CODE and not ran


async def test_a_second_plan_call_with_go_ahead_true_states_the_go(store, ran):
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-second-true"):
        await _call(ctx, "replan", subtasks=SUBS)
        await _call(ctx, "task_decompose", subtasks=["Appendix → appendix.md", "Index → index.md"], go_ahead=True)
        out = await _call(ctx, "autoadvance", count="all")
    assert _code(out) != CODE and len(ran) == 1


async def test_an_omitted_plan_only_does_not_reach_the_next_request(store, ran):
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-a"):
        await _call(ctx, "replan", subtasks=SUBS)
    with _rid("req-4we-b"):
        out = await _call(ctx, "autoadvance", count="all")
    assert _code(out) != CODE and len(ran) == 1


# ── the refusal is a designed stop ───────────────────────────────────────────

async def _refusals(store):
    """The two real refusals of the autoadvance arm (stated, not stated)."""
    out = []
    for i, kw in enumerate(({"go_ahead": False}, {})):
        ctx = _ctx(store, _project(store))
        with _rid(f"req-4we-stop-{i}"):
            await _call(ctx, "replan", subtasks=SUBS, **kw)
            out.append(await _call(ctx, "autoadvance", count="all"))
    return out


async def test_the_plan_only_refusal_is_not_a_failed_call_for_any_reader(store, ran):
    from ghost_agent.core.agent import _designed_stop_result
    from ghost_agent.core.failure_census import tool_class
    from ghost_agent.distill.outcome_heuristics import is_designed_stop, tool_failure_flags
    from ghost_agent.tools.outcome import OutcomeStatus
    for refusal in await _refusals(store):
        assert refusal.status is OutcomeStatus.REJECTED and _code(refusal) == CODE
        assert is_designed_stop(refusal) and _designed_stop_result(refusal)
        row = {"name": "manage_projects", "content": refusal}
        assert tool_failure_flags([row]) == []
        assert tool_class(row) == "asked_user"
    assert not ran


async def test_an_argument_error_of_the_same_tool_is_still_a_failed_call(store):
    """3af76bb9's other error (task_delete without a task_id) stays a failure: the exemption is the one code."""
    from ghost_agent.distill.outcome_heuristics import is_designed_stop, tool_failure_flags
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-argerr"):
        out = await _call(ctx, "task_delete")
    assert not is_designed_stop(out)
    assert tool_failure_flags([{"name": "manage_projects", "content": out}]) == [True]


def test_the_two_designed_stop_sets_are_one():
    from ghost_agent.distill.outcome_heuristics import DESIGNED_STOP_REASONS as H
    from ghost_agent.tools.outcome import DESIGNED_STOP_REASONS as T
    assert T == H and CODE in T


# ── what the model reads ─────────────────────────────────────────────────────

def test_the_model_is_told_what_an_omitted_go_ahead_does(store):
    from ghost_agent.core.planning import ProjectPlan
    from ghost_agent.core.prompts import build_project_briefing
    pid = store.create_project("Elena pacing", goal="g")
    ProjectPlan(store, pid).add_task("task a")
    brief = " ".join(build_project_briefing(store, pid).split())
    assert "counts as plan only until a call of this request passes go_ahead=true" in brief
    assert "go_ahead=false plan-only decision is lifted only by go_ahead=true AFTER a NEW message" in brief
    desc = P.MANAGE_PROJECTS_TOOL_DEF["function"]["parameters"]["properties"]["go_ahead"]["description"]
    assert "omitted keeps a go, else plan only until a true" in desc


# ── review 1 ─────────────────────────────────────────────────────────────────
# The stated rows again (the §4UY pins planned with go_ahead omitted, which the unstated lift now passes).

def _msg(text, rid):
    from ghost_agent.utils.provenance import note_added_user_message
    note_added_user_message(text, req_id=rid)


async def test_a_new_message_lifts_a_stated_plan_only(store, ran):
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-r1-lift"):
        await _call(ctx, "replan", subtasks=SUBS, go_ahead=False)
        assert _code(await _call(ctx, "autoadvance", count="all", go_ahead=True)) == CODE and not ran
        _msg("ok, build it", "req-4we-r1-lift")
        assert _code(await _call(ctx, "autoadvance", count="all")) == CODE and not ran    # the message alone decides nothing
        out = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert _code(out) not in P.PLAN_ONLY_CODES and len(ran) == 1


async def test_an_omitted_plan_call_keeps_the_message_count_of_a_stated_plan_only(store, ran):
    """Stated → the user's message → a plan call without the flag: the message still counts (n is kept)."""
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-r1-keep-n"):
        await _call(ctx, "replan", subtasks=SUBS, go_ahead=False)
        _msg("ok go", "req-4we-r1-keep-n")
        await _call(ctx, "task_decompose", subtasks=["Appendix → appendix.md", "Index → index.md"])
        out = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert _code(out) not in P.PLAN_ONLY_CODES and len(ran) == 1


async def test_a_message_does_not_turn_an_unstated_plan_only_into_a_go(store, ran):
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-r1-msg-unstated"):
        await _call(ctx, "replan", subtasks=SUBS)
        _msg("don't start anything yet", "req-4we-r1-msg-unstated")
        out = await _call(ctx, "autoadvance", count="all")
    assert _code(out) == CODE and not ran and "go_ahead=true" in str(out)


async def test_a_split_with_go_ahead_true_states_the_go_after_an_omitted_plan(store, ran):
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-r1-split"):
        await _call(ctx, "replan", subtasks=SUBS)
        tid = [t for t in store.list_tasks(ctx.current_project_id) if t["status"] == "PENDING"][0]["id"]
        await _call(ctx, "task_decompose", task_id=tid, go_ahead=True, subtasks=["Notes → notes.md", "Sources → sources.md"])
        out = await _call(ctx, "autoadvance", count="all")
    assert _code(out) not in P.PLAN_ONLY_CODES and len(ran) == 1


@pytest.mark.parametrize("flag,runs", [("true", True), ("false", False), ("True", True), ("no", False)])
async def test_a_go_ahead_sent_as_text_is_read_like_the_boolean(store, ran, flag, runs):
    ctx = _ctx(store, _project(store))
    with _rid(f"req-4we-r1-text-{flag}"):
        await _call(ctx, "replan", subtasks=SUBS, go_ahead=flag)
        out = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert (len(ran) == 1) is runs and (_code(out) == CODE) is (not runs)


# The repeat: a designed stop draws no strike, so the SAME refusal again is an ordinary one.

async def test_the_second_refusal_is_an_ordinary_refusal_and_a_new_message_starts_over(store, ran):
    from ghost_agent.distill.outcome_heuristics import is_designed_stop, tool_failure_flags
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-r1-repeat"):
        await _call(ctx, "replan", subtasks=SUBS, go_ahead=False)
        first = await _call(ctx, "autoadvance", count="all", go_ahead=True)
        second = await _call(ctx, "autoadvance", count="all", go_ahead=True)
        third = await _call(ctx, "autoadvance", count="all", go_ahead=True)
        assert [_code(first), _code(second), _code(third)] == [CODE, "plan_only_wall", "plan_only_wall"]   # §4WF: a stated repeat is a wall
        assert is_designed_stop(first) and not is_designed_stop(second)
        assert tool_failure_flags([{"name": "manage_projects", "content": o} for o in (first, second, third)]) == [True, True]
        _msg("don't start yet", "req-4we-r1-repeat")
        after = await _call(ctx, "autoadvance", count="all")
        again = await _call(ctx, "autoadvance", count="all")
    assert [_code(after), _code(again)] == [CODE, "plan_only_wall"] and not ran


async def test_an_unstated_refusal_repeated_bare_is_an_ordinary_refusal_too(store, ran):
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-r1-repeat-bare"):
        await _call(ctx, "replan", subtasks=SUBS)
        codes = [_code(await _call(ctx, "autoadvance", count="all")) for _ in range(2)]
        out = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert codes == [CODE, "plan_only_repeated"]
    assert _code(out) not in P.PLAN_ONLY_CODES and len(ran) == 1


# The trailing-promise steer ("DO it NOW") must not push a refused batch through.

async def test_a_reply_that_waits_for_the_go_ahead_is_not_a_broken_promise(store, ran):
    from ghost_agent.core.agent import _awaits_new_message_confirm
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-r1-promise"):
        plan = await _call(ctx, "replan", subtasks=SUBS)
        refusal = await _call(ctx, "autoadvance", count="all")
        repeat = await _call(ctx, "autoadvance", count="all")
        arg_error = await _call(ctx, "task_delete")
    rows = [{"name": "manage_projects", "content": plan}]
    for r in (refusal, repeat):
        assert _awaits_new_message_confirm(rows + [{"name": "manage_projects", "content": r}])
    assert not _awaits_new_message_confirm(rows + [{"name": "manage_projects", "content": arg_error}])
    assert not _awaits_new_message_confirm(rows + [{"name": "execute", "content": refusal}])


# ── review 2 ─────────────────────────────────────────────────────────────────

async def test_a_plan_only_decided_after_a_batch_ran_starts_its_own_count(store, ran):
    """Refused → go_ahead=true runs → a new plan stated plan-only: its first refusal is the designed stop."""
    ctx = _ctx(store, _project(store))
    with _rid("req-4we-r2-after-run"):
        await _call(ctx, "replan", subtasks=SUBS)
        assert _code(await _call(ctx, "autoadvance", count="all")) == CODE
        assert _code(await _call(ctx, "autoadvance", count="all", go_ahead=True)) not in P.PLAN_ONLY_CODES
        await _call(ctx, "task_decompose", subtasks=["Appendix → appendix.md", "Index → index.md"], go_ahead=False)
        codes = [_code(await _call(ctx, "autoadvance", count="all")) for _ in range(2)]
    assert codes == [CODE, "plan_only_wall"] and len(ran) == 1          # §4WF: a stated repeat is a wall


async def test_every_new_message_makes_the_next_refusal_a_designed_stop(store, ran):
    ctx = _ctx(store, _project(store))
    codes = []
    with _rid("req-4we-r2-two-messages"):
        await _call(ctx, "replan", subtasks=SUBS, go_ahead=False)
        for text in (None, "not yet", "still not yet"):
            if text:
                _msg(text, "req-4we-r2-two-messages")
            codes += [_code(await _call(ctx, "autoadvance", count="all")) for _ in range(2)]
    assert codes == [CODE, "plan_only_wall"] * 3 and not ran
