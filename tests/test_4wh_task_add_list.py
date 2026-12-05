"""§4WH — req 201f36c9 (2026-12-04): `task_add` sent with a list in `subtasks` and no description was refused,
and the mixed-batch note then told the model to "report … then stop" over a plain argument error.

People and projects are fictional (Elena, Markos)."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from ghost_agent.memory.projects import ProjectStore
from ghost_agent.tools import projects as P
from ghost_agent.tools.outcome import OutcomeStatus, ToolOutcome
from ghost_agent.tools.tool_failure import summarize_multi_op_outcomes
from ghost_agent.utils.logging import request_id_context


@pytest.fixture
def store(tmp_path):
    return ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")


def _ctx(store, pid):
    return SimpleNamespace(project_store=store, scratchpad=None, graph_memory=None, workspace_model=None,
                           current_project_id=pid, last_user_content="", sandbox_manager=None,
                           conversation_key="conv-elena")


def _j(out):
    s = str(getattr(out, "text", None) or out)
    return json.loads(s[s.index("{"):])


async def _call(store, pid, rid, **kw):
    tok = request_id_context.set(rid)
    try:
        return await P.tool_manage_projects_for_model(_ctx(store, pid), **kw)
    finally:
        request_id_context.reset(tok)


def _project(store):
    pid = store.create_project("Elena study", kind="CODING", goal="g")
    first = store.add_task(pid, "Protocol → protocol.md")
    return pid, first


# ── task_add with a list ─────────────────────────────────────────────────────

async def test_task_add_with_a_list_and_no_description_adds_the_tasks(store):
    pid, first = _project(store)
    out = await _call(store, pid, "req-4wh-list", action="task_add", subtasks=[
        {"description": "Experiment D: vocabulary pull", "kind": "model_run",
         "deliverable": "experiments/d.md", "depends_on": [1]},
        {"description": "Synthesis and final report", "kind": "write", "deliverable": "report.md"}])
    assert out.status is OutcomeStatus.OK, str(out)[:200]
    tasks = store.list_tasks(pid)
    assert len(tasks) == 3 and tasks[0]["id"] == first
    new = {t["description"]: t for t in tasks[1:]}
    d = next(t for k, t in new.items() if k.startswith("Experiment D"))
    assert "experiments/d.md" in d["description"] and d["kind"] == "model_run"     # the object's fields were read
    assert len(_j(out)["created"]) == 2


async def test_task_add_with_a_list_goes_under_the_parent_named(store):
    pid, first = _project(store)
    out = await _call(store, pid, "req-4wh-parent", action="task_add", parent_id=first,
                      subtasks=["Draft the prompts", "Check the prompts"])
    assert out.status is OutcomeStatus.OK
    kids = [t for t in store.list_tasks(pid) if t.get("parent_id") == first]
    assert [t["description"] for t in kids] == ["Draft the prompts", "Check the prompts"]


async def test_task_add_with_one_entry_adds_that_task(store):
    pid, _ = _project(store)
    out = await _call(store, pid, "req-4wh-one", action="task_add", subtasks=["Experiment D → experiments/d.md"])
    assert out.status is OutcomeStatus.OK
    assert [t["description"] for t in store.list_tasks(pid)][-1] == "Experiment D → experiments/d.md"


async def test_task_add_with_nothing_is_still_refused_and_says_where_a_list_goes(store):
    pid, _ = _project(store)
    out = await _call(store, pid, "req-4wh-none", action="task_add")
    blank = await _call(store, pid, "req-4wh-none", action="task_add", subtasks=[])
    for o in (out, blank):
        assert o.status is OutcomeStatus.REJECTED and "description is required" in str(o)
        assert "task_decompose" in str(o)
    assert len(store.list_tasks(pid)) == 1


async def test_task_add_with_a_description_still_adds_one_task_and_says_the_list_was_not_read(store):
    pid, _ = _project(store)
    out = _j(await _call(store, pid, "req-4wh-both", action="task_add", description="Experiment D → d.md",
                         subtasks=["a", "b"]))
    plain = _j(await _call(store, pid, "req-4wh-both", action="task_add", description="Experiment E → e.md"))
    assert len(store.list_tasks(pid)) == 3
    assert out["task_id"] in out["subtasks_not_read"] and "task_decompose" in out["subtasks_not_read"]
    assert "subtasks_not_read" not in plain


async def test_a_list_without_a_project_is_refused_as_before(store):
    out = await _call(store, None, "req-4wh-noproj", action="task_add", subtasks=["a", "b"])
    assert out.status is OutcomeStatus.REJECTED and "no active project" in str(out)


# ── the mixed-batch note ─────────────────────────────────────────────────────

OK = {"tool": "manage_projects", "ok": True, "preview": None}


def _failed(preview, **kw):
    return {"tool": "manage_projects", "ok": False, "preview": preview, **kw}


def test_after_a_refused_call_the_note_lets_the_corrected_call_go():
    text = summarize_multi_op_outcomes([OK, _failed("description is required for action=task_add", refused=True)])
    assert "send that ONE call again, corrected" in text
    assert "do NOT retry them" in text                       # the successes are still not re-sent
    assert not text.rstrip().endswith("Report exactly what succeeded and what failed, then stop.")


def test_after_a_real_failure_the_note_still_says_report_and_stop():
    text = summarize_multi_op_outcomes([OK, _failed("EXIT CODE: 1 — ValueError: bad seed")])
    assert text.rstrip().endswith("Report exactly what succeeded and what failed, then stop.")
    assert "corrected" not in text


def test_an_argument_error_from_a_tool_that_does_not_declare_refusals_counts_too():
    text = summarize_multi_op_outcomes([OK, _failed("'key' is a required argument. Worked call: …")])
    assert "send that ONE call again, corrected" in text


@pytest.mark.parametrize("outcome,plain", [
    (ToolOutcome.rejected("ERROR: description is required", reason_code="manage_projects_refused"), True),
    (ToolOutcome.rejected("NOT started: plan-only", reason_code="plan_only_request"), False),     # a designed stop
    (ToolOutcome.rejected("NOT started: plan-only", reason_code="plan_only_wall"), False),        # a wall
    (ToolOutcome.failed("EXIT CODE: 1"), False),
    (ToolOutcome.ok("SUCCESS: done"), False),
    ("ERROR: a plain string", False),
])
def test_what_counts_as_a_refusal_a_corrected_call_can_pass(outcome, plain):
    from ghost_agent.core.agent import _plain_refusal
    assert _plain_refusal(outcome) is plain


# ── review round 1 ───────────────────────────────────────────────────────────

@pytest.fixture
def ran(monkeypatch):
    from ghost_agent.core import project_advancer as PA
    calls = []

    async def fake_many(*a, **k):
        calls.append(1)
        return PA.AdvanceManyResult([], "count_reached", None)
    monkeypatch.setattr(PA, "advance_many", fake_many)
    return calls


async def test_tasks_added_through_task_add_are_not_a_plan_call(store, ran):
    """Review: the routed list made the request plan-only, and a later autoadvance was refused where a plain
    task_add let it run."""
    pid, _ = _project(store)
    out = _j(await _call(store, pid, "req-4wh-r1-pacing", action="task_add", subtasks=["A → a.md", "B → b.md"]))
    assert "plan_shown" not in out and out["tasks_added"] is True
    assert out["agent_instruction"].startswith("Added 2 task(s)")
    go = await _call(store, pid, "req-4wh-r1-pacing", action="autoadvance", count="all")
    assert getattr(go, "reason_code", None) not in P.PLAN_ONLY_CODES and len(ran) == 1


async def test_a_list_add_that_states_plan_only_is_one(store, ran):
    pid, _ = _project(store)
    out = _j(await _call(store, pid, "req-4wh-r1-stated", action="task_add", subtasks=["A → a.md", "B → b.md"],
                         go_ahead=False))
    assert out.get("plan_shown") is True
    refused = await _call(store, pid, "req-4wh-r1-stated", action="autoadvance", count="all")
    assert getattr(refused, "reason_code", None) == "plan_only_request" and not ran


@pytest.mark.parametrize("extra", [{"depends_on": ["x"]}, {"task_kind": "research"}, {"postconditions": ["p"]},
                                   {"dependency_type": "OR"}, {"alternatives": ["alt"]}])
async def test_a_list_with_single_task_arguments_is_refused_whole(store, extra):
    pid, first = _project(store)
    if "depends_on" in extra:
        extra = {"depends_on": [first]}
    out = await _call(store, pid, "req-4wh-r1-args", action="task_add", subtasks=["A → a.md", "B → b.md"], **extra)
    assert out.status is OutcomeStatus.REJECTED and "ONE task" in str(out) and next(iter(extra)) in str(out)
    assert len(store.list_tasks(pid)) == 1


def test_a_task_turn_cannot_lay_down_a_plan_through_task_add():
    from ghost_agent.core import project_turns as PT
    src = [n for n in dir(PT) if n.endswith("TurnWatch")]
    watch = getattr(PT, src[0]).__new__(getattr(PT, src[0]))
    watch.project_id, watch.task_id = "aaaaaaaaaaaa", "bbbbbbbbbbbb"
    watch._own = lambda i: str(i) == "bbbbbbbbbbbb"
    top = watch.scope_refusal("task_add", {"subtasks": ["A", "B"]})
    assert top is not None and top.reason_code == "task_turn_scope"
    assert watch.scope_refusal("task_add", {"subtasks": ["A", "B"], "parent_id": "bbbbbbbbbbbb"}) is None
    assert watch.scope_refusal("task_add", {"description": "a follow-up"}) is None      # still allowed at the top


@pytest.mark.parametrize("code", ["duplicate_append", "file_in_progress", "task_update_held_by_constraint",
                                  "task_turn_unverified_done", "shell_command_rejected"])
def test_refusals_a_reworded_call_must_not_be_invited_past(code):
    from ghost_agent.core.agent import _plain_refusal
    assert not _plain_refusal(ToolOutcome.rejected("ERROR: no", reason_code=code))


def test_a_refusal_read_off_prose_is_not_a_plain_refusal():
    from ghost_agent.core.agent import _plain_refusal
    assert not _plain_refusal(ToolOutcome.coerce("SYSTEM INSTRUCTION: do NOT search again"))
    assert not _plain_refusal(ToolOutcome.rejected("ERROR: x", reason_code="legacy_text", declared=False))
