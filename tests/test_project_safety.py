"""Tests for Phase 7 safety rails: budgets, human-gates, contradictions,
and the suggestion-only promotion heuristic."""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from types import SimpleNamespace

import pytest

from ghost_agent.memory.projects import ProjectStore
from ghost_agent.core.project_advancer import advance_once
from ghost_agent.core.project_safety import (
    BudgetDecision,
    check_budget, record_runtime,
    HUMAN_GATE_PREFIX, is_human_gate_text,
    detect_contradiction,
)


@pytest.fixture
def store(tmp_path):
    return ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")


@pytest.fixture
def context(store):
    return SimpleNamespace(
        project_store=store,
        scratchpad=None,
        graph_memory=None,
        contradiction_log=None,
        current_project_id=None,
    )


# --------------------------------------------------------------------- budgets

def test_check_budget_unbounded_by_default():
    d = check_budget({})
    assert d.allowed is True


def test_check_budget_blocks_on_exhausted_steps():
    d = check_budget({"steps_cap": 2, "steps_used": 2})
    assert d.allowed is False
    assert "steps" in d.reason


def test_check_budget_blocks_on_exhausted_runtime():
    d = check_budget({"runtime_cap_seconds": 60, "runtime_used_seconds": 61})
    assert d.allowed is False
    assert "runtime" in d.reason


def test_check_budget_blocks_on_exhausted_tool_calls():
    d = check_budget({"tool_call_cap": 10, "tool_call_used": 10})
    assert d.allowed is False
    assert "tool_calls" in d.reason


def test_check_budget_ok_when_partial():
    d = check_budget({"steps_cap": 5, "steps_used": 3,
                      "runtime_cap_seconds": 60, "runtime_used_seconds": 10})
    assert d.allowed is True
    assert "steps" in d.remaining


def test_record_runtime_accumulates(store):
    pid = store.create_project("P")
    record_runtime(store, pid, seconds=1.5, tool_calls=2)
    record_runtime(store, pid, seconds=2.0, tool_calls=1)
    meta = store.get_project(pid)["metadata"]
    assert abs(meta["runtime_used_seconds"] - 3.5) < 1e-6
    assert meta["tool_call_used"] == 3


def test_record_runtime_ignores_negative(store):
    pid = store.create_project("P")
    record_runtime(store, pid, seconds=-1, tool_calls=-1)
    meta = store.get_project(pid)["metadata"]
    assert "runtime_used_seconds" not in meta


def test_record_runtime_silent_on_missing_project(store):
    # Should not raise
    record_runtime(store, "no-such-id", seconds=1)


async def test_runtime_cap_blocks_advance(context, store):
    pid = store.create_project("P", metadata={
        "runtime_cap_seconds": 0, "runtime_used_seconds": 0.1,
    })
    store.add_task(pid, "Research something")
    r = await advance_once(context, pid)
    assert r.classification == "blocked"
    assert "runtime" in r.summary


async def test_advance_records_runtime_and_tool_calls(context, store):
    pid = store.create_project("P")
    store.add_task(pid, "Research foo")

    async def runner(name, args):
        return "ok"

    await advance_once(context, pid, tool_runner=runner)
    meta = store.get_project(pid)["metadata"]
    assert meta["tool_call_used"] == 1
    assert meta["runtime_used_seconds"] >= 0.0


# --------------------------------------------------------------------- human gates


# --------------------------------------------------------------------- contradictions

def test_detect_contradiction_catches_flip():
    assert detect_contradiction("fix is confirmed working",
                                "fix was denied") is not None


def test_detect_contradiction_tolerates_no_flip():
    assert detect_contradiction("hello world", "hello earth") is None


def test_detect_contradiction_handles_empty():
    assert detect_contradiction("", "anything") is None
    assert detect_contradiction("anything", "") is None


def test_detect_contradiction_agreeing_negatives_not_flagged():
    # Regression: 'supported' matched inside its own negation 'not
    # supported', so two AGREEING summaries were flagged as contradictory.
    assert detect_contradiction("streaming is not supported on this backend",
                                "we found streaming is not supported") is None
    assert detect_contradiction("that cast is unsafe",
                                "the cast is unsafe here too") is None
    assert detect_contradiction("driver is incompatible with kernel 6.8",
                                "confirmed the driver is incompatible") is None


def test_detect_contradiction_agreeing_positives_not_flagged():
    assert detect_contradiction("the migration is safe",
                                "the migration looks safe") is None
    assert detect_contradiction("SSE is supported by the proxy",
                                "SSE is supported end to end") is None


def test_detect_contradiction_genuine_negation_flip_flagged():
    # A real flip on the substring-containing pairs must still fire,
    # in both directions.
    assert detect_contradiction("the api is supported on linux",
                                "the api is not supported on linux") is not None
    assert detect_contradiction("the api is not supported on linux",
                                "the api is supported on linux") is not None
    assert detect_contradiction("the migration is safe",
                                "the migration is unsafe") is not None
    assert detect_contradiction("driver is incompatible with 6.8",
                                "driver is compatible with 6.8") is not None


def test_detect_contradiction_markers_are_word_bounded():
    # 'eyes'/'nothing' must not read as the yes/no markers.
    assert detect_contradiction("closed my eyes during the demo",
                                "nothing notable happened") is None


async def test_autoadvance_records_contradiction_event(context, store):
    pid = store.create_project("P")
    # Root task with two children — one DONE with "yes", one PENDING
    root = store.add_task(pid, "root")
    done_child = store.add_task(pid, "check A", parent_id=root)
    store.update_task(done_child, status="DONE",
                      result_summary="the build is confirmed green")
    store.add_task(pid, "check B", parent_id=root)

    async def runner(name, args):
        return "the build is denied — failing CI"

    r = await advance_once(context, pid, tool_runner=runner)
    assert r.ok is True
    ev = store.list_events(pid, event_type="contradiction_detected")
    assert ev


# --------------------------------------------------------------------- the promotion footer is gone (§4WZ)

def test_the_promotion_footer_is_removed():
    """operator 2026-12-08: the "💡 This looks like ongoing work … promote it to a tracked project?" footer
    is removed — it counted other chats' sandbox writes (one process-wide scratchpad key) and titled the
    offer with a greeting. Nothing in the agent decides or appends it any more."""
    import ast
    import inspect
    from ghost_agent.core import agent as A
    from ghost_agent.core import project_safety as PS
    assert not hasattr(PS, "should_suggest_promotion") and not hasattr(PS, "PromotionSuggestion")
    names = {getattr(n, "name", None) for n in ast.walk(ast.parse(inspect.getsource(A)))
             if isinstance(n, ast.alias)} | {n.id for n in ast.walk(ast.parse(inspect.getsource(A)))
                                              if isinstance(n, ast.Name)}
    assert "should_suggest_promotion" not in names and "_ssp" not in names


def test_project_safety_never_mutates_projects():
    """The suggestion heuristic must never create a project — it only
    returns a recommendation. This is a design invariant: if a future
    refactor adds an 'auto_promote' side-effect, this test catches it.
    """
    import ast
    from ghost_agent.core import project_safety

    src = open(project_safety.__file__).read()
    tree = ast.parse(src)

    # Find all function call *names* in the module's executable code.
    # Docstring mentions and comments are not AST nodes, so they pass.
    forbidden_calls = {"create_project", "add_task", "delete_project",
                       "tool_manage_projects", "promote_from_context"}
    offenders: list = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = ""
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            if name in forbidden_calls:
                offenders.append(name)
    assert offenders == [], f"project_safety must not mutate projects: {offenders}"
