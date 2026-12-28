"""§4YC (2026-12-18, after req 7d6b336b).

1. A who-may-act wall is logged as a WALL, not as "Execution Fail … (unknown)"
   — it still counts toward the cap (the brake of §4UR-w).
2. A turn renamed at registration (`job-x` → `job-x#2`) keeps the
   outside-content marks its launcher put on the id it was started with.
"""
import json
from unittest.mock import AsyncMock, patch

import pytest

from ghost_agent.core.agent import GhostAgent
from ghost_agent.tools.outcome import ToolOutcome
from ghost_agent.utils import provenance as P


@pytest.fixture(autouse=True)
def _clean():
    P._reset_for_tests()
    yield
    P._reset_for_tests()


# ------------------------------------------------------------ carry_marks

def test_the_marks_of_the_started_id_are_copied_to_the_renamed_turn():
    P.note_untrusted_content("job_output", req_id="job-4yc")
    assert P.untrusted_seen("job-4yc#2") == []                     # what was wrong
    assert P.carry_marks("job-4yc", "job-4yc#2") == 1
    assert P.untrusted_seen("job-4yc#2") == ["job_output"]
    assert P.untrusted_seen("job-4yc") == ["job_output"]           # copied, not moved


def test_carrying_twice_adds_nothing_and_keeps_the_turns_own_marks():
    P.note_untrusted_content("watch_output", req_id="sched-4yc")
    P.note_tool_result("browser", {"url": "https://example.org"}, req_id="sched-4yc#2")
    assert P.carry_marks("sched-4yc", "sched-4yc#2") == 1
    assert P.carry_marks("sched-4yc", "sched-4yc#2") == 0
    assert sorted(P.untrusted_seen("sched-4yc#2")) == ["browser", "watch_output"]


@pytest.mark.parametrize("old,new", [("", "job-a#2"), ("job-a", ""), ("job-a", "job-a"), (None, None),
                                     ("job-clean", "job-clean#2")])
def test_nothing_to_carry_is_nothing(old, new):
    assert P.carry_marks(old, new) == 0
    assert P.untrusted_seen(str(new or "")) == []


def test_a_renamed_job_wake_is_still_refused_a_skill():
    """The reason this matters: the mark is what stops a job wake from
    creating a skill out of the job's output."""
    P.note_untrusted_content("job_output", req_id="job-4yc-skill")
    assert P.refuse_if_untrusted("the skill", req_id="job-4yc-skill#2") is None      # before the carry
    P.carry_marks("job-4yc-skill", "job-4yc-skill#2")
    ref = P.refuse_if_untrusted("the skill", req_id="job-4yc-skill#2")
    assert ref is not None and ref.reason_code == "untrusted_content"


def test_an_owner_turn_renamed_under_a_shared_client_id_inherits_nothing():
    """Two overlapping owner requests with one client id are two requests."""
    P.note_tool_result("web_search", {"query": "x"}, req_id="web-4yc-dup")
    assert P.carry_marks("web-4yc-dup", "web-4yc-dup#2") == 0
    assert P.untrusted_seen("web-4yc-dup#2") == []


# ------------------------------------------------- end to end, handle_chat

_WALL_TEXT = ("NOT done: `delete` is the user's decision — only the user's own conversation runs it; "
              "nothing was changed.")


def _drive(agent, result, n_calls, seen_rids=None):
    state = {"n": 0}

    async def fake(payload, *a, **kw):
        state["n"] += 1
        if seen_rids is not None:
            from ghost_agent.utils.logging import request_id_context
            seen_rids.append(str(request_id_context.get() or ""))
        if state["n"] <= n_calls:
            return {"choices": [{"message": {"content": None, "tool_calls": [{
                "id": f"c{state['n']}", "function": {
                    "name": "manage_projects",
                    "arguments": json.dumps({"action": "delete", "project_id": "f28c7a9669de"})}}]}}]}
        return {"choices": [{"message": {"content": "It has to come from your own conversation.",
                                         "tool_calls": []}}]}

    agent.context.llm_client.chat_completion = AsyncMock(side_effect=fake)
    agent.available_tools["manage_projects"] = AsyncMock(return_value=result)


_REQ = {"messages": [{"role": "user", "content": "delete project f28c7a9669de"}], "model": "Qwen-Test"}


def _lines(mock_log, title):
    return [str(c.args[1]) for c in mock_log.call_args_list if c.args and c.args[0] == title]


@pytest.mark.asyncio
async def test_a_wall_has_its_own_log_line_and_is_not_an_execution_fail(mock_context):
    agent = GhostAgent(mock_context)
    _drive(agent, ToolOutcome.rejected(f"{_WALL_TEXT} [tok-4yc]", world_changed=False,
                                       reason_code="who_may_act"), 1)
    with patch("ghost_agent.core.agent.pretty_log") as log:
        await agent.handle_chat(_REQ, background_tasks=None)
    walls = _lines(log, "Wall")
    assert len(walls) == 1 and "who may act" in walls[0] and "nothing broke" in walls[0]
    assert "Counted as 1 (the turn stops at 6, or 8 counting temporary ones)" in walls[0] and "tok-4yc" in walls[0]
    assert _lines(log, "Execution Fail") == []
    # 🔒, never 🛑: the Slack status line maps 🛑 to "Stopping…" while the turn goes on
    from ghost_agent.utils.logging import Icons
    icons = [c.kwargs.get("icon") for c in log.call_args_list if c.args and c.args[0] == "Wall"]
    assert icons == [Icons.SHIELD]


@pytest.mark.asyncio
async def test_an_argument_refusal_is_still_an_execution_fail(mock_context):
    agent = GhostAgent(mock_context)
    _drive(agent, ToolOutcome.rejected("ERROR: unknown task: t1 [tok-4yc-arg]", world_changed=False,
                                       reason_code="manage_projects_refused"), 1)
    with patch("ghost_agent.core.agent.pretty_log") as log:
        await agent.handle_chat(_REQ, background_tasks=None)
    assert _lines(log, "Wall") == [] and len(_lines(log, "Execution Fail")) == 1


@pytest.mark.asyncio
async def test_a_wall_still_counts_so_a_wall_loop_still_ends_at_six(mock_context):
    mock_context.trajectory_collector = None      # the report after the cap is judged: no verdict file under a mock's path
    agent = GhostAgent(mock_context)
    _drive(agent, ToolOutcome.rejected(f"{_WALL_TEXT} [tok-4yc-cap]", world_changed=False,
                                       reason_code="who_may_act"), 12)
    with patch("ghost_agent.core.agent.pretty_log") as log:
        await agent.handle_chat(_REQ, background_tasks=None)
    assert agent.available_tools["manage_projects"].await_count == 6
    assert len(_lines(log, "Wall")) == 6


@pytest.mark.asyncio
async def test_a_turn_renamed_at_registration_keeps_its_launchers_mark(mock_context):
    """A job wake whose id is held by a live turn runs as `job-…#2`; the
    `job_output` mark its launcher noted follows it."""
    from ghost_agent.core.turns import get_turn_registry
    agent = GhostAgent(mock_context)
    reg = get_turn_registry(agent)
    held = reg.register("job-4yc-wake", preview="first", session_id="", kind="job")
    try:
        P.note_untrusted_content("job_output", req_id="job-4yc-wake")
        rids = []
        _drive(agent, None, 0, seen_rids=rids)
        await agent.handle_chat(dict(_REQ), background_tasks=None, request_id="job-4yc-wake")
    finally:
        reg.unregister("job-4yc-wake", held)
    assert rids and all(r == "job-4yc-wake#2" for r in rids), rids
    assert P.untrusted_seen("job-4yc-wake#2") == ["job_output"]
