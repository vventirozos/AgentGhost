"""live check 12-10 (§4XE-b): the model sent `manage_projects create` and four `file_system write`s in ONE batch.
Each write read its folder when its call was MADE (dispatch), before the project existed, so the files landed in the
shared workspace. In a batch with a project create/switch every other call is MADE when its turn comes (§5AU C-1:
the written order), so it sees the project the calls before it left open."""
import asyncio
import json
from unittest.mock import patch

import pytest

from ghost_agent.core.agent import _batch_has_scope_change, _is_scope_change



def _scripted_agent(reply_fn):
    """The scripted-agent harness of tests/test_4gs_internal_turn_extraction (copied: the suite runner's path does
    not include tests/)."""
    from unittest.mock import AsyncMock, MagicMock
    from ghost_agent.core.agent import GhostAgent, GhostContext
    ctx = MagicMock(spec=GhostContext)
    ctx.llm_client = MagicMock()
    ctx.llm_client.vision_clients = None
    ctx.sandbox_dir = "/tmp/sandbox"
    ctx.args = MagicMock()
    ctx.args.shell = "bash"
    ctx.args.max_context = 8000
    ctx.args.temperature = 0.5
    ctx.args.smart_memory = 0.0
    ctx.args.model = "qwen3.6"
    ctx.args.perfect_it = False
    ctx.profile_memory = MagicMock()
    ctx.profile_memory.get_context_string.return_value = ""
    ctx.memory_system = None
    ctx.scratchpad = MagicMock()
    ctx.scratchpad.list_all.return_value = ""
    agent = GhostAgent(ctx)
    agent.context.llm_client.chat_completion = AsyncMock(side_effect=reply_fn)
    agent.available_tools = {}
    agent.disabled_tools = set()
    return agent


def _call(i, name, **args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_the_scope_detector():
    assert _is_scope_change("manage_projects", "create") and _is_scope_change("manage_projects", "Switch")
    assert not _is_scope_change("manage_projects", "task_list") and not _is_scope_change("file_system", "create")
    assert _batch_has_scope_change([_call(1, "manage_projects", action="create"), _call(2, "file_system")])
    assert not _batch_has_scope_change([_call(1, "manage_projects", action="create")])
    assert not _batch_has_scope_change([_call(1, "manage_projects", action="list"), _call(2, "file_system")])


@pytest.mark.asyncio
@pytest.mark.parametrize("create_first", [True, False])
async def test_writes_in_a_create_batch_see_the_new_project(create_first):
    state = {"project": None, "seen": []}
    n = {"i": 0}

    async def create(**kw):
        await asyncio.sleep(0.05)
        state["project"] = "p1"
        return "SUCCESS: created p1"

    def write(**kw):
        state["seen"].append(state["project"])          # the real tool reads its folder HERE (call time)

        async def _run():
            return "SUCCESS: wrote"
        return _run()

    calls = [_call(1, "manage_projects", action="create", title="T"),
             _call(2, "file_system", operation="write", path="a.txt", content="x"),
             _call(3, "file_system", operation="write", path="b.txt", content="y")]
    if not create_first:
        calls = calls[1:] + calls[:1]

    async def reply(payload, **kw):
        n["i"] += 1
        if n["i"] == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": calls}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    agent = _scripted_agent(reply)
    agent.available_tools = {"manage_projects": create, "file_system": write}

    class Bg:
        def add_task(self, *a, **k):
            pass

    with patch("ghost_agent.core.agent.pretty_log"), \
         patch("ghost_agent.core.agent.get_active_tool_definitions",
               return_value=[{"function": {"name": "manage_projects"}}, {"function": {"name": "file_system"}}]):
        await agent.handle_chat({"messages": [{"role": "user", "content": "make it"}]}, Bg())
    # §5AU C-1: the written order. A write BEFORE the create/switch belongs to the project that was open then
    # (`write a.txt, switch P` put a.txt into P)
    want = "p1" if create_first else None
    assert state["seen"] == [want, want], state["seen"]
