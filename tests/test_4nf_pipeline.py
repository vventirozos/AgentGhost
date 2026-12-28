"""§4NF (2026-10-10): the per-turn pipeline review — production behaviour.

Operator decisions: the async verifier is silent toward the owner until its
precision is proven; the announced-work worker check is off. Clear fixes: the
pre-reply worker calls have a real deadline, the user-correction judge runs
beside the turn, no post-mortem item is written (§4NM removed the producer
and its consumer), the evidence-gate scan is skipped when its experiment is
off, no planner snapshot without the planner."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core.agent import GhostAgent


@pytest.fixture
def production(monkeypatch):
    """The production state: no stale switch is set (§4NM deleted it)."""
    monkeypatch.delenv("GHOST_VERIFIER_SHOW_OWNER", raising=False)


# ── the pre-reply worker calls have a real deadline ───────────────────





# ── the verifier is silent toward the owner ───────────────────────────

def test_the_owner_switch_is_gone(production, monkeypatch):
    """§4NM: the switch that showed the owner the verifier's corrections was
    deleted with its branch; setting the old env var changes nothing."""
    assert not hasattr(A, "_verifier_shows_owner")
    assert not hasattr(GhostAgent, "_notify_owner_correction")


# ── the correction judge runs beside the turn ─────────────────────────

async def test_a_slow_correction_judge_does_not_hold_the_reply(monkeypatch, tmp_path):
    """It relabels the PRIOR turn only; it blocked a turn up to 20 s."""
    from tests.test_requester_role import _agent, _resp, FakeBgTasks
    agent, ctx, _ = _agent(monkeypatch, tmp_path)
    gate = asyncio.Event()
    started = []

    async def _adj(self, *a, **k):
        started.append(1)
        await gate.wait()            # never set while the turn runs
        return None
    monkeypatch.setattr(GhostAgent, "_adjudicate_correction", _adj)
    ctx.llm_client.chat_completion = AsyncMock(return_value=_resp("Sorry — it is 4."))
    out = await asyncio.wait_for(agent.handle_chat(
        {"messages": [{"role": "user", "content": "what is 2+2?"},
                      {"role": "assistant", "content": "5."},
                      {"role": "user", "content": "No, that's wrong. What is 2+2?"}]},
        FakeBgTasks(), request_id="web-owner-4nf"), timeout=30)
    assert out is not None and started            # the judge ran, the reply did not wait
    gate.set()


async def test_the_judge_then_relabels_the_prior_turn(monkeypatch):
    a = GhostAgent.__new__(GhostAgent)
    calls = []

    async def _adj(messages, last):
        return True
    a._adjudicate_correction = _adj
    a._maybe_promote_prior_turn_via_user_correction = lambda m, l, contradicts=None: calls.append(contradicts)
    await a._promote_prior_turn_after_judge([{"role": "user", "content": "x"}], "No, wrong")
    assert calls == [True]


# ── the evidence-gate scan and the planner snapshot ───────────────────

async def test_no_planner_snapshot_even_with_the_old_flag(monkeypatch, tmp_path):
    """§4NF stopped the per-iteration request copy for the planner; §4NM
    deleted the planner and the snapshot — a stale `use_planning` attribute
    on args no longer brings either back."""
    from tests.test_requester_role import _agent, _resp, FakeBgTasks
    agent, ctx, _ = _agent(monkeypatch, tmp_path)
    ctx.args.use_planning = True
    ctx._planner_prefix = None
    ctx.llm_client.chat_completion = AsyncMock(return_value=_resp("Hello there."))
    await agent.handle_chat({"messages": [{"role": "user", "content": "explain how DNS resolution works in detail"}]},
                            FakeBgTasks(), request_id="web-owner-plan")
    assert getattr(ctx, "_planner_prefix", None) is None
    assert ctx.llm_client.chat_completion.await_count >= 1
    for c in ctx.llm_client.chat_completion.await_args_list:
        assert c.kwargs.get("task_label") != "planner"


# ── the dead post-mortem item and the episode record ──────────────────

def test_no_post_mortem_item_is_queued():
    """§4NF found the item written on every complex turn while its consumer
    discarded it; §4NM removed both. No `post_mortem` journal append exists
    in agent.py."""
    import ast, inspect
    tree = ast.parse(inspect.getsource(A))
    kinds = [c.args[0].value for c in ast.walk(tree) if isinstance(c, ast.Call)
             and getattr(c.func, "attr", "") == "_journal_append_safe"
             and c.args and isinstance(c.args[0], ast.Constant)]
    assert kinds and "post_mortem" not in kinds, kinds


async def test_the_episode_record_does_not_hold_the_reply(monkeypatch, tmp_path):
    """Its readers (the episodic tier, consolidation) are off by default; it
    was awaited before the reply on every complex turn."""
    from tests.test_requester_role import _agent, _resp, _tc, FakeBgTasks
    agent, ctx, _ = _agent(monkeypatch, tmp_path)
    ctx.args.smart_memory = 0.9
    ctx.journal = MagicMock()
    gate = asyncio.Event()
    started = []

    async def _slow_episode(self, *a, **k):
        started.append(1)
        await gate.wait()
    monkeypatch.setattr(GhostAgent, "_record_episode_safe", _slow_episode)
    agent.available_tools = {"web_search": AsyncMock(return_value="result")}
    ctx.llm_client.chat_completion = AsyncMock(side_effect=[
        _resp("", [_tc("c0", "web_search", {"query": "x"})]),
        _resp("", [_tc("c1", "web_search", {"query": "y"})]),
        _resp("", [_tc("c2", "web_search", {"query": "z"})]),
        _resp("It is 42."), _resp("Done."), _resp("Done.")])
    out = await asyncio.wait_for(agent.handle_chat(
        {"messages": [{"role": "user", "content": "search for x, y and z and tell me"}]},
        FakeBgTasks(), request_id="web-owner-ep"), timeout=20)
    await asyncio.sleep(0)
    assert out is not None and started            # it ran — beside the reply
    gate.set()


# ── fresh-reader round ────────────────────────────────────────────────
