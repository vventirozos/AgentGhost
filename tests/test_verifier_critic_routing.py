"""Verifier routes its LLM call to the critic pool when one is configured.

`Verifier._call_llm` prefers a dedicated critic pool (`use_critic=True`)
over the worker route, so the verdict runs on the spare-box judge model
and off both the worker pool and the foreground inference slot. When no
critic pool exists it must behave exactly as before (worker route →
direct call), and a broken/empty critic pool must fall through, not crash.
"""

import pytest
from unittest.mock import MagicMock, AsyncMock
from ghost_agent.core.verifier import Verifier


_VERDICT_JSON = (
    '{"verdict": "CONFIRMED", "confidence": 0.9, '
    '"reasoning": "ok", "issues": []}'
)


def _completion(content):
    return {"choices": [{"message": {"content": content}}]}


@pytest.mark.asyncio
async def test_verifier_uses_critic_pool_when_present():
    llm = MagicMock()
    llm.critic_clients = [{"url": "http://mini:8001", "model": "qwen3:9b"}]
    llm.chat_completion = AsyncMock(return_value=_completion(_VERDICT_JSON))
    # Worker route is present but must NOT be consulted once the critic
    # pool answered.
    llm.route = AsyncMock(return_value=None)

    verifier = Verifier(llm_client=llm)
    result = await verifier._call_llm("is it so?")

    assert result["verdict"] == "CONFIRMED"
    # critic pool consulted with use_critic=True...
    assert llm.chat_completion.await_count == 1
    args, kwargs = llm.chat_completion.await_args
    assert kwargs.get("use_critic") is True
    # ...as a FOREGROUND call, never is_background. The verifier is invoked
    # from inside a live user request; an is_background critic call would
    # park on _wait_for_foreground_clear waiting for THAT request to end —
    # a self-deadlock that hangs the turn. A bounded timeout must be set so
    # an unreachable node falls through instead of blocking.
    assert kwargs.get("is_background") is not True
    assert kwargs.get("timeout") is not None
    # ...with thinking DISABLED and a small token cap — the verdict is a
    # tiny JSON object; a <think> prelude is pure latency on an off-host
    # judge model. Both switches (portable + chat-template) must be set.
    #
    # ⚠ THIS IS THE NON-PRODUCTION BRANCH. `bin/start-ghost-agent.sh:293`
    # exports GHOST_CRITIC_NO_THINK=0, so the live agent runs the `else`
    # arm and passes the payload through untouched. This test only reached
    # the no-think arm because pytest leaves the variable unset and the
    # default is "1". See the sibling test below, which covers what
    # production actually does — it had NO coverage until R5 (replacing the
    # live branch with `raise AssertionError` passed 188 tests).
    critic_payload = args[0] if args else kwargs.get("payload")
    assert critic_payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert critic_payload["messages"][-1]["content"].rstrip().endswith("/no_think")
    assert critic_payload["max_tokens"] <= 512
    # ...and the worker route was never reached.
    llm.route.assert_not_awaited()


@pytest.mark.asyncio
async def test_verifier_falls_back_to_worker_when_no_critic_pool():
    llm = MagicMock()
    llm.critic_clients = []  # no critic pool
    llm.route = AsyncMock(return_value=_VERDICT_JSON)
    llm.chat_completion = AsyncMock(return_value=_completion(_VERDICT_JSON))

    verifier = Verifier(llm_client=llm)
    result = await verifier._call_llm("is it so?")

    assert result["verdict"] == "CONFIRMED"
    # Legacy path: worker route consulted, critic pool branch skipped.
    llm.route.assert_awaited()


@pytest.mark.asyncio
async def test_verifier_critic_pool_failure_falls_through():
    """A throwing critic pool must not crash the verdict — it falls
    through to the worker route / direct call."""
    llm = MagicMock()
    llm.critic_clients = [{"url": "http://mini:8001", "model": "qwen3:9b"}]
    llm.chat_completion = AsyncMock(side_effect=Exception("critic offline"))
    llm.route = AsyncMock(return_value=_VERDICT_JSON)

    verifier = Verifier(llm_client=llm)
    result = await verifier._call_llm("is it so?")

    assert result["verdict"] == "CONFIRMED"
    llm.route.assert_awaited()


@pytest.mark.asyncio
async def test_the_LIVE_critic_config_passes_the_payload_through_untouched(
        monkeypatch):
    """The branch the shipping agent runs: GHOST_CRITIC_NO_THINK=0.

    Suppressing thinking on this judge was benched and REJECTED — it
    produced false REFUTEs — so the live config deliberately leaves the
    payload alone. That decision was carried entirely by an env var read at
    IMPORT time, so no test could set it: the branch production actually
    executes had zero coverage, and replacing it with `raise AssertionError`
    passed 188 tests across ten verifier files (R5 lens B). Meanwhile the
    test above pinned the arm that is switched OFF live.
    """
    monkeypatch.setenv("GHOST_CRITIC_NO_THINK", "0")
    llm = MagicMock()
    llm.critic_clients = [{"url": "http://mini:8001", "model": "qwen3:9b"}]
    llm.chat_completion = AsyncMock(return_value=_completion(_VERDICT_JSON))
    llm.route = AsyncMock(return_value=None)

    verifier = Verifier(llm_client=llm)
    result = await verifier._call_llm("is it so?")
    assert result

    args, kwargs = llm.chat_completion.await_args
    payload = args[0] if args else kwargs.get("payload")
    assert "chat_template_kwargs" not in payload, (
        "thinking was suppressed on the critic despite "
        "GHOST_CRITIC_NO_THINK=0 — this judge produced false REFUTEs "
        "without a reasoning prelude, which is why the switch exists")
    assert not payload["messages"][-1]["content"].rstrip().endswith(
        "/no_think"), "the soft switch leaked into the live payload"
    assert kwargs.get("use_critic") is True
    assert kwargs.get("timeout") is not None
    assert kwargs.get("slot_wait") is not None, (
        "the critic leg inherits the 90s operator ceiling; worker and critic "
        "are the same physical box, so the pair queues on it twice per "
        "verdict")


@pytest.mark.asyncio
@pytest.mark.parametrize("switch_on", [True, False])
async def test_a_json_only_call_turns_thinking_off_on_every_pool(monkeypatch, switch_on):
    """The correction judge asks with ``json_only=True``.

    World where it fails: the worker or the main model spends its budget on
    thinking before a 60-token answer, or GHOST_VERIFY_STAGE_NO_THINK=0 no
    longer lets it think."""
    from ghost_agent.core import verifier as V
    monkeypatch.setattr(V, "_STAGE_NO_THINK", switch_on)
    seen = []

    class _LLM:
        critic_clients = None
        foreground_requests = 1

        async def route(self, task, payload, **kwargs):
            seen.append(payload)
            return None                     # the worker had nothing: the main model is asked

        async def chat_completion(self, payload, **kwargs):
            seen.append(payload)
            return _completion('{"contradicts": true}')

    out = await Verifier(llm_client=_LLM())._call_llm("is it so?", json_only=True)
    assert out == {"contradicts": True}
    assert len(seen) == 2
    for p in seen:
        assert p["messages"][0]["content"].rstrip().endswith("/no_think") is switch_on
        assert ("chat_template_kwargs" in p) is switch_on

    seen.clear()
    await Verifier(llm_client=_LLM())._call_llm("is it so?")
    assert all("chat_template_kwargs" not in p for p in seen) and len(seen) == 2


@pytest.mark.asyncio
async def test_an_unreadable_answer_goes_on_to_the_next_pool():
    """World where it fails: prose from the critic, or from the worker, ends
    the call with no answer although the main model was there to ask."""
    asked = []

    class _LLM:
        critic_clients = [{"url": "http://mini.example.org"}]
        foreground_requests = 1

        async def route(self, task, payload, **kwargs):
            asked.append("worker")
            return "I would say it is fine."

        async def chat_completion(self, payload, **kwargs):
            asked.append("critic" if kwargs.get("use_critic") else "main")
            return _completion("no JSON here" if kwargs.get("use_critic") else _VERDICT_JSON)

    out = await Verifier(llm_client=_LLM())._call_llm("is it so?")
    assert asked == ["critic", "worker", "main"]
    assert out["verdict"] == "CONFIRMED"


@pytest.mark.asyncio
@pytest.mark.parametrize("live, background", [(0, True), (1, False)])
async def test_the_critic_call_is_background_only_when_no_request_is_live(live, background):
    """World where it fails: a check made while nobody waits counts as a live
    user and holds back the idle work."""
    seen = {}

    class _LLM:
        critic_clients = [{"url": "http://mini.example.org"}]
        foreground_requests = live

        async def chat_completion(self, payload, **kwargs):
            seen.update(kwargs)
            return _completion(_VERDICT_JSON)

    await Verifier(llm_client=_LLM())._call_llm("is it so?")
    assert seen["use_critic"] is True and bool(seen.get("is_background")) is background


@pytest.mark.asyncio
async def test_a_main_model_that_says_nothing_is_a_warning(monkeypatch):
    """World where it fails: the call ends with no answer and no line says so."""
    from ghost_agent.utils import logging as L
    lines = []
    monkeypatch.setattr(L, "pretty_log", lambda t, m, **k: lines.append((m, k.get("level"))))

    class _LLM:
        critic_clients = None
        foreground_requests = 1

        async def chat_completion(self, payload, **kwargs):
            return {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}

    assert await Verifier(llm_client=_LLM())._call_llm("is it so?") == {}
    assert [lv for m, lv in lines if "NO content" in m and "length" in m] == ["WARNING"]
