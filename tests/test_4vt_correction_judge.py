"""§4VT — the correction judge's ruling is read (2026-11-30, review of character, mood and tone).

`Verifier._call_llm` returns the judge's JSON already parsed; `_adjudicate_correction` read it as a chat
completion, so every ruling was "no judge ruled": 13 judge calls from 2026-11-11 to 11-30, 0 rulings, 0
correction events ever. Every test here drives the REAL `Verifier._call_llm` over a fake model client — the
earlier pins faked that call itself, with the one shape it never returns.
"""
from unittest.mock import AsyncMock

import pytest

from ghost_agent.core.verifier import Verifier
from ghost_agent.distill.user_correction import adjudication_ruling
from tests.test_4tc_mood_hooks import HISTORY, _mood, _traj_agent, owner  # noqa: F401 — `owner` is a fixture

WRONG = [{"role": "user", "content": "how far is Tripoli from Athens by car?"},
         {"role": "assistant", "content": "About 220 km, roughly 2 h 15 m."},
         {"role": "user", "content": "well you are wrong. its only 160 km away"}]


def _chat(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


class _Client:
    """A model client with a critic pool, as in production (`--critic-nodes`)."""
    def __init__(self, content, *, critic=True, raises=None):
        self.critic_clients = [{"url": "http://critic.invalid", "model": "judge"}] if critic else []
        self.calls = []
        self._content, self._raises = content, raises

    async def chat_completion(self, payload, **kw):
        self.calls.append((payload, kw))
        if self._raises:
            raise self._raises
        return _chat(self._content)


def _agent(tmp_path, client):
    agent = _traj_agent(tmp_path)
    agent.context.verifier = Verifier(client)
    agent._prior_turn_changed_mid_turn = lambda messages: False
    return agent


@pytest.mark.parametrize("content,ruling", [
    ('{"correct": true}', True), ('{"corrects": true}', True), ('{"correct": false}', False),
    ('{"corrects": false}', False), ("I think so", None), ('{"is_correct": true}', None), ("", None),
])
async def test_the_real_judge_call_gives_a_ruling(tmp_path, content, ruling):
    """The True and False rows fail in the world of 11-11 to 11-30 (the parsed object has no "choices", so
    every ruling read None); the others are answers that are no ruling in either world."""
    client = _Client(content)
    agent = _agent(tmp_path, client)
    assert await agent._adjudicate_correction(WRONG, WRONG[-1]["content"]) is ruling
    assert len(client.calls) >= 1 and client.calls[0][1].get("use_critic") is True


async def test_a_judge_that_cannot_be_reached_has_not_ruled(tmp_path):
    agent = _agent(tmp_path, _Client("", raises=RuntimeError("node down")))
    assert await agent._adjudicate_correction(WRONG, WRONG[-1]["content"]) is None


async def test_a_ruling_through_the_real_call_lowers_the_mood(tmp_path, owner):  # noqa: F811
    agent = _agent(tmp_path, _Client('{"correct": true}'))
    await agent._promote_prior_turn_after_judge(HISTORY, "no, he is nine")
    v = _mood(agent)
    assert (v.p, v.label, v.intensity) == (-0.27, "down", 1)
    assert v.cause == "the owner corrected one of my replies"


async def test_a_no_through_the_real_call_moves_nothing(tmp_path, owner):  # noqa: F811
    agent = _agent(tmp_path, _Client('{"correct": false}'))
    await agent._promote_prior_turn_after_judge(HISTORY, "no, he is nine")
    assert _mood(agent).neutral


@pytest.mark.parametrize("result,ruling", [
    ({"correct": True}, True), ({"corrects": False}, False), (_chat('{"correct": true}'), True),
    (_chat('{"corrects": false}'), False), (_chat(None), None), ({"choices": []}, None), ({}, None), (None, None),
    ('{"correct": true}', None), ([1], None), ({"is_correct": True}, None), ({"correct": True, "sure": True}, None),
    ({"corrects": "true"}, None), ({"corrects": 1}, None),
    # review: the parsed object is read by its own top-level keys, never searched as text
    ({"analysis": {"corrects": False}, "corrects": True}, True),
    ({"corrects": True, "evidence": {"quote": "x"}}, True), ({"corrects": False, "reason": "said {x}"}, False),
])
def test_the_ruling_in_what_the_judge_call_returns(result, ruling):
    assert adjudication_ruling(result) is ruling


@pytest.mark.parametrize("content,ruling", [('{"correct": true}', True), ('{"correct": false}', False)])
async def test_without_a_critic_pool_the_ruling_still_arrives(tmp_path, content, ruling):
    """The last-resort leg (no critic pool, no worker route): a direct call, parsed the same way."""
    client = _Client(content, critic=False)
    agent = _agent(tmp_path, client)
    assert await agent._adjudicate_correction(WRONG, WRONG[-1]["content"]) is ruling
    assert client.calls and not client.calls[0][1].get("use_critic")


async def test_a_yes_marks_the_previous_turn_and_a_no_keeps_the_phrase_test_out(tmp_path, owner):  # noqa: F811
    """What the ruling is handed to: True and False are both passed on (False is a judge that looked and said
    no — it must not arrive as None, which restores the phrase test)."""
    from unittest.mock import MagicMock
    for content, ruling in (('{"correct": true}', True), ('{"correct": false}', False)):
        agent = _agent(tmp_path, _Client(content))
        agent._maybe_promote_prior_turn_via_user_correction = MagicMock()
        await agent._promote_prior_turn_after_judge(HISTORY, "no, he is nine")
        assert agent._maybe_promote_prior_turn_via_user_correction.call_args.kwargs["contradicts"] is ruling
