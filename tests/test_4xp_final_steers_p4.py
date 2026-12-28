"""§4XP P4: `agent._final_reply_steer` — the one call the turn loop makes when a generation ends without a tool call. The facts it builds
from the loop's values, the latch it marks, the look request set it keeps."""
from __future__ import annotations

import types

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import final_steers as FS


def _agent(**kw):
    a = types.SimpleNamespace(context=types.SimpleNamespace(sandbox_dir=None), available_tools={"web_search": None},
                              _scoped_sandbox_for=lambda pid: "/nowhere")
    a.__dict__.update(kw)
    return a


@pytest.fixture
def spy(monkeypatch):
    seen = []
    answer = {"p": None}

    async def arbitrate(facts, latch):
        seen.append((facts, latch, latch.look_fired))
        return answer["p"]
    monkeypatch.setattr(FS, "arbitrate", arbitrate)
    monkeypatch.setattr(A, "_is_task_turn", lambda ctx: False)
    return seen, answer


async def _call(agent, latch, req_id="r1", **kw):
    args = dict(msg={"role": "assistant", "content": "d"}, final_ai_content="", req_id=req_id, clean_ui="d",
                ui_content="d", last_user_content="q", turn=1, max_turns=40, is_final=False, forced=False,
                stop=False, tools_run=[], messages=[])
    args.update(kw)
    return await A._final_reply_steer(agent, latch=latch, **args)


async def test_the_look_time_left_is_above_the_report_floor(spy, monkeypatch):
    seen, _ = spy
    monkeypatch.setattr(A._glog, "request_remaining_s", lambda rid: 1000.0)
    monkeypatch.setattr(A._glog, "request_deadline_s", lambda rid: 3600.0)
    monkeypatch.setattr(A, "effective_report_floor", lambda deadline, rid: 300.0)
    await _call(_agent(), FS.Latch())
    assert seen[0][0].look_time_left() == 700.0


async def test_a_request_already_looked_at_keeps_its_look_latch(spy):
    """Requests share the agent's look set by id (the latch object is per request; the set outlives it)."""
    seen, _ = spy
    await _call(_agent(_look_steered_reqs={"r1": True}), FS.Latch(), req_id="r1")
    await _call(_agent(_look_steered_reqs={"r1": True}), FS.Latch(), req_id="r2")
    assert [s[2] for s in seen] == [True, False]


async def test_a_look_goes_into_the_set_and_the_oldest_of_too_many_drops(spy):
    _, answer = spy
    answer["p"] = FS.Proposal("look", "LOOK", log_title="Look Steer", log_level="INFO")
    reqs = {f"old{i}": True for i in range(A._LOOK_REQS_MAX)}
    agent, latch, msgs = _agent(_look_steered_reqs=reqs), FS.Latch(), []
    assert await _call(agent, latch, req_id="new", messages=msgs) == ""
    assert len(reqs) == A._LOOK_REQS_MAX == 512 and "old0" not in reqs and "old1" in reqs and reqs["new"] is True
    assert latch.look_fired and msgs[-1] == {"role": "user", "content": "LOOK"}


async def test_the_set_is_made_on_the_first_look(spy):
    _, answer = spy
    answer["p"] = FS.Proposal("look", "LOOK", log_title="Look Steer")
    agent = _agent()
    await _call(agent, FS.Latch(), req_id="r9")
    assert agent._look_steered_reqs == {"r9": True}


async def test_a_request_without_an_id_keeps_its_look_to_itself(spy):
    """§4XP P7 (proposal 5): no id → only the request's own latch; it used to share the key "" with every other
    id-less request, so the first one's look silenced all later ones."""
    seen, answer = spy
    answer["p"] = FS.Proposal("look", "LOOK", log_title="Look Steer")
    agent, first = _agent(), FS.Latch()
    await _call(agent, first, req_id=None)
    assert getattr(agent, "_look_steered_reqs", None) in (None, {}) and first.look_fired
    answer["p"] = None
    await _call(agent, first, req_id=None)                   # same request again: its own latch holds
    await _call(agent, FS.Latch(), req_id=None)              # another id-less request: free
    assert [s[2] for s in seen[1:]] == [True, False]


@pytest.mark.parametrize("kind,attr", [("announced_work", "work_nudge_used"), ("promise", "promise_fired")])
async def test_a_fired_steer_marks_its_once_flag(spy, kind, attr):
    _, answer = spy
    answer["p"] = FS.Proposal(kind, "T", log_title="x")
    latch = FS.Latch()
    await _call(_agent(), latch)
    assert getattr(latch, attr) is True
