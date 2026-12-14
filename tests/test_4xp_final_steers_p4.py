"""§4XP P4: `agent._final_reply_steer` — the one call the turn loop makes at each steer point. The facts it builds
from the loop's values, the stage it asks, the latch it marks, the look request set it keeps."""
from __future__ import annotations

import types

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import final_steers as FS


def _agent(**kw):
    a = types.SimpleNamespace(context=types.SimpleNamespace(sandbox_dir=None), available_tools={"web_search": None},
                              suppress_meta_task_nudges=False, _scoped_sandbox_for=lambda pid: "/nowhere")
    a.__dict__.update(kw)
    return a


@pytest.fixture
def spy(monkeypatch):
    seen = []
    answer = {"p": None}

    async def arbitrate(facts, latch, stage=FS.STAGE_REPLY):
        seen.append((facts, latch, stage, latch.look_fired))
        return answer["p"]
    monkeypatch.setattr(FS, "arbitrate", arbitrate)
    monkeypatch.setattr(A, "_is_task_turn", lambda ctx: False)
    return seen, answer


async def _call(agent, latch, stage="reply", req_id="r1", **kw):
    args = dict(msg={"role": "assistant", "content": "d"}, final_ai_content="", req_id=req_id, clean_ui="d",
                ui_content="d", last_user_content="q", turn=1, max_turns=40, is_final=False, forced=False,
                stop=False, tools_run=[], raw_called=set(), messages=[])
    args.update(kw)
    return await A._final_reply_steer(agent, stage, latch=latch, **args)


@pytest.mark.parametrize("stage,expect", [("reply", FS.STAGE_REPLY), ("after_recovery", ("meta_task",))])
async def test_each_stage_asks_its_own_kinds(spy, stage, expect):
    seen, _ = spy
    assert await _call(_agent(), FS.Latch(), stage) is None
    assert seen[0][2] == expect


@pytest.mark.parametrize("kind_of_request,public", [("owner", False), ("owner", True), ("probe", False)])
async def test_the_facts_carry_who_asked_and_where_it_goes(spy, monkeypatch, kind_of_request, public):
    import ghost_agent.utils.logging as L
    seen, _ = spy
    monkeypatch.setattr(L, "request_kind", lambda: kind_of_request)
    monkeypatch.setattr(A, "reply_is_public", lambda: public)
    await _call(_agent(), FS.Latch())
    f = seen[0][0]
    assert f.owner_request == (kind_of_request == "owner") and f.public_reply == public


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
    assert [s[3] for s in seen] == [True, False]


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
    assert [s[3] for s in seen[1:]] == [True, False]


@pytest.mark.parametrize("kind,attr", [("announced_work", "work_nudge_used"), ("notify", "notify_fired"),
                                       ("promise", "promise_fired"), ("meta_task", "meta_fired")])
async def test_a_fired_steer_marks_its_once_flag(spy, kind, attr):
    _, answer = spy
    answer["p"] = FS.Proposal(kind, "T", keep_draft=kind != "meta_task", log_title="x")
    latch = FS.Latch()
    await _call(_agent(), latch)
    assert getattr(latch, attr) is True
