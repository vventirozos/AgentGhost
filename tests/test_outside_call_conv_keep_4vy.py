"""§4VY (bug 2026-12-03): outside calls refused for ever under GHOST_CONV_KEEP.

The fly-sim scientist brackets each llama call with POST
/api/slot/outside-call start/end and retries a refused start every 20 s.
Under GHOST_CONV_KEEP `slot_kept` has no window: a conversation owns the slot
until another call needs it — and the route refused while it did, so after
an image conversation ended at 12:56:59 the scientist was refused for as
long as nothing else came. Background calls get past the same state by
saving the conversation first (`_conv_before_background`); now the outside
start does too (`GhostAgent._conv_before_outside`), and the conversation's
next request restores it from disk — not the bare head (`_slot_switch_before`'s
outside branch tries the conversation file first; §4VX r2's open item).

A live request still refuses without any save; without GHOST_CONV_KEEP the
keep window is as before. Refusals name the caller in the log.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from ghost_agent.api import routes
from ghost_agent.core import head_saves as H
from ghost_agent.core import llm as L
from tests.test_4ro_head_saves import _as_wait, _switch_env, _turn, _warm_with_file, warm  # noqa: F401
from tests.test_4rv_conv_keep import _conv_env, conv, cwarm  # noqa: F401


async def _start(agent, body, *, disconnected=False, lines=None, monkeypatch=None):
    if monkeypatch is not None and lines is not None:
        monkeypatch.setattr(routes, "pretty_log", lambda title, text, icon=None, **k: lines.append(text))
    req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(agent=agent)))

    async def _json():
        return body

    async def _disc():
        return disconnected
    req.json = _json
    req.is_disconnected = _disc

    async def _body():
        import json as _j
        return _j.dumps(await _json()).encode()
    req.body = _body
    resp = await routes.api_slot_outside_call(req)
    return resp.status_code, json.loads(resp.body)


async def _kept(cwarm, monkeypatch):
    """sess-a's conversation owns the slot (its call was the last one), no request live."""
    agent, llm, st = cwarm
    await _warm_with_file(agent, st, quiet=True)
    assert callable(llm.before_background_dispatch)
    _switch_env(agent, llm, st, monkeypatch, slot=40000)
    _conv_env(agent, llm, st, monkeypatch)
    llm._outside_slot_dirty = False
    llm._outside_call_live = False
    llm.foreground_requests = 0
    llm._main_streams_open = 0
    assert L.slot_kept(llm)
    st["lines"].clear()
    return agent, llm, st


async def test_a_kept_conversation_is_saved_and_the_outside_call_let_in(cwarm, monkeypatch):
    agent, llm, st = await _kept(cwarm, monkeypatch)
    rlines = []
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"},
                              lines=rlines, monkeypatch=monkeypatch)
    assert (code, body) == (200, {"ok": True})
    assert len(st["conv_saves"]) == 1 and st["conv_saves"][0][0] == H.conv_key("id", "sess-a")
    assert llm._slot_session is None and not L.slot_kept(llm)
    assert llm._outside_call_live is True and llm._outside_slot_dirty is True
    assert any("saved to disk before an outside 'fly-scientist' call" in m for m in st["lines"])
    assert rlines == ["call started"]


async def test_a_request_that_starts_during_the_save_refuses_and_marks_nothing(cwarm, monkeypatch):
    agent, llm, st = await _kept(cwarm, monkeypatch)

    async def idle(base, late, stop=None):
        llm.foreground_requests = 1                       # the owner's next message arrived
        return not stop()
    monkeypatch.setattr(agent, "_slot_wait", _as_wait(idle))
    rlines = []
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"},
                              lines=rlines, monkeypatch=monkeypatch)
    assert code == 409 and body["reason"] == "a request started during the conversation save"
    assert llm._outside_call_live is False and llm._outside_slot_dirty is False
    assert llm._slot_session == "sess-a"                  # the request may be its next one
    assert rlines == ["call refused (fly-scientist): a request started during the conversation save"]


async def test_a_request_that_starts_after_the_save_landed_still_refuses(cwarm, monkeypatch):
    agent, llm, st = await _kept(cwarm, monkeypatch)
    save = H.save

    def save_then_request(*a, **k):
        r = save(*a, **k)
        llm.foreground_requests = 1
        return r
    monkeypatch.setattr(H, "save", save_then_request)
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"})
    assert code == 409 and "request started" in body["reason"]
    assert len(st["conv_saves"]) == 1 and llm._outside_call_live is False
    assert llm._outside_slot_dirty is False


async def test_a_stream_that_opens_during_the_save_refuses(cwarm, monkeypatch):
    agent, llm, st = await _kept(cwarm, monkeypatch)

    async def idle(base, late, stop=None):
        llm._main_streams_open = 1
        return not stop()
    monkeypatch.setattr(agent, "_slot_wait", _as_wait(idle))
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"})
    assert code == 409 and llm._outside_call_live is False and st["conv_saves"] == []


@pytest.mark.parametrize("live", ["request", "stream"])
async def test_a_live_request_refuses_without_any_save(cwarm, monkeypatch, live):
    agent, llm, st = await _kept(cwarm, monkeypatch)
    if live == "request":
        llm.foreground_requests = 1
    else:
        llm._main_streams_open = 1
    rlines = []
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"},
                              lines=rlines, monkeypatch=monkeypatch)
    assert code == 409 and body["reason"].endswith("request(s) live")
    assert st["conv_saves"] == [] and llm._slot_session == "sess-a"
    assert llm._outside_call_live is False and llm._outside_slot_dirty is False
    assert rlines and rlines[0].startswith("call refused (fly-scientist): ")


async def test_a_failed_save_refuses_once_and_the_next_start_gets_in(cwarm, monkeypatch):
    agent, llm, st = await _kept(cwarm, monkeypatch)
    monkeypatch.setattr(H, "save", lambda *a, **k: (False, "HTTPError 500"))
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"})
    assert code == 409 and "not saved to disk" in body["reason"]
    assert llm._outside_call_live is False
    # the record was let go (as for a background call): the retry is not refused for ever
    assert (await _start(agent, {"state": "start", "label": "fly-scientist"}))[0] == 200


async def test_a_caller_that_left_during_the_save_is_not_marked_live(cwarm, monkeypatch):
    """fly-sim's start has a 30 s timeout; a longer save must not leave a
    'live' outside call that never sends its end."""
    agent, llm, st = await _kept(cwarm, monkeypatch)
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"}, disconnected=True)
    assert code == 409 and "left" in body["reason"]
    assert llm._outside_call_live is False and llm._outside_slot_dirty is False
    assert len(st["conv_saves"]) == 1 and not L.slot_kept(llm)   # on disk; its next start gets in


async def test_without_conv_keep_the_keep_window_is_as_before(cwarm, monkeypatch):
    agent, llm, st = await _kept(cwarm, monkeypatch)
    monkeypatch.setenv(L.CONV_KEEP_ENV, "0")
    monkeypatch.delenv("GHOST_SLOT_KEEP_S", raising=False)
    llm._slot_session_used = time.monotonic() - 10       # inside the 600 s window
    rlines = []
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"},
                              lines=rlines, monkeypatch=monkeypatch)
    assert code == 409 and body["reason"] == "a conversation keeps the slot"
    assert st["conv_saves"] == [] and llm._slot_session == "sess-a"
    assert rlines == ["call refused (fly-scientist): a conversation keeps the slot"]
    llm._slot_session_used = time.monotonic() - 700      # past it
    assert (await _start(agent, {"state": "start", "label": "fly-scientist"}))[0] == 200
    assert st["conv_saves"] == []


async def test_conv_keep_without_the_hook_keeps_the_window(cwarm, monkeypatch):
    agent, llm, st = await _kept(cwarm, monkeypatch)
    llm.before_background_dispatch = None
    monkeypatch.delenv("GHOST_SLOT_KEEP_S", raising=False)
    llm._slot_session_used = time.monotonic() - 10
    code, body = await _start(agent, {"state": "start", "label": "x"})
    assert code == 409 and body["reason"] == "a conversation keeps the slot" and st["conv_saves"] == []


async def test_an_unlabelled_refusal_says_so(cwarm, monkeypatch):
    agent, llm, st = await _kept(cwarm, monkeypatch)
    llm.foreground_requests = 2
    rlines = []
    await _start(agent, {"state": "start"}, lines=rlines, monkeypatch=monkeypatch)
    assert rlines == ["call refused (unlabelled): 2 request(s) live"]


# ── the conversation's next request gets it back from disk ─────────────────

async def _after_outside_call(cwarm, monkeypatch):
    agent, llm, st = await _kept(cwarm, monkeypatch)
    assert (await _start(agent, {"state": "start", "label": "fly-scientist"}))[0] == 200
    assert (await _start(agent, {"state": "end", "label": "fly-scientist"}))[0] == 200
    assert L.outside_slot_dirty(llm)
    st["order"].clear()
    st["restores"].clear()
    st["lines"].clear()
    return agent, llm, st


async def test_the_next_request_restores_the_conversation_not_the_bare_head(cwarm, monkeypatch):
    from ghost_agent.utils.logging import request_id_context, slot_session_context
    agent, llm, st = await _after_outside_call(cwarm, monkeypatch)
    ckey = st["conv_saves"][0][0]
    t1, t2 = slot_session_context.set("sess-a"), request_id_context.set("req-next")
    try:
        await agent._slot_switch_before(_turn(st))
    finally:
        slot_session_context.reset(t1)
        request_id_context.reset(t2)
    assert st["restores"] == [ckey]                         # the conversation's file, not the head's
    assert llm._slot_session == "sess-a" and llm._slot_request == "req-next"
    assert not L.outside_slot_dirty(llm)
    assert any("restored from disk in" in m for m in st["lines"])
    assert not any("over an outside call" in m for m in st["lines"])


async def test_another_conversation_without_a_file_after_an_outside_call_gets_the_head(cwarm, monkeypatch):
    from ghost_agent.utils.logging import request_id_context, slot_session_context
    agent, llm, st = await _after_outside_call(cwarm, monkeypatch)
    t1, t2 = slot_session_context.set("sess-z"), request_id_context.set("req-z")
    try:
        await agent._slot_switch_before(_turn(st))
    finally:
        slot_session_context.reset(t1)
        request_id_context.reset(t2)
    assert st["restores"] == [agent._head_plan_last["key"]]
    assert not L.outside_slot_dirty(llm)
    assert any("restored the head over an outside call's state" in m for m in st["lines"])


async def test_without_conv_keep_the_outside_branch_restores_the_head(cwarm, monkeypatch):
    """Off, no conversation file is read — the §4RQ head restore, as before."""
    from ghost_agent.utils.logging import request_id_context, slot_session_context
    agent, llm, st = await _after_outside_call(cwarm, monkeypatch)
    monkeypatch.setenv(L.CONV_KEEP_ENV, "0")
    t1, t2 = slot_session_context.set("sess-a"), request_id_context.set("req-next")
    try:
        await agent._slot_switch_before(_turn(st))
    finally:
        slot_session_context.reset(t1)
        request_id_context.reset(t2)
    assert st["restores"] == [agent._head_plan_last["key"]]


async def test_an_outside_call_still_live_keeps_its_mark_after_the_conversation_restore(cwarm, monkeypatch):
    from ghost_agent.utils.logging import request_id_context, slot_session_context
    agent, llm, st = await _kept(cwarm, monkeypatch)
    assert (await _start(agent, {"state": "start", "label": "fly-scientist"}))[0] == 200
    llm._last_main_call_end = time.monotonic() + 1        # its prompt reached the slot after the save
    t1, t2 = slot_session_context.set("sess-a"), request_id_context.set("req-next")
    try:
        await agent._slot_switch_before(_turn(st))
    finally:
        slot_session_context.reset(t1)
        request_id_context.reset(t2)
    assert st["restores"] == [st["conv_saves"][0][0]]
    assert L.outside_slot_dirty(llm)                       # still live: its state may come back


# ── review r1 ───────────────────────────────────────────────────────────────

async def _next_call(agent, st, key, rid):
    from ghost_agent.utils.logging import request_id_context, slot_session_context
    t1, t2 = slot_session_context.set(key), request_id_context.set(rid)
    try:
        await agent._slot_switch_before(_turn(st))
    finally:
        slot_session_context.reset(t1)
        request_id_context.reset(t2)


async def test_a_background_call_with_the_conversations_key_gets_only_the_head(cwarm, monkeypatch):
    """r1: a background task inherits its spawning request's key; it must not
    pull that conversation's multi-GB file back in for itself."""
    agent, llm, st = await _after_outside_call(cwarm, monkeypatch)
    tok = L._BACKGROUND_DISPATCH.set(True)
    try:
        await _next_call(agent, st, "sess-a", "req-old")
    finally:
        L._BACKGROUND_DISPATCH.reset(tok)
    assert st["restores"] == [agent._head_plan_last["key"]]
    assert llm._slot_session is None


async def test_the_background_hook_marks_its_dispatch_as_background():
    seen = []
    fake = SimpleNamespace(_outside_slot_dirty=True, _outside_call_live=False, foreground_requests=0,
                           _head_ref=("h", "s"))

    async def before(payload):
        seen.append(L.background_dispatch())
    fake._before_main_dispatch = before
    import unittest.mock as um
    with um.patch.object(L, "opens_with_head", lambda p, r: True):
        await L.LLMClient._outside_head_before_background(fake, {"messages": []}, "deferred-verdict")
    assert seen == [True] and L.background_dispatch() is False


async def test_a_call_that_is_not_the_running_turns_gets_no_conversation(cwarm, monkeypatch):
    agent, llm, st = await _after_outside_call(cwarm, monkeypatch)
    agent._turn_lock_rid = "req-other"                    # another turn holds the lock
    await _next_call(agent, st, "sess-a", "req-next")
    assert st["conv_saves"][0][0] not in st["restores"]
    assert llm._slot_session is None


async def test_a_keyless_request_after_an_outside_call_gets_the_head(cwarm, monkeypatch):
    agent, llm, st = await _after_outside_call(cwarm, monkeypatch)
    await _next_call(agent, st, "", "probe-1")
    assert st["restores"] == [agent._head_plan_last["key"]]


async def test_a_refused_conversation_file_falls_back_to_the_head(cwarm, monkeypatch):
    agent, llm, st = await _after_outside_call(cwarm, monkeypatch)
    import pathlib
    ckey = st["conv_saves"][0][0]
    meta = pathlib.Path(H.head_dir()) / f"head-{ckey}.json"
    m = json.loads(meta.read_text())
    m["head"] = "another-head"                            # saved on another head
    meta.write_text(json.dumps(m))
    await _next_call(agent, st, "sess-a", "req-next")
    assert st["restores"] == [agent._head_plan_last["key"]]
    assert any("saved on another head" in x for x in st["lines"])


async def test_the_conversation_restore_records_the_level_it_leaves(cwarm, monkeypatch):
    agent, llm, st = await _after_outside_call(cwarm, monkeypatch)
    monkeypatch.setattr(agent, "_call_level", lambda payload: "medium")
    agent._slot_level = "high"
    await _next_call(agent, st, "sess-a", "req-next")
    assert agent._slot_level == "medium"


@pytest.mark.parametrize("what", ["request", "stream", "kept"])
async def test_the_gate_is_read_again_after_the_connection_check(cwarm, monkeypatch, what):
    """r1: `is_disconnected` awaits — a request (or a conversation) that came in
    then must still win."""
    agent, llm, st = await _kept(cwarm, monkeypatch)
    req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(agent=agent)))

    async def _json():
        return {"state": "start", "label": "fly-scientist"}

    async def _disc():
        if what == "request":
            llm.foreground_requests = 1
        elif what == "stream":
            llm._main_streams_open = 1
        else:
            llm._slot_session = "sess-b"
        return False
    req.json, req.is_disconnected = _json, _disc

    async def _body():
        import json as _j
        return _j.dumps(await _json()).encode()
    req.body = _body
    resp = await routes.api_slot_outside_call(req)
    assert resp.status_code == 409 and llm._outside_call_live is False


# ── review r2 ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("why", ["under the floor", "moved on"])
async def test_a_save_skipped_on_purpose_lets_the_call_in(cwarm, monkeypatch, why):
    """r2: a short conversation (under the save floor) or a slot that moved on
    has nothing worth a file — the start was refused 20 s for nothing."""
    from ghost_agent.core import agent as A
    agent, llm, st = await _kept(cwarm, monkeypatch)
    if why == "under the floor":
        st["slot"] = 28213 + 100
    else:
        llm._slot_moved_on = True
    seen = []
    real = A._conv_save_skip
    monkeypatch.setattr(A, "_conv_save_skip", lambda w: (seen.append(w), real(w)))
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"})
    assert (code, body) == (200, {"ok": True})
    assert st["conv_saves"] == [] and seen == [why]
    assert llm._outside_call_live is True and not L.slot_kept(llm)
    assert A._CONV_SAVE_NOTE.get() is None                   # the box is gone with the call


async def test_another_saves_skip_never_passes_for_this_ones_failure(cwarm, monkeypatch):
    """r3: a save in another task that skipped (under the floor) while this
    one failed — the instance marker of r2 let the outside call in over a
    conversation that is on no disk."""
    import asyncio
    from ghost_agent.core import agent as A
    agent, llm, st = await _kept(cwarm, monkeypatch)
    monkeypatch.setattr(H, "save", lambda *a, **k: (False, "HTTPError 500"))
    real_locked = agent._conv_save_locked

    async def locked(*a, **k):
        # another task's save notes a skip in ITS context while ours runs
        async def other():
            A._CONV_SAVE_NOTE.set({})
            A._conv_save_skip("under the floor")
        await asyncio.ensure_future(other())
        return await real_locked(*a, **k)
    monkeypatch.setattr(agent, "_conv_save_locked", locked)
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"})
    assert code == 409 and "not saved to disk" in body["reason"]


async def test_a_skip_outside_any_box_is_harmless():
    from ghost_agent.core import agent as A
    A._conv_save_skip("moved on")                            # a background save: no box
    assert A._CONV_SAVE_NOTE.get() is None


async def test_the_background_flag_is_reset_when_the_hook_raises():
    fake = SimpleNamespace(_outside_slot_dirty=True, _outside_call_live=False, foreground_requests=0,
                           _head_ref=("h", "s"))

    async def before(payload):
        raise RuntimeError("hook failed")
    fake._before_main_dispatch = before
    import unittest.mock as um
    with um.patch.object(L, "opens_with_head", lambda p, r: True):
        with pytest.raises(RuntimeError):
            await L.LLMClient._outside_head_before_background(fake, {"messages": []}, "x")
    assert L.background_dispatch() is False


# ── review r4 ───────────────────────────────────────────────────────────────

async def test_a_slot_that_moves_on_while_read_counts_as_moved_on_not_the_floor(cwarm, monkeypatch):
    """r4: under the floor but a call reached the slot during the read — the
    floor skip needs the conversation still there; the state is gone either
    way (moved on: let in, not a 'not saved' refusal)."""
    from ghost_agent.core import agent as A
    agent, llm, st = await _kept(cwarm, monkeypatch)

    def tokens(base):
        llm._slot_moved_on = True                          # another call took the slot meanwhile
        return 28213 + 100
    monkeypatch.setattr(H, "slot_tokens", tokens)
    seen = []
    real = A._conv_save_skip
    monkeypatch.setattr(A, "_conv_save_skip", lambda w: (seen.append(w), real(w)))
    code, _ = await _start(agent, {"state": "start", "label": "fly-scientist"})
    assert code == 200 and seen == ["moved on"] and st["conv_saves"] == []


async def test_a_file_discarded_after_the_save_counts_as_moved_on(cwarm, monkeypatch):
    agent, llm, st = await _kept(cwarm, monkeypatch)
    save = H.save

    def save_then_moved(*a, **k):
        r = save(*a, **k)
        llm._slot_moved_on = True                          # a call reached the slot during the save
        return r
    monkeypatch.setattr(H, "save", save_then_moved)
    code, _ = await _start(agent, {"state": "start", "label": "fly-scientist"})
    assert code == 200 and any("was discarded" in m for m in st["lines"])
    import pathlib
    assert not list(pathlib.Path(H.head_dir()).glob(f"head-{st['conv_saves'][0][0]}.bin"))


async def test_a_skip_with_no_box_leaves_a_later_failure_refused(cwarm, monkeypatch):
    """r4: r3's race shape — a background save skipped (no box) just before ours failed."""
    from ghost_agent.core import agent as A
    agent, llm, st = await _kept(cwarm, monkeypatch)
    A._conv_save_skip("under the floor")
    monkeypatch.setattr(H, "save", lambda *a, **k: (False, "HTTPError 500"))
    code, body = await _start(agent, {"state": "start", "label": "fly-scientist"})
    assert code == 409 and "not saved to disk" in body["reason"]
