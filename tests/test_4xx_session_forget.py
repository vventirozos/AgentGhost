"""§4XX (12-17): DELETE /api/sessions/{id} also forgets what the agent keeps beside the messages under that id.

The dashboard's /clear deletes the stored conversation and goes on under the same id; the next message was still told
"WORK ALREADY DONE IN THIS CONVERSATION" and stayed in the old project."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from ghost_agent.api import routes as R
from ghost_agent.core import step_memory as SM
from ghost_agent.core import task_state as TS
from ghost_agent.core.sessions import SessionStore
from ghost_agent.core.turns import TurnRegistry
from ghost_agent.memory.projects import ProjectStore
from ghost_agent.tools import checklist as CL

from types import SimpleNamespace as _NS
_REQ = _NS(headers={})        # §5AO: the route reads the caller marks


class Pad(dict):
    def set(self, k, v, namespace=None):
        self[k] = v

    def delete(self, k):
        self.pop(k, None)


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    store = SessionStore(tmp_path / "sessions")
    c = SimpleNamespace(scratchpad=Pad(), project_store=ProjectStore(tmp_path / "projects"), sessions=store,
                        session_store=store, memory_dir=tmp_path / "system" / "memory", turns=TurnRegistry())
    agent = SimpleNamespace(context=c, turn_registry=c.turns)
    monkeypatch.setattr(R, "get_agent", lambda _r: agent)
    pid = c.project_store.create_project("Trip")
    c.pid = pid if isinstance(pid, str) else pid["id"]
    for sid in ("mine", "other", "slack:dm:U1"):
        SM.store_last_work(sid, "ran ls")
        TS.persist_state_of_work(c.scratchpad, sid, "half done")
        c.project_store.set_focus(sid if sid.startswith("slack:") else f"session:{sid}", c.pid)
    yield c
    for sid in ("mine", "other", "slack:dm:U1"):
        SM.forget_last_work(sid)


def _kept(c, sid):
    key = sid if sid.startswith("slack:") else f"session:{sid}"
    return bool(SM.recall_last_work(sid)), bool(TS.recall_state_of_work(c.scratchpad, sid)), c.project_store.get_focus(key) == c.pid


async def test_a_deleted_session_leaves_nothing_for_the_next_message_under_its_id(ctx):
    ctx.sessions.append_turn("mine", [{"role": "user", "content": "hi"}], "hello")
    assert _kept(ctx, "mine") == (True, True, True)
    r = await R.sessions_delete(_REQ, "mine")
    assert r.status_code == 200 and ctx.sessions.get("mine") is None
    assert _kept(ctx, "mine") == (False, False, False)
    assert _kept(ctx, "other") == (True, True, True)


async def test_the_notes_go_even_when_no_message_was_stored(ctx):
    with pytest.raises(HTTPException) as e:
        await R.sessions_delete(_REQ, "mine")
    assert e.value.status_code == 404 and _kept(ctx, "mine") == (False, False, False)


# (§5BE K4: the exact key of a Slack conversation is one since `/clear` works in a DM — test_5be_slack.py)
@pytest.mark.parametrize("sid", [" slack:dm:U1", " other"])
async def test_an_id_that_is_no_session_forgets_nothing(ctx, sid):
    with pytest.raises(HTTPException) as e:
        await R.sessions_delete(_REQ, sid)
    assert e.value.status_code == 404
    assert _kept(ctx, "slack:dm:U1") == _kept(ctx, "other") == (True, True, True)


def _list(c, key):
    scope = CL.scope_key(SimpleNamespace(current_project_id=c.pid)) if key == "project" else _scope(key)
    CL._save(c, scope, {"items": [{"id": 1, "title": "T", "check": "true", "status": "open"}]})
    return scope


def _scope(key):
    from ghost_agent.utils.logging import conversation_key_context
    tok = conversation_key_context.set(key)
    try:
        return CL.scope_key(SimpleNamespace(current_project_id=None))      # the name the tool itself uses
    finally:
        conversation_key_context.reset(tok)


async def test_the_conversations_checklist_goes_and_a_projects_stays(ctx):
    mine, other, project = _list(ctx, "session:mine"), _list(ctx, "session:other"), _list(ctx, "project")
    with pytest.raises(HTTPException):
        await R.sessions_delete(_REQ, "mine")
    assert not CL.load(ctx, mine)["items"] and CL.load(ctx, other)["items"] and CL.load(ctx, project)["items"]


async def test_unread_messages_go_with_the_conversation(ctx):
    for sid in ("mine", "other"):
        with ctx.turns._lock:
            ctx.turns._add_leftovers_locked(sid, "owner", [{"text": "and the ferry?", "ts": 1.0}], tag="")
    with pytest.raises(HTTPException):
        await R.sessions_delete(_REQ, "mine")
    assert ctx.turns.take_leftovers("mine", kind="owner") == []
    assert ctx.turns.take_leftovers("other", kind="owner") == ["and the ferry?"]


async def test_a_running_request_would_store_it_again_so_nothing_is_deleted(ctx):
    ctx.sessions.append_turn("mine", [{"role": "user", "content": "hi"}], "hello")
    turn = ctx.turns.register("r1", session_id="mine", kind="owner")          # still waiting counts too
    with pytest.raises(HTTPException) as e:
        await R.sessions_delete(_REQ, "mine")
    assert e.value.status_code == 409 and "still running" in e.value.detail
    assert ctx.sessions.get("mine") is not None and _kept(ctx, "mine") == (True, True, True)
    ctx.turns.unregister("r1", turn)
    assert (await R.sessions_delete(_REQ, "mine")).status_code == 200


async def test_another_conversations_request_is_no_reason_to_refuse(ctx):
    ctx.sessions.append_turn("mine", [{"role": "user", "content": "hi"}], "hello")
    ctx.turns.register("r1", session_id="other", kind="owner")
    assert (await R.sessions_delete(_REQ, "mine")).status_code == 200


async def test_a_file_that_cannot_be_removed_is_not_answered_as_gone(ctx, monkeypatch):
    ctx.sessions.append_turn("mine", [{"role": "user", "content": "hi"}], "hello")

    real = Path.unlink

    def _refuse(self, *a, **k):
        if self.name == "mine.json":             # the conversation itself, not a note beside it
            raise PermissionError("read-only")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", _refuse)
    with pytest.raises(HTTPException) as e:
        await R.sessions_delete(_REQ, "mine")
    assert e.value.status_code == 500 and ctx.sessions.get("mine") is not None


async def test_notes_that_cannot_be_forgotten_leave_the_messages(ctx, monkeypatch):
    ctx.sessions.append_turn("mine", [{"role": "user", "content": "hi"}], "hello")

    def _locked(_key):
        raise RuntimeError("database is locked")
    monkeypatch.setattr(ctx.project_store, "clear_focus", _locked)
    with pytest.raises(HTTPException) as e:
        await R.sessions_delete(_REQ, "mine")
    assert e.value.status_code == 500 and ctx.sessions.get("mine") is not None


async def test_without_a_session_store_the_notes_still_go(ctx):
    ctx.session_store = None
    with pytest.raises(HTTPException) as e:
        await R.sessions_delete(_REQ, "mine")
    assert e.value.status_code == 404 and _kept(ctx, "mine") == (False, False, False)


async def test_an_agent_without_those_stores_still_deletes(ctx):
    ctx.sessions.append_turn("mine", [{"role": "user", "content": "hi"}], "hello")
    ctx.scratchpad = ctx.project_store = None
    assert (await R.sessions_delete(_REQ, "mine")).status_code == 200
