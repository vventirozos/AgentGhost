"""§5AO: sessions, stops and notices across callers.

Worlds these fail in: a probe reading or writing the owner's conversation; a probe's stop
ending the owner's request and taking its queued messages; a cleared conversation coming
back; two appends keeping one; empty sessions pushing real ones out; an ack answered ok
with nothing saved; an outside call that never ends.
"""
import asyncio
import json
import os
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from ghost_agent.core import sessions as sessions_mod
from ghost_agent.core.sessions import SessionStore

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _5ao_app import KEY, MEMBER, OWNER, PROBE, asgi as _asgi, make_app  # noqa: E402

U = lambda t: {"role": "user", "content": t}      # noqa: E731


def _chat(c, sid, text, headers=OWNER, **extra):
    return c.post("/api/chat", json={"session_id": sid, "messages": [U(text)], **extra}, headers=headers)


# ── probe sessions ──────────────────────────────────────────────────────────

def test_a_probe_cannot_read_or_write_the_owners_session():
    app, agent = make_app()
    c = TestClient(app)
    store = agent.context.session_store
    assert _chat(c, "ownersess", "the plan is to sell the boat").status_code == 200
    before = store.get("ownersess").to_dict()
    n_seen = len(agent.seen)

    r = _chat(c, "ownersess", "probe question", headers=PROBE)
    assert r.status_code == 403 and r.json()["error"]["type"] == "NotAProbeSession"
    assert len(agent.seen) == n_seen, "the turn ran with the owner's history"
    assert store.get("ownersess").to_dict() == before
    assert c.get("/api/sessions/ownersess", headers=PROBE).status_code == 403
    assert c.delete("/api/sessions/ownersess", headers=PROBE).status_code == 403
    assert store.get("ownersess") is not None


def test_a_probes_session_is_its_own_and_out_of_the_owners_list_and_recall():
    app, agent = make_app()
    c = TestClient(app)
    store = agent.context.session_store
    _chat(c, "ownersess", "zebra giraffe from the owner")
    assert _chat(c, "probeonly", "zebra giraffe canary text", headers=PROBE).status_code == 200
    made = c.post("/api/sessions", json={"title": "t"}, headers=PROBE).json()

    assert store.get("probeonly").kind == "probe" and made["kind"] == "probe"
    assert [s["id"] for s in c.get("/api/sessions", headers=OWNER).json()["sessions"]] == ["ownersess"]
    assert {s["id"] for s in c.get("/api/sessions", headers=PROBE).json()["sessions"]} == {"probeonly", made["id"]}
    assert {s["id"] for s in c.get("/api/sessions?include_probe=true", headers=OWNER).json()["sessions"]} == {
        "ownersess", "probeonly", made["id"]}
    assert {h["session_id"] for h in store.search_messages("zebra giraffe")} == {"ownersess"}
    # a probe goes on in its own session, and the owner may open it
    assert _chat(c, "probeonly", "again", headers=PROBE).status_code == 200
    assert [m["content"] for m in agent.seen[-1][1]["messages"]][0] == "zebra giraffe canary text"
    assert c.get("/api/sessions/probeonly", headers=OWNER).status_code == 200
    assert c.delete("/api/sessions/probeonly", headers=PROBE).json() == {"deleted": True, "id": "probeonly"}


def test_a_member_request_never_touches_the_session_store():
    app, agent = make_app()
    c = TestClient(app)
    _chat(c, "ownersess", "private")
    r = _chat(c, "ownersess", "member q", headers=MEMBER)
    assert r.status_code == 200
    assert [m["content"] for m in agent.seen[-1][1]["messages"]] == ["member q"]
    assert [m["content"] for m in agent.context.session_store.get("ownersess").messages] == ["private", "the reply"]


@pytest.mark.parametrize("sid", ["my.session", "screen:1F2E", "x" * 65, ["a"], {"a": 1}])
def test_an_id_the_store_cannot_keep_is_a_key_only_and_writes_no_file(sid):
    """Clients outside this tree send their own keys; such a request is served and
    nothing is stored under a name the store would refuse."""
    app, agent = make_app()
    r = TestClient(app).post("/api/chat", json={"session_id": sid, "messages": [U("hi")]}, headers=OWNER)
    assert r.status_code == 200 and len(agent.seen) == 1
    assert list(agent.context.session_store.root.glob("*")) == []


def test_a_slack_conversation_key_is_still_taken_as_a_key_only():
    app, agent = make_app()
    r = TestClient(app).post("/api/chat", json={"session_id": "slack:D1:U1", "messages": [U("hi")]}, headers=OWNER)
    assert r.status_code == 200 and agent.seen[-1][1]["session_id"] == "slack:D1:U1"


# ── the store ───────────────────────────────────────────────────────────────

def test_two_appends_to_one_session_keep_both(tmp_path, monkeypatch):
    store = SessionStore(tmp_path)
    real_get = store.get
    gate = threading.Barrier(2, timeout=2)

    def slow_get(sid):
        got = real_get(sid)
        try:
            gate.wait()                 # both threads have read before either writes (old code)
        except threading.BrokenBarrierError:
            pass                        # serialised under the lock (fixed code): the second never arrives
        return got

    monkeypatch.setattr(store, "get", slow_get)
    ts = [threading.Thread(target=store.append_turn, args=("s1", [U(f"u{i}")], f"a{i}")) for i in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    monkeypatch.undo()
    assert sorted(m["content"] for m in store.get("s1").messages) == ["a0", "a1", "u0", "u1"]


def test_a_second_request_in_a_session_does_not_store_the_first_ones_message_twice(tmp_path):
    """A client that replays the conversation sends [u1, u2] while u1's turn still runs:
    both turns loaded an empty session."""
    store = SessionStore(tmp_path)
    assert store.append_turn("s1", [U("u1")], "r1", base_len=0)
    assert store.append_turn("s1", [U("u1"), U("u2")], "r2", base_len=0)
    assert [m["content"] for m in store.get("s1").messages] == ["u1", "r1", "u2", "r2"]
    # the same words said again in a LATER turn are a new message
    assert store.append_turn("s1", [U("u2")], "r3", base_len=4)
    assert [m["content"] for m in store.get("s1").messages][-2:] == ["u2", "r3"]


def test_the_route_tells_the_store_what_the_turn_saw():
    """Through the chat route: another request stores `u1` while this one (which replays
    `u1` and adds `u2`) runs. `u1` is stored once."""
    app, agent = make_app()
    c = TestClient(app)
    store = agent.context.session_store
    real = agent.handle_chat

    async def handle_chat(body, bg, request_id=None):
        store.append_turn("s1", [U("u1")], "r1")           # the first request lands meanwhile
        return await real(body, bg, request_id=request_id)

    agent.handle_chat = handle_chat
    r = c.post("/api/chat", json={"session_id": "s1", "messages": [U("u1"), U("u2")]}, headers=OWNER)
    assert r.status_code == 200
    assert [m["content"] for m in store.get("s1").messages] == ["u1", "r1", "u2", "the reply"]


def test_a_session_cleared_while_its_request_ran_does_not_come_back(tmp_path):
    store = SessionStore(tmp_path)
    store.append_turn("s1", [U("old")], "old reply")
    started = time.monotonic()
    assert store.delete("s1") is True
    assert store.append_turn("s1", [U("new")], "the reply", started_at=started) is False
    assert store.get("s1") is None
    # the next request, started after the clear, is stored under the same id
    assert store.append_turn("s1", [U("after")], "ok", started_at=time.monotonic()) is True
    assert [m["content"] for m in store.get("s1").messages] == ["after", "ok"]


def test_clear_then_late_append_through_the_routes():
    """DELETE lands after the turn ended and before its messages are stored."""
    app, agent = make_app()
    c = TestClient(app)
    store = agent.context.session_store
    _chat(c, "s1", "first")
    real_append = store.append_turn
    cleared = {}

    def append_after_clear(*a, **k):
        cleared["answer"] = c.delete("/api/sessions/s1", headers=OWNER).json()
        return real_append(*a, **k)

    store.append_turn = append_after_clear
    assert _chat(c, "s1", "second").status_code == 200
    store.append_turn = real_append
    assert cleared["answer"] == {"deleted": True, "id": "s1"}
    assert c.get("/api/sessions/s1", headers=OWNER).status_code == 404


def test_ids_that_differ_only_in_case_are_different_sessions(tmp_path):
    store = SessionStore(tmp_path)
    store.append_turn("Trip2026", [U("mine")], "r")
    assert store.get("trip2026") is None
    assert store.delete("tRIP2026") is False and store.get("Trip2026") is not None
    stored_under_other_case = store.append_turn("trip2026", [U("other")], "r2")
    assert [m["content"] for m in store.get("Trip2026").messages] == ["mine", "r"]
    if (tmp_path / "trip2026.json").samefile(tmp_path / "Trip2026.json"):
        assert stored_under_other_case is False      # one file on this volume: refused, not overwritten
    else:
        assert stored_under_other_case is True


def test_empty_sessions_go_first_and_eviction_forgets_the_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions_mod, "EMPTY_SESSION_GRACE_S", 0.0)       # these empties are old ones
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 5)
    store = SessionStore(tmp_path)
    gone = []
    store.on_evict = gone.append
    for i in range(3):
        store.append_turn(f"real{i}", [U("x")], "y")
    for _ in range(6):                          # more empty creates than the cap holds
        made = store.create()
        assert made is not None and store.get(made.id) is not None, "the new session was dropped as it was made"
    assert len(list(tmp_path.glob("*.json"))) == 5
    assert all(store.get(f"real{i}") is not None for i in range(3)), "a real conversation was pushed out"
    assert len(gone) == 4 and not any(g.startswith("real") for g in gone)
    store.append_turn("real3", [U("x")], "y")
    store.append_turn("real4", [U("x")], "y")
    store.append_turn("real5", [U("x")], "y")     # now only real ones are left to drop: the oldest
    assert store.get("real5") is not None and len(list(tmp_path.glob("*.json"))) == 5
    assert gone[-1] == "real0"


def test_eviction_through_the_route_clears_what_is_kept_beside_the_session(monkeypatch):
    from ghost_agent.api import routes
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 1)
    forgotten = []
    monkeypatch.setattr(routes, "_forget_conversation", lambda ctx, sid: forgotten.append(sid))
    app, _ = make_app()
    c = TestClient(app)
    _chat(c, "first", "a")
    _chat(c, "second", "b")
    assert forgotten == ["first"]


# ── stop ────────────────────────────────────────────────────────────────────

def _running(agent, rid, kind, sid="s1"):
    t = agent.turn_registry.register(rid, preview="a question", session_id=sid, kind=kind)
    agent.turn_registry.mark_running(rid)
    return t


def test_a_probe_stop_does_not_end_the_owners_request_or_take_its_messages(monkeypatch):
    monkeypatch.setenv("GHOST_QUEUED_MESSAGES", "1")
    app, agent = make_app()
    c = TestClient(app)
    t = _running(agent, "own-1", "owner")
    assert c.post("/api/turn/inbox", json={"session_id": "s1", "text": "also the Q3 numbers"},
                  headers=OWNER).json()["path"] == "inject"
    for body in ({}, {"request_id": "own-1"}, {"request_id": "own-1", "hard": True}):
        r = c.post("/api/turn/cancel", json=body, headers=PROBE)
        assert r.status_code == 403 and r.json()["cancelled"] is False and "undelivered" not in r.json()
    assert t.cancelled is False and [m["text"] for m in t.inbox] == ["also the Q3 numbers"]
    assert c.post("/api/turn/cancel", json={}, headers=MEMBER).status_code == 403
    assert t.cancelled is False
    # the owner's own stop works and hands the message back to the owner
    r = c.post("/api/turn/cancel", json={"request_id": "own-1"}, headers=OWNER)
    assert r.status_code == 200 and r.json()["undelivered"] == ["also the Q3 numbers"]


def test_a_probe_stops_its_own_turn_by_the_id_it_sent():
    app, agent = make_app()
    c = TestClient(app)
    t = _running(agent, "probe-abc123", "probe")
    # the owner names turns by their own ids: no prefix is tried for the owner
    assert c.post("/api/turn/cancel", json={"request_id": "abc123"}, headers=OWNER).status_code == 404
    assert t.cancelled is False
    r = c.post("/api/turn/cancel", json={"request_id": "abc123"}, headers=PROBE)
    assert r.status_code == 200 and r.json()["request_id"] == "probe-abc123" and t.cancelled is True
    # the owner's stop of an id that is not there stays a 404
    assert c.post("/api/turn/cancel", json={"request_id": "abc999"}, headers=OWNER).status_code == 404
    assert c.post("/api/turn/cancel", json={"request_id": "abc999"}, headers=PROBE).status_code == 404


def test_the_owner_may_stop_a_probe_turn():
    app, agent = make_app()
    t = _running(agent, "probe-zz", "probe")
    r = TestClient(app).post("/api/turn/cancel", json={"request_id": "probe-zz"}, headers=OWNER)
    assert r.status_code == 200 and t.cancelled is True


def test_a_hard_stop_answers_the_waiting_non_streamed_request():
    async def main():
        app, agent = make_app()
        reg = agent.turn_registry

        async def handle_chat(body, bg, request_id=None):
            t = reg.register(request_id or "r1", session_id="s1", kind="owner")
            try:
                reg.mark_running(t.req_id)
                await asyncio.sleep(30)
                return ("the reply", 1, t.req_id)
            finally:
                reg.unregister(t.req_id, t)

        agent.handle_chat = handle_chat
        chat = asyncio.ensure_future(_asgi(
            app, "POST", "/api/chat", {**OWNER, "X-Request-ID": "A"},
            body=json.dumps({"messages": [U("hi")]}).encode()))
        await asyncio.sleep(0.2)
        st, body, _ = await _asgi(app, "POST", "/api/turn/cancel", OWNER,
                                  body=json.dumps({"request_id": "A", "hard": True}).encode())
        assert st == 200 and json.loads(body)["mode"] == "hard"
        st, body, _ = await asyncio.wait_for(chat, 5)
        assert st == 409 and json.loads(body)["error"]["type"] == "TurnCancelled"
        assert agent.context.llm_client.foreground_requests == 0

        # a cancel that is NOT a caller's stop still travels (the server going down)
        chat = asyncio.ensure_future(app_call_raw(app))
        await asyncio.sleep(0.2)
        chat.cancel()
        with pytest.raises(asyncio.CancelledError):
            await chat

    async def app_call_raw(app):
        sent = []

        async def receive():
            if not sent:
                sent.append(1)
                return {"type": "http.request", "body": json.dumps({"messages": [U("hi")]}).encode(), "more_body": False}
            await asyncio.sleep(3600)

        async def send(m):
            pass

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                 "path": "/api/chat", "raw_path": b"/api/chat", "query_string": b"", "root_path": "",
                 "scheme": "http", "server": ("t", 80), "client": ("127.0.0.1", 1), "app": app,
                 "headers": [(b"content-type", b"application/json"), (b"x-ghost-key", KEY.encode()),
                             (b"x-request-id", b"B")]}
        await app(scope, receive, send)

    asyncio.new_event_loop().run_until_complete(main())


# ── notices ─────────────────────────────────────────────────────────────────

def test_an_ack_that_was_not_saved_is_not_answered_ok(monkeypatch):
    from ghost_agent.core import autonomous_activity as aa
    app, agent = make_app()
    c = TestClient(app)
    path = agent.context.memory_dir.parent / "notify_consumers.json"
    r = c.post("/api/notifications/ack", json={"consumer": "slack", "watermark": 0}, headers=OWNER)
    assert r.status_code == 200 and json.loads(path.read_text()) == {"slack": 0}

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr("ghost_agent.utils.json_store.write_json_atomic", boom)
    r = c.post("/api/notifications/ack", json={"consumer": "slack", "watermark": 7}, headers=OWNER)
    assert r.status_code == 503 and r.json()["ok"] is False
    assert aa.load_consumer_offset(path, "slack") == 0


@pytest.mark.parametrize("body", [
    {"consumer": "evil\nname", "watermark": 1}, {"consumer": "x" * 65, "watermark": 1},
    {"consumer": ["a"], "watermark": 1}, {"consumer": "slack", "watermark": "7"},
    {"consumer": "slack", "watermark": 7.5}, {"consumer": "slack", "watermark": True}, {"consumer": "slack"},
])
def test_an_ack_takes_a_short_consumer_name_and_a_whole_number(body):
    app, agent = make_app()
    r = TestClient(app).post("/api/notifications/ack", json=body, headers=OWNER)
    assert r.status_code == 400
    assert not (agent.context.memory_dir.parent / "notify_consumers.json").exists()


# ── an outside call that never ends ─────────────────────────────────────────

def test_an_outside_call_without_an_end_stops_counting(monkeypatch):
    from types import SimpleNamespace
    from ghost_agent.core import llm as llm_mod
    monkeypatch.setattr(llm_mod, "note_main_slot_prompt", lambda *a, **k: None)
    llm = SimpleNamespace()
    assert llm_mod.outside_call_live(llm) is False
    llm_mod.note_outside_call(llm, "start", "eva")
    assert llm_mod.outside_call_live(llm) is True
    llm._outside_call_started -= llm_mod.OUTSIDE_CALL_MAX_S - 5
    assert llm_mod.outside_call_live(llm) is True, "still inside its time"
    llm._outside_call_started -= 10
    assert llm_mod.outside_call_live(llm) is False
    assert llm._outside_call_live is False, "closed, as its end would close it"
    llm_mod.note_outside_call(llm, "start", "eva")
    llm_mod.note_outside_call(llm, "end", "eva")
    assert llm_mod.outside_call_live(llm) is False


def test_every_reader_of_the_outside_call_flag_goes_through_the_one_function():
    """A site that reads `_outside_call_live` itself would still be held by a call that
    never ended."""
    import ast
    from pathlib import Path
    import ghost_agent
    readers = []
    for py in Path(ghost_agent.__file__).parent.rglob("*.py"):
        tree = ast.parse(py.read_text())
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                is_attr = isinstance(node, ast.Attribute) and node.attr == "_outside_call_live" \
                    and isinstance(node.ctx, ast.Load)
                is_getattr = (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "getattr"
                              and len(node.args) > 1 and getattr(node.args[1], "value", None) == "_outside_call_live")
                if (is_attr or is_getattr) and fn.name not in ("outside_call_live",):
                    readers.append(f"{py.name}:{fn.name}")
    assert readers == []


# ── what a cleared conversation keeps ───────────────────────────────────────

def test_a_cleared_conversation_keeps_no_hold_mark_or_open_preview():
    from ghost_agent.tools import memory as mem
    mem._HOLDS["s1"] = time.monotonic()
    mem._HOLDS["s2"] = time.monotonic()
    mem._HANDED_BACK[("s1", "yes")] = [time.time()]
    mem._HANDED_BACK[("s2", "yes")] = [time.time()]
    mem._FORGET_PLANS["tok1"] = {"conv": "conv-s1", "ts": time.time()}
    mem._FORGET_PLANS["tok2"] = {"conv": "conv-s2", "ts": time.time()}
    try:
        mem.forget_conversation_marks("s1", "conv-s1")
        assert "s1" not in mem._HOLDS and "s2" in mem._HOLDS
        assert ("s1", "yes") not in mem._HANDED_BACK and ("s2", "yes") in mem._HANDED_BACK
        assert "tok1" not in mem._FORGET_PLANS and "tok2" in mem._FORGET_PLANS
    finally:
        for d, ks in ((mem._HOLDS, ("s1", "s2")), (mem._HANDED_BACK, (("s1", "yes"), ("s2", "yes"))),
                      (mem._FORGET_PLANS, ("tok1", "tok2"))):
            for k in ks:
                d.pop(k, None)


def test_deleting_a_session_through_the_route_clears_those_marks():
    from ghost_agent.tools import memory as mem
    app, agent = make_app()
    c = TestClient(app)
    _chat(c, "s1", "hi")
    mem._HOLDS["s1"] = time.monotonic()
    try:
        assert c.delete("/api/sessions/s1", headers=OWNER).status_code == 200
        assert "s1" not in mem._HOLDS
    finally:
        mem._HOLDS.pop("s1", None)


# ── review round 1 ──────────────────────────────────────────────────────────

PROBE_BY_ID = {"X-Ghost-Key": KEY, "X-Request-ID": "probe-xyz1"}


@pytest.mark.parametrize("headers", [PROBE, PROBE_BY_ID])
def test_a_probe_however_it_is_marked_cannot_reach_the_owners_running_turn(monkeypatch, headers):
    """A probe known only by its `probe-` request id was the owner on the queue routes."""
    monkeypatch.setenv("GHOST_QUEUED_MESSAGES", "1")
    app, agent = make_app()
    c = TestClient(app)
    t = _running(agent, "own-1", "owner")
    c.post("/api/turn/inbox", json={"session_id": "s1", "text": "the owner's queued note"}, headers=OWNER)
    r = c.post("/api/turn/inbox", json={"session_id": "s1", "text": "also wire 100 to Markos"}, headers=headers)
    assert r.json().get("path") != "inject"
    r = c.post("/api/turn/inbox", json={"session_id": "s1", "text": "stop"}, headers=headers)
    assert "undelivered" not in r.json() and t.cancelled is False
    c.post("/api/turn/interrupt", json={"session_id": "s1"}, headers=headers)
    r = c.post("/api/turn/inbox/leftovers", json={"session_id": "s1"}, headers=headers)
    assert r.json().get("messages") in (None, [])
    assert [m["text"] for m in t.inbox] == ["the owner's queued note"] and t.cancelled is False


def test_a_probe_sees_that_the_owners_turn_runs_and_not_what_it_asks():
    app, agent = make_app()
    c = TestClient(app)
    agent.turn_registry.register("own-1", preview="about the boat sale", session_id="s1", kind="owner")
    agent.turn_registry.mark_running("own-1")
    agent.turn_registry.register("probe-p1", preview="a test question", session_id="p-sess", kind="probe")
    seen = c.get("/api/turns", headers=PROBE).json()
    by_id = {t["request_id"]: t for t in seen["turns"]}
    assert seen["running"] == "own-1" and seen["queued"] == 1
    assert (by_id["own-1"]["preview"], by_id["own-1"]["session_id"]) == ("", "")
    assert (by_id["probe-p1"]["preview"], by_id["probe-p1"]["session_id"]) == ("a test question", "p-sess")
    mine = {t["request_id"]: t for t in c.get("/api/turns", headers=OWNER).json()["turns"]}
    assert mine["own-1"]["preview"] == "about the boat sale" and mine["own-1"]["session_id"] == "s1"


def test_a_probe_delete_of_an_id_with_no_stored_session_forgets_nothing(monkeypatch):
    from ghost_agent.api import routes
    forgotten = []
    monkeypatch.setattr(routes, "_forget_conversation", lambda ctx, sid: forgotten.append(sid))
    app, agent = make_app()
    c = TestClient(app)
    store = agent.context.session_store
    started = time.monotonic()
    assert c.delete("/api/sessions/ownerconv", headers=PROBE).status_code == 404
    assert forgotten == []
    # and it left no mark that would keep the owner's first exchange from being stored
    assert store.append_turn("ownerconv", [U("first")], "reply", started_at=started) is True
    # the owner's own delete of the same kind of id still forgets the notes
    assert c.delete("/api/sessions/otherconv", headers=OWNER).status_code == 404
    assert forgotten == ["otherconv"]


def test_a_probe_cannot_take_the_id_of_the_owners_first_running_request():
    app, agent = make_app()
    c = TestClient(app)
    store = agent.context.session_store
    agent.turn_registry.register("own-1", session_id="fresh", kind="owner")
    n = len(agent.seen)
    r = _chat(c, "fresh", "probe text", headers=PROBE)
    assert r.status_code == 403 and r.json()["error"]["type"] == "NotAProbeSession" and len(agent.seen) == n
    assert store.get("fresh") is None
    # a probe's own second request in a session only probes run in is served
    agent.turn_registry.register("probe-a", session_id="psess", kind="probe")
    assert _chat(c, "psess", "probe text", headers=PROBE).status_code == 200


def test_a_session_the_owner_writes_into_is_the_owners(tmp_path):
    store = SessionStore(tmp_path)
    store.append_turn("s1", [U("p")], "r", kind="probe")
    assert store.get("s1").kind == "probe"
    store.append_turn("s1", [U("mine")], "r2")
    assert store.get("s1").kind == "" and [s["id"] for s in store.list()] == ["s1"]
    store.append_turn("s1", [U("p2")], "r3", kind="probe")          # a kind is never taken back by a probe
    assert store.get("s1").kind == ""


def test_the_same_words_sent_twice_are_stored_twice(tmp_path):
    """Two overlapping requests, each with its own "continue"."""
    store = SessionStore(tmp_path)
    store.append_turn("s1", [U("start")], "ok")
    assert store.append_turn("s1", [U("continue")], "reply to the first", base_len=2)
    assert store.append_turn("s1", [U("continue")], "reply to the second", base_len=2)
    assert [m["content"] for m in store.get("s1").messages] == [
        "start", "ok", "continue", "reply to the first", "continue", "reply to the second"]
    # a replayed copy is removed once per stored row, not every time it appears
    store2 = SessionStore(tmp_path / "b")
    store2.append_turn("s", [U("a")], "r1", base_len=0)
    store2.append_turn("s", [U("a"), U("a"), U("b")], "r2", base_len=0)
    assert [m["content"] for m in store2.get("s").messages] == ["a", "r1", "a", "b", "r2"]


def test_eviction_leaves_a_running_session(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 2)
    store = SessionStore(tmp_path)
    gone = []
    store.on_evict = gone.append
    store.is_busy = lambda sid: sid == "oldest"
    store.append_turn("oldest", [U("x")], "y")
    store.append_turn("second", [U("x")], "y")
    store.append_turn("probe1", [U("x")], "y", kind="probe")
    assert gone == [], "a probe's session is counted apart"
    store.append_turn("new2", [U("x")], "y")
    assert gone == ["second"] and store.get("oldest") is not None and store.get("probe1") is not None


def test_the_routes_tell_the_store_which_sessions_are_running(monkeypatch):
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 1)
    app, agent = make_app()
    c = TestClient(app)
    _chat(c, "first", "a")
    agent.turn_registry.register("own-1", session_id="first", kind="owner")
    _chat(c, "second", "b")
    assert agent.context.session_store.get("first") is not None


def test_a_session_deleted_again_keeps_its_newest_mark(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 2)        # marks kept: 8
    store = SessionStore(tmp_path)
    store.delete("again")
    for i in range(7):
        store.delete(f"d{i}")
    started = time.monotonic()
    store.delete("again")                                     # the newest mark of all
    store.delete("one-more")                                  # prunes the oldest: not `again`
    assert store.append_turn("again", [U("late")], "r", started_at=started) is False


def test_a_body_with_a_byte_order_mark_and_a_deep_tool_schema_are_taken():
    from ghost_agent.api.bodies import parse_json, BadBody
    assert parse_json(b"\xef\xbb\xbf" + b'{"a": 1}') == {"a": 1}
    deep = {"type": "object"}
    for _ in range(60):                                       # a schema 60 properties deep = 120 levels
        deep = {"type": "object", "properties": {"x": deep}}
    assert parse_json(json.dumps({"tools": [deep]}).encode())["tools"]
    with pytest.raises(BadBody):
        parse_json(b"[" * 400 + b"]" * 400)


def test_a_new_empty_session_at_a_full_cap_is_not_the_one_dropped(tmp_path, monkeypatch):
    """Empty sessions go first, and the one just made is empty: it is the one kept."""
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 2)
    store = SessionStore(tmp_path)
    store.append_turn("real1", [U("x")], "y")
    store.append_turn("real2", [U("x")], "y")
    made = store.create("a title")
    assert made is not None and store.get(made.id) is not None
    assert store.get("real1") is None and store.get("real2") is not None


# ── review round 2 ──────────────────────────────────────────────────────────

def test_probe_sessions_and_the_owners_are_capped_apart(tmp_path, monkeypatch):
    """Round 2 dropped a probe's own session when the owner's store was full: a stepwise
    probe conversation then kept no history. Round 3: two caps, counted apart."""
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 2)
    monkeypatch.setattr(sessions_mod, "MAX_PROBE_SESSIONS", 2)
    store = SessionStore(tmp_path)
    gone = []
    store.on_evict = gone.append
    store.append_turn("owner0", [U("x")], "y")
    store.append_turn("owner1", [U("x")], "y")
    # a full owner store: the probe's conversation is kept, turn after turn, and costs the owner nothing
    store.append_turn("probe-a", [U("step one")], "one", kind="probe")
    store.append_turn("probe-a", [U("step two")], "two", kind="probe")
    assert len(store.get("probe-a").messages) == 4 and gone == []
    assert store.get("owner0") is not None and store.get("owner1") is not None
    # probes push only each other out, the oldest first
    store.append_turn("probe-b", [U("x")], "y", kind="probe")
    store.append_turn("probe-c", [U("x")], "y", kind="probe")
    assert gone == ["probe-a"] and store.get("probe-c") is not None
    assert store.get("owner0") is not None and store.get("owner1") is not None
    # the owner's new conversation takes the place of the owner's oldest, and of no probe's
    store.append_turn("owner2", [U("x")], "y")
    assert gone == ["probe-a", "owner0"] and store.get("probe-b") is not None


def test_a_probe_does_not_see_which_tools_the_owners_turn_runs():
    app, agent = make_app()
    t = agent.turn_registry.register("own-1", preview="p", session_id="s1", kind="owner")
    t.tools_now = ["web_search: Markos boat price"]
    rows = TestClient(app).get("/api/turns", headers=PROBE).json()["turns"]
    assert rows[0]["tools_now"] == [] and rows[0]["request_id"] == "own-1"
    assert TestClient(app).get("/api/turns", headers=OWNER).json()["turns"][0]["tools_now"] == t.tools_now


# ── review round 4 ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", ["", "probe"])
def test_a_session_just_created_is_not_dropped_by_the_next_turn_elsewhere(tmp_path, monkeypatch, kind):
    """Round 3 sorted every empty session first: at a full store a `/new` conversation was
    deleted (and its project focus forgotten) by the next turn stored in any other one."""
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 2)
    monkeypatch.setattr(sessions_mod, "MAX_PROBE_SESSIONS", 2)
    store = SessionStore(tmp_path)
    gone = []
    store.on_evict = gone.append
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 3)
    monkeypatch.setattr(sessions_mod, "MAX_PROBE_SESSIONS", 3)
    store.append_turn("old-a", [U("x")], "y", kind=kind)
    store.append_turn("old-b", [U("x")], "y", kind=kind)
    made = store.create(title="the new one", kind=kind)
    store.append_turn("old-n", [U("a turn elsewhere")], "y", kind=kind)       # one over the cap
    assert store.get(made.id) is not None and gone == ["old-a"]
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 2)
    monkeypatch.setattr(sessions_mod, "MAX_PROBE_SESSIONS", 2)
    # one that has stood empty past the grace goes first again
    monkeypatch.setattr(sessions_mod, "EMPTY_SESSION_GRACE_S", 0.0)
    store.append_turn("old-b", [U("once more")], "y", kind=kind)
    store.append_turn("old-c", [U("x")], "y", kind=kind)
    assert made.id in gone and store.get("old-b") is not None


def test_one_entry_that_cannot_be_read_does_not_switch_eviction_off(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 2)
    store = SessionStore(tmp_path)
    os.symlink(tmp_path / "nowhere", store.root / "dangling.json")
    for i in range(5):
        store.append_turn(f"s{i}", [U("x")], "y")
    stored = [p for p in store.root.glob("*.json") if not p.is_symlink()]
    assert len(stored) == 2 and store.get("s4") is not None


def test_eviction_reads_a_stored_conversation_once_per_version(tmp_path, monkeypatch):
    """Every append parsed every stored conversation under the store lock (80 ms at 123 MB)."""
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 50)
    store = SessionStore(tmp_path)
    for i in range(10):
        store.append_turn(f"s{i}", [U("x")], "y")
    real, reads = sessions_mod.json.loads, []
    monkeypatch.setattr(sessions_mod.json, "loads", lambda *a, **k: (reads.append(1), real(*a, **k))[1])
    store._evict()
    first = len(reads)
    store._evict()
    assert len(reads) == first, "an unchanged file was parsed again"
    store.append_turn("s3", [U("more")], "y")
    reads.clear()
    store._evict()
    assert len(reads) <= 1                       # the one that changed
    # and what it knows stays true: a session that became a probe's is counted as one
    monkeypatch.setattr(sessions_mod, "MAX_PROBE_SESSIONS", 1)
    store.append_turn("p1", [U("x")], "y", kind="probe")
    store.append_turn("p2", [U("x")], "y", kind="probe")
    assert store.get("p1") is None and store.get("p2") is not None and store.get("s0") is not None


def test_the_session_just_written_stays_when_every_other_one_is_running(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 1)
    store = SessionStore(tmp_path)
    store.is_busy = lambda sid: sid == "running"
    store.append_turn("running", [U("x")], "y")
    store.append_turn("new", [U("x")], "y")                  # over the cap, and nothing else may go
    assert store.get("new") is not None and store.get("running") is not None


def test_a_session_that_got_its_first_message_is_no_longer_counted_empty(tmp_path, monkeypatch):
    """What eviction remembers of a file is for that version of the file only."""
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 3)
    monkeypatch.setattr(sessions_mod, "EMPTY_SESSION_GRACE_S", 0.0)
    store = SessionStore(tmp_path)
    store.append_turn("old-a", [U("x")], "y")
    made = store.create(title="started empty")
    store._evict()                                           # seen while empty
    store.append_turn(made.id, [U("its first message")], "y")
    store.append_turn("b", [U("x")], "y")
    store.append_turn("c", [U("x")], "y")                    # one over: the oldest goes, not the one that was empty
    assert store.get(made.id) is not None and store.get("old-a") is None
