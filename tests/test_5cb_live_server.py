"""§5CB, step 2: the live feed of the web server (interface/live_feed.py) without a browser: who hears what, and who does not.
The windows themselves: test_5cb_live.py."""
import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tests.test_interface_review_f1_f7 import DONE, MEMBER, PROBE, _auth, _frame, server
from interface import live_feed

KEY = server.GHOST_API_KEY
ME = {"X-Ghost-Client": "window-1"}


class Heard(list):
    """A window that only listens: every event, parsed."""

    def put_nowait(self, raw):
        self.append(json.loads(raw))

    def kinds(self):
        return [e["t"] for e in self]

    __hash__ = object.__hash__


class Site:
    def __init__(self):
        self.owner, self.probe, self.bodies, self.answers = Heard(), Heard(), [], {}
        live_feed.OWNER.queues.add(self.owner)
        live_feed.PROBE.queues.add(self.probe)
        self.c = TestClient(server.app)

    def agent(self, req):
        if req.url.path == "/api/chat":
            self.bodies.append(json.loads(req.content))
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_frame("Yes.") + DONE)
        status, body = self.answers.get(f"{req.method} {req.url.path}", (200, {}))
        return httpx.Response(status, json=body)

    def chat(self, sid="s1", text="hello", headers=ME, **more):
        return self.c.post("/api/chat", headers=_auth(headers), json={"messages": [{"role": "user", "content": text}], "session_id": sid, "stream": True, **more})

    def post(self, path, body, headers=ME):
        return self.c.post(path, headers=_auth(headers), json=body)


def task(sid="s1", probe=False, **more):
    t = {"probe": probe, "done": False, "buffer": [], "new_data_event": asyncio.Event(), "background_task": None, **more}
    server.active_chat_tasks[f"t{len(server.active_chat_tasks)}"] = t
    live_feed.began(f"t{len(server.active_chat_tasks) - 1}", t, sid, "hello", live_feed.ask_marks(None), "window-2")
    return t


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_LIVE_FILE", str(tmp_path / "live.json"))
    monkeypatch.setattr(live_feed, "OWNER", live_feed.Feed(live_feed.store_path))
    monkeypatch.setattr(live_feed, "PROBE", live_feed.Feed())
    monkeypatch.setattr(server, "_get_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(s.agent)))
    server.active_chat_tasks.clear()
    s = Site()
    yield s
    server.active_chat_tasks.clear()


# ── a chat request ───────────────────────────────────────────────────────

def test_a_question_is_told_when_it_starts_and_when_it_ends_and_the_agent_never_sees_the_marks(site):
    r = site.chat(live={"n": 4, "cut": {"text": "old one", "nth": 1}})
    assert r.status_code == 200 and site.owner.kinds() == ["turn", "ended"]
    turn, end = site.owner
    assert (turn["from"], turn["sid"], turn["text"], turn["n"], turn["cut"]) == ("window-1", "s1", "hello", 4, {"text": "old one", "nth": 1})
    assert turn["task"] == end["task"] == r.headers["X-Task-ID"] and end["ok"] is True and end["stopped"] is False
    assert "live" not in site.bodies[0] and site.probe == []


@pytest.mark.parametrize("headers", [MEMBER, {"X-Ghost-Screen": "1"}, {"X-Ghost-Requester": "member"}])
def test_a_member_and_a_screen_question_are_told_to_nobody(site, headers):
    assert site.chat(headers={**ME, **headers}, live={"n": 0}).status_code == 200
    assert site.owner == site.probe == [] and "live" not in site.bodies[0]


@pytest.mark.parametrize("sid", [None, 7, "", "a b", "x" * 65, ["s1"]])
def test_a_request_outside_any_conversation_is_told_to_nobody(site, sid):
    site.chat(sid=sid)
    assert site.owner == []


def test_a_probe_is_told_to_probes_only(site):
    site.chat(headers={**ME, **PROBE})
    assert site.owner == [] and site.probe.kinds() == ["turn", "ended"]


def test_the_second_window_that_asks_at_once_is_told_who_was_first(site):
    task()
    r = site.chat(text="me too")
    assert r.status_code == 409 and r.json()["running"]["task"] == "t0" and r.json()["running"]["text"] == "hello"
    assert site.bodies == [] and len(server.active_chat_tasks) == 1
    assert site.chat(headers={}).status_code == 200              # the terminal client and the app's voice name no window: as before
    assert site.chat(sid="s2").status_code == 200                # another conversation


@pytest.mark.parametrize("state", [{"done": True}, {"saw_done": True}, {"cancelled": True}])
def test_a_request_that_is_over_stands_in_nobodys_way(site, state):
    task().update(state)
    assert site.chat().status_code == 200


def test_a_question_with_a_picture_is_told_without_its_text(site):
    site.c.post("/api/chat", headers=_auth(ME), json={"stream": True, "session_id": "s1", "messages": [{"role": "user", "content": [{"type": "text", "text": "see"}]}]})
    assert site.owner[0]["t"] == "turn" and site.owner[0]["text"] is None


@pytest.mark.parametrize("raw, want", [
    (None, {"n": None, "cut": None}), ([], {"n": None, "cut": None}), ({"n": 3}, {"n": 3, "cut": None}),
    ({"n": True}, {"n": None, "cut": None}), ({"n": -1, "cut": {"text": "a", "nth": -1}}, {"n": None, "cut": None}),
    ({"n": 0, "cut": {"text": "a", "nth": 0, "x": 1}}, {"n": 0, "cut": {"text": "a", "nth": 0}}),
    ({"cut": {"text": 1, "nth": 0}}, {"n": None, "cut": None}), ({"cut": {"text": "a" * (live_feed.MAX_TEXT + 1), "nth": 0}}, {"n": None, "cut": None})])
def test_marks_are_cleaned(raw, want):
    assert live_feed.ask_marks(raw) == want


# ── the end of a request is told once, wherever it ends ──────────────────

def test_a_stopped_request_is_told_once(site):
    t = task()

    async def stop():
        await server._finish_stopped_task(t, None)
        await server._finish_stopped_task(t, None)
    asyncio.run(stop())
    assert site.owner.kinds() == ["turn", "ended"]
    live_feed.ended(t)
    assert site.owner.kinds() == ["turn", "ended"] and site.owner[1]["stopped"] is True and site.owner[1]["ok"] is False


def test_a_request_dropped_for_space_is_told_too(site, monkeypatch):
    task()
    monkeypatch.setattr(server, "ACTIVE_TASK_HARD_CAP", 0)
    server._enforce_active_task_cap()
    assert site.owner.kinds() == ["turn", "ended"] and server.active_chat_tasks == {}


@pytest.mark.parametrize("state, ok", [({"saw_done": True}, True), ({}, False), ({"saw_done": True, "agent_failed": True}, False), ({"saw_done": True, "cancelled": True}, False)])
def test_ok_means_a_whole_reply(site, state, ok):
    t = task()
    t.update(state)
    live_feed.ended(t)
    assert site.owner[1]["ok"] is ok


def test_what_runs_and_what_ended_a_moment_ago(site):
    task("s1"), task("s2", done=True, finished_at=time.time()), task("s3", done=True, finished_at=time.time() - live_feed.RECENT_S - 1)
    task("s4", cancelled=True), task("s5", probe=True)
    server.active_chat_tasks["x"] = {"done": False}               # not one of the feed's
    ids = lambda **k: [e["sid"] for e in live_feed.running(server.active_chat_tasks, **k)]      # noqa: E731
    assert ids() == ["s1", "s2"] and ids(recent=False) == ["s1"] and ids(probe=True) == ["s5"]


# ── messages, clear, the current conversation ────────────────────────────

def test_a_message_the_running_request_took_is_told_with_its_request(site):
    task()
    site.answers["POST /api/turn/inbox"] = (200, {"path": "inject"})
    site.post("/api/turn/inbox", {"session_id": "s1", "text": "only mornings"})
    assert site.owner[1] == {"t": "added", "from": "window-1", "task": "t0", "sid": "s1", "text": "only mornings"}
    site.answers["POST /api/turn/inbox"] = (200, {"path": "queue"})
    site.post("/api/turn/inbox", {"session_id": "s1", "text": "later"})
    site.answers["POST /api/turn/inbox"] = (409, {"path": "inject"})
    site.post("/api/turn/inbox", {"session_id": "s1", "text": "refused"})
    assert len(site.owner) == 2


def test_messages_handed_back_are_told_only_when_there_are_some(site):
    p = "/api/turn/inbox/leftovers"
    site.answers["POST " + p] = (200, {"messages": []})
    assert site.post(p, {"session_id": "s1"}).json() == {"messages": []}
    site.answers["POST " + p] = (200, {"messages": ["one", 7, "two"]})
    site.post(p, {"session_id": "s1"})
    assert site.owner == [{"t": "handed", "from": "window-1", "sid": "s1", "texts": ["one", "two"]}]


@pytest.mark.parametrize("status, told", [(200, True), (404, True), (500, False), (409, False)])
def test_a_deleted_conversation_is_told_when_it_is_gone(site, status, told):
    site.answers["DELETE /api/sessions/s1"] = (status, {})
    assert site.c.delete("/api/sessions/s1", headers=_auth(ME)).status_code == status
    assert site.owner == ([{"t": "cleared", "from": "window-1", "sid": "s1", "at": site.owner[0]["at"]}] if told else [])


def test_new_moves_the_current_conversation_and_a_restart_keeps_it(site, tmp_path):
    assert site.post("/api/live/current", {"session_id": "s1", "only_if_unset": True}).json() == {"current": "s1"}
    assert site.post("/api/live/current", {"session_id": "s2", "only_if_unset": True}).json() == {"current": "s1"}
    assert site.post("/api/live/current", {"session_id": "s2"}).json() == {"current": "s2"}
    site.post("/api/live/current", {"session_id": "s2"})                                        # nothing moved: nothing told
    assert [(e["t"], e["sid"]) for e in site.owner] == [("current", "s1"), ("current", "s2")]
    assert live_feed.Feed(live_feed.store_path).current == "s2" and [p.name for p in tmp_path.iterdir()] == ["live.json"]


def test_nobody_is_moved_away_from_a_reply(site):
    site.post("/api/live/current", {"session_id": "s1"})
    t = task("s1")
    r = site.post("/api/live/current", {"session_id": "s2"})
    assert r.status_code == 409 and r.json()["current"] == "s1" == live_feed.OWNER.current
    t["done"] = True
    assert site.post("/api/live/current", {"session_id": "s2"}).status_code == 200


def test_who_may_move_it(site):
    assert site.c.post("/api/live/current", json={"session_id": "s1"}).status_code == 401
    assert site.post("/api/live/current", {"session_id": "s1"}, {"X-Ghost-Requester": "member"}).status_code == 403
    for bad in ({"session_id": "../x"}, {"session_id": ""}, {}, []):
        assert 400 <= site.post("/api/live/current", bad).status_code < 500
    site.post("/api/live/current", {"session_id": "p1"}, PROBE)
    assert live_feed.PROBE.current == "p1" and live_feed.OWNER.current is None and site.owner == []


@pytest.mark.parametrize("text", ["", "{", "[]", '{"current": 5}', '{"current": "../../x"}'])
def test_a_broken_file_costs_only_the_pointer(site, tmp_path, text):
    (tmp_path / "live.json").write_text(text)
    f = live_feed.Feed(live_feed.store_path)
    assert f.current is None
    f.move("s9", None)
    assert live_feed.Feed(live_feed.store_path).current == "s9"


# ── the socket ───────────────────────────────────────────────────────────

def _code(ws):
    with pytest.raises(WebSocketDisconnect) as e:
        ws.receive_json()
    return e.value.code


@pytest.mark.parametrize("first, code", [({"key": "wrong"}, 4401), ({"client": "a"}, 4401), ({}, 4400), ([1], 4400), ({"key": KEY, "x": "y" * 5000}, 4400)])
def test_no_key_no_event(site, first, code):
    task()
    with site.c.websocket_connect("/live") as ws:
        ws.send_json(first)
        assert _code(ws) == code
    assert live_feed._open == 0


def test_a_window_hears_what_runs_and_then_each_event(site):
    live_feed.OWNER.move("s1", None)
    task(), task(probe=True)
    with site.c.websocket_connect("/live") as ws:
        ws.send_json({"key": KEY, "client": "window-3"})
        hello = ws.receive_json()
        assert hello["t"] == "hello" and hello["current"] == "s1" and [r["task"] for r in hello["running"]] == ["t0"]
        ws.send_text("not json")
        ws.send_json({"t": "ping"})
        assert ws.receive_json() == {"t": "pong"}
        ws.send_json({"t": "look"})
        assert [r["task"] for r in ws.receive_json()["running"]] == ["t0"]
        assert len(live_feed.OWNER.queues) == 2
    assert len(live_feed.OWNER.queues) == 1 and live_feed._open == 0


def test_a_probes_window_hears_probes(site):
    task(), task(probe=True)
    with site.c.websocket_connect("/live") as ws:
        ws.send_json({"key": KEY, "probe": True})
        assert [r["task"] for r in ws.receive_json()["running"]] == ["t1"]


def test_a_silent_and_a_slow_window_are_let_go(site, monkeypatch):
    monkeypatch.setattr(live_feed, "SILENT_S", .2)
    with site.c.websocket_connect("/live") as ws:
        ws.send_json({"key": KEY})
        ws.receive_json()
        assert _code(ws) == 1000
    monkeypatch.setattr(live_feed, "SILENT_S", 20)
    f = live_feed.Feed()

    async def slow():
        q = live_feed._Waiting()
        f.queues.add(q)
        for i in range(live_feed.MAX_WAITING):
            f.tell("x", None, i=i)
        assert not q.behind.is_set() and q in f.queues
        f.tell("x", None)
        assert q.behind.is_set() and q not in f.queues
    asyncio.run(slow())
    with site.c.websocket_connect("/live") as ws:
        ws.send_json({"key": KEY})
        ws.receive_json()
        q = next(q for q in live_feed.OWNER.queues if q is not site.owner)
        ws.portal.call(q.behind.set)
        assert _code(ws) == 4408


def test_a_window_that_says_nothing_does_not_stay(site, monkeypatch):
    monkeypatch.setattr(live_feed, "HELLO_S", .1)
    with site.c.websocket_connect("/live") as ws:
        assert _code(ws) == 4400


def test_there_is_a_limit(site, monkeypatch):
    monkeypatch.setattr(live_feed, "MAX_SOCKETS", 1)
    with site.c.websocket_connect("/live") as a:
        a.send_json({"key": KEY})
        a.receive_json()
        with site.c.websocket_connect("/live") as b:
            assert _code(b) == 4429
        assert live_feed._open == 1
    assert live_feed._open == 0


def test_windows_that_never_name_a_key_do_not_take_the_owners_places(site, monkeypatch):
    monkeypatch.setattr(live_feed, "MAX_KNOCKING", 1)
    with site.c.websocket_connect("/live") as owner:
        owner.send_json({"key": KEY})
        owner.receive_json()
        with site.c.websocket_connect("/live"):                  # it knocks and says nothing
            with site.c.websocket_connect("/live") as third:
                assert _code(third) == 4429
        assert live_feed._open == 1
    assert live_feed._knocking == live_feed._open == 0


def test_a_window_that_was_away_is_told_what_was_cleared(site, monkeypatch):
    site.c.delete("/api/sessions/s1", headers=_auth(ME))
    with site.c.websocket_connect("/live") as ws:
        ws.send_json({"key": KEY})
        assert ws.receive_json()["cleared"] == {"s1": site.owner[0]["at"]}
    monkeypatch.setattr(live_feed, "MAX_CLEARED", 2)
    for s in ("s2", "s3", "s1"):
        site.c.delete("/api/sessions/" + s, headers=_auth(ME))
    assert list(live_feed.OWNER.cleared) == ["s3", "s1"]


def test_a_fault_in_the_feed_costs_no_reply(site, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no")
    monkeypatch.setattr(live_feed.Feed, "tell", boom)
    r = site.chat()
    assert r.status_code == 200 and "Yes." in r.text
    assert "live" not in list(server.active_chat_tasks.values())[0]
    t = {"live": {"id": "x", "sid": "s1"}}
    live_feed.ended(t)
