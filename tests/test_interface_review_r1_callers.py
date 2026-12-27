"""Review r1, finding 2: who a keyed request says it is counts on the routes the web server answers ITSELF.

World where these fail: the marks (`X-Ghost-Requester`, `X-Ghost-Origin: probe`, a `probe-` request id) are
read only by the agent. A route that never reaches the agent (a reply's resume stream, its ack, the push
subscriptions, the page's saved settings, the voice routes) answered a request marked `member` as the owner's.

The rule table is `server._CALLER_RULES`. The walks below take the routes from the app itself.
"""
import asyncio

import httpx
import pytest

from tests.test_interface_review_f1_f7 import (  # noqa: F401  (fixtures and the harness)
    DONE, MEMBER, PROBE, _Req, _agent_answers, _api_routes, _auth, _frame, _iface, _isolated, agent, pushes, server,
)
from interface import webpush_notify

BY_ID = {"X-Request-ID": "probe-4f2a"}          # a probe that says so with its request id only
SUB = {"subscription": {"endpoint": "https://push.example.test/elena", "keys": {"p256dh": "BPk", "auth": "YXV0aA"}}}


def _kw(method, route):
    if route in ("/api/upload", "/api/workspace/load", "/api/stt"):
        return {"files": {"file": ("notes.txt", b"hello", "text/plain")}}
    if method in ("POST", "DELETE"):
        return {"json": {"session_id": "s1", "request_id": "r1", "text": "hi", "face_form": "vortex", **SUB,
                         "endpoint": SUB["subscription"]["endpoint"], "messages": [{"role": "user", "content": "hi"}]}}
    return {}


def test_every_keyed_route_has_a_rule_and_no_rule_is_left_over():
    routes = {(m, route) for m, _, route in _api_routes()}
    assert len(routes) >= 33
    assert routes - set(server._CALLER_RULES) == set()
    assert set(server._CALLER_RULES) - routes == set()
    assert set(server._CALLER_RULES.values()) <= {server._TO_THE_AGENT, server._OWNER_ONLY, server._PROBE_TOO,
                                                  server._PROBE_OWN_TASK}


@pytest.mark.parametrize("who", [b"member", b"Member", b" guest ", b"owners", "ΜΕΛΟΣ".encode("utf-8")])
async def test_a_member_gets_the_agents_routes_with_its_mark_and_none_of_this_servers_own(agent, who):
    """Every route is one or the other: sent on to the agent WITH the mark (the agent's table decides), or
    refused here. A route the table calls the agent's that did not reach it fails this too."""
    agent.on(_agent_answers)
    marks = {"X-Ghost-Requester": who}
    local, forwarded = [], []
    async with _iface(_auth(marks)) as c:
        for method, path, route in _api_routes():
            before = len(agent.seen)
            r = await c.request(method, path, **_kw(method, route))
            sent = agent.seen[before:]
            if server._CALLER_RULES[(method, route)] == server._TO_THE_AGENT:
                forwarded.append((method, route))
                assert r.status_code != 403 and len(sent) == 1, (method, route, r.status_code)
                assert dict(sent[0].headers.raw)[b"X-Ghost-Requester"] == who                # the bytes as they came
            else:
                local.append((method, route))
                assert r.status_code == 403 and r.json()["error"] and sent == [], (method, route, r.status_code)
    assert len(local) >= 13 and len(forwarded) >= 19
    assert webpush_notify.subscription_count() == 0 and server._read_ui_prefs() == {}


@pytest.mark.parametrize("who", ["owner", "OWNER", "  Owner  ", ""])
async def test_the_word_owner_in_any_case_is_the_owner(agent, who):
    async with _iface(_auth({"X-Ghost-Requester": who})) as c:
        assert (await c.post("/api/ui/prefs", json={"face_form": "vortex"})).status_code == 200
        assert (await c.get("/api/interface/health")).status_code == 200


async def _running_turn(agent, headers=None):
    gate = asyncio.Event()

    async def answers(req):
        if req.url.path == "/api/chat":
            async def gen():
                yield _frame("for Elena only ")
                await gate.wait()
                yield _frame("and the rest") + DONE
            return httpx.Response(200, content=gen())
        return httpx.Response(200, json={"cancelled": False})
    agent.on(answers)
    resp = await server.chat_proxy(_Req({"stream": True, "messages": [{"role": "user", "content": "ask Elena"}]}, headers))
    await asyncio.sleep(0.05)
    return resp.headers["X-Task-ID"], gate


@pytest.mark.parametrize("marks", [MEMBER, {**PROBE, **MEMBER}, PROBE, BY_ID])
async def test_the_owners_reply_cannot_be_read_acked_or_stopped_by_a_member_or_a_probe(agent, pushes, marks):
    tid, gate = await _running_turn(agent)
    task = server.active_chat_tasks[tid]
    async with _iface(_auth(marks)) as c:
        stream = await c.get(f"/api/chat/resume/{tid}?offset=0")
        state = await c.get(f"/api/chat/task/{tid}/state")
        stop = await c.post(f"/api/chat/cancel/{tid}")
        gate.set()
        await asyncio.wait_for(asyncio.shield(task["background_task"]), 5)
        ack = await c.post(f"/api/chat/ack/{tid}")
    assert [r.status_code for r in (stream, state, stop, ack)] == [403, 403, 403, 403]
    assert b"Elena" not in stream.content and "request_id" not in state.text
    assert agent.to_agent("/api/turn/cancel") == [] and not task.get("cancelled")
    assert not task.get("client_acked")
    await asyncio.sleep(0.4)
    assert pushes == ["Reply ready — ask Elena"]            # the refused ack silenced nothing


@pytest.mark.parametrize("marks", [PROBE, BY_ID])
async def test_a_probe_may_read_ack_and_stop_a_probes_task(agent, pushes, marks):
    tid, gate = await _running_turn(agent, marks)
    task = server.active_chat_tasks[tid]
    assert task["probe"] is True and task["request_id"].startswith("probe-")
    async with _iface(_auth(marks)) as c:
        state = await c.get(f"/api/chat/task/{tid}/state")
        stop = await c.post(f"/api/chat/cancel/{tid}")
        gate.set()
        stream = await c.get(f"/api/chat/resume/{tid}?offset=0")
        ack = await c.post(f"/api/chat/ack/{tid}")
        unknown = await c.get("/api/chat/task/no-such-task/state")
    assert state.json()["exists"] is True and stop.json()["status"] == "not_cancelled"
    assert stream.content == _frame("for Elena only ") + _frame("and the rest") + DONE and ack.json() == {"ok": True}
    assert unknown.json() == {"exists": False}
    sent = agent.to_agent("/api/turn/cancel")
    assert len(sent) == 1 and sent[0].headers["x-ghost-origin"] == "probe"
    await asyncio.sleep(0.4)
    assert pushes == []


@pytest.mark.parametrize("marks", [PROBE, BY_ID])
async def test_a_probe_changes_nothing_of_the_owners_and_may_use_the_rest(agent, monkeypatch, marks):
    monkeypatch.setattr(server.voice, "synthesize", lambda text, client=None: _wav())
    refused, allowed = [], []
    async with _iface(_auth(marks)) as c:
        for method, path, route in _api_routes():
            rule = server._CALLER_RULES[(method, route)]
            if rule in (server._TO_THE_AGENT, server._PROBE_OWN_TASK) or route == "/api/stt":
                continue
            r = await c.request(method, path, **_kw(method, route))
            (refused if r.status_code == 403 else allowed).append((method, route))
            assert (r.status_code == 403) is (rule == server._OWNER_ONLY), (method, route, r.status_code)
    assert sorted(refused) == [("POST", "/api/push/subscribe"), ("POST", "/api/push/unsubscribe"), ("POST", "/api/ui/prefs")]
    assert {("GET", "/api/ui/prefs"), ("GET", "/api/push/vapid"), ("POST", "/api/tts"), ("GET", "/api/interface/health")} <= set(allowed)
    assert webpush_notify.subscription_count() == 0 and server._read_ui_prefs() == {}


async def _wav():
    return b"RIFF....WAVEfmt "


async def test_a_probe_request_id_marks_the_turn_a_probe_for_the_agent_too(agent, pushes):
    agent.on(_agent_answers)
    async with _iface(_auth(BY_ID)) as c:
        await c.get("/api/sessions")
        await c.post("/api/feedback", json={"request_id": "r1", "signal": "up"})
        chat = await c.post("/api/chat", json={"stream": True, "messages": [{"role": "user", "content": "ask Markos"}]})
        await c.get("/api/sessions", headers={"X-Request-ID": "improbe-1"})
        await c.get("/api/sessions", headers={"X-Request-ID": "web-probe-1"})
    sessions, feedback, turn, *plain = agent.to_agent()
    assert [r.headers.get("x-ghost-origin") for r in (sessions, feedback, turn)] == ["probe"] * 3
    assert turn.headers["x-request-id"].startswith("probe-") and chat.headers["x-request-id"] == turn.headers["x-request-id"]
    assert ["x-ghost-origin" in r.headers for r in plain] == [False, False]      # the id must START with the prefix
    assert server.active_chat_tasks[chat.headers["x-task-id"]]["probe"] is True
    await asyncio.sleep(0.4)
    assert pushes == []


async def test_the_mark_is_judged_after_the_key_and_a_preflight_is_let_through():
    async with _iface({**MEMBER}) as c:                                         # no key
        assert (await c.post("/api/ui/prefs", json={"face_form": "vortex"})).status_code == 401
        pre = await c.options("/api/ui/prefs", headers={"Origin": "http://elena.example.test",
                                                        "Access-Control-Request-Method": "POST"})
        assert pre.status_code == 200
    cookie_only = httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://eve.example.ts.net",
                                    cookies={server._PAGE_COOKIE: server._page_cookie_token()})
    async with cookie_only as c:
        assert (await c.get("/api/push/vapid")).status_code == 200
        assert (await c.get("/api/push/vapid", headers=MEMBER)).status_code == 403
    async with _iface(_auth(MEMBER)) as c:
        assert (await c.get("/api/no/such/route")).status_code == 404


# ── review round 3: bodies ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw", [
    b"[" * 100_000 + b"]" * 100_000,                              # nested too deep to parse
    b'{"messages": [{"role": "user", "content": "cut \\ud83d"}], "stream": false}',     # a lone half of an emoji
    b'{"temperature": NaN, "messages": []}',
    b'{"n": Infinity}',
], ids=["deep", "lone surrogate", "NaN", "Infinity"])
@pytest.mark.parametrize("path", ["/api/chat", "/api/ui/prefs", "/api/push/subscribe", "/api/workspace/save"])
async def test_a_body_that_cannot_be_parsed_or_sent_on_is_a_400_and_never_reaches_the_agent(agent, raw, path):
    seen = []

    async def answers(req):
        seen.append(req.url.path)
        return httpx.Response(200, json={})
    agent.on(answers)
    async with _iface() as c:
        r = await c.post(path, content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and r.json() == {"error": "Request body is not valid JSON"}, (r.status_code, r.text[:200])
    assert seen == []


@pytest.mark.parametrize("path", ["/api/upload", "/api/workspace/load"])
async def test_an_upload_without_its_file_part_is_this_servers_400(agent, path):
    async with _iface() as c:
        r = await c.post(path, data={"note": "no file here"})
    assert r.status_code == 400 and set(r.json()) == {"error"}, (r.status_code, r.text[:200])
