"""§5CB, step 2: several windows on one conversation, in Chromium against the real web server. Only the agent is made up:
it streams a reply when the test lets it, takes messages for a running request, and keeps conversations."""
import asyncio
import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn

pytest.importorskip("playwright.sync_api")
from tests.browser_page import chromium  # noqa: E402,F401
from tests.test_interface_dash_sessions import STAGE  # noqa: E402
from tests.test_interface_review_f1_f7 import server  # noqa: E402
from interface import live_feed, webpush_notify  # noqa: E402

KEY = server.GHOST_API_KEY
LOOP = {}


def _sse(obj):
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def _say(text):
    return _sse({"id": "chatcmpl-r1", "choices": [{"delta": {"content": text}}]})


class Agent:
    """Replies "Re: <question>" once `let(question)` was called; until then the request runs."""

    def __init__(self):
        self.sessions, self.running, self.free, self.asked, self.seen, self.left, self.slow_store, self.slow_stop = {}, {}, set(), [], [], {}, 0, 0

    def let(self, *texts):
        self.free.update(texts)

    async def __call__(self, req):
        p, m = req.url.path, req.method
        self.seen.append((m, p))
        body = json.loads(req.content or b"{}") if req.content[:1] == b"{" else {}
        sid = body.get("session_id")
        if p == "/api/chat":
            self.asked.append(body)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Reply(self, sid, body["messages"], req.headers["x-request-id"]))
        if p == "/api/turn/cancel":
            run = next((r for r in self.running.values() if r["rid"] == body.get("request_id")), None)
            if run:
                run["stop"] = True
                await asyncio.sleep(self.slow_stop)
            return httpx.Response(200, json={"cancelled": bool(run)})
        if p == "/api/turn/inbox":
            run = self.running.get(sid)
            if not run:
                return httpx.Response(200, json={"path": "queue"})
            run["added"].append(body["text"])
            return httpx.Response(200, json={"path": "inject", "request_id": run["rid"]})
        if p == "/api/turn/inbox/leftovers":
            return httpx.Response(200, json={"messages": self.left.pop(sid, [])})
        if p == "/api/sessions":
            return httpx.Response(200, json={"enabled": True, "sessions": [{"id": k, "title": v[0]["content"], "updated_at": 1, "message_count": len(v)} for k, v in self.sessions.items() if v]})
        if p.startswith("/api/sessions/"):
            k = p.rsplit("/", 1)[1]
            if m == "DELETE":
                return httpx.Response(200 if self.sessions.pop(k, None) else 404, json={})
            return httpx.Response(200, json={"id": k, "messages": self.sessions[k]}) if self.sessions.get(k) else httpx.Response(404, json={"error": "no"})
        if p == "/api/notifications/pending":
            return httpx.Response(200, json={"enabled": True, "records": [], "watermark": 0})
        return httpx.Response(200, json={"status": "ok", "turns": []})


class _Reply(httpx.AsyncByteStream):
    def __init__(self, agent, sid, messages, rid):
        self.a, self.sid, self.q, self.rid = agent, sid, messages[-1]["content"], rid

    async def __aiter__(self):
        a, run = self.a, {"rid": self.rid, "added": [], "stop": False}
        a.running[self.sid] = run
        yield _sse({"ghost": {"progress": {"seq": 1, "tools": {"web_search": 1}, "label": "Searching", "running": True}}})
        yield _say("Re: ")
        while self.q not in a.free and not run["stop"]:
            await asyncio.sleep(.02)
        a.running.pop(self.sid, None)
        old = a.sessions.setdefault(self.sid, [])
        new = [{"role": "user", "content": self.q}] + [{"role": "user", "content": t} for t in run["added"]]
        if run["stop"]:
            old += new[:1]
            return
        yield _say(self.q)
        if a.slow_store:
            asyncio.get_running_loop().call_later(a.slow_store, lambda: old.extend(new + [{"role": "assistant", "content": "Re: " + self.q}]))
        else:
            old += new + [{"role": "assistant", "content": "Re: " + self.q}]
        yield b"data: [DONE]\n\n"


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    tmp, mp, box = tmp_path_factory.mktemp("live"), pytest.MonkeyPatch(), {}
    mp.setattr(webpush_notify, "_SUBS_FILE", tmp / "push_subs.json")
    mp.setattr(webpush_notify, "_VAPID_FILE", tmp / "vapid.json")

    async def handler(req):
        LOOP["it"] = asyncio.get_running_loop()
        return await box["agent"](req)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=server._chat_timeout())
    mp.setattr(server, "_get_http_client", lambda: client)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(200):
        if srv.started:
            break
        time.sleep(.05)
    assert srv.started
    yield f"http://127.0.0.1:{port}", box
    srv.should_exit = True
    th.join(10)
    mp.undo()


class Windows:
    def __init__(self, chromium, site, agent):
        self.b, self.site, self.agent, self.open_, self.errors = chromium, site, agent, [], []

    def new(self, ctx=None, wait=True):
        ctx = ctx or self.b.new_context(viewport={"width": 1100, "height": 800})
        ctx.route("**/stage.js*", lambda r: r.fulfill(content_type="text/javascript", body=STAGE))
        pg = ctx.new_page()
        pg.on("pageerror", lambda e: self.errors.append(str(e)))
        pg.goto(f"{self.site}/?key={KEY}")
        pg.wait_for_function("window.__ready === true", timeout=30_000)
        self.open_.append(ctx)
        if wait:
            pg.wait_for_function("sessionStorage.getItem('ghost_dash_current')", timeout=10_000)
            pg.wait_for_timeout(250)
        return pg

    def close(self):
        for c in {id(c): c for c in self.open_}.values():
            c.close()


@pytest.fixture
def w(chromium, site, tmp_path, monkeypatch):  # noqa: F811
    url, box = site
    box["agent"] = agent = Agent()
    monkeypatch.setenv("GHOST_LIVE_FILE", str(tmp_path / "live.json"))
    monkeypatch.setattr(live_feed, "OWNER", live_feed.Feed(live_feed.store_path))
    monkeypatch.setattr(live_feed, "PROBE", live_feed.Feed())
    server.active_chat_tasks.clear()
    ws = Windows(chromium, url, agent)
    yield ws
    ws.close()
    agent.free = type("All", (), {"__contains__": lambda s, x: True})()
    assert ws.errors == []


def server_loop(q):
    """Cuts one window's line, from its own loop."""
    LOOP["it"].call_soon_threadsafe(q.behind.set)


def ask(pg, text):
    pg.fill("#ask", text)
    pg.keyboard.press("Enter")


def shown(pg):
    """What the window shows, in order: ("user" | "bot", text)."""
    return [tuple(x) for x in pg.evaluate("""[...document.querySelectorAll('#log > .msg')].map(e => [e.classList.contains('user') ? 'user' : 'bot',
        (e.classList.contains('user') ? e : e.querySelector('.say')).textContent.trim()])""")]


def until(pg, want, secs=8):
    end = time.time() + secs
    while time.time() < end:
        got = shown(pg)
        if got == want:
            return
        pg.wait_for_timeout(50)
    assert shown(pg) == want


def over(pg):
    """No request runs in this window any more: the button under an empty box would send, not stop."""
    pg.wait_for_function("!/stop/i.test(document.querySelector('#go').title + document.querySelector('#go').ariaLabel)")
    pg.wait_for_timeout(250)                                        # and what follows a reply (messages that were not read) is done


def edit(pg, i):
    """Opens the edit of the i-th question. The button does nothing in the moment in which the last request is being put away."""
    pg.wait_for_timeout(50)
    pg.wait_for_function("!document.querySelector('#new').disabled")
    m = pg.locator("#log > .msg.user").nth(i)
    m.hover()
    m.locator("button[title*=dit]").click(force=True)
    pg.wait_for_selector("#edit:not([hidden])", timeout=3000)


def sid(pg):
    return pg.evaluate("sessionStorage.getItem('ghost_dash_session')")


def note(pg):
    return pg.inner_text("#note")


Q, R = ("user", "ferries to Naxos"), ("bot", "Re: ferries to Naxos")


def test_a_question_its_steps_and_its_reply_show_in_both_windows_as_they_happen(w):
    a, b = w.new(), w.new()
    assert sid(a) == sid(b)                                       # the second window opened on the current conversation
    ask(a, Q[1])
    until(b, [Q, ("bot", "Re:")])                                 # while the request still runs
    assert b.locator("#log .fold .dot").count() == 1             # the step
    w.agent.let(Q[1])
    for pg in (a, b):
        until(pg, [Q, R])
    # and the next question of the second window carries the same conversation
    w.agent.let("and back?")
    ask(b, "and back?")
    until(a, [Q, R, ("user", "and back?"), ("bot", "Re: and back?")])
    assert [m["content"] for m in w.agent.asked[-1]["messages"]] == [Q[1], R[1], "and back?"]
    assert all("live" not in body for body in w.agent.asked)


@pytest.mark.parametrize("late", [0, .4], ids=["", "the agent ends the reply before it answers the stop"])
def test_stop_in_the_other_window_stops_both_without_an_error(w, late):
    w.agent.slow_stop = late
    a, b = w.new(), w.new()
    ask(a, Q[1])
    until(b, [Q, ("bot", "Re:")])
    b.click("#go")
    for pg in (a, b):
        pg.wait_for_function("document.querySelector('#log').textContent.includes('Stopped here.')", timeout=8000)
        assert "cut off" not in pg.inner_text("#log")


def test_a_message_added_in_one_window_shows_in_the_other_and_stands_once_in_both(w):
    a, b = w.new(), w.new()
    ask(a, Q[1])
    until(b, [Q, ("bot", "Re:")])
    ask(b, "only morning ones")
    a.wait_for_function("document.querySelector('#queue').textContent.includes('Added in another window')", timeout=5000)
    b.wait_for_function("document.querySelector('#queue').textContent.includes('Ghost reads this')", timeout=5000)
    w.agent.let(Q[1])
    for pg in (a, b):
        until(pg, [Q, ("user", "only morning ones"), R])
        assert pg.locator("#queue .q").count() == 0
    assert ("POST", "/api/turn/inbox/leftovers") in w.agent.seen
    assert w.agent.seen.count(("POST", "/api/turn/inbox/leftovers")) == 1        # only the window that typed it asks


def test_new_chat_moves_the_other_window_unless_somebody_writes_there(w):
    a, b, c = w.new(), w.new(), w.new()
    w.agent.let(Q[1])
    ask(a, Q[1])
    for pg in (a, b, c):
        until(pg, [Q, R])
    old = sid(a)
    c.fill("#ask", "half a sent")
    a.click("#new")
    until(b, [])
    assert sid(a) == sid(b) != old and sid(c) == old and shown(c) == [Q, R] and c.input_value("#ask") == "half a sent"
    c.wait_for_function("document.querySelector('#note').textContent.includes('in another window')", timeout=4000)


def test_an_older_conversation_opened_in_one_window_moves_only_that_one(w):
    w.agent.sessions["old1"] = [{"role": "user", "content": "the boat"}, {"role": "assistant", "content": "Leaves at 9."}]
    a, b = w.new(), w.new()
    w.agent.let(Q[1], "and now?")
    ask(a, Q[1])
    until(b, [Q, R])
    b.click("#tab")
    b.click("#slist button.open[data-id=old1]")
    until(b, [("user", "the boat"), ("bot", "Leaves at 9.")])
    ask(b, "and now?")
    until(b, [("user", "the boat"), ("bot", "Leaves at 9."), ("user", "and now?"), ("bot", "Re: and now?")])
    assert shown(a) == [Q, R] and live_feed.OWNER.current == sid(a)
    a.click("#new")                                                # and it stays there when a new one is started elsewhere
    until(a, [])
    b.wait_for_timeout(500)
    assert sid(b) == "old1" and len(shown(b)) == 4


def test_clear_empties_both(w):
    a, b = w.new(), w.new()
    w.agent.let(Q[1])
    ask(a, Q[1])
    until(b, [Q, R])
    over(a)          # until its own request is over it refuses, and says so
    ask(a, "/clear")
    for pg in (a, b):
        until(pg, [])
    assert sid(a) == sid(b)


def test_two_windows_that_ask_at_once_get_one_order(w):
    a, b = w.new(), w.new()
    b.evaluate("WebSocket.prototype.send = () => {}")
    # b does not know yet that a asked: its socket hears nothing
    live = b.evaluate("1") and live_feed.OWNER
    queues, live.queues = live.queues, set()
    ask(a, Q[1])
    until(a, [Q, ("bot", "Re:")])
    live.queues = queues
    ask(b, "the weather")
    until(b, [Q, ("bot", "Re:")])
    assert "the weather" in b.inner_text("#queue") and len(w.agent.asked) == 1
    w.agent.let(Q[1])
    until(b, [Q, R])


def test_a_replaced_question_goes_in_the_other_window_too(w):
    a, b = w.new(), w.new()
    w.agent.let("one", "two", "one more")
    for q in ("one", "two", "one"):
        n = len(shown(a))
        ask(a, q)
        until(b, shown(b)[:n] + [("user", q), ("bot", "Re: " + q)])
        until(a, shown(b))
    edit(a, 2)
    a.fill("#ask", "one more")
    a.keyboard.press("Enter")
    want = [("user", "one"), ("bot", "Re: one"), ("user", "two"), ("bot", "Re: two"), ("user", "one more"), ("bot", "Re: one more")]
    until(a, want)
    until(b, want)


def test_a_window_that_was_away_shows_what_it_missed(w):
    a, b = w.new(), w.new()
    w.agent.let(Q[1], "second")
    ask(a, Q[1])
    until(b, [Q, R])
    b.context.set_offline(True)
    for q in list(live_feed.OWNER.queues):                         # both lines are cut; b cannot come back
        server_loop(q)
    a.wait_for_timeout(2500)
    ask(a, "second")
    until(a, [Q, R, ("user", "second"), ("bot", "Re: second")])
    b.context.set_offline(False)
    b.evaluate("dispatchEvent(new Event('online'))")
    until(b, [Q, R, ("user", "second"), ("bot", "Re: second")], 20)


def _away(pg):
    """The window's line is cut and cannot come back until `_back`."""
    pg.context.set_offline(True)
    for q in list(live_feed.OWNER.queues):
        server_loop(q)
    pg.wait_for_timeout(300)


def _back(pg):
    pg.context.set_offline(False)
    pg.evaluate("dispatchEvent(new Event('online'))")


def test_a_clear_while_a_window_was_away_empties_it_too(w):
    a, b = w.new(), w.new()
    w.agent.let(Q[1])
    ask(a, Q[1])
    until(b, [Q, R])
    _away(b)
    a.wait_for_timeout(2000)                                       # a's own line is back
    ask(a, "/clear")
    until(a, [])
    b.fill("#ask", "half a sent")
    _back(b)
    until(b, [], 15)
    assert b.input_value("#ask") == "half a sent"
    w.agent.let("fresh")
    ask(a, "fresh")
    until(b, [("user", "fresh"), ("bot", "Re: fresh")])


def test_a_conversation_that_went_missing_without_a_clear_stays_on_the_screen(w):
    a = w.new()
    w.agent.let(Q[1])
    ask(a, Q[1])
    until(a, [Q, R])
    w.agent.sessions.clear()                                       # thrown out for space, or unreadable
    _away(a)
    _back(a)
    a.wait_for_timeout(3500)
    assert shown(a) == [Q, R]


def test_a_conversation_the_agent_never_kept_stays_on_the_screen(w, monkeypatch):
    """A request that failed at once left nothing with the agent: that is no clear."""
    a = w.new()
    ask(a, Q[1])
    until(a, [Q, ("bot", "Re:")])
    a.click("#go")
    a.wait_for_function("document.querySelector('#log').textContent.includes('Stopped here.')", timeout=8000)
    w.agent.sessions.clear()
    before = shown(a)
    _away(a)
    _back(a)
    a.wait_for_timeout(4000)
    assert shown(a) == before


def test_what_is_written_waits_and_is_read_stays_when_the_window_catches_up(w):
    a, b = w.new(), w.new()
    w.agent.let(Q[1], "second")
    ask(a, Q[1])
    until(b, [Q, R])
    _away(b)
    b.fill("#ask", "half a sent")
    s = w.agent.sessions[sid(a)]
    s += [{"role": "user", "content": "second"}, {"role": "assistant", "content": "Re: second"}]
    _back(b)
    until(b, [Q, R, ("user", "second"), ("bot", "Re: second")], 15)
    assert b.input_value("#ask") == "half a sent" and b.locator("#queue .q").count() == 0


def test_a_reload_during_a_reply_gives_one_question_and_one_reply(w):
    a = w.new()
    ask(a, Q[1])
    until(a, [Q, ("bot", "Re:")])
    a.reload()
    a.wait_for_function("window.__ready === true")
    until(a, [Q, ("bot", "Re:")])
    w.agent.let(Q[1])
    until(a, [Q, R])
    a.wait_for_timeout(700)
    assert shown(a) == [Q, R] and a.locator("#queue .q").count() == 0


def test_a_window_opened_during_a_reply_follows_it(w):
    a = w.new()
    ask(a, Q[1])
    until(a, [Q, ("bot", "Re:")])
    b = w.new()
    until(b, [Q, ("bot", "Re:")])
    w.agent.slow_store = .8
    w.agent.let(Q[1])
    for pg in (a, b):
        until(pg, [Q, R])
    c = w.new()                                                    # the agent has not stored it yet
    until(c, [Q, R])
    c.wait_for_timeout(1500)
    assert shown(c) == [Q, R]


def test_a_member_conversation_is_nobody_elses(w):
    a, b = w.new(), w.new()
    a.select_option("#who", "member")
    w.agent.let("hello there")
    ask(a, "hello there")
    until(a, [("user", "hello there"), ("bot", "Re: hello there")])
    b.wait_for_timeout(500)
    assert shown(b) == [] and live_feed.OWNER.current == sid(b) != sid(a)


def test_only_the_window_that_asked_confirms_that_the_reply_was_seen(w):
    a, b = w.new(), w.new()
    acks = {"a": [], "b": []}
    a.on("request", lambda r: "/api/chat/ack/" in r.url and acks["a"].append(1))
    b.on("request", lambda r: "/api/chat/ack/" in r.url and acks["b"].append(1))
    w.agent.let(Q[1])
    ask(a, Q[1])
    for pg in (a, b):
        until(pg, [Q, R])
    a.wait_for_timeout(300)
    assert acks == {"a": [1], "b": []}


def test_a_conversation_opened_from_the_list_shows_the_request_that_runs_there(w):
    w.agent.sessions["old1"] = [{"role": "user", "content": "the boat"}, {"role": "assistant", "content": "Leaves at 9."}]
    a, b = w.new(), w.new()
    a.click("#tab")
    a.click("#slist button.open[data-id=old1]")
    until(a, [("user", "the boat"), ("bot", "Leaves at 9.")])
    ask(a, "and now?")
    until(a, [("user", "the boat"), ("bot", "Leaves at 9."), ("user", "and now?"), ("bot", "Re:")])
    b.click("#tab")
    b.click("#slist button.open[data-id=old1]")
    until(b, [("user", "the boat"), ("bot", "Leaves at 9."), ("user", "and now?"), ("bot", "Re:")])
    w.agent.let("and now?")
    until(b, [("user", "the boat"), ("bot", "Leaves at 9."), ("user", "and now?"), ("bot", "Re: and now?")])


@pytest.mark.parametrize("i", range(4))       # the two windows race: the order differs from run to run
def test_a_message_that_waited_in_one_window_goes_out_once_after_the_others_reply(w, i):
    """Both windows hold something for after the reply: the web server lets one ask, the other follows and asks next."""
    a, b = w.new(), w.new()
    ask(a, Q[1])
    until(b, [Q, ("bot", "Re:")])
    for pg, text in ((a, "from the first"), (b, "from the second")):
        pg.route("**/api/turn/inbox", lambda r: r.fulfill(json={"path": "queue"}))
        ask(pg, text)
        pg.wait_for_function("document.querySelector('#queue').textContent.includes('Goes out after')", timeout=5000)
    w.agent.let(Q[1], "from the first", "from the second")
    a.wait_for_function("document.querySelectorAll('#log > .msg').length === 6", timeout=15000)
    end = time.time() + 8
    while shown(a) != shown(b) and time.time() < end:
        a.wait_for_timeout(100)
    assert shown(a) == shown(b) and len(w.agent.asked) == 3
    assert {b_["messages"][-1]["content"] for b_ in w.agent.asked[1:]} == {"from the first", "from the second"}
    assert a.locator("#queue .q").count() == b.locator("#queue .q").count() == 0


def test_a_window_nobody_sees_reads_no_stream_and_catches_up_when_it_is_seen(w):
    a, b = w.new(), w.new()
    read = []
    b.on("request", lambda r: "/api/chat/resume/" in r.url and read.append(r.url))
    b.evaluate("window.__h = true; Object.defineProperty(document, 'hidden', {get: () => window.__h, configurable: true})")
    ask(a, Q[1])
    until(a, [Q, ("bot", "Re:")])
    b.wait_for_timeout(500)
    assert read == [] and shown(b) == []
    b.evaluate("window.__h = false; document.dispatchEvent(new Event('visibilitychange'))")
    until(b, [Q, ("bot", "Re:")])
    b.evaluate("window.__h = true")
    w.agent.let(Q[1], "second")
    until(a, [Q, R])
    ask(a, "second")
    until(a, [Q, R, ("user", "second"), ("bot", "Re: second")])
    b.evaluate("window.__h = false; document.dispatchEvent(new Event('visibilitychange'))")
    until(b, [Q, R, ("user", "second"), ("bot", "Re: second")])
    assert len(read) == 1


def test_a_second_tab_of_the_same_browser_opened_during_a_reply_is_not_the_asker(w):
    """Tabs share the browser's storage; the other tests give each window a browser of its own."""
    a = w.new()
    acks = []
    ask(a, Q[1])
    until(a, [Q, ("bot", "Re:")])
    b = w.new(ctx=a.context)
    b.on("request", lambda r: "/api/chat/ack/" in r.url and acks.append(1))
    until(b, [Q, ("bot", "Re:")])
    w.agent.let(Q[1])
    for pg in (a, b):
        until(pg, [Q, R])
    a.wait_for_timeout(400)
    assert acks == []


def test_a_reload_after_a_stopped_request_shows_the_next_one_once(w):
    a = w.new()
    ask(a, "first")
    until(a, [("user", "first"), ("bot", "Re:")])
    a.click("#go")
    a.wait_for_function("document.querySelector('#log').textContent.includes('Stopped here.')", timeout=8000)
    w.agent.let("second")
    a.wait_for_timeout(300)
    ask(a, "second")
    a.wait_for_function("document.querySelector('#log').textContent.includes('Re: second')", timeout=8000)
    a.wait_for_timeout(200)
    a.reload()
    a.wait_for_function("window.__ready === true")
    a.wait_for_timeout(1500)
    assert shown(a).count(("user", "second")) == 1


def test_an_open_edit_waits_for_the_other_windows_request(w):
    a, b = w.new(), w.new()
    w.agent.let(Q[1])
    ask(a, Q[1])
    until(b, [Q, R])
    edit(b, 0)
    ask(a, "second")
    until(a, [Q, R, ("user", "second"), ("bot", "Re:")])
    b.wait_for_timeout(200)
    b.fill("#ask", "ferries to Paros")
    b.keyboard.press("Enter")
    b.wait_for_function("document.querySelector('#note').textContent.includes('answering another window')", timeout=3000)
    assert b.input_value("#ask") == "ferries to Paros" and shown(b) == [Q, R]


def test_a_greeting_that_comes_late_still_brings_a_new_tab_to_the_current_conversation(w):
    a = w.new()
    w.agent.let(Q[1])
    ask(a, Q[1])
    until(a, [Q, R])
    ctx = w.b.new_context(viewport={"width": 1100, "height": 800})
    ctx.add_init_script("""const S = WebSocket.prototype.send; WebSocket.prototype.send = function (d) { setTimeout(() => S.call(this, d), 2500); }""")
    b = w.new(ctx=ctx)
    until(b, [Q, R], 6)
    assert sid(a) == sid(b)


def test_a_late_greeting_does_not_pull_away_somebody_who_has_begun(w):
    a = w.new()
    w.agent.let(Q[1], "my own")
    ask(a, Q[1])
    until(a, [Q, R])
    ctx = w.b.new_context(viewport={"width": 1100, "height": 800})
    ctx.add_init_script("""const S = WebSocket.prototype.send; WebSocket.prototype.send = function (d) { setTimeout(() => S.call(this, d), 3000); }""")
    b = w.new(ctx=ctx, wait=False)
    b.wait_for_function("!document.querySelector('#new').disabled", timeout=5000)
    ask(b, "my own")
    until(b, [("user", "my own"), ("bot", "Re: my own")])
    b.wait_for_timeout(2500)
    assert shown(b) == [("user", "my own"), ("bot", "Re: my own")] and sid(a) != sid(b)


def test_a_message_typed_before_a_refusal_goes_with_the_request_that_runs(w):
    a, b = w.new(), w.new()
    live = live_feed.OWNER
    queues, live.queues = live.queues, set()
    ask(a, Q[1])
    until(a, [Q, ("bot", "Re:")])
    live.queues = queues
    b.evaluate("const F = window.fetch; window.fetch = async (u, o) => { if (String(u).endsWith('/api/chat')) await new Promise(r => setTimeout(r, 900)); return F(u, o); }")
    ask(b, "the weather")
    b.wait_for_timeout(100)
    ask(b, "and the wind")
    until(b, [Q, ("bot", "Re:")])
    w.agent.let(Q[1])
    for pg in (a, b):
        until(pg, [Q, ("user", "and the wind"), R])
    assert b.locator("#queue .q").count() == 1 and "another window asked first" in b.inner_text("#queue")


@pytest.mark.parametrize("named", [True, False], ids=["a window asked", "the app asked"])
def test_a_window_opened_after_several_quick_questions_shows_each_once(w, named):
    """What ended a moment ago is told to a new window too; all of it is in the agent's copy already (the app sends no place)."""
    a = w.new()
    w.agent.let("one", "two", "three")
    if not named:
        a.route("**/api/chat", lambda r: r.continue_(post_data=json.dumps({k: v for k, v in r.request.post_data_json.items() if k != "live"})))
    want = []
    for t in ("one", "two", "one", "three"):
        ask(a, t)
        want += [("user", t), ("bot", "Re: " + t)]
        until(a, want)
        a.wait_for_timeout(150)
    b = w.new()
    b.wait_for_timeout(2500)
    assert shown(b) == want


@pytest.mark.parametrize("named", [True, False], ids=["a window asked", "the app asked"])
def test_the_same_words_again_are_shown_although_the_copy_has_only_the_first(w, named):
    """The reply is stored a moment after it ended: the first one with these words must not be taken for the second."""
    a = w.new()
    w.agent.let("one")
    if not named:
        a.route("**/api/chat", lambda r: r.continue_(post_data=json.dumps({k: v for k, v in r.request.post_data_json.items() if k != "live"})))
    pair = [("user", "one"), ("bot", "Re: one")]
    ask(a, "one")
    until(a, pair)
    over(a)
    a.wait_for_timeout(200)
    w.agent.slow_store = 1.2
    ask(a, "one")
    until(a, pair * 2)
    b = w.new()
    until(b, pair * 2)
    b.wait_for_timeout(1500)
    assert shown(b) == pair * 2


def nameless(pg):
    """This window asks as the app's voice does: it does not say where in the conversation its request stands."""
    pg.route("**/api/chat", lambda r: r.continue_(post_data=json.dumps({k: v for k, v in r.request.post_data_json.items() if k != "live"})))


def test_the_same_words_twice_in_a_row_from_the_app_show_twice_in_an_open_window(w):
    a, b = w.new(), w.new()
    nameless(a)
    w.agent.let("one")
    pair = [("user", "one"), ("bot", "Re: one")]
    ask(a, "one")
    until(b, pair)
    over(a)
    w.agent.free.clear()
    ask(a, "one")
    until(b, pair + [("user", "one"), ("bot", "Re:")])          # while it runs already
    c = w.new()                                                     # opened meanwhile: it can't tell the two apart until the end
    until(c, pair)
    c.wait_for_timeout(500)
    w.agent.let("one")
    until(b, pair * 2)
    until(c, pair * 2)


def test_the_same_words_again_while_a_window_was_hidden_and_opened_during_the_run(w):
    a, b = w.new(), w.new()
    nameless(a)
    w.agent.let("one")
    pair = [("user", "one"), ("bot", "Re: one")]
    b.evaluate("window.__h = true; Object.defineProperty(document, 'hidden', {get: () => window.__h, configurable: true})")
    ask(a, "one")
    until(a, pair)
    over(a)
    w.agent.free.clear()
    ask(a, "one")
    until(a, pair + [("user", "one"), ("bot", "Re:")])
    b.evaluate("window.__h = false; document.dispatchEvent(new Event('visibilitychange'))")
    until(b, pair)
    b.wait_for_timeout(600)
    w.agent.let("one")
    until(b, pair * 2)


def test_looking_again_in_the_background_keeps_nobody_waiting(w):
    a = w.new()
    nameless(a)
    w.agent.let("one")
    ask(a, "one")
    until(a, [("user", "one"), ("bot", "Re: one")])
    over(a)
    b = w.new()                                                     # it is told of a request that ended, and can't tell which
    until(b, [("user", "one"), ("bot", "Re: one")])
    b.evaluate("""() => { window.__off = 0; const n = document.querySelector('#new'); new MutationObserver(() => { if (n.disabled) window.__off++; }).observe(n, {attributes: true}); }""")
    w.agent.seen.clear()
    b.wait_for_timeout(4500)
    assert sum(p.startswith("/api/sessions/") for _, p in w.agent.seen) >= 2 and b.evaluate("window.__off") == 0


def test_a_reply_that_is_stored_late_still_reaches_a_window_that_was_hidden(w):
    a, b = w.new(), w.new()
    w.agent.let("one", "two")
    ask(a, "one")
    until(b, [("user", "one"), ("bot", "Re: one")])
    over(a)
    b.evaluate("window.__h = true; Object.defineProperty(document, 'hidden', {get: () => window.__h, configurable: true})")
    w.agent.slow_store = 4
    ask(a, "two")
    both = [("user", "one"), ("bot", "Re: one"), ("user", "two"), ("bot", "Re: two")]
    until(a, both)
    a.wait_for_timeout(300)
    b.evaluate("window.__h = false; document.dispatchEvent(new Event('visibilitychange'))")
    b.wait_for_timeout(2300)
    b.fill("#composer textarea", "three")                                       # nobody has to wait for it
    assert not b.evaluate("document.querySelector('#go').disabled")
    b.fill("#composer textarea", "")
    until(b, both, 10)
