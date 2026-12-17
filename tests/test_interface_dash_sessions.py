"""§4XU-c — the dashboard's Sessions tab, and the cubes beside a reply, on the real page in Chromium. The 3D scene is replaced by a stub, so no GPU
is needed; the agent's answers are made up here."""
import json
from pathlib import Path

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

STATIC = Path(__file__).resolve().parents[1] / "interface" / "static"
STAGE = """
import { initUI } from './ui.js?v=5';
const TOOLS = ['Files', 'Web Search', 'Code Sandbox', 'System'];
const box = {x: 700, y: 300, w: 40, h: 40}, el = document.createElement('div'); let reading = false;
const ui = initUI({calm: true, id: t => TOOLS.indexOf(t), name: i => TOOLS[i], color: () => '#fff', ink: () => '#fff', W: () => innerWidth, H: () => innerHeight,
  lit: () => false, cube: () => box, label: () => el, reading: () => reading, read: v => { reading = v; document.body.classList.toggle('reading', v); },
  core: () => box, start() {}, stop() {}, think() {}, voice() {}});
window.__stageClicks = 0; addEventListener('click', e => { if (!e.target.closest('button,#chat,#sessions')) window.__stageClicks++; });
window.__hover = t => ui.hover(t ? TOOLS.indexOf(t) : -1); window.__marked = t => ui.marked(TOOLS.indexOf(t)); window.__click = t => ui.clickCube(TOOLS.indexOf(t));
let last = performance.now(); requestAnimationFrame(function loop(n) { ui.step(Math.min(.05, (n - last) / 1000)); last = n; requestAnimationFrame(loop); });
ui.boot(); window.__ready = true;
"""
EVIL = "<img src=x onerror=window.PWN=1> Kos"


class Agent:
    def __init__(self):
        self.sessions = {"old": [{"role": "user", "content": "Plan a weekend in Kos"}, {"role": "assistant", "content": "**Saturday:** the old town."}],
                         "new": [{"role": "user", "content": "Write a haiku"}, {"role": "assistant", "content": "Snow on the old roof"}]}
        self.enabled, self.status, self.chats, self.held = True, 200, [], None
        self.deleted, self.stuck = [], set()
        self.inbox, self.says, self.unread, self.undelivered = [], {"path": "inject"}, [], []
        self.taken, self.slow_stop = [], []

    def route(self, route):
        path = route.request.url.split("://", 1)[1].split("/", 1)[1].split("?")[0]
        if path == "dash":
            return route.fulfill(body=(STATIC / "dash" / "index.html").read_text(), content_type="text/html")
        if path == "static/dash/stage.js":
            return route.fulfill(body=STAGE, content_type="text/javascript")
        if path.startswith("static/"):
            return route.fulfill(body=(STATIC / path[7:]).read_bytes(), content_type="text/javascript")
        if path == "api/sessions":
            rows = [{"id": k, "title": EVIL if k == "old" else "Haiku", "updated_at": 1000.0 + n, "message_count": len(v)}
                    for n, (k, v) in enumerate(self.sessions.items())]
            return route.fulfill(status=self.status, body=json.dumps({"enabled": self.enabled, "sessions": rows}), content_type="application/json")
        if path.startswith("api/sessions/"):
            sid = path.rsplit("/", 1)[1]
            if route.request.method == "DELETE":
                self.deleted.append(sid)
                if sid in self.stuck:
                    return route.fulfill(status=500, body="{}", content_type="application/json")
                return route.fulfill(status=200 if self.sessions.pop(sid, None) else 404, body="{}", content_type="application/json")
            found = self.sessions.get(sid)
            return route.fulfill(status=200 if found else 404, body=json.dumps({"messages": found}), content_type="application/json")
        if path == "api/turn/inbox":
            self.inbox.append(json.loads(route.request.post_data))
            if self.says and self.says["path"] == "inject":
                self.taken.append(self.inbox[-1]["text"])
            return route.fulfill(status=200 if self.says else 502, body=json.dumps(self.says or {}), content_type="application/json")
        if path == "api/turn/inbox/leftovers":
            out, self.unread = self.unread, []
            return route.fulfill(status=200 if out is not None else 502, body=json.dumps({"messages": out}), content_type="application/json")
        if path == "api/chat/cancel/t1":
            if self.slow_stop:
                self.slow_stop.append(route)
                return None
            return route.fulfill(body=json.dumps({"agent": {"cancelled": True, "undelivered": self.undelivered}}), content_type="application/json")
        if path == "api/chat/task/t9/state":
            return route.fulfill(body=json.dumps({"exists": True, "done": False}), content_type="application/json")
        if path == "api/chat/resume/t9":
            return route.fulfill(body="data: " + json.dumps({"choices": [{"delta": {"content": "Bring a coat."}}]}) + "\n\ndata: [DONE]\n\n",
                                 content_type="text/event-stream")
        if path == "api/chat":
            self.chats.append(json.loads(route.request.post_data))
            self.held = route
            return None
        return route.fulfill(status=404, body="{}", content_type="application/json")

    def answer(self, text):
        """As the real one: the conversation is stored with the messages it read on the way."""
        if self.inbox:
            user = [{"role": "user", "content": t} for t in self.taken if t not in (self.unread or [])]
            self.sessions[self.chats[-1]["session_id"]] = self.chats[-1]["messages"] + user + [{"role": "assistant", "content": text}]
            self.taken = []
        self.held.fulfill(body="data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\ndata: [DONE]\n\n",
                          content_type="text/event-stream", headers={"X-Task-ID": "t1"})


@pytest.fixture(scope="module")
def browser():
    with playwright_api.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture
def page(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, service_workers="block")
    pg, pg.agent = ctx.new_page(), Agent()
    pg.set_default_timeout(15000)
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    pg.route("**/*", pg.agent.route)
    # localhost: crypto.randomUUID needs a secure origin
    pg.goto("http://localhost/dash")
    pg.wait_for_function("window.__ready")
    yield pg
    assert pg.errors == []
    ctx.close()


def _open(page):
    page.click("#tab")
    page.wait_for_selector("#slist button")


def test_closed_on_every_load_and_newest_first(page):
    assert page.is_hidden("#drawer") and page.get_attribute("#tab", "aria-expanded") == "false"
    assert page.locator("input[type=color]").count() == 0
    _open(page)
    assert page.locator("#slist b").all_inner_texts() == ["Haiku", EVIL]      # a title is text, never html
    assert page.evaluate("window.PWN") is None
    page.reload()
    page.wait_for_function("window.__ready")
    assert page.is_hidden("#drawer")


def test_opening_one_replaces_the_conversation_and_the_next_message_goes_there(page):
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    assert page.is_hidden("#drawer")
    _open(page)
    page.click("#slist li:nth-child(2) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('old town')")
    assert "Snow" not in page.text_content("#log")
    page.fill("#ask", "And Sunday?")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    sent = page.agent.chats[0]
    assert sent["session_id"] == "old"
    assert [m["content"] for m in sent["messages"]] == ["Plan a weekend in Kos", "**Saturday:** the old town.", "And Sunday?"]
    # no switching while a request runs: the reply would land in the wrong conversation
    _open(page)
    assert page.locator("#slist button:disabled").count() == 2
    page.agent.sessions["old"] = sent["messages"] + [{"role": "assistant", "content": "The beach."}]
    page.agent.answer("The beach.")
    page.wait_for_function("document.querySelector('#slist').textContent.includes('4 messages')")
    assert page.locator("#slist button:disabled").count() == 0
    assert page.get_attribute("#slist button:has-text('Kos')", "aria-current") == "true"


def test_escape_and_a_click_outside_close_only_the_list(page):
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.body.classList.contains('reading')")
    _open(page)
    page.keyboard.press("Escape")
    assert page.is_hidden("#drawer") and page.evaluate("document.body.classList.contains('reading')")
    _open(page)
    page.mouse.click(1250, 450)
    assert page.is_hidden("#drawer") and page.evaluate("window.__stageClicks") == 0      # that click did only this
    page.mouse.click(1250, 450)
    assert page.evaluate("window.__stageClicks") == 1


def test_what_can_go_wrong_is_said_in_the_list(page):
    _open(page)
    page.agent.sessions.pop("new")
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#snote').textContent.includes('no longer exists')")
    assert page.locator("#slist button").count() == 1 and page.text_content("#log") == ""
    page.keyboard.press("Escape")
    page.agent.status = 503
    page.click("#tab")
    page.wait_for_function("document.querySelector('#snote').textContent.includes('could not be loaded')")
    page.keyboard.press("Escape")
    page.agent.status, page.agent.enabled = 200, False
    page.click("#tab")
    page.wait_for_function("document.querySelector('#snote').textContent.includes('turned off')")


# ---------- the cubes beside a reply ----------
def _frame(**p):
    return "data: " + json.dumps({"ghost": {"progress": p}, "choices": []}) + "\n\n"


def _reply(page):
    page.fill("#ask", "How cold was it?")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    hits = [["Daily temperatures <b>x</b>", "weather.example"], ["Cold week ahead", "news.example"]]
    page.agent.held.fulfill(content_type="text/event-stream", headers={"X-Task-ID": "t1"}, body=(
        _frame(seq=1, tools={"web_search": 1}, label="Running web search…", running=True)
        + _frame(seq=1, tools={"web_search": 1}, summary="Searched the web", results=[{"tool": "web_search", "kind": "list", "rows": hits}])
        + _frame(seq=2, tools={"web_search": 1, "execute": 1}, summary="Searched the web and ran a command (1 failed)", failed=1, results=[
            {"tool": "web_search", "kind": "list", "rows": [["Third page", "c.example"]]},
            {"tool": "execute", "kind": "code", "rows": [["cmd", "$ python t.py"], ["err", "exit code 1"]]}])
        + "data: " + json.dumps({"choices": [{"delta": {"content": "About 3 degrees."}}]}) + "\n\ndata: [DONE]\n\n"))
    page.wait_for_function("document.querySelector('#go').title !== 'Stop' && !document.querySelector('.tile')")


def _hover(page, tool):
    page.evaluate("t => window.__hover(t)", tool)


def test_resting_on_a_cube_shows_what_it_did_for_this_reply(page):
    _reply(page)
    assert page.evaluate("[window.__marked('Web Search'), window.__marked('Code Sandbox'), window.__marked('Files')]") == [True, True, False]
    _hover(page, "Web Search")
    page.wait_for_selector(".tile.peek")
    card = page.inner_text(".tile.peek")
    for part in ("Used in 2 steps of this reply", "Daily temperatures <b>x</b>", "weather.example", "news.example", "Third page"):
        assert part in card
    assert "python t.py" not in card                                     # the other tool of that step has its own cube
    _hover(page, "Code Sandbox")
    page.wait_for_function("[...document.querySelectorAll('.tile')].map(e => e.innerText).join().includes('python t.py')")
    _hover(page, None)
    page.wait_for_function("!document.querySelector('.tile')")
    _hover(page, "Files")
    page.wait_for_timeout(500)
    assert page.locator(".tile").count() == 0


def test_a_click_keeps_the_card_and_another_conversation_clears_it(page):
    _reply(page)
    _hover(page, "Web Search")
    page.wait_for_selector(".tile.peek")
    page.evaluate("window.__click('Web Search')")
    _hover(page, None)
    page.wait_for_timeout(900)
    assert page.locator(".tile.peek").count() == 1
    page.click("#new")
    page.wait_for_function("!document.querySelector('.tile')")
    assert page.evaluate("window.__marked('Web Search')") is False


def _live_stream(page):
    """The reply's headers arrive at once and its body stays open, as with the real server."""
    page.evaluate("""() => { const real = window.fetch; window.fetch = (u, o) => String(u) !== '/api/chat' ? real(u, o)
        : Promise.resolve(new Response(new ReadableStream({start(c) { window.__push = t => { try { c.enqueue(new TextEncoder().encode(t)); } catch {} }; }}), {headers: {'X-Task-ID': 't1'}})); }""")


# ---------- a request and the conversation it belongs to ----------
def test_late_output_of_a_stopped_request_does_not_reach_the_next_conversation(page):
    _live_stream(page)
    page.fill("#ask", "A long job")
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.click("#go")                                                    # the stop call fails here, the stream stays open
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    _open(page)
    page.click("#slist button:has-text('Haiku')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    before = page.text_content("#log")
    for frame in (_frame(seq=1, tools={"execute": 1}, label="Running execute…", running=True),
                  "data: " + json.dumps({"choices": [{"delta": {"content": "LATE TEXT"}}]}) + "\n\n",
                  "data: " + json.dumps({"error": {"message": "LATE ERROR"}}) + "\n\n"):
        page.evaluate("t => window.__push(t)", frame)
        page.wait_for_timeout(150)
    assert page.text_content("#log") == before and page.locator(".tile").count() == 0


def test_opening_a_conversation_picks_up_its_running_request(page):
    page.agent.sessions["old"].append({"role": "user", "content": "And what to pack?"})
    flight = json.dumps({"task": "t9", "sid": "old", "text": "And what to pack?", "at": 1})
    page.evaluate("f => { for (const s of [localStorage, sessionStorage]) s.setItem('ghost_dash_inflight', f); }", flight)
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    assert "coat" not in page.text_content("#log")
    _open(page)
    page.click("#slist li:nth-child(2) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Bring a coat.')")
    assert page.text_content("#log").count("And what to pack?") == 1


def test_each_browser_tab_keeps_its_own_conversation(page):
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    page.evaluate("localStorage.setItem('ghost_dash_session', 'old')")    # another tab moved on
    page.reload()
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")


def test_a_new_chat_starts_empty(page):
    _reply(page)
    page.click("#new")
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.body.classList.contains('reading')")
    assert page.evaluate("window.__marked('Web Search')") is False       # the cubes belong to the conversation on screen
    page.click("#new")
    page.fill("#ask", "Hello")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    sent = page.agent.chats[-1]
    assert [m["content"] for m in sent["messages"]] == ["Hello"] and sent["session_id"] not in page.agent.sessions


def test_clear_all_needs_a_second_click_and_empties_the_page(page):
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    _open(page)
    page.click("#wipe")
    assert "all 2" in page.inner_text("#wipe") and page.agent.deleted == []
    page.mouse.move(1250, 450)                                           # leaving the list is a no
    page.click("#wipe")
    assert page.agent.deleted == []
    page.keyboard.press("Escape")                                        # so is closing it
    _open(page)
    page.click("#wipe")
    assert page.agent.deleted == []
    page.agent.stuck = {"old"}
    page.click("#wipe")
    page.wait_for_function("document.querySelector('#snote').textContent.includes('1 of 2 could not')")
    assert sorted(page.agent.deleted) == ["new", "old"] and page.locator("#slist button").count() == 1
    assert page.text_content("#log") == "" and page.evaluate("sessionStorage.ghost_dash_session") != "new"
    page.agent.stuck = set()
    page.click("#wipe")
    page.click("#wipe")
    page.wait_for_function("document.querySelector('#snote').textContent.includes('No saved sessions')")
    assert page.is_hidden("#wipe")


def test_clear_all_waits_for_a_running_request(page):
    page.fill("#ask", "Hello")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    _open(page)
    assert page.is_disabled("#wipe") and page.is_disabled("#new")


# ---------- messages typed while a request runs ----------
def _ask(page, text="Plan a trip"):
    page.fill("#ask", text)
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")


def _add(page, text, says):
    page.fill("#ask", text)
    assert page.get_attribute("#go", "title") == "Send"
    page.keyboard.press("Enter")
    page.wait_for_function("t => document.querySelector('#queue').textContent.includes(t)", arg=says)


def _chats(page, n):
    for _ in range(100):
        if len(page.agent.chats) >= n:
            return page.agent.chats[-1]["messages"]
        page.wait_for_timeout(50)
    raise AssertionError(f"{len(page.agent.chats)} requests, wanted {n}")


def _idle(page):
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    page.wait_for_timeout(400)


def test_a_message_the_agent_read_stands_before_the_reply(page):
    _ask(page)
    _add(page, "  by train ", "next step")
    assert page.agent.inbox == [{"session_id": page.agent.chats[0]["session_id"], "text": "by train"}]
    page.agent.answer("Take the night train.")
    page.wait_for_function("document.querySelector('#queue').hidden")
    assert page.locator(".msg").all_inner_texts() == ["Plan a trip", "by train", "Take the night train."]
    assert len(page.agent.chats) == 1
    _ask(page, "Thanks")
    assert [m["content"] for m in _chats(page, 2)] == ["Plan a trip", "by train", "Take the night train.", "Thanks"]


def test_a_message_it_did_not_read_goes_out_after_the_reply_one_at_a_time(page):
    _ask(page)
    _add(page, "read", "next step")
    _add(page, "unread", "next step")
    page.agent.says = {"path": "queue", "reason": "the turn is finishing"}
    _add(page, "late", "Goes out after")
    page.agent.unread = ["unread"]
    page.agent.answer("Done.")
    assert [m["content"] for m in _chats(page, 2)] == ["Plan a trip", "read", "Done.", "unread"]
    assert "late" in page.inner_text("#queue")
    page.agent.answer("Second.")
    assert _chats(page, 3)[-1]["content"] == "late"


@pytest.mark.parametrize("silent", ["inbox", "leftovers"])
def test_an_agent_that_does_not_answer_loses_nothing_and_nothing_is_sent_twice(page, silent):
    _ask(page)
    if silent == "inbox":
        page.agent.says = None
        _add(page, "by train", "did not answer")
    else:
        _add(page, "by train", "next step")
        page.agent.unread = None
    page.agent.answer("Done.")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('may have read')")
    _idle(page)
    assert len(page.agent.chats) == 1                                    # it waits for a click
    page.agent.unread = []
    page.click("#queue button:has-text('Send')")
    assert _chats(page, 2)[-1]["content"] == "by train" and page.is_hidden("#queue")


def test_stop_sends_nothing_more(page):
    _live_stream(page)
    _ask(page)
    page.wait_for_function("!!window.__push")
    _add(page, "unread", "next step")
    page.agent.says = {"path": "queue", "reason": "a system command"}
    _add(page, "mirror", "Goes out after")
    page.agent.undelivered = ["unread"]
    assert page.get_attribute("#go", "title") == "Stop"
    page.click("#go")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('you stopped')")
    page.wait_for_timeout(500)
    assert page.locator("#queue .back").count() == 2 and page.get_attribute("#go", "title") == "Send"
    assert "may have read" not in page.inner_text("#queue")              # the agent's answer to the stop named it as unread
    page.click("#queue .q:nth-child(1) button:has-text('Remove')")
    assert page.locator("#queue .q").count() == 1 and "mirror" in page.inner_text("#queue")


def test_wait_holds_what_was_typed_beside_it(page):
    _ask(page)
    _add(page, "wait", "next step")
    _add(page, "delete the old plan", "next step")
    page.agent.unread = ["delete the old plan"]
    page.agent.answer("Waiting.")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('you wrote')")
    _idle(page)
    assert len(page.agent.chats) == 1


def test_a_status_question_and_a_stop_word_are_not_messages(page):
    _ask(page)
    page.agent.says = {"path": "status", "reply": "Running execute for 12 s."}
    page.fill("#ask", "how is it going?")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Running execute for 12 s.')")
    assert page.is_hidden("#queue")
    page.agent.says = {"path": "cancel", "undelivered": []}
    page.fill("#ask", "stop")
    page.keyboard.press("Enter")
    _idle(page)
    page.wait_for_function("document.querySelector('#log').textContent.includes('Stopped')")
    assert page.is_hidden("#queue") and len(page.agent.chats) == 1


def test_waiting_messages_survive_a_reload_and_belong_to_their_conversation(page):
    _ask(page)
    _add(page, "by train", "next step")
    page.reload()
    page.wait_for_function("window.__ready")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('may have read')")
    _idle(page)
    assert len(page.agent.chats) == 1
    _open(page)
    page.click("#slist button:has-text('Haiku')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    assert page.is_hidden("#queue")


def _later(page, *texts):
    """Messages the running request did not take."""
    page.agent.says = {"path": "queue", "reason": "the turn is finishing"}
    for t in texts:
        _add(page, t, t)


@pytest.mark.parametrize("how", ["stop", "fail"])
def test_the_chain_ends_when_a_waiting_message_is_stopped_or_fails(page, how):
    _ask(page)
    _later(page, "one", "two")
    page.agent.answer("ok")
    _chats(page, 2)
    if how == "stop":
        page.click("#go")
        page.agent.held.fulfill(body="", content_type="text/event-stream", headers={"X-Task-ID": "t1"})
    else:
        page.agent.held.fulfill(status=502, body="{}")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('Not sent, because')")
    _idle(page)
    assert len(page.agent.chats) == 2 and "two" in page.inner_text("#queue")


def test_the_web_server_taking_a_message_is_not_the_agent_taking_it(page):
    """With the agent down the web server still answers 200 with a task, then reports the error in the stream."""
    _ask(page)
    _later(page, "one")
    page.agent.answer("ok")
    _chats(page, 2)
    page.agent.held.fulfill(body='data: {"error": "agent unreachable"}\n\ndata: [DONE]\n\n', content_type="text/event-stream", headers={"X-Task-ID": "t1"})
    page.wait_for_function("document.querySelector('#queue').textContent.includes('before Ghost started')")
    page.reload()
    page.wait_for_function("document.querySelector('#queue').textContent.includes('one')")


def test_a_waiting_message_goes_out_from_a_page_in_the_background(page):
    _ask(page)
    _later(page, "one")
    page.evaluate("() => { Object.defineProperty(document, 'hidden', {value: true}); window.requestAnimationFrame = () => 0; }")
    page.wait_for_timeout(100)
    page.agent.answer("ok")
    assert _chats(page, 2)[-1]["content"] == "one"


def test_messages_left_in_a_conversation_open_in_another_tab(page):
    _ask(page)
    page.agent.says = None
    _add(page, "held", "did not answer")
    page.agent.held.fulfill(status=502, body="{}")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('may have')")
    _idle(page)
    _open(page)
    page.click("#new")
    page.wait_for_function("document.querySelector('#queue').hidden")
    b = page.context.new_page()
    b.route("**/*", page.agent.route)
    b.goto("http://localhost/dash")
    b.wait_for_function("window.__ready")
    _open(b)
    b.click("#slist button:has-text('Not sent yet')")
    b.wait_for_function("document.querySelector('#queue').textContent.includes('held')")
    b.close()


def test_a_conversation_that_does_not_load_does_not_hold_the_page(page):
    _ask(page)
    _add(page, "by train", "next step")
    page.route("**/api/sessions/" + page.agent.chats[0]["session_id"], lambda r: None)
    page.agent.answer("ok")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('may have read')")
    page.wait_for_function("!document.querySelector('#mic').disabled")


def test_a_waiting_message_that_could_not_be_sent_comes_back(page):
    _ask(page)
    _later(page, "one")
    page.agent.answer("ok")
    _chats(page, 2)
    page.agent.held.abort()
    page.wait_for_function("document.querySelector('#queue').textContent.includes('before Ghost started')")
    _idle(page)
    page.reload()
    page.wait_for_function("document.querySelector('#queue').textContent.includes('one')")
    page.click("#queue button:has-text('Send')")
    assert [m["content"] for m in _chats(page, 3)] == ["Plan a trip", "ok", "one"]


def test_read_is_claimed_only_when_the_stored_conversation_has_it(page):
    _ask(page)
    _add(page, "by train", "next step")
    page.agent.taken = []                                                # the agent restarted: no leftovers, nothing stored
    page.agent.answer("ok")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('may have read')")
    assert page.locator(".msg").all_inner_texts() == ["Plan a trip", "ok"]


def test_a_request_that_ended_while_the_page_was_away_is_not_shown_twice(page):
    _ask(page)
    _add(page, "by train", "next step")
    sid = page.agent.chats[0]["session_id"]
    page.agent.sessions[sid] = [{"role": "user", "content": "Plan a trip"}, {"role": "user", "content": "by train"}, {"role": "assistant", "content": "Done."}]
    flight = json.dumps({"task": "t9", "sid": sid, "text": "Plan a trip", "at": 1})
    page.evaluate("f => { for (const s of [localStorage, sessionStorage]) s.setItem('ghost_dash_inflight', f); }", flight)
    page.route("**/api/chat/task/t9/state", lambda r: r.fulfill(body=json.dumps({"exists": True, "done": True}), content_type="application/json"))
    page.reload()
    page.wait_for_function("document.querySelector('#log').textContent.includes('Done.')")
    page.wait_for_timeout(800)
    assert page.locator(".msg").all_text_contents() == ["Plan a trip", "by train", "Done.\n"] and page.is_hidden("#queue")


def test_two_tabs_keep_their_own_messages(page):
    _ask(page)
    _later(page, "from A")
    first = page.agent.held
    b = page.context.new_page()
    b.agent = page.agent
    b.route("**/*", page.agent.route)
    b.goto("http://localhost/dash")
    b.wait_for_function("window.__ready")
    b.wait_for_timeout(800)
    assert b.is_hidden("#queue")                                         # A is open and will send it itself
    assert b.evaluate("sessionStorage.ghost_dash_tab") != page.evaluate("sessionStorage.ghost_dash_tab")
    _ask(b, "other")
    page.agent.says = None
    _add(b, "from B", "did not answer")
    page.agent.answer("ok")
    b.wait_for_function("document.querySelector('#queue').textContent.includes('may have')")
    page.agent.held = first
    n = len(page.agent.chats)
    page.bring_to_front()
    page.agent.answer("ok")
    _chats(page, n + 1)
    page.wait_for_timeout(600)
    assert [c["messages"][-1]["content"] for c in page.agent.chats].count("from A") == 1
    page.close()                                                         # what a closed tab left waits in the next one
    b.reload()
    b.wait_for_function("document.querySelector('#queue').textContent.includes('from B')")
    b.close()


def test_a_message_typed_while_the_page_loads_does_not_replace_the_waiting_one(page):
    _ask(page)
    page.agent.says = None
    _add(page, "held", "did not answer")
    page.agent.held.fulfill(status=502, body="{}")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('may have')")
    sid, slow = page.agent.chats[0]["session_id"], []
    page.route("**/api/sessions/" + sid, lambda r: slow.append(r))
    page.reload()
    page.wait_for_function("window.__ready")
    _ask(page, "hello")
    _add(page, "more", "more")
    slow[0].fulfill(status=404, body="{}")
    page.wait_for_timeout(600)
    assert page.locator("#queue b").all_inner_texts() == ["held", "more"]


def test_a_new_chat_leaves_a_way_back_to_unsent_messages(page):
    _ask(page)
    page.agent.says = None
    _add(page, "held", "did not answer")
    page.agent.held.fulfill(status=502, body="{}")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('may have')")
    _idle(page)
    _open(page)
    page.click("#new")
    page.wait_for_function("document.querySelector('#queue').hidden")
    if page.is_hidden("#drawer"):
        _open(page)
    page.click("#slist button:has-text('Not sent yet')")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('held')")


def test_removing_by_keyboard_stays_in_the_list_and_never_stops_the_request(page):
    _live_stream(page)
    _ask(page)
    page.wait_for_function("!!window.__push")
    _later(page, "one", "two")
    page.focus("#queue .q:nth-child(1) button")
    page.keyboard.press("Enter")
    assert page.evaluate("document.activeElement.textContent") == "Remove"
    page.keyboard.press("Enter")
    page.keyboard.press("Enter")                                         # the list is empty now: the empty composer
    page.wait_for_timeout(2500)
    assert page.is_hidden("#queue") and page.get_attribute("#go", "title") == "Stop"


def test_a_reply_cut_short_sends_nothing_more(page):
    cut = "data: " + json.dumps({"choices": [{"delta": {"content": "Half a rep"}}]}) + "\n\n"
    page.route("**/api/chat/task/t1/state", lambda r: r.fulfill(body=json.dumps({"exists": True, "done": True}), content_type="application/json"))
    page.route("**/api/chat/resume/t1**", lambda r: r.fulfill(body=cut, content_type="text/event-stream"))
    _ask(page)
    _later(page, "one")
    page.agent.held.fulfill(body=cut, content_type="text/event-stream", headers={"X-Task-ID": "t1"})
    page.wait_for_function("document.querySelector('#queue').textContent.includes('Not sent, because')")
    _idle(page)
    assert len(page.agent.chats) == 1


def test_a_waiting_message_lets_the_spoken_reply_finish(page):
    import io
    import wave
    raw = io.BytesIO()
    with wave.open(raw, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x10\x10" * 16000 * 2)
    page.route("**/api/tts", lambda r: r.fulfill(body=raw.getvalue(), content_type="audio/wav"))
    page.evaluate("""() => { window.S = []; const P = AudioBufferSourceNode.prototype, s = P.start;
        P.start = function () { S.push('start'); this.addEventListener('ended', () => S.push('ended')); return s.call(this); }; }""")
    page.click("#snd")
    _ask(page)
    _later(page, "one")
    page.agent.answer("This is the first reply, a whole sentence to be read aloud.")
    page.wait_for_function("S.length === 1")
    page.wait_for_timeout(700)
    assert len(page.agent.chats) == 1
    _chats(page, 2)
    assert page.evaluate("S") == ["start", "ended"]


def test_an_answer_that_comes_after_the_reply_still_counts(page):
    late = []
    page.route("**/api/turn/inbox", lambda r: late.append(r))
    _ask(page)
    _add(page, "by train", "Sending")
    page.agent.unread = ["by train"]
    page.agent.inbox = [1]
    page.agent.answer("ok")
    page.wait_for_timeout(500)
    late[0].fulfill(body=json.dumps({"path": "inject"}), content_type="application/json")
    assert _chats(page, 2)[-1]["content"] == "by train"


def test_a_slow_answer_to_stop_is_waited_for(page):
    page.agent.slow_stop = [None]
    _live_stream(page)
    _ask(page)
    page.wait_for_function("!!window.__push")
    _add(page, "unread", "next step")
    page.click("#go")
    page.wait_for_timeout(2500)
    page.agent.slow_stop[1].fulfill(body=json.dumps({"agent": {"cancelled": True, "undelivered": ["unread"]}}), content_type="application/json")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('you stopped')")


def test_a_long_message_leaves_its_buttons_in_view(page):
    _ask(page)
    _later(page, "a hotel near the harbour with parking " * 8 + "end")
    row, button = (page.locator(q).bounding_box() for q in ("#composer", "#queue button"))
    assert button["x"] + button["width"] <= row["x"] + row["width"]
