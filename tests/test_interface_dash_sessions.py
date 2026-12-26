"""§4XU-c — the dashboard's Sessions tab, and the dots above a reply, on the real page in Chromium. The 3D scene is replaced by a stub, so no GPU
is needed; the agent's answers are made up here."""
import json
from pathlib import Path

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

STATIC = Path(__file__).resolve().parents[1] / "interface" / "static"
STAGE = """
import { initUI } from './ui.js?v=14';
const TOOLS = ['Files', 'Web Search', 'Code Sandbox', 'System', 'Projects'];
const box = {x: 700, y: 300, w: 40, h: 40}; let reading = false; window.__boxes = {}; window.__split = false;
const ui = initUI({calm: true, id: t => TOOLS.indexOf(t), name: i => TOOLS[i], color: () => '#fff', ink: () => '#fff', W: () => innerWidth, H: () => innerHeight,
  split: () => window.__split, reading: () => reading, read: v => { reading = v; document.body.classList.toggle('reading', v); },
  core: () => box, think() {}, voice() {},
  start: i => { window.__boxes[TOOLS[i]] = {on: true, bad: false}; }, stop: (i, bad) => { Object.assign(window.__boxes[TOOLS[i]], {on: false, bad}); }});
window.__stageClicks = 0; addEventListener('click', e => { if (!e.target.closest('button,#chat,#sessions')) window.__stageClicks++; });
window.__cloud = on => ui.hover(on ? TOOLS.length : -1);      // the pointer on the cloud, or off it
window.__sides = () => { window.__split = true; document.body.classList.add('split'); document.documentElement.style.setProperty('--gap', '200px'); document.documentElement.style.setProperty('--chat', '1240px'); ui.relayout(); };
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
        self.health, self.uploads, self.upload_status, self.labels, self.label_status = {}, [], 200, [], []
        self.memory, self.notices, self.acks, self.loaded = [], None, [], None
        self.slow = None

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
        def js(body, status=200, **kw):
            return route.fulfill(status=status, body=json.dumps(body), content_type="application/json", **kw)
        if path == "api/health":
            return js(self.health)
        if path == "api/upload" and self.slow is not None:
            self.slow.append(route)
            return None
        if path == "api/workspace/load" and self.slow is not None:
            self.slow.append(route)
            return None
        if path == "api/upload":
            raw = route.request.post_data_buffer
            self.uploads.append((raw.split(b'filename="')[1].split(b'"')[0].decode(), route.request.url.split("session_id=")[1]))
            return js({"filename": self.uploads[-1][0]} if self.upload_status == 200 else {"detail": "File type not allowed"}, self.upload_status)
        if path.startswith("api/download/"):
            return route.fulfill(body="the file", content_type="text/plain") if path.endswith("notes.txt") else js({"detail": "File not found"}, 404)
        if path == "api/workspace/save":
            return route.fulfill(body="zip", headers={"content-disposition": 'attachment; filename="ws.zip"', "X-Ghost-Archive-Omitted": "2"})
        if path == "api/workspace/load":
            return js(self.loaded or {"error": "not a zip"})
        if path == "api/feedback":
            self.labels.append(json.loads(route.request.post_data))
            return js({"hint": "Say the rule."}, self.label_status.pop(0) if self.label_status else 200)
        if path.startswith("api/memory/"):
            self.memory.append((path[11:], json.loads(route.request.post_data)))
            return js({"ok": True}) if "coast" in route.request.post_data else js({"ok": False, "error": "no memory matches"}, 409)
        if path == "api/notifications/pending":
            assert "consumer=web-dash-" in route.request.url
            return js(self.notices) if self.notices else route.fulfill(status=502, body="{}")
        if path == "api/notifications/ack":
            self.acks.append(json.loads(route.request.post_data))
            return js({"ok": True})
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

    def answer(self, text, **extra):
        """As the real one: the conversation is stored with the messages it read on the way."""
        if self.inbox:
            user = [{"role": "user", "content": t} for t in self.taken if t not in (self.unread or [])]
            self.sessions[self.chats[-1]["session_id"]] = self.chats[-1]["messages"] + user + [{"role": "assistant", "content": text}]
            self.taken = []
        self.held.fulfill(body="data: " + json.dumps({"id": "chatcmpl-r" + str(len(self.chats)), "choices": [{"delta": {"content": text}}], **extra}) + "\n\ndata: [DONE]\n\n",
                          content_type="text/event-stream", headers={"X-Task-ID": "t1"})


@pytest.fixture(scope="module")
def browser():
    with playwright_api.sync_playwright() as p:
        b = p.chromium.launch(args=["--disable-audio-output"])      # silent, and the clock runs whatever the state of this machine's speakers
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
    page.wait_for_selector("#slist .open")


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
    # no switching before the request has its id (the made-up agent holds the headers back): nothing could pick it up again
    _open(page)
    assert page.locator("#slist .open:disabled").count() == 2
    page.agent.sessions["old"] = sent["messages"] + [{"role": "assistant", "content": "The beach."}]
    page.agent.answer("The beach.")
    page.wait_for_function("document.querySelector('#slist').textContent.includes('4 messages')")
    assert page.locator("#slist .open:disabled").count() == 0
    assert page.get_attribute("#slist .open:has-text('Kos')", "aria-current") == "true"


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
    assert page.locator("#slist .open").count() == 1 and page.text_content("#log") == ""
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
    """The pointer on a tool's dot above the newest reply; with no tool, off it."""
    if tool:
        page.locator(f'.fold .dot[data-tool="{tool}"]').last.hover()
    else:
        page.mouse.move(640, 5)


def test_a_dot_above_a_reply_shows_what_its_tool_did(page):
    _reply(page)
    page.wait_for_timeout(400)                                           # the conversation has slid in
    assert page.evaluate("[...document.querySelectorAll('.fold .dot')].map(e => e.dataset.tool)") == ["Web Search", "Code Sandbox"]
    _hover(page, "Web Search")
    page.wait_for_selector(".tile.tip")
    card = page.inner_text(".tile.tip")
    for part in ("Used in 2 steps of this reply", "Daily temperatures <b>x</b>", "weather.example", "news.example", "Third page"):
        assert part in card
    assert "python t.py" not in card                                     # the other tool of that step has its own dot
    _hover(page, "Code Sandbox")
    page.wait_for_function("[...document.querySelectorAll('.tile')].map(e => e.innerText).join().includes('python t.py')")
    assert page.locator(".tile").count() == 1
    _hover(page, None)
    page.wait_for_function("!document.querySelector('.tile')")
    assert page.is_hidden(".steps") or page.locator(".steps .step:visible").count() == 0      # a dot does not open the list


def test_a_click_keeps_the_card_and_another_conversation_clears_it(page):
    _reply(page)
    page.wait_for_timeout(400)
    page.click('.fold .dot[data-tool="Web Search"]')
    _hover(page, None)
    page.wait_for_timeout(900)
    assert page.locator(".tile.tip").count() == 1
    page.click("#new")
    page.wait_for_function("!document.querySelector('.tile')")


def test_the_dots_of_an_older_reply_keep_their_own_steps(page):
    _reply(page)
    _live_stream(page)
    page.fill("#ask", "And now?")
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.evaluate("t => window.__push(t)", _frame(seq=1, tools={"web_search": 1}, summary="Searched again") + "data: "
                  + json.dumps({"choices": [{"delta": {"content": "Colder."}}]}) + "\n\ndata: [DONE]\n\n")
    page.evaluate("window.__end()")
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    page.wait_for_timeout(400)
    page.locator('.fold .dot[data-tool="Web Search"]').nth(0).hover()
    page.wait_for_selector(".tile.tip")
    assert "weather.example" in page.inner_text(".tile.tip") and "Searched again" not in page.inner_text(".tile.tip")
    page.locator('.fold .dot[data-tool="Web Search"]').nth(1).hover()
    page.wait_for_function("document.querySelector('.tile.tip')?.innerText.includes('Searched again')")


def _live_stream(page):
    """The reply's headers arrive at once and its body stays open, as with the real server."""
    page.evaluate("""() => { const real = window.fetch; window.fetch = (u, o) => String(u) !== '/api/chat' ? real(u, o)
        : Promise.resolve(new Response(new ReadableStream({start(c) { window.__push = t => { try { c.enqueue(new TextEncoder().encode(t)); } catch {} }; window.__end = () => c.close(); }}), {headers: {'X-Task-ID': 't1'}})); }""")


# ---------- a request and the conversation it belongs to ----------
def test_late_output_of_a_stopped_request_does_not_reach_the_next_conversation(page):
    _live_stream(page)
    page.fill("#ask", "A long job")
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.click("#go")                                                    # the stop call fails here, the stream stays open
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    _open(page)
    page.click("#slist .open:has-text('Haiku')")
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
    assert page.locator(".fold .dot").count() == 0                       # the dots belong to the replies on screen
    page.click("#new")
    page.fill("#ask", "Hello")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    sent = page.agent.chats[-1]
    assert [m["content"] for m in sent["messages"]] == ["Hello"] and sent["session_id"] not in page.agent.sessions


def _sid(page):
    return page.evaluate("sessionStorage.ghost_dash_session")


def test_clear_empties_this_conversation_and_keeps_it(page):
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    page.fill("#ask", " /Clear ")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#note').textContent.includes('is cleared')")
    assert page.agent.deleted == ["new"] and _sid(page) == "new" and "old" in page.agent.sessions
    assert page.text_content("#log") == "" and page.input_value("#ask") == "" and not page.agent.chats
    page.fill("#ask", "Hello")
    page.keyboard.press("Enter")
    _chats(page, 1)
    sent = page.agent.chats[-1]
    assert sent["session_id"] == "new" and [m["content"] for m in sent["messages"]] == ["Hello"] and not page.errors


def test_clear_works_before_anything_was_said(page):
    was = _sid(page)
    page.fill("#ask", "/clear")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#note').textContent.includes('is cleared')")      # the agent's 404 is no failure
    assert _sid(page) == was and page.agent.deleted == [was]


def test_a_clear_that_fails_changes_nothing(page):
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    page.agent.stuck = {"new"}
    page.fill("#ask", "/clear")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#note').textContent.includes('could not be cleared')")
    assert "Snow" in page.text_content("#log") and page.input_value("#ask") == "/clear"
    page.fill("#ask", "Another one")
    page.keyboard.press("Enter")
    _chats(page, 1)
    assert len(page.agent.chats[-1]["messages"]) == 3


def test_clear_waits_for_a_running_request_and_is_never_a_message(page):
    _ask(page)
    page.fill("#ask", "/clear")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#note').textContent.includes('then clear')")
    assert not page.agent.deleted and not page.agent.inbox and len(page.agent.chats) == 1
    assert page.input_value("#ask") == "/clear"


def test_only_the_word_alone_clears(page):
    page.fill("#ask", "/clear the table in my lab")
    page.keyboard.press("Enter")
    _chats(page, 1)
    assert not page.agent.deleted and page.agent.chats[-1]["messages"][-1]["content"] == "/clear the table in my lab"


def test_clear_takes_the_unsent_messages_and_a_started_edit_with_it(page):
    _reply(page)
    page.evaluate("""() => { const id = sessionStorage.ghost_dash_session;
      localStorage.setItem('ghost_dash_queue', JSON.stringify({[id]: {gone: [{text: 'Left here', state: 'back', note: ''}]}, other: {gone: [{text: 'Theirs', state: 'back', note: ''}]}})); }""")
    page.reload()
    page.wait_for_function("document.querySelector('#queue').textContent.includes('Left here')")
    page.fill("#ask", "/clear")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#note').textContent.includes('is cleared')")
    page.wait_for_timeout(300)
    assert page.is_hidden("#queue")
    left = page.evaluate("localStorage.ghost_dash_queue")
    assert "Left here" not in left and "Theirs" in left


def test_clear_typed_into_an_edit_is_not_kept_as_its_text(page):
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    page.hover(".msg.user")
    page.click(".msg.user .acts button:last-child")
    page.wait_for_selector("#edit:not([hidden])")
    page.fill("#ask", "/clear")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#note').textContent.includes('is cleared')")
    assert page.is_hidden("#edit") and page.is_hidden("#queue") and page.input_value("#ask") == ""


def test_a_failed_clear_typed_into_an_edit_never_becomes_a_message(page):
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    page.agent.stuck = {"new"}
    page.hover(".msg.user")
    page.click(".msg.user .acts button:last-child")
    page.wait_for_selector("#edit:not([hidden])")
    page.fill("#ask", "/clear")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#note').textContent.includes('could not be cleared')")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    assert page.is_hidden("#queue") and "Snow" in page.text_content("#log")


def test_what_is_typed_while_it_clears_is_kept_and_not_sent(page):
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    _open(page)                                  # choosing a session closed the list
    slow = []
    page.route("**/api/sessions/new", lambda r: slow.append(r) if r.request.method == "DELETE" else r.fallback())
    page.fill("#ask", "/clear")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#ask').value === ''")
    page.fill("#ask", "Next thing")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#note').textContent.includes('Still clearing')")
    assert not page.agent.chats and len(slow) == 1
    slow[0].fallback()
    page.wait_for_function("document.querySelector('#note').textContent.includes('is cleared')")
    assert page.input_value("#ask") == "Next thing" and not page.agent.chats
    page.wait_for_function("document.querySelectorAll('#slist li').length === 1")       # the open list is read again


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
    assert sorted(page.agent.deleted) == ["new", "old"] and page.locator("#slist .open").count() == 1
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
    page.click("#slist .open:has-text('Haiku')")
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
    b.click("#slist .open:has-text('Not sent yet')")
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
    page.click("#slist .open:has-text('Not sent yet')")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('held')")


def test_removing_by_keyboard_stays_in_the_list_and_never_stops_the_request(page):
    _live_stream(page)
    _ask(page)
    page.wait_for_function("!!window.__push")
    _later(page, "one", "two")
    page.wait_for_function("document.querySelectorAll('#queue button').length === 2")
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


# ---------- files ----------
PNG = b"\x89PNG\r\n\x1a\n"


def _file(name="plan.txt", mime="text/plain", data=b"x" * 2000):
    return {"name": name, "mimeType": mime, "buffer": data}


def _texts(page):
    return [e.strip() for e in page.locator(".msg").all_text_contents()]


def test_a_file_goes_up_with_the_question_about_it(page):
    page.set_input_files("#pick", [_file(), _file("image.png", "image/png", PNG)])
    assert "plan.txt" in page.inner_text("#chips") and "2 KB" in page.inner_text("#chips") and not page.agent.uploads
    page.fill("#ask", "What is this?")
    page.keyboard.press("Enter")
    sent = _chats(page, 1)[-1]["content"]
    names = [n for n, _ in page.agent.uploads]
    assert names[0] == "plan.txt" and names[1].startswith("photo-2")     # a camera or clipboard name is never reused
    assert sent == f"What is this?\n\n(File just uploaded to the sandbox: {', '.join(names)})"
    assert {s for _, s in page.agent.uploads} == {page.agent.chats[0]["session_id"]}
    assert page.is_hidden("#chips") and page.input_value("#ask") == ""


def test_a_file_without_a_question_is_only_uploaded(page):
    page.set_input_files("#pick", [_file()])
    assert page.get_attribute("#go", "title") == "Upload"
    page.click("#go")
    page.wait_for_function("document.querySelector('#log').textContent.includes('plan.txt is in the sandbox')")
    assert not page.agent.chats and page.is_hidden("#chips")


def test_a_failed_upload_sends_nothing_and_keeps_the_text_and_the_file(page):
    page.agent.upload_status = 400
    page.set_input_files("#pick", [_file()])
    page.fill("#ask", "What is this?")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#chips').textContent.includes('File type not allowed')")
    assert not page.agent.chats and page.input_value("#ask") == "What is this?"
    page.click("#chips button")
    assert page.is_hidden("#chips")


def test_a_file_sent_while_ghost_works_joins_the_waiting_messages(page):
    _ask(page)
    page.set_input_files("#pick", [_file()])
    _add(page, "and this", "next step")
    assert page.agent.inbox[0]["text"] == "and this\n\n(File just uploaded to the sandbox: plan.txt)"


def test_a_dropped_file_is_attached_and_the_page_stays(page):
    page.evaluate("""() => { const d = new DataTransfer(); d.items.add(new File(['x'], 'dropped.txt', {type: 'text/plain'}));
        for (const t of ['dragover', 'drop']) document.body.dispatchEvent(new DragEvent(t, {dataTransfer: d, bubbles: true, cancelable: true})); }""")
    assert "dropped.txt" in page.inner_text("#chips")


def test_a_file_is_downloaded_by_name_and_a_wrong_name_says_why(page):
    page.click("#plus")
    page.click("text=Download a file")
    page.fill("#get input", "nothing.txt")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#get').textContent.includes('File not found')")
    page.fill("#get input", "/out/notes.txt")
    with page.expect_request("**/api/download/**") as r, page.expect_download() as d:
        page.click("#get .main")
    assert r.value.url.endswith("/api/download/out%2Fnotes.txt")         # names are relative to the sandbox
    assert d.value.suggested_filename == "notes.txt"
    page.wait_for_function("!document.querySelector('#get').open")


def test_a_workspace_is_saved_and_says_what_is_missing(page):
    page.click("#plus")
    assert page.is_disabled("#files [data-do=save]")                     # nothing to save yet
    page.keyboard.press("Escape")
    _ask(page)
    page.agent.answer("ok")
    _idle(page)
    page.click("#plus")
    with page.expect_download() as d:
        page.click("#files [data-do=save]")
    assert d.value.suggested_filename == "ws.zip"
    page.wait_for_function("document.querySelector('#log').textContent.includes('2 files could not be read')")


def test_a_loaded_workspace_is_a_conversation_of_its_own(page):
    _ask(page)
    page.agent.answer("ok")
    _idle(page)
    page.set_input_files("#zip", [_file("ws.zip", "application/zip")])
    page.wait_for_function("document.querySelector('#log').textContent.includes('not a zip')")
    assert "Plan a trip" in _texts(page)
    page.agent.loaded = {"chat_history": [{"role": "user", "content": "Old question"}, {"role": "assistant", "content": "Old answer"}], "unrestored": [{"path": "a.txt", "reason": "x"}]}
    page.set_input_files("#zip", [_file("ws.zip", "application/zip")])
    page.wait_for_function("document.querySelector('#log').textContent.includes('a.txt')")
    assert _texts(page)[:2] == ["Old question", "Old answer"]
    _ask(page, "Next")
    assert page.agent.chats[1]["session_id"] != page.agent.chats[0]["session_id"]
    assert [m["content"] for m in page.agent.chats[1]["messages"]] == ["Old question", "Old answer", "Next"]


# ---------- the buttons of a message ----------
def _talk(page, *pairs):
    for n, (q, a) in enumerate(pairs, 1):
        _ask(page, q)
        _chats(page, n)
        page.agent.answer(a)
        _idle(page)


def test_copy_gives_the_text_as_it_was_written(page):
    page.evaluate("() => { navigator.clipboard.writeText = async t => { window.COPIED = t; }; }")
    _talk(page, ("Plan a trip", "**Day one:** the port."))
    page.click(".msg.bot [title=Copy]")
    assert page.evaluate("COPIED") == "**Day one:** the port."
    page.hover(".msg.user")
    page.click(".msg.user [title=Copy]")
    assert page.evaluate("COPIED") == "Plan a trip"


def test_answer_again_sends_the_same_question_in_place_of_the_old_answer(page):
    _talk(page, ("One", "a1"), ("Two", "a2"))
    page.click(".msg.bot:last-of-type [title='Answer again']")
    assert [m["content"] for m in _chats(page, 3)] == ["One", "a1", "Two"]
    page.agent.answer("a3")
    _idle(page)
    assert _texts(page) == ["One", "a1", "Two", "a3"]


def test_an_earlier_message_is_edited_and_nothing_is_lost_before_it_is_sent(page):
    _talk(page, ("One", "a1"), ("Two", "a2"))
    page.fill("#ask", "my draft")
    page.hover(".msg.user >> nth=0")
    page.click(".msg.user >> nth=0 >> [title='Edit and send again']")
    assert page.input_value("#ask") == "One" and len(_texts(page)) == 4
    page.keyboard.press("Escape")
    assert page.input_value("#ask") == "my draft" and page.is_hidden("#edit")
    page.hover(".msg.user >> nth=0")
    page.click(".msg.user >> nth=0 >> [title='Edit and send again']")
    page.fill("#ask", "One, better\nwith two lines")
    page.keyboard.press("Enter")
    assert [m["content"] for m in _chats(page, 3)] == ["One, better\nwith two lines"]
    assert page.input_value("#ask") == "my draft" and page.is_hidden("#edit")


def test_try_again_after_a_failure(page):
    _ask(page)
    page.agent.held.fulfill(status=502, body="{}")
    page.click(".again button")
    assert [m["content"] for m in _chats(page, 2)] == ["Plan a trip"]
    assert page.locator(".again").count() == 0
    page.agent.answer("ok")
    _idle(page)
    assert _texts(page) == ["Plan a trip", "ok"] and page.locator(".again").count() == 0


def test_nothing_is_done_again_while_ghost_works(page):
    _talk(page, ("One", "a1"))
    _ask(page, "Two")
    page.evaluate("document.querySelector(\"[title='Answer again']\").click()")
    page.evaluate("document.querySelector(\"[title='Edit and send again']\").click()")
    assert len(page.agent.chats) == 2 and page.is_hidden("#edit") and page.input_value("#ask") == ""


def test_enter_sends_and_shift_enter_is_a_new_line(page):
    page.click("#ask")
    page.keyboard.type("a")
    page.keyboard.press("Shift+Enter")
    page.keyboard.type("b")
    tall = page.locator("#ask").bounding_box()["height"]
    page.keyboard.press("Enter")
    assert _chats(page, 1)[-1]["content"] == "a\nb"
    assert page.locator("#ask").bounding_box()["height"] < tall


# ---------- thumbs, memory, effort ----------
def test_a_thumb_names_the_turn_is_taken_back_by_a_second_press_and_survives_a_reload(page):
    _talk(page, ("One", "a1"))
    up = ".msg.bot [title='Good answer']"
    page.click(up)
    page.wait_for_selector(up + "[aria-pressed=true]")
    assert page.agent.labels == [{"request_id": "r1", "signal": "positive", "source": "web"}]
    sid = page.agent.chats[0]["session_id"]
    page.agent.sessions[sid] = [{"role": "user", "content": "One"}, {"role": "assistant", "content": "a1"}]
    page.reload()
    page.wait_for_selector(up + "[aria-pressed=true]", state="attached")
    if page.evaluate("!document.body.classList.contains('reading')"):
        page.click("#more")
    page.click(up)
    page.wait_for_selector(up + "[aria-pressed=false]")
    assert page.agent.labels[-1]["signal"] == "retract:positive" and page.agent.labels[-1]["request_id"] == "r1"


def test_a_thumb_too_early_is_tried_once_more_and_a_lost_one_says_so(page):
    page.agent.label_status = [404, 200, 503, 503]
    _talk(page, ("One", "a1"))
    page.click(".msg.bot [title='Good answer']")
    page.wait_for_selector("[title='Good answer'][aria-pressed=true]")
    page.click(".msg.bot [title='Bad answer']")
    page.wait_for_function("document.querySelector('#note').textContent.includes('was not saved')")
    assert page.get_attribute("[title='Good answer']", "aria-pressed") == "true" and len(page.agent.labels) == 4


def test_a_system_answer_has_no_thumbs(page):
    _ask(page)
    page.agent.answer("Done.", ghost={"labelable": False})
    _idle(page)
    assert page.locator("[title='Good answer']").count() == 0 and page.locator(".msg.bot [title=Copy]").count() == 1


def test_a_memory_is_corrected_or_forgotten(page):
    _talk(page, ("Where is the house?", "It is by the coast."))
    page.evaluate("() => { const n = document.querySelector('.say p').firstChild, r = document.createRange(); r.setStart(n, 9); r.setEnd(n, 18); getSelection().removeAllRanges(); getSelection().addRange(r); }")
    page.click("[title='Correct a memory']")
    assert page.input_value("#memory [name=match]") == "the coast"       # what was selected in the reply
    page.click("#memory .main")
    assert "Type the correct text" in page.inner_text("#memory") and not page.agent.memory
    page.fill("#memory [name=to]", "the hills")
    page.click("#memory .main")
    page.wait_for_function("!document.querySelector('#memory').open")
    assert page.agent.memory == [("correct", {"match": "the coast", "replacement": "the hills"})]
    page.click("[title='Correct a memory']")
    page.fill("#memory [name=match]", "unknown")
    page.click("#memory [data-forget]")
    page.wait_for_function("document.querySelector('#memory').textContent.includes('no memory matches')")
    assert page.agent.memory[-1] == ("delete", {"match": "unknown"})
    page.keyboard.press("Escape")
    assert page.evaluate("!document.querySelector('#memory').open && document.body.classList.contains('reading')")


def test_effort_is_offered_by_the_agent_and_sent_only_when_picked(page):
    assert page.is_hidden("#effort")
    page.agent.health = {"reasoning_effort": True, "reasoning_effort_default": "medium", "reasoning_effort_names": {"low": "low", "medium": "high", "xhigh": "xhigh"}}
    page.reload()
    page.wait_for_selector("#effort")
    assert page.locator("#effort option:not([hidden])").all_inner_texts() == ["Low", "High", "X-high"]
    _talk(page, ("One", "a1"))
    lit = lambda: page.evaluate("[...document.querySelectorAll('#signal i')].filter(b => getComputedStyle(b).backgroundColor === 'rgb(219, 229, 241)').length")
    assert lit() == 3 and page.get_attribute("#effort", "title") == "Reasoning effort: High"
    page.select_option("#effort", "low")
    assert lit() == 1
    page.select_option("#effort", "xhigh")
    assert lit() == 4 and page.get_attribute("#effort", "title") == "Reasoning effort: X-high"
    _ask(page, "Two")
    assert "reasoning_effort" not in page.agent.chats[0] and page.agent.chats[1]["reasoning_effort"] == "xhigh"


# ---------- notifications ----------
def test_notifications_are_counted_read_and_never_shown_twice(page):
    page.agent.notices = {"enabled": True, "baseline": True, "records": [{"ts": 1.0, "phase": "task", "summary": "Long ago"}], "watermark": 5}
    page.reload()
    page.wait_for_function("window.__ready")
    page.wait_for_timeout(300)
    assert page.locator("#bell b").count() == 0                          # a new reader does not get the old ones
    assert [a["watermark"] for a in page.agent.acks] == [5] and page.agent.acks[0]["consumer"].startswith("web-dash-")
    rec = {"ts": 1765000000.0, "phase": "task", "summary": "The backup finished <img src=x onerror=window.PWN=1>"}
    page.agent.notices = {"enabled": True, "records": [rec], "watermark": 9}
    page.reload()
    page.wait_for_selector("#bell b")
    assert page.inner_text("#bell b") == "1"
    page.wait_for_function("document.querySelector('#note').textContent.includes('backup finished')")
    page.click("#bell")
    assert "The backup finished <img" in page.inner_text("#notices") and page.evaluate("window.PWN") is None
    assert page.locator("#bell b").count() == 0
    page.reload()                                                        # served again: the list already has it
    page.wait_for_function("window.__ready")
    page.wait_for_timeout(400)
    assert page.locator("#bell b").count() == 0
    page.click("#bell")
    assert page.locator("#notices .n").count() == 1
    page.click("#notices .clear")
    assert page.locator("#notices .n").count() == 0 and page.is_visible("#notices")
    page.keyboard.press("Escape")
    assert page.is_hidden("#notices")
    page.reload()
    page.wait_for_function("window.__ready")
    page.wait_for_timeout(400)
    page.click("#bell")
    assert page.locator("#notices .n").count() == 0                      # cleared stays cleared


def test_a_picture_is_pasted_anywhere_but_copied_text_stays_text(page):
    paste = """t => { const d = new DataTransfer(); d.items.add(new File(['x'], 'image.png', {type: 'image/png'})); if (t) d.setData('text/plain', t);
        document.body.dispatchEvent(new ClipboardEvent('paste', {clipboardData: d, bubbles: true, cancelable: true})); }"""
    page.evaluate(paste, "a table cell")
    assert page.is_hidden("#chips")
    page.evaluate(paste, "")
    assert "photo-" in page.inner_text("#chips")


# ---------- what a review found: things that happen at the same time ----------
def test_nothing_is_sent_while_a_workspace_loads(page):
    page.agent.slow = []
    page.set_input_files("#zip", [_file("ws.zip", "application/zip")])
    page.wait_for_function("document.querySelector('#note').textContent.includes('Loading')")
    page.fill("#ask", "too early")
    page.keyboard.press("Enter")
    assert page.is_disabled("#mic")
    page.agent.slow[0].fulfill(body=json.dumps({"chat_history": []}), content_type="application/json")
    page.wait_for_function("document.querySelector('#log').textContent.includes('is loaded')")
    assert not page.agent.chats and page.input_value("#ask") == "too early"


@pytest.mark.parametrize("how", ["fails", "wait", "clean"])
def test_a_file_that_is_up_after_the_request_ended(page, how):
    """It follows a clean reply by itself; after a failure or a "wait" it waits for a click."""
    _ask(page)
    if how == "wait":
        _add(page, "wait", "next step")
    page.agent.slow = []
    page.set_input_files("#pick", [_file()])
    page.fill("#ask", "read this")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#chips button').disabled")
    if how == "fails":
        page.agent.held.fulfill(status=502, body="{}")
    else:
        page.agent.answer("ok")
    page.wait_for_timeout(700)
    page.agent.slow[0].fulfill(body=json.dumps({"filename": "plan.txt"}), content_type="application/json")
    if how == "clean":
        assert _chats(page, 2)[-1]["content"].startswith("read this")
    else:
        page.wait_for_function("document.querySelector('#queue').textContent.includes('read this')")
        page.wait_for_timeout(300)
        assert len(page.agent.chats) == 1


def test_an_upload_can_be_stopped_and_keeps_everything(page):
    page.agent.slow = []
    page.set_input_files("#pick", [_file()])
    page.fill("#ask", "read this")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    page.click("#go")
    page.wait_for_function("document.querySelector('#chips').textContent.includes('Stopped')")
    assert page.input_value("#ask") == "read this" and not page.agent.chats and page.is_enabled("#new")


def test_an_edit_with_a_file_is_not_undone_by_escape(page):
    _talk(page, ("One", "a1"))
    page.fill("#ask", "draft")
    page.hover(".msg.user")
    page.click("[title='Edit and send again']")
    page.fill("#ask", "One, better")
    page.agent.slow = []
    page.set_input_files("#pick", [_file()])
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    page.keyboard.press("Escape")
    page.agent.slow[0].fulfill(body=json.dumps({"filename": "plan.txt"}), content_type="application/json")
    sent = _chats(page, 2)
    assert len(sent) == 1 and sent[0]["content"].startswith("One, better") and page.input_value("#ask") == "draft"


def test_a_changed_edit_is_kept_when_it_is_left(page):
    _talk(page, ("One", "a1"))
    page.hover(".msg.user")
    page.click("[title='Edit and send again']")
    assert page.is_disabled("#mic")
    page.fill("#ask", "One, much longer")
    _open(page)
    page.keyboard.press("Escape")                                        # the list first, then the edit
    assert page.is_hidden("#drawer") and page.is_visible("#edit")
    page.keyboard.press("Escape")
    assert page.is_hidden("#edit") and "One, much longer" in page.inner_text("#queue") and "not sent" in page.inner_text("#queue")
    page.wait_for_timeout(300)
    assert len(page.agent.chats) == 1


def test_equal_replies_get_no_thumbs_after_a_reload(page):
    _talk(page, ("One", "Done."), ("Two", "Done."), ("Three", "Other."))
    sid = page.agent.chats[0]["session_id"]
    page.agent.sessions[sid] = page.agent.chats[2]["messages"] + [{"role": "assistant", "content": "Other."}]
    page.reload()
    page.wait_for_function("document.querySelectorAll('.msg.bot').length === 3")
    assert [e.locator("[title='Good answer']").count() for e in page.locator(".msg.bot").all()] == [0, 0, 1]


def test_an_attached_file_stays_with_its_conversation(page):
    _talk(page, ("One", "a1"))
    page.agent.sessions[page.agent.chats[0]["session_id"]] = [{"role": "user", "content": "One"}, {"role": "assistant", "content": "a1"}]
    page.set_input_files("#pick", [_file()])
    page.click("#new")
    assert page.is_hidden("#chips")
    _ask(page, "Other")
    assert not page.agent.uploads and _chats(page, 2)[-1]["content"] == "Other"
    page.agent.answer("ok")
    _idle(page)
    _open(page)
    page.click("#slist .open >> nth=0")
    page.wait_for_function("document.querySelector('#log').textContent.includes('a1')")
    assert "plan.txt" in page.inner_text("#chips")


def test_a_started_correction_is_still_there_when_the_dialog_opens_again(page):
    _talk(page, ("One", "a1"))
    page.click("[title='Correct a memory']")
    page.fill("#memory [name=to]", "a long correction")
    page.keyboard.press("Escape")
    page.evaluate("() => { const r = document.createRange(); r.selectNodeContents(document.querySelector('.say p')); getSelection().removeAllRanges(); getSelection().addRange(r); }")
    page.click("[title='Correct a memory']")
    assert page.input_value("#memory [name=to]") == "a long correction"
    assert page.input_value("#memory [name=match]") == ""                # a new selection does not mix into it


def test_two_files_with_one_name_are_both_sent(page):
    page.set_input_files("#pick", [_file()])
    page.set_input_files("#pick", [_file()])
    page.fill("#ask", "compare")
    page.keyboard.press("Enter")
    _chats(page, 1)
    assert [n for n, _ in page.agent.uploads] == ["plan.txt", "plan-2.txt"]


def test_a_file_message_waits_its_turn_behind_the_older_ones(page):
    _ask(page)
    _later(page, "older")
    page.agent.slow = []
    page.set_input_files("#pick", [_file()])
    page.fill("#ask", "read this")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#chips button').disabled")
    page.agent.answer("ok")
    page.wait_for_timeout(600)
    page.agent.slow[0].fulfill(body=json.dumps({"filename": "plan.txt"}), content_type="application/json")
    assert _chats(page, 2)[-1]["content"] == "older"
    page.agent.answer("ok")
    assert _chats(page, 3)[-1]["content"].startswith("read this")


def test_a_file_message_beside_a_request_picked_up_after_a_reload(page):
    """The page opens, the user sends a file, and only then the old request comes back and fails."""
    sid = page.evaluate("sessionStorage.ghost_dash_session")
    page.evaluate("f => { for (const s of [localStorage, sessionStorage]) s.setItem('ghost_dash_inflight', f); }", json.dumps({"task": "t9", "sid": sid, "text": "old one", "at": 1}))
    state, stream = [], []
    page.route("**/api/chat/task/t9/state", lambda r: state.append(r))
    page.route("**/api/chat/resume/t9**", lambda r: stream.append(r))
    page.reload()
    page.wait_for_function("window.__ready")
    page.agent.slow = []
    page.set_input_files("#pick", [_file()])
    page.fill("#ask", "read this")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#chips button').disabled")
    page.wait_for_timeout(300)
    state[0].fulfill(body=json.dumps({"exists": True, "done": False}), content_type="application/json")
    page.wait_for_timeout(300)
    stream[0].fulfill(body='data: {"error": "broken"}\n\ndata: [DONE]\n\n', content_type="text/event-stream")
    page.wait_for_timeout(500)
    page.agent.slow[0].fulfill(body=json.dumps({"filename": "plan.txt"}), content_type="application/json")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('read this')")
    page.wait_for_timeout(300)
    assert not page.agent.chats


def test_a_double_click_on_send_does_not_stop_the_upload(page):
    page.agent.slow = []
    page.set_input_files("#pick", [_file()])
    page.fill("#ask", "read this")
    page.dblclick("#go")
    page.agent.slow[0].fulfill(body=json.dumps({"filename": "plan.txt"}), content_type="application/json")
    assert _chats(page, 1)[-1]["content"].startswith("read this")


def test_clearing_all_sessions_keeps_the_open_edit(page):
    _talk(page, ("One", "a1"))
    sid = page.agent.chats[0]["session_id"]
    page.agent.sessions[sid] = [{"role": "user", "content": "One"}, {"role": "assistant", "content": "a1"}]
    page.hover(".msg.user")
    page.click("[title='Edit and send again']")
    page.fill("#ask", "One, longer")
    _open(page)
    page.click("#wipe")
    page.click("#wipe")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('One, longer')")
    page.wait_for_function("t => !localStorage.ghost_dash_queue.includes(t)", arg=sid)


def test_a_file_in_a_new_chat_can_be_found_again(page):
    page.set_input_files("#pick", [_file()])
    _open(page)
    page.click("#slist .open:has-text('Haiku')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    assert page.is_hidden("#chips")
    _open(page)
    page.click("#slist .open:has-text('plan.txt')")
    page.wait_for_selector("#chips li")


def test_forgetting_nothing_is_refused(page):
    _talk(page, ("One", "a1"))
    page.click("[title='Correct a memory']")
    page.fill("#memory [name=match]", " ")
    page.click("#memory [data-forget]")
    page.wait_for_function("document.querySelector('#memory').textContent.includes('Type the text that is wrong')")
    assert not page.agent.memory


def test_try_again_goes_away_when_something_else_is_asked(page):
    _ask(page)
    _chats(page, 1)
    page.agent.held.fulfill(status=500, body="{}", content_type="application/json")
    page.wait_for_selector(".again button", state="attached")
    _idle(page)
    _ask(page, "Another thing")
    assert page.locator(".again").count() == 0


def test_the_conversation_cannot_be_left_during_an_upload(page):
    page.agent.slow = []
    page.set_input_files("#pick", [_file()])
    page.fill("#ask", "read this")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#chips button').disabled")
    page.wait_for_timeout(200)
    sid = page.evaluate("sessionStorage.ghost_dash_session")
    page.evaluate("document.querySelector('#new').click()")
    assert page.evaluate("sessionStorage.ghost_dash_session") == sid and page.is_disabled("#new")
    page.agent.slow[0].fulfill(body=json.dumps({"filename": "plan.txt"}), content_type="application/json")
    assert _chats(page, 1)[-1]["content"].startswith("read this")


# ---------- a project's tasks ----------
def _box(page, tool, on=True, bad=False):
    """Waits until the scene was told that a tool works (or has ended, as a failure or not)."""
    page.wait_for_function("([t, on, bad]) => { const b = window.__boxes[t]; return !!b && b.on === on && b.bad === bad; }", arg=[tool, on, bad])


def test_a_tasks_steps_show_their_own_tools_under_their_task(page):
    _live_stream(page)
    page.evaluate("__sides()")
    page.fill("#ask", "Do all the tasks")
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    push = lambda **f: page.evaluate("t => window.__push(t)", _frame(**f))
    tasks = lambda a, b, n: {"done": n, "of": 2, "items": [{"id": "a", "title": "Write the <b>data</b>", "state": a}, {"id": "b", "title": "Train it", "state": b}]}
    push(seq=1, tools={"manage_projects.autoadvance": 1}, label="Advancing the project", running=True)
    push(seq=1, tasks=tasks("now", "next", 0))
    push(**{"seq": 2, "in": 1, "task": "a", "tools": {"file_system.write": 1}, "label": "Writing a file", "running": True})
    _box(page, "Files")
    _box(page, "Projects")
    page.wait_for_timeout(400)
    assert page.locator(".tile").count() == 0                            # no card opens by itself (operator 12-22)
    _hover(page, "Projects")
    page.wait_for_selector(".tile .k-tasks .now")
    assert "0 of 2 tasks done" in page.inner_text(".tile") and "Write the <b>data</b>" in page.inner_text(".tile")
    push(**{"seq": 2, "in": 1, "task": "a", "tools": {"file_system.write": 1}, "summary": "Wrote a file", "none": "task"})
    push(**{"seq": 3, "in": 1, "task": "a", "tools": {"manage_projects.task_update": 1}, "label": "Updating a task", "running": True})
    push(**{"seq": 3, "in": 1, "task": "a", "tools": {"manage_projects.task_update": 1}, "summary": "Updated a task", "none": "task"})
    _box(page, "Files", on=False)
    _box(page, "Projects")                                               # still works, whatever its own steps did
    push(seq=1, tasks=tasks("done", "now", 1))
    push(**{"seq": 4, "in": 1, "task": "b", "tools": {"execute": 1}, "label": "Running a command", "running": True})
    push(**{"seq": 4, "in": 1, "task": "b", "tools": {"execute": 1}, "summary": "Ran a command (failed)", "failed": 1, "none": "task",
            "results": [{"tool": "execute", "kind": "code", "rows": [["cmd", "$ python train.py"]]}]})
    _box(page, "Code Sandbox", on=False, bad=True)
    page.wait_for_function("document.querySelector('.tile').innerText.includes('1 of 2 tasks done')")    # an open card moves along
    _hover(page, None)
    push(seq=1, tasks={"done": 2, "of": 2, "items": [{"id": "b", "title": "Train it", "state": "done"}]})
    push(seq=1, tools={"manage_projects.autoadvance": 1}, summary="Advanced the project's tasks", none="off")
    _box(page, "Projects", on=False)
    page.evaluate("t => window.__push(t)", "data: " + json.dumps({"choices": [{"delta": {"content": "All done."}}]}) + "\n\ndata: [DONE]\n\n")
    page.evaluate("window.__end()")
    _idle(page)
    page.wait_for_function("!document.querySelector('.tile')")
    page.wait_for_timeout(400)
    _hover(page, "Code Sandbox")
    page.wait_for_selector(".tile.peek")
    assert "Train it" in page.inner_text(".tile.peek") and "python train.py" in page.inner_text(".tile.peek")
    lines = page.evaluate("[...document.querySelectorAll('.steps > *')].map(e => [e.className, e.textContent])")
    assert [c for c, _ in lines] == ["step", "undertask", "step sub", "step sub", "undertask", "step sub"]
    assert lines[1][1] == "Write the <b>data</b>" and lines[4][1] == "Train it"      # a name stays when the list moved on


def _run_steps(page):
    _live_stream(page)
    page.fill("#ask", "Go")
    page.keyboard.press("Enter")
    page.wait_for_function("!!window.__push && document.querySelector('#go').title === 'Stop'")
    return lambda **f: page.evaluate("t => window.__push(t)", _frame(**f))


def test_a_step_that_goes_while_the_tab_is_hidden_does_not_keep_the_tile_running(page):
    push = _run_steps(page)
    push(seq=1, tools={"execute": 1}, label="One", running=True)
    push(seq=2, tools={"execute": 1}, label="Two", running=True)
    _box(page, "Code Sandbox")
    page.evaluate("Object.defineProperty(document, 'hidden', {value: true, configurable: true})")
    push(seq=1, gone=True)
    page.wait_for_timeout(200)
    page.evaluate("delete document.hidden")
    push(seq=2, tools={"execute": 1}, summary="Ran a command", none="off")
    _box(page, "Code Sandbox", on=False)


@pytest.mark.parametrize("outer, inner", [(1, 0), (0, 1)])
def test_the_projects_tool_ends_as_the_whole_call_did(page, outer, inner):
    push = _run_steps(page)
    tool = {"manage_projects.autoadvance": 1}
    push(seq=1, tools=tool, label="Advancing", running=True)
    push(seq=1, tasks={"done": 0, "of": 1, "items": [{"id": "a", "title": "Only task", "state": "now"}]})
    _box(page, "Projects")
    push(**{"seq": 2, "in": 1, "task": "a", "tools": tool, "summary": "Updated a task", "failed": inner, "none": "task"})
    push(seq=1, tools=tool, summary="Advanced the tasks", failed=outer, none="off")
    _box(page, "Projects", on=False, bad=bool(outer))
    assert page.locator(".steps .k-tasks .now").count() == 0 and page.locator(".steps .k-tasks .open").count() == 1    # over: nothing runs


def test_a_new_reply_gets_its_own_copy_of_a_picture_with_the_same_name(page):
    """§4YG, req 685d10e1: two requests each saved `webos_shot.png`; the page had the first one's bytes in memory
    under that path and showed them for the second reply. Every turn fetches its pictures anew, uncached;
    the first reply keeps the picture it was shown with."""
    served = []
    def shot(route):
        served.append(route.request)
        route.fulfill(body=b"\x89PNG" + b"x" * len(served), content_type="image/png")
    page.route("**/api/download/webos_shot.png", shot)
    sizes = """async () => { const out = []; for (const i of document.querySelectorAll('#log img')) out.push((await (await fetch(i.src)).blob()).size); return out; }"""
    for n in (1, 2):
        page.fill("#ask", f"build number {n}")
        page.keyboard.press("Enter")
        page.wait_for_function("document.querySelector('#go').title === 'Stop'")
        page.agent.answer("Done.\n\n![shot](/api/download/webos_shot.png)")
        page.wait_for_function("n => [...document.querySelectorAll('#log img')].filter(i => i.src.startsWith('blob:')).length === n", arg=n)
    assert len(served) == 2                                              # not one fetch shown twice
    assert page.evaluate(sizes) == [5, 6]                                # each reply: the bytes of its own turn
    assert page.evaluate("fetch('/api/download/webos_shot.png').then(()=>0)") == 0


def test_a_retake_within_one_turn_is_fetched_again(page):
    """§4YG review: fix-and-reshoot writes the same name twice in ONE turn; the second step and the reply showed the first take."""
    served = []
    def shot(route):
        served.append(1)
        route.fulfill(body=b"\x89PNG" + b"x" * len(served), content_type="image/png")
    page.route("**/api/download/shot.png", shot)
    pic = {"tool": "browser", "kind": "picture", "path": "/api/download/shot.png"}
    page.fill("#ask", "fix it and show me")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    page.agent.held.fulfill(content_type="text/event-stream", headers={"X-Task-ID": "t1"}, body=(
        _frame(seq=1, tools={"browser": 1}, summary="Took a screenshot", results=[pic])
        + _frame(seq=2, tools={"browser": 1, "execute": 1}, summary="Ran a command", results=[{"tool": "execute", "kind": "code", "rows": [["cmd", "$ fix"]]}])
        + _frame(seq=3, tools={"browser": 2, "execute": 1}, summary="Took a screenshot", results=[dict(pic)])
        + "data: " + json.dumps({"choices": [{"delta": {"content": "Fixed.\n\n![shot](/api/download/shot.png)"}}]}) + "\n\ndata: [DONE]\n\n"))
    page.wait_for_function("[...document.querySelectorAll('#log img')].some(i => i.src.startsWith('blob:'))")
    page.wait_for_function("document.querySelector('#go').title !== 'Stop'")
    assert len(served) == 2                                              # the retake was fetched; the reply reuses it
    size = page.evaluate("async () => (await (await fetch([...document.querySelectorAll('#log img')].pop().src)).blob()).size")
    assert size == 6                                                     # the reply shows the SECOND take
