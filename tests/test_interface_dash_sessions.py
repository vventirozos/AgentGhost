"""§4XU-c — the dashboard's Sessions tab, and the cubes beside a reply, on the real page in Chromium. The 3D scene is replaced by a stub, so no GPU
is needed; the agent's answers are made up here."""
import json
from pathlib import Path

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

STATIC = Path(__file__).resolve().parents[1] / "interface" / "static"
STAGE = """
import { initUI } from './ui.js?v=4';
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


# ---------- a request and the conversation it belongs to ----------
def test_late_output_of_a_stopped_request_does_not_reach_the_next_conversation(page):
    page.evaluate("""() => { const real = window.fetch; window.fetch = (u, o) => String(u) !== '/api/chat' ? real(u, o)
        : Promise.resolve(new Response(new ReadableStream({start(c) { window.__push = t => { try { c.enqueue(new TextEncoder().encode(t)); } catch {} }; }}), {headers: {'X-Task-ID': 't1'}})); }""")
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
