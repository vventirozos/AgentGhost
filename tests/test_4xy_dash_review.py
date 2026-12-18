"""§4XY r1 + r2 — the independent reviews of the §4XY fixes: the scenarios they ran, kept as tests. (Leaving a running
conversation, where most of them were, was removed after r2 on the operator's word: those scenarios went with it.)"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "src"), str(_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_interface_dash_sessions as H  # noqa: E402
from test_interface_dash_sessions import browser, page, _open, _frame, _live_stream  # noqa: E402,F401


def _route(page, state, resume_body=None, log=None):
    def route(r):
        url = r.request.url
        if log is not None: log.append(r.request.method + " " + url.split("localhost", 1)[1])
        if url.endswith("/api/chat/task/t1/state"):
            return r.fulfill(body=json.dumps(state), content_type="application/json")
        if "/api/chat/resume/t1" in url:
            return r.fulfill(body=resume_body if resume_body is not None else "data: " + json.dumps({"choices": [{"delta": {"content": "The long answer."}}]}) + "\n\ndata: [DONE]\n\n", content_type="text/event-stream")
        if "/api/chat/ack/" in url:
            return r.fulfill(body="{}", content_type="application/json")
        return page.agent.route(r)
    page.unroute("**/*"); page.route("**/*", route)

def _text(page, text):
    page.evaluate("t => window.__push('data: ' + JSON.stringify({choices: [{delta: {content: t}}]}) + '\\n\\n')", text)

def _ask_live(page, text):
    page.fill("#ask", text); page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.wait_for_function("!!sessionStorage.getItem('ghost_dash_inflight')")

def _sid(page): return page.evaluate("sessionStorage.getItem('ghost_dash_session')")

def test_S1_same_question_twice_gets_the_old_reply(page):
    _open(page); page.click("#slist .open:has-text('Kos')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('old town')")
    _route(page, {"exists": False}); _live_stream(page)
    page.fill("#ask", "Plan a weekend in Kos"); page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    _text(page, "This time: Sun")
    page.evaluate("window.__end()")
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    page.wait_for_timeout(500)
    log = page.text_content("#log")
    assert log.count("the old town") == 1, "old reply shown as the answer to the new question"

def _open_any(page):
    page.click("#tab"); page.wait_for_selector("#slist .open")

def test_S4_failed_first_request_vanishes_on_reload(page):
    err = "data: " + json.dumps({"error": {"message": "The model server is down"}}) + "\n\ndata: [DONE]\n\n"
    _route(page, {"exists": True, "done": True, "error": "x"}, resume_body=err)
    sid = _sid(page)
    page.evaluate("f => { for (const s of [localStorage, sessionStorage]) s.setItem('ghost_dash_inflight', f); }", json.dumps({"task": "t1", "sid": sid, "text": "Summarise my notes", "at": 1}))
    page.reload(); page.wait_for_function("window.__ready"); page.wait_for_timeout(1500)
    assert "Summarise my notes" in page.text_content("#log")

def test_S8_retry_clock_is_not_reset_by_a_good_reconnect(page):
    state = {"exists": True, "done": False}; log = []
    _route(page, state, log=log)
    page.evaluate("""() => { const real = window.fetch, now = Date.now.bind(Date); let off = 0; Date.now = () => now() + off; window.__skip = ms => { off += ms; };
      window.__resumes = 0; const live = name => new Response(new ReadableStream({start(c) { window[name] = t => { try { c.enqueue(new TextEncoder().encode(t)); } catch {} }; window[name + 'End'] = () => c.close(); }}), {headers: {'X-Task-ID': 't1'}});
      window.fetch = (u, o) => String(u) === '/api/chat' ? Promise.resolve(live('__push')) : String(u).includes('/api/chat/resume/') ? (window.__resumes++, Promise.resolve(live('__r'))) : real(u, o); }""")
    page.fill("#ask", "A very long job"); page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.evaluate("window.__pushEnd()")                         # the line drops
    page.wait_for_function("window.__resumes === 1", timeout=10000)   # reconnected fine
    page.evaluate("window.__r('data: ' + JSON.stringify({choices: [{delta: {content: 'working fine '}}]}) + '\\n\\n')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('working fine')")
    page.evaluate("window.__skip(11 * 60 * 1000); window.__rEnd()")   # 11 healthy minutes later the line drops again
    page.wait_for_timeout(12000)
    assert page.evaluate("window.__resumes") >= 2


# ───────────────────────── r2 ─────────────────────────

ERR_BODY = "data: " + json.dumps({"error": {"message": "The model server is down"}}) + "\n\ndata: [DONE]\n\n"


def test_R2_the_ten_minutes_start_again_after_a_long_connection_that_ends_in_a_network_error(page):
    """The clock was set back only when the stream closed cleanly; a Wi-Fi drop makes the read reject."""
    _route(page, {"exists": True, "done": False})
    page.evaluate("""() => { const real = window.fetch, now = Date.now.bind(Date); let off = 0; Date.now = () => now() + off; window.__skip = ms => { off += ms; };
      window.__resumes = 0; const live = name => new Response(new ReadableStream({start(c) { window[name] = t => { try { c.enqueue(new TextEncoder().encode(t)); } catch {} }; window[name + 'End'] = () => c.close(); window[name + 'Err'] = () => c.error(new TypeError('network error')); }}), {headers: {'X-Task-ID': 't1'}});
      window.fetch = (u, o) => String(u) === '/api/chat' ? Promise.resolve(live('__push')) : String(u).includes('/api/chat/resume/') ? (window.__resumes++, Promise.resolve(live('__r'))) : real(u, o); }""")
    page.fill("#ask", "A very long job"); page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.evaluate("window.__pushEnd()")
    page.wait_for_function("window.__resumes === 1", timeout=10000)
    page.evaluate("window.__r('data: ' + JSON.stringify({choices: [{delta: {content: 'working fine '}}]}) + '\\n\\n')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('working fine')")
    page.evaluate("window.__skip(11 * 60 * 1000); window.__rErr()")
    page.wait_for_function("window.__resumes >= 2", timeout=15000)
    assert "did not come back" not in page.text_content("#log")


def test_R2_a_page_that_gave_up_offers_no_second_try_beside_the_first(page):
    _route(page, {"exists": True, "done": False})
    page.evaluate("""() => { const real = window.fetch, now = Date.now.bind(Date); let off = 0; Date.now = () => now() + off; window.__skip = ms => { off += ms; };
      const live = () => new Response(new ReadableStream({start(c) { window.__push = t => c.enqueue(new TextEncoder().encode(t)); window.__pushEnd = () => c.close(); }}), {headers: {'X-Task-ID': 't1'}});
      window.fetch = (u, o) => String(u) === '/api/chat' ? Promise.resolve(live()) : String(u).includes('/api/chat/resume/') ? Promise.reject(new TypeError('offline')) : real(u, o); }""")
    page.fill("#ask", "A very long job"); page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.evaluate("window.__pushEnd()")
    page.wait_for_timeout(300)                                             # the ten minutes count from the moment the line dropped
    page.evaluate("window.__skip(11 * 60 * 1000)")
    page.wait_for_function("document.querySelector('#log').textContent.includes('did not come back')", timeout=15000)
    assert page.locator(".again").count() == 0
    assert json.loads(page.evaluate("sessionStorage.getItem('ghost_dash_inflight')"))["task"] == "t1"      # a reload still finds it


def test_R2_answer_again_does_not_show_the_replaced_answer_as_the_new_one(page):
    """The stored conversation still holds the answer being replaced: a forgotten request must not be 'found' there."""
    _open(page); page.click("#slist .open:has-text('Kos')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('old town')")
    _route(page, {"exists": False}); _live_stream(page)
    page.click(".msg.bot .acts button[title='Answer again']")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.evaluate("window.__end()")
    page.wait_for_function("document.querySelector('#go').title === 'Send'", timeout=15000)
    page.wait_for_timeout(300)
    assert "old town" not in page.text_content("#log") and "no longer has this request" in page.text_content("#log")


def test_R2_a_repeated_question_that_failed_is_shown_as_failed_after_a_reload(page):
    """The same words were asked and answered before: the failed second request was taken for the first one, done."""
    _open(page); page.click("#slist .open:has-text('Kos')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('old town')")
    asked = page.evaluate("document.querySelector('.msg.user').textContent")
    _route(page, {"exists": True, "done": True, "error": "x"}, resume_body=ERR_BODY)
    page.evaluate("f => { for (const s of [localStorage, sessionStorage]) s.setItem('ghost_dash_inflight', f); }",
                  json.dumps({"task": "t1", "sid": _sid(page), "text": asked.strip(), "at": 1}))
    page.reload(); page.wait_for_function("window.__ready")
    page.wait_for_function("document.querySelector('#log').textContent.includes('The model server is down')", timeout=10000)


def test_R2_another_tab_cannot_delete_a_conversation_that_is_working(page):
    two = page.context.new_page()
    busy = {"exists": True, "done": False}
    two.route("**/*", lambda r: r.fulfill(body=json.dumps(busy), content_type="application/json") if r.request.url.endswith("/api/chat/task/t1/state") else page.agent.route(r))
    two.goto("http://localhost/dash"); two.wait_for_function("window.__ready")
    two.click("#new")
    _route(page, busy); _live_stream(page)
    page.bring_to_front()
    _ask_live(page, "A long job"); first = _sid(page)
    page.agent.sessions[first] = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "earlier reply"}]
    two.bring_to_front()
    two.click("#tab"); two.wait_for_selector("#slist .open")
    two.wait_for_selector(f"#slist .del[data-id='{first}']")
    two.click(f"#slist .del[data-id='{first}']"); two.click("#slist .del.sure")
    two.wait_for_function("document.querySelector('#snote').textContent.includes('another tab')")
    two.click("#wipe"); two.click("#wipe")
    two.wait_for_function("document.querySelector('#snote').textContent.includes('could not be deleted')")
    assert first not in page.agent.deleted and page.agent.deleted            # the others went, this one stayed
    busy.update(done=True)                                                   # the request ended: it can go
    two.click(f"#slist .del[data-id='{first}']"); two.click("#slist .del.sure")
    two.wait_for_function("!document.querySelector('#slist li')")
    assert first in page.agent.deleted
