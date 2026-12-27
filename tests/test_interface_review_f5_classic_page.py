"""F5, the classic page: a reply that was stopped elsewhere is shown and stored as stopped.

The server ends the stream of every reader of a stopped task with a `ghost.stopped` frame and `[DONE]`
(tests/test_interface_review_f1_f7.py). World where this fails: the page reads that as a clean end and keeps
the partial text as a whole reply.

The real page runs in Chromium with the fetch double of test_4rn_turn_clock_browser.py; its streams gain
`raw` (one frame as the server sends it) and `close`.
"""
import pytest

from tests.test_4rn_turn_clock_browser import _FETCH_DOUBLE, _serve, chromium  # noqa: F401

_RAW = "raw(s) { ctl.enqueue(enc(s)); }, close() { ctl.close(); },\n        kill() {"


@pytest.fixture
def classic(chromium):  # noqa: F811
    assert _FETCH_DOUBLE.count("kill() {") == 1
    ctx = chromium.new_context()
    ctx.route("http://ghost.test/**", _serve)
    ctx.route_web_socket("**/*", lambda ws: None)
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.add_init_script(_FETCH_DOUBLE.replace("kill() {", _RAW))
    pg.goto("http://ghost.test/")
    pg.wait_for_function("document.getElementById('chat-input') !== null")
    yield pg
    ctx.close()
    assert not errors, errors


_SAYS_STOPPED = "[...document.querySelectorAll('.message')].some(m => m.textContent.includes('Stopped by user.'))"
_STORED = """(() => { for (const st of [localStorage, sessionStorage]) for (let i = 0; i < st.length; i++) {
  try { const v = JSON.parse(st.getItem(st.key(i))); if (Array.isArray(v) && v.some(m => m && m.role === 'assistant')) return v; } catch (e) {} }
  return []; })()"""


@pytest.mark.parametrize("stopped", [True, False])
def test_the_classic_page_shows_a_reply_stopped_elsewhere_as_stopped(classic, stopped):
    classic.fill("#chat-input", "what is the answer")
    classic.click("#send-btn")
    classic.wait_for_function("window.__streams.length === 1")
    classic.evaluate("window.__streams[0].send('The answer is forty')")
    classic.evaluate("""(stopped) => { const s = window.__streams[0];
        if (stopped) s.raw('data: {"ghost":{"stopped":true}}\\n\\n');
        s.raw('data: [DONE]\\n\\n'); s.close(); }""", stopped)
    classic.wait_for_function("document.getElementById('turn-status').classList.contains('hidden')")
    classic.wait_for_function(_STORED + ".length > 0")
    replies = [m["content"] for m in classic.evaluate(_STORED) if m["role"] == "assistant"]
    assert len(replies) == 1 and replies[0].startswith("The answer is forty")
    assert replies[0].endswith("*[Aborted]*") is stopped
    assert classic.evaluate(_SAYS_STOPPED) is stopped
    assert "stopped" not in classic.evaluate("[...document.querySelectorAll('.message.agent')].map(m => m.textContent).join(' ')")


def test_the_classic_page_stopped_before_any_text_stores_no_reply(classic):
    classic.fill("#chat-input", "what is the answer")
    classic.click("#send-btn")
    classic.wait_for_function("window.__streams.length === 1")
    classic.evaluate("""() => { const s = window.__streams[0]; s.raw('data: {"ghost":{"stopped":true}}\\n\\ndata: [DONE]\\n\\n'); s.close(); }""")
    classic.wait_for_function(_SAYS_STOPPED)
    assert [m for m in classic.evaluate(_STORED) if m["role"] == "assistant"] == []
    assert classic.evaluate("document.querySelectorAll('.message.agent').length") == 0
