"""§5BJ: the page at `/`, tried in Chromium.

Two worlds. `net`: a real local web server, because how a browser words a cut connection, and what a page that
is being reloaded still does, cannot be faked. `tab`: the fetch double of test_4rn_turn_clock_browser.py with
answers the test sets in `window.__api` ({path: object, or [status, object]}) and a list of the calls.
"""
import json
import socket
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests.test_4rn_turn_clock_browser import _FETCH_DOUBLE, _serve, chromium  # noqa: F401

_INTERFACE = Path(__file__).resolve().parents[1] / "interface"
_BUBBLES = "[...document.querySelectorAll('.message')].map(m => m.textContent)"
_RETRY = ".msg-retry-btn"
_SID = "sess-1"            # the conversation the fetch double opens


def _frame(text):
    return b"data: " + json.dumps({"choices": [{"delta": {"content": text}}]}).encode() + b"\n\n"


# ── a real server ─────────────────────────────────────────────────────────

class _Net:
    """The page, and a chat that says "First half." and then waits for `go` (or cuts the line)."""

    def __init__(self):
        self.calls, self.cut, self.go = [], False, threading.Event()
        net = self

        class H(SimpleHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def __init__(self, *a):
                super().__init__(*a, directory=str(_INTERFACE))

            def log_message(self, *a):
                pass

            def answer(self, body, kind="application/json"):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def handle_any(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path = urlsplit(self.path).path
                if path == "/":
                    self.path = "/static/index.html"
                if self.path.startswith("/static/"):
                    return super().do_GET()
                net.calls.append(f"{self.command} {path}")
                if path == "/api/chat" or path.startswith("/api/chat/resume/"):
                    return self.stream(first=path == "/api/chat")
                if path.endswith("/state"):
                    return self.answer(b'{"exists": true}')
                if path == "/api/sessions":
                    return self.answer(b'{"enabled": true, "sessions": []}')
                return self.answer(b"{}")

            def stream(self, first):
                self.send_response(200)
                for k, v in (("Content-Type", "text/event-stream"), ("X-Task-ID", "task-1"),
                             ("Transfer-Encoding", "chunked")):
                    self.send_header(k, v)
                self.end_headers()

                def say(data):
                    self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                    self.wfile.flush()
                say(_frame("First half. "))
                if first and net.cut:
                    net.go.wait(20)
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                net.go.wait(20)
                say(_frame("Second half."))
                say(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")

            do_GET = do_POST = do_DELETE = handle_any

        class Quiet(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):
                pass                                  # a browser that went away

        self.srv = Quiet(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}/"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


@pytest.fixture
def net(chromium):  # noqa: F811
    n = _Net()
    ctx = chromium.new_context()
    ctx.route_web_socket("**/*", lambda ws: None)
    n.page = ctx.new_page()
    n.page.goto(n.url)
    n.page.wait_for_function("window.__ghostSessionId")
    n.page.fill("#chat-input", "how is the backup on Kos")
    n.page.click("#send-btn")
    n.page.wait_for_function(_BUBBLES + ".some(t => t.includes('First half.'))")
    yield n
    n.go.set()
    ctx.close()
    n.srv.shutdown()


def test_a_reload_in_the_middle_of_a_reply_picks_the_reply_up(net):
    """Fails where the page that goes away takes the cut stream for a failed request and deletes its handle:
    the reloaded page then shows the question alone (Chromium says "network error", which was on no list)."""
    net.page.reload()
    net.page.wait_for_function(_BUBBLES + ".some(t => t.includes('First half.'))")
    net.go.set()
    net.page.wait_for_function(_BUBBLES + ".some(t => t.includes('First half. Second half.'))")
    assert net.calls.count("POST /api/chat") == 1


def test_a_cut_connection_goes_on_with_the_same_reply(net):
    """Fails where a cut line leaves half a reply with "Network Error" and a Retry."""
    net.cut = True
    net.page.reload()                       # (a fresh page: the chat of the fixture was opened uncut)
    net.go.set()
    net.page.wait_for_function(_BUBBLES + ".some(t => t.includes('Second half.'))")
    net.go.clear()
    net.page.fill("#chat-input", "and the one on Paros")
    net.page.click("#send-btn")
    net.page.wait_for_function(_BUBBLES + ".filter(t => t.includes('First half.')).length === 2")
    net.go.set()
    net.page.wait_for_function(_BUBBLES + ".filter(t => t.includes('First half. Second half.')).length === 2")
    assert not net.page.evaluate(_BUBBLES + ".some(t => t.includes('Error'))")
    assert net.calls.count("POST /api/chat") == 2       # one for each question


# ── the fetch double ──────────────────────────────────────────────────────

_API = """
(() => {
  if (window !== window.top) return;
  const inner = window.fetch;
  window.__calls = []; window.__api = window.__api || {}; window.__said = [];
  window.fetch = async (input, init) => {
    const u = new URL(typeof input === 'string' ? input : input.url, location.href);
    if (!u.pathname.startsWith('/api/')) return inner(input, init);
    let body = null; try { body = JSON.parse(init.body); } catch (e) {}
    window.__calls.push({ path: u.pathname, query: u.search, body });
    let a = window.__api[u.pathname];
    if (typeof a === 'function') a = await a(body, u);
    if (a === undefined) {
      const r = await inner(input, init);
      if (u.pathname.startsWith('/api/chat') && init && init.signal && window.__streams.length) {
        const s = window.__streams[window.__streams.length - 1];
        init.signal.addEventListener('abort', () => { try { s.fail(new DOMException('stopped', 'AbortError')); } catch (e) {} });
      }
      return r;
    }
    if (a === 'down') throw new TypeError('Failed to fetch');
    const [status, o] = Array.isArray(a) ? a : [200, a];
    return new Response(JSON.stringify(o), { status, headers: { 'Content-Type': 'application/json' } });
  };
  Object.defineProperty(document, 'hidden', { get: () => !!window.__hidden });
})();
"""
_STREAM = "raw(s) { ctl.enqueue(enc(s)); }, close() { ctl.close(); },\n        fail(e) { ctl.error(e); },\n        kill() {"


@pytest.fixture
def tab(chromium):  # noqa: F811
    ctx = chromium.new_context()
    ctx.route("http://ghost.test/**", _serve)
    ctx.route_web_socket("**/*", lambda ws: None)
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.add_init_script(_FETCH_DOUBLE.replace("kill() {", _STREAM))
    pg.add_init_script(_API)
    yield pg
    ctx.close()
    assert not errors, errors


def _open(pg, init=""):
    if init:
        pg.add_init_script("if (window === window.top) { " + init + " }")
    pg.goto("http://ghost.test/")
    pg.wait_for_function("window.__ghostWorkspace !== undefined")


def _ask(pg, text="q", n=1):
    pg.fill("#chat-input", text)
    pg.click("#send-btn")
    pg.wait_for_function(f"window.__streams.length === {n}")


def _paths(pg):
    return [c["path"] for c in pg.evaluate("window.__calls")]


def _idle(pg):
    pg.wait_for_function("!window.GhostCore.isProcessing()")


def _toasts(pg):
    return pg.evaluate("[...document.querySelectorAll('.toast')].map(t => t.textContent)")


_WORDINGS = ["Load failed", "network error", "Error in input stream", "The network connection was lost."]


@pytest.mark.parametrize("words", _WORDINGS)
def test_every_engines_word_for_a_cut_stream_is_a_cut_stream(tab, words):
    """Fails where a lost connection is recognised by a list of phrases."""
    _open(tab)
    _ask(tab)
    tab.evaluate("w => { window.__streams[0].send('Half'); window.__streams[0].fail(new TypeError(w)); }", words)
    tab.wait_for_function("window.__streams.length === 2")
    assert tab.evaluate("window.__streams[1].path") == "/api/chat/resume/task-1"
    assert tab.locator(_RETRY).count() == 0


def test_a_line_that_drops_after_the_end_marker_lost_nothing(tab):
    """Fails where a whole reply is asked for again because the connection closed badly after it."""
    _open(tab)
    _ask(tab)
    tab.evaluate("window.__streams[0].send('Whole.'); window.__streams[0].raw('data: [DONE]\\n\\n')")
    tab.wait_for_timeout(200)
    tab.evaluate("window.__streams[0].fail(new TypeError('network error'))")
    _idle(tab)
    tab.wait_for_timeout(1500)
    assert tab.evaluate("window.__streams.length") == 1
    assert tab.evaluate(_BUBBLES + ".filter(t => t.includes('Whole.')).length") == 1


def test_a_fault_of_the_page_itself_is_not_a_lost_connection(tab):
    """Fails where any error while a reply is read counts as a cut connection: the page would ask for the
    same stream again and again."""
    _open(tab)
    _ask(tab)
    tab.evaluate("(() => { const d = TextDecoder.prototype.decode; TextDecoder.prototype.decode = function (b, o) {"
                 " if (o && o.stream) throw new Error('fetch broke'); return d.call(this, b, o); }; })()")
    tab.evaluate("window.__streams[0].send('x')")
    tab.wait_for_selector(_RETRY)
    tab.wait_for_timeout(1300)
    assert tab.evaluate("window.__streams.length") == 1


def test_a_server_that_stays_away_hands_the_turn_to_the_saved_conversation(tab):
    """Fails where the page gives up after three tries in three seconds (a restart of the web server takes
    longer) and never shows the reply that the agent finished."""
    _open(tab)
    _ask(tab)
    sid = _SID
    tab.evaluate("window.__api['/api/chat/resume/task-1'] = 'down'; window.__api['/api/turns'] = 'down';"
                 "window.__streams[0].kill()")
    tab.wait_for_function("window.__calls.filter(c => c.path === '/api/chat/resume/task-1').length === 3")
    tab.wait_for_timeout(1500)
    tab.evaluate("""sid => { window.__api['/api/turns'] = {turns: []};
        window.__api['/api/sessions/' + sid] = {messages: [{role: 'user', content: 'q'}, {role: 'assistant', content: 'All done.'}]}; }""", sid)
    tab.wait_for_function(_BUBBLES + ".some(t => t.includes('All done.'))", timeout=15_000)
    assert _paths(tab).count("/api/chat") == 1


_OTHER = """window.__api['/api/sessions/other'] = {messages: [{role: 'user', content: 'OTHER q'}, {role: 'assistant', content: 'OTHER a'}]};"""


@pytest.mark.parametrize("change", ["switchTo('other')", "newChat()"])
@pytest.mark.parametrize("tries", [0, 3])
def test_a_reply_never_lands_in_another_conversation(tab, change, tries):
    """Fails where a conversation opened in the second between two attempts gets the old reply: streamed into it,
    or, at the give-up, a line about a request that is not its own; and where the old attempts count for it."""
    _open(tab, _OTHER)
    _ask(tab)
    if tries:
        tab.evaluate("window.__api['/api/chat/resume/task-1'] = 'down'")
    tab.evaluate("window.__streams[0].send('Half'); window.__streams[0].kill()")
    if tries:
        tab.wait_for_function("window.__calls.filter(c => c.path === '/api/chat/resume/task-1').length === 3")
    _idle(tab)
    before = len(_paths(tab))
    tab.evaluate(f"window.__ghostWorkspace.sessions.{change}")
    tab.wait_for_timeout(2500)
    shown = tab.evaluate(_BUBBLES)
    assert not [t for t in shown if "Half" in t or "recovered" in t or "working" in t], shown
    assert not [p for p in _paths(tab)[before:] if "resume" in p]
    assert tab.evaluate("window.GhostCore.getChatHistory().length") == (2 if "other" in change else 0)
    assert tab.evaluate("Object.keys(localStorage).filter(k => k.startsWith('ghost_inflight_turn')).length") == 0
    # the next request has its three attempts
    n = tab.evaluate("window.__streams.length") + 1
    _ask(tab, "q2", n)
    tab.evaluate(f"delete window.__api['/api/chat/resume/task-1']; window.__streams[{n - 1}].kill()")
    tab.wait_for_function(f"window.__streams.length === {n + 1}")
    assert "resume" in tab.evaluate(f"window.__streams[{n}].path")


_CUT = "Some of it.\\n\\n_(Reply cut off: the stream was closed before it ended.)_"


@pytest.mark.parametrize("stored,says", [
    ("[{role: 'user', content: 'q'}, {role: 'assistant', content: 'Whole.'}]", "Recovered the reply"),
    ("[{role: 'user', content: 'q'}, {role: 'assistant', content: '" + _CUT + "'}]", "cut off before its end"),
    ("[{role: 'user', content: 'from phone'}, {role: 'assistant', content: 'phone reply'}]", "your last message has no reply"),
    ("[{role: 'user', content: 'q'}]", "your last message has no reply"),
    (None, "your last message has no reply"),
])
def test_the_recovery_says_what_it_found(tab, stored, says):
    """Fails where "Recovered the reply" stands under a cut reply or under a question nobody answered, with no
    Retry left."""
    sid = _lost_request(tab)
    tab.evaluate("sid => { window.__api['/api/turns'] = {turns: [{session_id: sid, running: true}]};"
                 " window.__api['/api/sessions/' + sid] = " + ("{messages: " + stored + "}" if stored else "[404, {}]") + "; }", sid)
    tab.click(_RETRY)
    tab.wait_for_function(_BUBBLES + ".some(t => t.includes('still working'))")
    tab.evaluate("window.__api['/api/turns'] = {turns: []}")
    tab.wait_for_function("w => " + _BUBBLES + ".some(t => t.includes(w))", arg=says, timeout=15_000)
    if says.startswith("Recovered"):
        assert tab.locator(_RETRY).count() == 0
        tab.reload()                                   # it is kept, not only drawn
        assert "Whole." in tab.evaluate("JSON.stringify({...localStorage, ...sessionStorage})")
        return
    assert not tab.evaluate(_BUBBLES + ".some(t => t.includes('Recovered'))")
    tab.locator(_RETRY).last.click()
    tab.wait_for_function("window.__calls.some(c => c.path === '/api/chat')")
    assert tab.evaluate("window.__calls.find(c => c.path === '/api/chat').body.messages.at(-1).content") == "q"


def test_retry_in_a_conversation_that_was_left_sends_nothing(tab):
    """Fails where a Retry that waits for the server cuts and resends the last question of the conversation the
    owner opened meanwhile."""
    _open(tab, _OTHER)
    _ask(tab)
    tab.click("#send-btn")
    tab.wait_for_selector(_RETRY)
    _idle(tab)
    tab.evaluate("window.__api['/api/turns'] = () => new Promise(r => { window.__answer = () => r({turns: []}); }); 0")
    tab.click(_RETRY)
    tab.wait_for_function("!!window.__answer")
    tab.evaluate("window.__ghostWorkspace.sessions.switchTo('other')")
    tab.wait_for_function(_BUBBLES + ".some(t => t.includes('OTHER a'))")
    tab.evaluate("window.__answer()")
    tab.wait_for_timeout(400)
    assert _paths(tab).count("/api/chat") == 1
    assert tab.evaluate("window.GhostCore.getChatHistory().length") == 2


# Retry: `lost` = the request left and no answer came back

def _lost_request(pg):
    _open(pg, "window.__api = {'/api/chat': 'down'};")
    pg.fill("#chat-input", "q")
    pg.click("#send-btn")
    pg.wait_for_selector(_RETRY)
    pg.evaluate("delete window.__api['/api/chat']; window.__calls.length = 0")
    return _SID


@pytest.mark.parametrize("state", ["running", "queued"])
def test_retry_waits_for_the_first_request_when_it_still_runs(tab, state):
    """Fails where Retry sends the question a second time beside the one that runs or waits its turn."""
    sid = _lost_request(tab)
    tab.evaluate("([sid, s]) => { window.__api['/api/turns'] = {turns: [{session_id: sid, [s]: true}]}; }", [sid, state])
    tab.click(_RETRY)
    tab.wait_for_function(_BUBBLES + ".some(t => t.includes('still working'))")
    assert "/api/chat" not in _paths(tab)


def test_retry_shows_the_reply_when_the_first_request_has_finished(tab):
    """Fails where Retry does the work again though its reply is already saved."""
    sid = _lost_request(tab)
    tab.evaluate("""sid => { window.__api['/api/turns'] = {turns: []}; window.__api['/api/sessions/' + sid] =
        {messages: [{role: 'user', content: 'q'}, {role: 'assistant', content: 'Here it is.'}]}; }""", sid)
    tab.click(_RETRY)
    tab.wait_for_function(_BUBBLES + ".some(t => t.includes('Here it is.'))")
    assert "/api/chat" not in _paths(tab)


@pytest.mark.parametrize("answers", [
    "{'/api/turns': {turns: []}}",
    "{'/api/turns': 'down'}",
    "{'/api/turns': {turns: [{session_id: 'another one', running: true}]}}",
    "{'/api/turns': {turns: []}, SID: {messages: [{role: 'user', content: 'older'}, {role: 'assistant', content: 'older reply'}]}}",
])
def test_retry_sends_when_nothing_of_the_first_request_is_there(tab, answers):
    """Fails where the check before a Retry keeps the owner from sending at all."""
    sid = _lost_request(tab)
    tab.evaluate("Object.assign(window.__api, " + answers.replace("SID", f"'/api/sessions/{sid}'") + ")")
    tab.click(_RETRY)
    tab.wait_for_function("window.__calls.some(c => c.path === '/api/chat')")


@pytest.mark.parametrize("cancelled", [True, False])
def test_retry_after_a_stop(tab, cancelled):
    """Fails where a stopped request that is still winding down blocks its Retry, and where one that the stop
    did not reach is sent a second time."""
    _open(tab)
    _ask(tab)
    sid = _SID
    tab.evaluate("window.__streams[0].send('Some')")
    tab.wait_for_function(_BUBBLES + ".some(t => t.includes('Some'))")
    tab.evaluate("""([sid, c]) => { window.__api['/api/chat/cancel/task-1'] = {agent: {cancelled: c}};
        window.__api['/api/turn/cancel'] = [503, {detail: 'agent restarting'}];
        window.__api['/api/turns'] = {turns: [{request_id: 'r1', session_id: sid, running: true, cancelled: c}]}; }""", [sid, cancelled])
    tab.click("#send-btn")
    tab.wait_for_selector(_RETRY)
    if not cancelled:
        tab.wait_for_function(_BUBBLES + ".some(t => t.includes('NOT the agent'))")
        assert not tab.evaluate(_BUBBLES + ".some(t => /turn panel|status strip/.test(t))")
    _idle(tab)
    tab.click(_RETRY)
    if cancelled:
        tab.wait_for_function("window.__streams.length === 2")
    else:
        tab.wait_for_function(_BUBBLES + ".some(t => t.includes('still working'))")
        assert tab.evaluate("window.__streams.length") == 1


# ── what the hidden tab says ──────────────────────────────────────────────

_NOTIFY = """
Object.defineProperty(Notification, 'permission', { get: () => window.__perm || 'granted' });
Object.defineProperty(navigator, 'serviceWorker', { value: {
  addEventListener() {}, register: async () => ({ addEventListener() {} }), controller: {},
  ready: Promise.resolve({ showNotification: (t, o) => { window.__said.push(o.body); }, pushManager: {
    getSubscription: async () => window.__sub ?? null,
    subscribe: async () => { if (window.__noSub) throw new Error('push service error');
      window.__made = (window.__made || 0) + 1; return window.__sub = window.__mk('NEW' + window.__made); } } }) } });
window.__mk = (name, key) => ({ endpoint: 'https://web.push.apple.com/' + name, options: { applicationServerKey: new Uint8Array(key || [4, 1, 2]).buffer },
  unsubscribe: async () => { window.__sub = null; return true; }, toJSON: () => ({ endpoint: 'https://web.push.apple.com/' + name, keys: { p256dh: 'a', auth: 'b' } }) });
window.PushManager = window.PushManager || function () {};
"""


@pytest.mark.parametrize("frame,says", [
    ('data: {"choices":[{"delta":{"content":"Fine."}}]}\n\n', "Response complete."),
    ('event: error\ndata: {"error":{"message":"model stalled"}}\n\n', "The request failed."),
    ('data: {"ghost":{"stopped":true}}\n\n', "The request was stopped."),
])
def test_the_alert_of_a_hidden_tab_says_how_the_request_ended(tab, frame, says):
    """Fails where a failed or stopped request is announced as "Response complete."."""
    _open(tab, _NOTIFY)
    _ask(tab)
    tab.evaluate("f => { window.__hidden = true; window.__streams[0].raw(f + 'data: [DONE]\\n\\n'); window.__streams[0].close(); }", frame)
    tab.wait_for_function("window.__said.length > 0")
    assert tab.evaluate("window.__said") == [says]


# ── lock-screen alerts: the words follow the server ───────────────────────

_VAPID = "window.__api['/api/push/vapid'] = {enabled: true, key: 'BAEC'%s};"      # BAEC = [4, 1, 2]
_LAST = "window.__sub = window.__mk('A'); localStorage.setItem('ghost.push.renewed', String(Date.now())); window.__api['/api/push/subscribe'] = {ok: true, last: '%s'};"


def _posts(pg, path="/api/push/subscribe"):
    return [c["body"] for c in pg.evaluate("window.__calls") if c["path"] == path]


def _row(pg, wanted):
    pg.click("#notif-btn")
    pg.wait_for_function("w => document.querySelector('.notif-push-row')?.textContent.includes(w)", arg=wanted, timeout=8000)


@pytest.mark.parametrize("setup,wanted", [
    (_VAPID % "" + "window.__sub = window.__mk('A');", "alerts are on"),                                   # an older server
    (_VAPID % ", delivery: 'ok'" + "window.__sub = window.__mk('A');", "alerts are on"),
    (_VAPID % ", delivery: 'unknown'" + "window.__sub = window.__mk('A');", "alerts are on"),
    (_VAPID % ", delivery: 'refused'" + "window.__sub = window.__mk('A');", "do not get through"),
    (_VAPID % ", delivery: 'ok'" + _LAST % "refused", "do not get through"),                                 # another device's success
    (_VAPID % ", delivery: 'refused'" + _LAST % "ok", "alerts are on"),
    (_VAPID % ", delivery: 'ok'" + _LAST % "unknown", "allowed, not tried yet"),
    (_VAPID % "" + "window.__noSub = true;", "do not get through. push service error"),
    ("window.__api['/api/push/vapid'] = {enabled: false, key: null};", "do not get through. The server has no working key"),
    (_VAPID % "" + "window.__api['/api/push/subscribe'] = [503, {error: 'store unreadable'}];", "do not get through. store unreadable"),
])
def test_the_bell_says_whether_alerts_work(tab, setup, wanted):
    """Fails where the bell reads the browser's permission alone and says "on" for alerts that never arrive."""
    _open(tab, _NOTIFY + setup)
    _row(tab, wanted)
    assert all("test" not in b for b in _posts(tab)), "a page load must not send a test alert"


@pytest.mark.parametrize("server", [", delivery: 'refused'};", ", delivery: 'ok'}; window.__api['/api/push/subscribe'] = "
                                    "b => ({ok: true, last: b.subscription.endpoint.endsWith('OLD') ? 'refused' : 'unknown'});"])
def test_a_refused_device_gets_a_new_address_once_a_day(tab, server):
    """Fails where a browser whose address the push service refuses offers the same address at every load, and
    where it makes a new one at every load."""
    _open(tab, _NOTIFY + "window.__api['/api/push/vapid'] = {enabled: true, key: 'BAEC'" + server + "window.__sub = window.__mk('OLD');")
    tab.wait_for_function("window.__calls.filter(c => c.path === '/api/push/subscribe').length === 2")
    assert [b["subscription"]["endpoint"][-4:] for b in _posts(tab)] == ["/OLD", "NEW1"]
    assert [b["endpoint"][-3:] for b in _posts(tab, "/api/push/unsubscribe")] == ["OLD"]
    tab.reload()
    tab.wait_for_function("window.__calls.some(c => c.path === '/api/push/subscribe')")
    tab.wait_for_timeout(300)
    assert [b["subscription"]["endpoint"][-3:] for b in _posts(tab)] == ["OLD"]        # (the double starts anew)
    tab.evaluate("localStorage.setItem('ghost.push.renewed', String(Date.now() - 25 * 3600 * 1000))")
    tab.reload()
    tab.wait_for_function("window.__calls.filter(c => c.path === '/api/push/subscribe').length === 2")


def test_an_address_made_for_an_older_key_is_replaced(tab):
    """Fails where a subscription bound to a retired server key is offered again."""
    _open(tab, _NOTIFY + _VAPID % "" + "window.__sub = window.__mk('OLD', [9, 9, 9]);")
    _row(tab, "alerts are on")
    assert _posts(tab)[0]["subscription"]["endpoint"].endswith("NEW1")


@pytest.mark.parametrize("answers,row,tests", [
    ("[{sent: true}]", "alerts are on", 1),
    ("[{sent: false, stale: false, reason: 'The push service did not answer.'}]", "do not get through. The push service did not answer.", 1),
    ("[{sent: false, stale: true, reason: 'x'}, {sent: true}]", "alerts are on", 2),
    ("[{sent: false, stale: true, reason: 'x'}, {sent: false, stale: true, reason: 'Still refused.'}]", "do not get through. Still refused.", 2),
    ("[undefined]", "alerts are on", 1),                                                                   # an older server
])
def test_turning_alerts_on_tries_one(tab, answers, row, tests):
    """Fails where turning alerts on says "on" with nothing sent, where a dead address is not replaced, and
    where a server that keeps refusing is asked for ever."""
    _open(tab, _NOTIFY + "window.__perm = 'default'; Notification.requestPermission = async () => window.__perm = 'granted';"
          + _VAPID % ", delivery: 'refused'".replace("refused", "ok")
          + "window.__tests = " + answers + ";"
          "window.__api['/api/push/subscribe'] = b => ({ok: true, ...(b.test ? {test: window.__tests.shift()} : {})});")
    tab.click("#notif-btn")
    tab.click(".notif-push-btn")
    tab.wait_for_function("w => document.querySelector('.notif-push-row').textContent.includes(w)", arg=row)
    assert [b.get("test") for b in _posts(tab)] == [True] * tests
    assert any(("alerts on" in t) == ("are on" in row) and "alerts" in t for t in _toasts(tab)), _toasts(tab)


_ENABLE = "window.__perm = 'default'; Notification.requestPermission = async () => { window.__perm = 'granted'; %s return 'granted'; };"


def test_a_refused_test_is_still_said_when_the_bell_opens_again(tab):
    """Fails where the bell answers a refusal of a minute ago with a new address and "not tried yet"."""
    _open(tab, _NOTIFY + _ENABLE % "" + _VAPID % ", delivery: 'refused'" + "window.__api['/api/push/subscribe'] ="
          " b => ({ok: true, last: 'refused', ...(b.test ? {test: {sent: false, stale: false, reason: 'No.'}} : {})});")
    tab.click("#notif-btn")
    tab.click(".notif-push-btn")
    tab.wait_for_function("document.querySelector('.notif-push-row').textContent.includes('get through. No.')")
    tab.click("#notif-close")
    _row(tab, "refused the last one")
    assert {b["subscription"]["endpoint"][-4:] for b in _posts(tab)} == {"NEW1"}


def test_the_test_alert_goes_out_beside_a_check_that_runs(tab):
    """Fails where turning alerts on joins a check that is under way: no test alert is asked for."""
    _open(tab, _NOTIFY + _ENABLE % "window.GhostCore.checkPush();" + "window.__api['/api/push/vapid'] = async () => {"
          " await new Promise(r => setTimeout(r, 200)); return {enabled: true, key: 'BAEC'}; };")
    tab.click("#notif-btn")
    tab.click(".notif-push-btn")
    tab.wait_for_function("window.__calls.filter(c => c.path === '/api/push/subscribe').length === 2")
    assert [b.get("test") for b in _posts(tab)] == [None, True]


def test_a_check_with_nothing_to_check_leaves_the_state_alone(tab):
    """Fails where a page without the permission loses its push state: the bell then breaks once it is given."""
    _open(tab, _NOTIFY + "window.__perm = 'default';")
    tab.evaluate("window.GhostCore.checkPush()")
    tab.evaluate("window.__perm = 'granted'; window.__api['/api/push/vapid'] = () => new Promise(() => {}); 0")
    _row(tab, "alerts are allowed in this browser")


def test_a_worker_that_never_starts_is_said(tab):
    """Fails where turning alerts on waits for ever for a service worker that cannot start."""
    _open(tab, _NOTIFY + "navigator.serviceWorker.ready = new Promise(() => {});" + _ENABLE % "" + _VAPID % "")
    tab.click("#notif-btn")
    tab.click(".notif-push-btn")
    tab.wait_for_function("document.querySelector('.notif-push-row').textContent.includes('did not start')", timeout=14_000)
    assert not _posts(tab)


# ── the bell's list ───────────────────────────────────────────────────────

_NOTE = """(() => { let served = false; window.__api['/api/notifications/pending'] = () => {
  if (served || sessionStorage.__served) return {enabled: true, records: [], watermark: 7};
  served = true; sessionStorage.__served = 1;
  return {enabled: true, watermark: 7, records: [{ts: 1800000000, phase: 'dream', summary: 'The Kos report failed'}]}; }; })();"""


def test_notifications_survive_a_reload(tab):
    """Fails where a record that was confirmed to the server lives only in the page's memory."""
    _open(tab, _NOTE)
    tab.wait_for_function("document.getElementById('notif-badge').textContent === '1'")
    tab.reload()
    tab.wait_for_function("window.__ghostWorkspace !== undefined")
    assert tab.inner_text("#notif-badge") == "1"
    tab.click("#notif-btn")
    assert "The Kos report failed" in tab.inner_text("#notif-list")
    assert not tab.is_visible("#notif-badge")
    tab.click("#notif-clear")
    tab.reload()
    tab.wait_for_function("window.__ghostWorkspace !== undefined")
    assert tab.evaluate("window.__ghostWorkspace.notifications.count()") == 0


def test_what_was_shown_is_confirmed_to_the_server(tab):
    """Fails where the position is never confirmed: the server serves the same records for ever."""
    _open(tab, _NOTE)
    tab.wait_for_function("window.__calls.some(c => c.path === '/api/notifications/ack')")
    ack = tab.evaluate("window.__calls.find(c => c.path === '/api/notifications/ack').body")
    assert ack == {"consumer": tab.evaluate("localStorage.getItem('ghost_bell_reader')"), "watermark": 7}


def test_a_record_that_arrives_in_the_open_panel_is_read(tab):
    """Fails where the bell counts as unread what stands before the owner's eyes."""
    _open(tab)
    tab.click("#notif-btn")
    tab.evaluate(_NOTE)
    tab.evaluate("window.__ghostWorkspace.notifications.poll()")
    assert "The Kos report failed" in tab.inner_text("#notif-list")
    tab.click("#notif-close")
    assert not tab.is_visible("#notif-badge")


def test_the_list_has_a_limit(tab):
    """Fails where the kept list grows without end in the browser's storage."""
    _open(tab)
    tab.evaluate("window.__api['/api/notifications/pending'] = {enabled: true, watermark: 7, records:"
                 " [...Array(130).keys()].map(i => ({ts: i, phase: 'x', summary: 's' + i}))}")
    tab.evaluate("window.__ghostWorkspace.notifications.poll()")
    assert tab.evaluate("JSON.parse(localStorage.getItem('ghost_bell_notes')).list.map(r => r.ts)") == list(range(129, 29, -1))


_TWO_NAMES = """{ let known = false; window.__old = OLD; window.__api['/api/notifications/ack'] = () => { known = true; return {ok: true}; };
window.__api['/api/notifications/pending'] = (b, u) => u.searchParams.get('consumer') === 'web-ui' ? window.__old
  : {enabled: true, records: [], watermark: 9, baseline: !known}; }"""
_NOW = "Date.now() / 1000"


@pytest.mark.parametrize("old,count", [
    ("{enabled: true, watermark: 9, records: [{ts: " + _NOW + " - 3600, phase: 'x', summary: 'waiting'}]}", 1),
    ("{enabled: true, watermark: 9, records: [{ts: " + _NOW + " - 40 * 86400, phase: 'x', summary: 'last month'}]}", 0),
    ("{enabled: true, watermark: 9, records: [], baseline: true}", 0),
])
def test_what_waits_under_the_old_name_is_shown_once(tab, old, count):
    """Fails where the first load after the update skips the notices that wait under the name all browsers
    shared, and where a browser new next month gets everything since."""
    _open(tab, _TWO_NAMES.replace("OLD", old))
    tab.wait_for_function("window.__calls.some(c => c.path === '/api/notifications/ack')")
    assert tab.evaluate("window.__ghostWorkspace.notifications.count()") == count
    tab.evaluate("window.__ghostWorkspace.notifications.poll()")
    assert tab.evaluate("window.__calls.filter(c => c.query.includes('consumer=web-ui&')).length") == 1


@pytest.mark.parametrize("held", ["[503, {}]", "{enabled: true, records: [], watermark: 3, quiet_hours: true, held: 1}"])
def test_a_baseline_waits_for_what_the_old_name_holds(tab, held):
    """Fails where the new name starts at the end while the old one cannot be read, or holds a notice for the
    quiet hours: that notice is then never shown."""
    _open(tab, _TWO_NAMES.replace("OLD", held))
    tab.wait_for_function("window.__calls.some(c => c.query.includes('consumer=web-ui&'))")
    tab.wait_for_timeout(200)
    assert "/api/notifications/ack" not in _paths(tab)
    tab.evaluate("window.__old = {enabled: true, watermark: 9, records: [{ts: Date.now() / 1000, phase: 'x', summary: 'late'}]}")
    tab.evaluate("window.__ghostWorkspace.notifications.poll()")
    assert tab.evaluate("window.__ghostWorkspace.notifications.count()") == 1


def test_a_record_served_twice_is_listed_once(tab):
    """Fails where a record whose confirmation was lost comes back as a new one, after a Clear too."""
    _open(tab, "window.__api['/api/notifications/pending'] = {enabled: true, watermark: 7, records: [{ts: 5, phase: 'x', summary: 'one'}]};")
    tab.wait_for_function("window.__ghostWorkspace.notifications.count() === 1")
    tab.evaluate("window.__ghostWorkspace.notifications.poll()")
    assert tab.evaluate("window.__ghostWorkspace.notifications.count()") == 1
    tab.evaluate("document.getElementById('notif-clear').click()")
    tab.evaluate("window.__ghostWorkspace.notifications.poll()")
    assert tab.evaluate("window.__ghostWorkspace.notifications.count()") == 0


def test_a_full_browser_storage_does_not_empty_the_bell(tab):
    """Fails where a list the browser refuses to store hides the records that just arrived: behind an empty
    list, or behind the older one that is stored."""
    _open(tab, _NOTE + "localStorage.setItem('ghost_bell_notes', JSON.stringify({list: [{ts: 1, phase: 'x', summary: 'old', fresh: false}], known: ['1|old']}));"
          "{ const set = Storage.prototype.setItem; Storage.prototype.setItem = function (k, v) {"
          " if (String(k) === 'ghost_bell_notes') throw new DOMException('full', 'QuotaExceededError'); return set.call(this, k, v); }; }")
    tab.wait_for_function("window.__ghostWorkspace.notifications.count() === 2", timeout=8000)


def test_the_tabs_of_one_browser_show_one_list(tab):
    """Fails where a tab learns of a record, or of a Clear, in another tab only after a reload."""
    _open(tab)
    other = tab.context.new_page()
    other.add_init_script(_FETCH_DOUBLE)
    other.add_init_script(_API)
    _open(other, _NOTE)
    other.wait_for_function("document.getElementById('notif-badge').textContent === '1'")
    tab.wait_for_function("document.getElementById('notif-badge').textContent === '1'", timeout=8000)
    other.evaluate("document.getElementById('notif-clear').click()")
    tab.wait_for_function("document.getElementById('notif-badge').classList.contains('hidden')", timeout=8000)


def test_two_browsers_read_for_themselves(tab, chromium):  # noqa: F811
    """Fails where every browser reads under one name: a forgotten tab takes the notifications of the others."""
    names = []
    _open(tab)
    tab.reload()
    ctx = chromium.new_context()
    ctx.route("http://ghost.test/**", _serve)
    ctx.route_web_socket("**/*", lambda ws: None)
    other = ctx.new_page()
    other.add_init_script(_FETCH_DOUBLE)
    other.add_init_script(_API)
    other.goto("http://ghost.test/")
    for pg in (tab, other):
        pg.wait_for_function("window.__calls.some(c => c.path === '/api/notifications/pending')")
        names.append(pg.evaluate("window.__calls.find(c => c.path === '/api/notifications/pending').query.match(/consumer=([^&]+)/)[1]"))
        assert names[-1] == pg.evaluate("localStorage.getItem('ghost_bell_reader')")
    ctx.close()
    assert names[0] != names[1]
    from ghost_agent.core.autonomous_activity import valid_consumer_name
    assert all(valid_consumer_name(n) for n in names)


# ── small things that were lost or silent ─────────────────────────────────

_WAITING = """
navigator.serviceWorker.getRegistration = async () => ({});
Object.defineProperty(navigator.serviceWorker, 'controller', { value: {} });
navigator.serviceWorker.register = async () => ({ waiting: { postMessage: m => window.__said.push(m.type) }, addEventListener() {} });
"""
_OFFER = _BUBBLES + ".filter(t => t.includes('new version')).length"


def test_the_offer_of_a_new_version_stays_when_a_conversation_is_drawn(tab):
    """Fails where opening a conversation wipes the offer: it stood 39 ms at every load."""
    _open(tab, _NOTIFY + _WAITING.replace("Object.defineProperty(navigator.serviceWorker, 'controller', { value: {} });", ""))
    tab.wait_for_function(_OFFER + " === 1")
    tab.evaluate("window.GhostCore.renderHistoryToLog([{role: 'user', content: 'hello'}, {role: 'assistant', content: 'hi'}])")
    assert tab.evaluate(_OFFER) == 1
    tab.evaluate("window.__ghostWorkspace.sessions.newChat()")
    assert tab.evaluate(_OFFER) == 1
    tab.click(_RETRY)
    assert tab.evaluate("window.__said") == ["SKIP_WAITING"]


def test_save_is_offered_for_a_conversation_that_was_opened(tab):
    """Fails where Save stays grey after a saved conversation is opened from an empty chat."""
    _open(tab)
    assert tab.is_disabled("#workspace-save-btn")
    tab.evaluate("window.GhostCore.setChatHistory([{role: 'user', content: 'hello'}])")
    assert tab.is_enabled("#workspace-save-btn")
    tab.evaluate("window.GhostCore.setChatHistory([])")
    assert tab.is_disabled("#workspace-save-btn")


@pytest.mark.parametrize("button", ["upload-btn", "download-btn", "workspace-load-btn", "workspace-save-btn"])
def test_a_button_that_must_wait_says_so(tab, button):
    """Fails where a press during a request does nothing and says nothing."""
    _open(tab)
    _ask(tab)
    tab.evaluate("b => document.getElementById(b).click()", button)
    assert _toasts(tab) == ["Wait for the current turn to finish first"]


def test_a_file_picked_while_a_request_started_waits_in_its_sheet(tab):
    """Fails where Upload in the sheet is dead without a word while a request runs, or loses the file."""
    _open(tab)
    _ask(tab)
    tab.set_input_files("#file-upload-input", {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"x"})
    tab.fill("#upload-ask-input", "sum it up")
    tab.click("#upload-ask-send")
    assert _toasts(tab) == ["Wait for the current turn to finish first"]
    assert tab.is_visible("#upload-ask-modal") and tab.input_value("#upload-ask-input") == "sum it up"
    assert "/api/upload" not in _paths(tab)


def test_a_workspace_picked_while_a_request_started_is_not_loaded(tab):
    """Fails where a restore replaces the conversation, and the files, under a running request."""
    _open(tab)
    _ask(tab)
    tab.set_input_files("#workspace-upload-input", {"name": "w.zip", "mimeType": "application/zip", "buffer": b"PK"})
    assert _toasts(tab) == ["Wait for the current turn to finish first"]
    assert "/api/workspace/load" not in _paths(tab)


@pytest.mark.parametrize("html", ["Text<style>body{display:none}</style>", "Text<svg><style>@import url(http://x.example.org/a.css);</style></svg>"])
def test_a_reply_cannot_restyle_the_page(tab, html):
    """Fails where a raw <style> in a reply reaches the document: it restyles everything and fetches its url()."""
    _open(tab)
    tab.evaluate("h => window.GhostCore.renderHistoryToLog([{role: 'assistant', content: h}])", html)
    assert tab.evaluate("document.querySelectorAll('#chat-log style').length") == 0
    assert tab.is_visible("#chat-log")
    assert "Text" in tab.inner_text("#chat-log") and "display:none" not in tab.inner_text("#chat-log")
