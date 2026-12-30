"""§5BJ: the dashboard page in Chromium against a small web server that really streams (test_interface_dash_sessions.py hands each
reply over in one piece). What is written arrives in pieces, a connection can be cut or go silent, and the owner scrolls, clicks and
selects meanwhile. The 3D scene is the stub of the other page tests."""
import io
import json
import re
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_interface_dash_sessions import STAGE, browser  # noqa: E402,F401

STATIC = Path(__file__).resolve().parents[1] / "interface" / "static"
DONE = "data: [DONE]\n\n"
KINDS = {".js": "text/javascript", ".html": "text/html", ".css": "text/css", ".png": "image/png"}


def _page_file(path) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()



def text(t):
    return "data: " + json.dumps({"id": "chatcmpl-r1", "choices": [{"delta": {"content": t}}]}) + "\n\n"


def words(n, gap=.006):
    for i in range(n):
        yield text(f"word{i} " + ("\n\n" if i % 12 == 11 else ""))
        yield gap


def _wav(secs=.2):
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\1" * int(16000 * secs))
    return f.getvalue()


class Web:
    """The web server and the agent behind it, made up. ``chat(body)`` yields frames and pauses in seconds. ``cuts``: for each new
    connection to a reply, (after so many frames, "cut" or "silent"). ``over``: "METHOD /path" -> f(handler)."""

    def __init__(self):
        self.sessions, self.tasks, self.over, self.log, self.cuts, self.n = {}, {}, {}, [], [], 0
        self.chat, self.ends = lambda body: iter([text("Yes."), DONE]), False
        web = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def raw(self, data, kind, status=200):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def js(self, body, status=200):
                self.raw(json.dumps(body).encode(), "application/json", status)

            def do_GET(self):
                try:
                    web.answer(self)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            do_POST = do_DELETE = do_GET

        class Server(ThreadingHTTPServer):
            daemon_threads, request_queue_size = True, 64

            def handle_error(self, *a):
                pass
        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://localhost:{self.server.server_port}/dash"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def asked(self, path):
        return [json.loads(b) if b else {} for _, p, b in self.log if p == path]

    def stream(self, h, task, tid):
        cut = self.cuts.pop(0) if self.cuts else None
        h.send_response(200)
        for k, v in (("Content-Type", "text/event-stream"), ("X-Task-ID", tid), ("Connection", "close")):
            h.send_header(k, v)
        h.end_headers()
        i = 0
        while not self.ends:
            while i < len(task["buf"]):
                if cut and i >= cut[0]:
                    while cut[1] == "silent" and not self.ends:
                        time.sleep(.05)
                    return
                h.wfile.write(task["buf"][i].encode())
                h.wfile.flush()
                i += 1
            if task["done"]:
                return
            time.sleep(.004)

    def work(self, body, task):
        said = ""
        for x in self.chat(body):
            if task["cancelled"] or self.ends:
                break
            if not isinstance(x, str):
                time.sleep(x)
                continue
            task["buf"].append(x)
            if x != DONE:
                said += (json.loads(x[6:]).get("choices") or [{"delta": {}}])[0]["delta"].get("content", "")
        if task["cancelled"]:
            task["buf"].append('data: {"ghost":{"stopped":true}}\n\n' + DONE)
        else:
            self.sessions[body["session_id"]] = body["messages"] + [{"role": "assistant", "content": said}]
        task["done"] = True

    def answer(self, h):
        path = h.path.split("?")[0]
        n = int(h.headers.get("Content-Length") or 0)
        body = h.rfile.read(n) if n else b""
        if path.startswith("/api/"):
            self.log.append((h.command, h.path if path == "/api/sessions" else path, body if body[:1] == b"{" else b""))
        special = self.over.get(f"{h.command} {path}") or self.over.get(f"{h.command} *" if path.startswith("/api/") else "")
        if special and special(h) is not False:
            return None
        if path == "/dash":
            return h.raw((STATIC / "dash" / "index.html").read_bytes().replace(b"</title>", b'</title><script>window.GHOST_API_KEY="an-invented-key"</script>', 1), "text/html")
        if path == "/static/dash/stage.js":
            return h.raw(STAGE.encode(), "text/javascript")
        if path.startswith("/static/"):
            f = STATIC / path[8:]
            if not f.is_file():
                return h.js({}, 404)
            return h.raw(_page_file(f), KINDS.get(f.suffix, "application/octet-stream"))
        if path == "/api/sessions":
            limit = int((re.search(r"limit=(\d+)", h.path) or [0, 50])[1])          # as the agent: 50 unless told, 200 at most
            rows = [{"id": k, "title": str(v[0]["content"])[:60], "updated_at": 1e9 - i, "message_count": len(v)} for i, (k, v) in enumerate(self.sessions.items())]
            return h.js({"enabled": True, "sessions": rows[:min(limit, 200)]})
        if path.startswith("/api/sessions/"):
            sid = path.rsplit("/", 1)[1]
            if h.command == "DELETE":
                return h.js({}, 200 if self.sessions.pop(sid, None) else 404)
            return h.js({"messages": self.sessions[sid]}) if sid in self.sessions else h.js({}, 404)
        if path == "/api/health":
            return h.js({"model_profile": {"server_model": "made-up"}})
        if path == "/api/notifications/pending":
            return h.js({"enabled": True, "records": [], "watermark": 1})
        if path == "/api/tts":
            return h.raw(_wav(), "audio/wav")
        if path == "/api/turn/inbox":
            return h.js({"path": "queue"})
        if path == "/api/turn/inbox/leftovers":
            return h.js({"messages": []})
        if path == "/api/chat":
            self.n += 1
            tid, sent = f"t{self.n}", json.loads(body)
            task = self.tasks[tid] = {"buf": [], "done": False, "cancelled": False}
            threading.Thread(target=self.work, args=(sent, task), daemon=True).start()
            return self.stream(h, task, tid)
        m = re.fullmatch(r"/api/chat/(?:task/)?(resume/|ack/|cancel/)?([^/]+)(/state)?", path)
        if m:
            task, op = self.tasks.get(m[2]), (m[1] or m[3]).strip("/")
            if op == "state":
                return h.js({"exists": bool(task), "done": bool(task and task["done"]), "cancelled": bool(task and task["cancelled"]), "error": None})
            if not task:
                return h.js({"error": "gone"}, 404)
            if op == "resume":
                return self.stream(h, task, m[2])
            if op == "cancel":
                task["cancelled"] = True
                return h.js({"agent": {"cancelled": True}})
            return h.js({"ok": True})
        return h.js({"detail": "none"}, 404)


@pytest.fixture
def web():
    w = Web()
    yield w
    w.ends = True
    w.server.shutdown()
    w.server.server_close()


@pytest.fixture
def opened(web, browser):  # noqa: F811
    made = []

    def make(before="", **options):
        ctx = browser.new_context(**{"viewport": {"width": 1000, "height": 760}, "service_workers": "block", **options})
        pg = ctx.new_page()
        pg.set_default_timeout(15000)
        pg.bad = []
        pg.on("pageerror", lambda e: pg.bad.append(str(e)))
        if before:
            pg.add_init_script(before)
        pg.goto(web.url)
        ready(pg)
        made.append((ctx, pg))
        return pg
    yield make
    for ctx, pg in made:
        ctx.close()
        assert not pg.bad, pg.bad[0][:400]


def ready(pg):
    pg.wait_for_function("window.__ready && !document.querySelector('#new').disabled")


def ask(pg, t="Go on"):
    n = pg.locator(".msg.user").count()
    pg.fill("#ask", t)
    pg.keyboard.press("Enter")
    pg.wait_for_function("n => document.querySelectorAll('.msg.user').length > n", arg=n)      # not the Stop button: a short answer is over before one looks


def idle(pg):
    pg.wait_for_function("document.querySelector('#go').title !== 'Stop' && !document.querySelector('#new').disabled")


AT = "Math.round(document.querySelector('#log').scrollTop)"
REST = "(l => Math.round(l.scrollHeight - l.clientHeight - l.scrollTop))(document.querySelector('#log'))"


def grown(pg, px=500):
    pg.wait_for_function("px => { const l = document.querySelector('#log'); return l.scrollHeight > l.clientHeight + px; }", arg=px)


# ---------- 1: the page stays where one reads, and follows at the end ----------

def _wheel(pg, dy):
    pg.mouse.move(500, 300)
    pg.mouse.wheel(0, dy)


def _finger(pg, dy):
    pg.context.new_cdp_session(pg).send("Input.synthesizeScrollGesture", {"x": 190, "y": 330, "yDistance": -dy, "gestureSourceType": "touch", "speed": 1200, "preventFling": True})


def _keys(pg, dy):
    pg.evaluate("(() => { const l = document.querySelector('#log'); l.tabIndex = 0; l.focus({preventScroll: true}); })()")
    pg.keyboard.press("PageUp" if dy < -100 else "ArrowUp" if dy < 0 else "End")


PHONE = {"viewport": {"width": 393, "height": 695}, "has_touch": True, "is_mobile": True}


@pytest.mark.parametrize("move,how", [(_wheel, {}), (_keys, {}), (_finger, PHONE)], ids=["wheel", "keys", "finger"])
@pytest.mark.parametrize("sides", [False, True], ids=["one column", "beside the cloud"])
def test_the_page_stays_where_one_reads_and_follows_again_at_the_end(web, opened, move, how, sides):
    """Fails where the end of a reply moves somebody who reads its beginning to its last line, or where the page stops following."""
    if sides and how:
        pytest.skip("a phone has one column")
    web.chat = lambda body: words(520, .008)
    pg = opened(**how)
    if sides:
        pg.evaluate("window.__sides()")
    ask(pg)
    grown(pg)
    assert pg.evaluate(REST) < 60, "at the end it follows"
    move(pg, -300)
    pg.wait_for_timeout(400)                                    # a key scrolls smoothly
    here = pg.evaluate(AT)
    assert pg.evaluate(REST) > 60
    pg.wait_for_timeout(500)
    assert pg.evaluate(AT) == here and pg.get_attribute("#go", "title") == "Stop", "while it is written"
    idle(pg)
    pg.wait_for_timeout(150)
    assert pg.evaluate(AT) == here, "and when it ends"
    move(pg, 90000)
    pg.wait_for_function(f"{REST} < 2")
    web.chat = lambda body: words(200)
    ask(pg, "More")
    pg.wait_for_function("document.querySelectorAll('.msg.bot').length === 2 && document.querySelectorAll('.msg.bot')[1].textContent.includes('word150')")
    assert pg.evaluate(REST) < 60, "a message of one's own takes the page to the end again"
    idle(pg)


def test_one_small_step_up_is_enough(web, opened):
    """Fails where a step up shorter than 60 px is taken back at the next words."""
    web.chat = lambda body: words(500)
    pg = opened()
    ask(pg)
    grown(pg)
    _wheel(pg, -25)
    pg.wait_for_timeout(120)
    here = pg.evaluate(AT)
    pg.wait_for_timeout(500)
    assert pg.evaluate(AT) == here
    _wheel(pg, 90000)
    pg.wait_for_timeout(500)
    assert pg.get_attribute("#go", "title") == "Stop" and pg.evaluate(REST) < 60, "back at the end it follows"


def test_coming_back_near_the_end_is_enough(web, opened):
    """Fails where one must hit the very last pixel before the page follows again."""
    def chat(body):
        yield from words(240, .001)
        yield 2.5
        yield from words(120, .001)
        yield DONE
    web.chat = chat
    pg = opened()
    ask(pg)
    pg.wait_for_function("document.querySelector('.say')?.textContent.includes('word239')")
    pg.wait_for_timeout(200)
    _wheel(pg, -300)
    pg.wait_for_timeout(150)
    _wheel(pg, 270)
    pg.wait_for_timeout(150)
    assert 2 < pg.evaluate(REST) < 60
    idle(pg)
    pg.wait_for_timeout(150)
    assert pg.evaluate(REST) < 2


def _history(n=16):
    return [m for i in range(n) for m in ({"role": "user", "content": f"Question {i}"}, {"role": "assistant", "content": "An answer of some length. " * 60})]


def _open_first(pg, n):
    pg.click("#tab")
    pg.wait_for_selector("#slist .open")
    pg.wait_for_timeout(200)
    pg.locator("#slist .open").first.click()
    pg.wait_for_function("n => document.querySelectorAll('#log .msg').length === n", arg=n)
    ready(pg)


def test_what_happens_by_itself_moves_nobody(web, opened):
    """Fails where the first words of an answer, a message of the page, or a waiting message that goes out by itself takes the reader to the end."""
    web.sessions["s"] = _history()
    web.chat = lambda body: iter([.9, text("It begins."), 1.0, DONE])
    pg = opened()
    _open_first(pg, 32)
    ask(pg, "First")
    pg.fill("#ask", "Second")
    pg.keyboard.press("Enter")
    pg.wait_for_selector("#queue .q")
    _wheel(pg, -3000)
    pg.wait_for_timeout(300)
    here = pg.evaluate(AT)
    pg.wait_for_function("document.querySelector('#log').textContent.includes('It begins.')")
    pg.wait_for_timeout(100)
    assert pg.evaluate(AT) == here
    pg.wait_for_function("document.querySelectorAll('.msg.user').length === 18")
    pg.wait_for_timeout(200)
    assert pg.evaluate(AT) == here and web.n == 2
    web.over["POST /api/chat/cancel/t2"] = lambda h: h.js({"detail": "no"}, 502)
    pg.click("#go")
    pg.wait_for_function("document.querySelector('#log').textContent.includes('Stop did not reach the agent')")
    assert pg.evaluate(AT) == here
    assert "Stop did not reach the agent" in pg.inner_text("#note"), "said where it can be seen"


def test_the_place_is_kept_when_charts_appear_above_it(web, opened):
    """Fails where a table above the place being read gets its chart at the end of the reply and pushes the text away."""
    table = "| Day | Rain |\n|---|---|\n| Mon | 3 |\n| Tue | 5 |\n| Wed | 4 |\n\n"
    web.chat = lambda body: iter([text(table + "\n\n".join(f"Paragraph {i}. " + "Some words. " * 30 for i in range(30)) + "\n\n"), 1.5, text("End."), DONE])
    pg = opened()
    ask(pg)
    grown(pg)
    pg.evaluate("document.querySelector('#log').scrollTop = 900")
    pg.wait_for_timeout(100)
    find = "(() => { const top = document.querySelector('#log').getBoundingClientRect().top, p = [...document.querySelectorAll('.say p')].find(e => e.getBoundingClientRect().bottom > top); return [p.textContent.slice(0, 14), Math.round(p.getBoundingClientRect().top - top)]; })()"
    was = pg.evaluate(find)
    idle(pg)
    pg.wait_for_selector(".chart svg", state="attached")
    pg.wait_for_timeout(200)
    now = pg.evaluate(find)
    assert now[0] == was[0] and abs(now[1] - was[1]) <= 2, (was, now)


def test_a_conversation_put_away_stays_away_and_comes_back_where_it_was(web, opened):
    """Fails where the end of a reply brings the text back over the cloud, or bringing it back loses the place."""
    web.chat = lambda body: words(300)
    pg = opened()
    ask(pg)
    grown(pg, 200)
    pg.wait_for_timeout(900)
    _wheel(pg, -90)
    pg.wait_for_timeout(150)
    here = pg.evaluate(AT)
    pg.click("#more")
    idle(pg)
    assert not pg.evaluate("document.body.classList.contains('reading')")
    pg.click("#more")
    pg.wait_for_timeout(900)
    assert pg.evaluate("document.body.classList.contains('reading')") and pg.evaluate(AT) == here

    def refuse(h):
        time.sleep(1.2)
        h.js({"detail": "Too many."}, 413)
    web.over["POST /api/chat"] = refuse
    ask(pg, "Again")
    if pg.evaluate("document.body.classList.contains('reading')"):
        pg.click("#more")
    assert not pg.evaluate("document.body.classList.contains('reading')") and pg.locator(".again").count() == 0
    pg.wait_for_selector(".again", state="attached")
    pg.wait_for_function("document.body.classList.contains('reading')")                 # what failed without an answer is shown


# ---------- 3: a reply being written can be used ----------

def test_a_reply_that_is_still_written_can_be_clicked_selected_and_scrolled(web, opened):
    """Fails where every few words draw the whole reply again: the link under the pointer, the selection and the code's place are gone."""
    def chat(body):
        yield text("See [the guide](https://example.org/guide) first.\n\n```\n" + "x" * 400 + "\n```\n\n<details><summary>More</summary>inside</details>\n\nThe paragraph that grows: ")
        for i in range(600):
            yield text(f"w{i} ")
            yield .008
        yield DONE
    web.chat = chat
    pg = opened()
    pg.evaluate("window.__c = 0; addEventListener('click', e => { if (e.target.closest?.('a')) { e.preventDefault(); window.__c++; } }, true)")
    ask(pg)
    pg.wait_for_selector(".say a")
    grown(pg, 40)
    _wheel(pg, -3000)
    pg.wait_for_timeout(200)
    pg.evaluate("document.querySelector('.say pre').scrollLeft = 300; document.querySelector('.say details').open = true")
    b = pg.locator(".say a").bounding_box()
    for _ in range(5):
        pg.mouse.move(b["x"] + 20, b["y"] + 8)
        pg.mouse.down()
        pg.wait_for_timeout(120)
        pg.mouse.up()
    pg.evaluate("(() => { const t = [...document.querySelectorAll('.say p')].at(-1).firstChild, r = document.createRange(); r.setStart(t, 4); r.setEnd(t, 24); getSelection().removeAllRanges(); getSelection().addRange(r); })()")
    long = pg.evaluate("document.querySelector('.say').textContent.length")
    pg.wait_for_timeout(400)
    assert pg.evaluate("document.querySelector('.say').textContent.length") > long, "it goes on being written beside a selection"
    assert pg.evaluate("[window.__c, document.querySelector('.say pre').scrollLeft, document.querySelector('.say details').open, String(getSelection())]") == [5, 300, True, "paragraph that grows"]
    idle(pg)
    assert "w599" in pg.inner_text(".say") and pg.evaluate("String(getSelection())") == "paragraph that grows", "nothing is held back at the end"


def test_a_lost_release_of_the_pointer_holds_nothing_up(web, opened):
    """Fails where the page waits with drawing until a pointer goes up that never does."""
    web.chat = lambda body: iter([text("![p](/api/download/a.png)\n\nOne. "), .8, text("Two. "), 2.5, DONE])
    web.over["GET /api/download/a.png"] = lambda h: h.raw((STATIC / "icons" / "ghost-180.png").read_bytes(), "image/png")
    pg = opened()
    ask(pg)
    pg.wait_for_selector(".say .made img[src]")
    pg.evaluate("document.querySelector('.made').dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0}))")
    pg.wait_for_function("document.querySelector('.say').textContent.includes('Two.')", timeout=2200)
    assert pg.get_attribute("#go", "title") == "Stop"
    pg.keyboard.press("Escape")
    pg.click("#go")


DOCS = [
    "Intro *with* **marks** and `code`.\n\n- one\n- two\n  - deep **b**\n  - deeper\n- three\n\n1. a\n2. b\n\nEnd [l](https://example.org) x",
    "Title\n=====\n\ntext\n\nSub\n---\n\n> quote\n> more\n\n---\n\n| a | b |\n|---|---|\n| 1 | a cell that is long enough to be one |\n| 2 | y |\n| 3 | z |\n\nafter\n\n| a | b |\n|---|---|\n| 1 | 5 |\n| 2 | 6 |\n",
    "```python\nprint('<b>')\n\nfor x in y: pass\n```\n\nThen ~~~ and\n\n~~~\nraw\n~~~\n\n```csv\nDay,Rain\nMon,3\nTue,4\n```\n\nlast *",
    "A ![p](/api/download/a.png) b\n\n![p](/api/download/a.png)\n\n- ![q](/api/download/b.png) in a list\n- [ ] open\n- [x] done\n\n<details><summary>S</summary>\n\ninner **x**\n\n</details>\n\nfin",
    "a_b_c **bold _both_** & &amp; <b>raw</b> <i>it</i> <kbd>K</kbd>\nline two  \nbroken\n\n* star\n\n    indented\n\nx<sub>2</sub> <https://example.org/a> [ref][1]\n\n[1]: https://example.org/r\n",
]


@pytest.mark.parametrize("n", range(len(DOCS)))
@pytest.mark.parametrize("size", [1, 7])
def test_a_reply_in_pieces_ends_as_the_same_page_as_one_drawn_at_once(web, opened, n, size):
    """Fails where drawing only what changed leaves something of an earlier state behind, or a picture or chart twice."""
    doc = DOCS[n]

    def chat(body):
        for i in range(0, len(doc), size):
            yield text(doc[i:i + size])
            yield .02 * size ** .5
        yield DONE
    web.chat = chat
    web.over["GET /api/download/a.png"] = web.over["GET /api/download/b.png"] = lambda h: h.raw((STATIC / "icons" / "ghost-180.png").read_bytes(), "image/png")
    pg = opened()
    ask(pg)
    idle(pg)
    look = r"document.querySelector('.say').innerHTML.replace(/blob:[^\"]+/g, 'B').replace(/(id|clip-path|url)=?\"?\(?#?[\w-]*c\d+[^\"]*\"?/g, '')"
    pg.wait_for_timeout(300)
    pieces = pg.evaluate(look)
    pg.reload()
    ready(pg)
    pg.wait_for_selector(".msg.bot .say")
    pg.wait_for_timeout(300)
    assert pieces == pg.evaluate(look)


def test_an_address_that_became_one_of_ours_is_not_opened_in_a_new_tab(web, opened):
    """Fails where what an earlier state of the text set stays: half of the address of a file here is a link to somewhere else."""
    link = web.url.replace("/dash", "/api/download/a.png")

    def chat(body):
        for c in link + " is it":
            yield text(c)
            yield .02
        yield DONE
    web.chat = chat
    pg = opened()
    ask(pg)
    pg.wait_for_selector(".say a[target]", state="attached")
    idle(pg)
    assert pg.get_attribute(".say a", "href") == link and pg.get_attribute(".say a", "target") is None


def test_a_reply_cannot_restyle_the_page(web, opened):
    """Fails where a raw <style> in a reply hides the message box and fetches its picture."""
    web.chat = lambda body: iter([text("Use:\n\n<style>#composer{display:none} #log{background:url(/api/leak)}</style>\n\nDone."), DONE])
    pg = opened()
    ask(pg)
    pg.wait_for_function("document.querySelector('.say').textContent.includes('Done.')")
    pg.wait_for_timeout(200)
    assert pg.is_visible("#composer") and not web.asked("/api/leak") and pg.locator(".say style").count() == 0


# ---------- 2: all sessions ----------

def test_an_older_conversation_is_found_and_clear_all_is_all(web, opened):
    """Fails where the list has the newest 50 only: a search says there is none, and Clear all leaves the rest."""
    for i in range(200):
        web.sessions[f"c{i}"] = [{"role": "user", "content": "Holiday in Kos" if i == 180 else f"Talk {i}"}, {"role": "assistant", "content": "ok"}]
    pg = opened(**PHONE)
    pg.context.new_cdp_session(pg).send("Emulation.setCPUThrottlingRate", {"rate": 6})
    pg.evaluate("window.__long = []; new PerformanceObserver(l => { for (const e of l.getEntries()) window.__long.push(e.duration); }).observe({entryTypes: ['longtask']})")
    pg.click("#tab")
    pg.wait_for_function("document.querySelectorAll('#slist .open').length === 200")
    pg.fill("#sfind", "kos")
    pg.wait_for_function("document.querySelectorAll('#slist .open').length === 1")
    assert pg.inner_text("#snote") == ""
    pg.fill("#sfind", "")
    pg.wait_for_function("document.querySelectorAll('#slist .open').length === 200")
    assert max(pg.evaluate("window.__long") or [0]) < 400, "a phone, six times slower than this computer"

    def slip(h):                                                # one more is stored while they are deleted
        web.sessions["late"] = [{"role": "user", "content": "Started meanwhile"}, {"role": "assistant", "content": "ok"}]
        return False
    web.over["DELETE /api/sessions/c199"] = slip
    pg.click("#wipe")
    pg.click("#wipe")
    pg.wait_for_function("!document.querySelector('#new').disabled && document.querySelectorAll('#slist .open').length === 1", timeout=30000)
    assert list(web.sessions) == ["late"] and "200 were deleted" in pg.inner_text("#snote")


# ---------- 4, 5: the voice ----------

def test_the_speaker_switched_on_while_ghost_thinks_reads_that_reply(web, opened):
    """Fails where the button says that replies are spoken and the one being waited for is not."""
    web.chat = lambda body: iter([.7, text("Hello there. All is fine."), DONE])
    pg = opened()
    ask(pg)
    pg.click("#snd")
    pg.wait_for_function("document.querySelector('#log').textContent.includes('All is fine')")
    pg.wait_for_function("document.querySelector('#go').title === 'Send'")
    pg.wait_for_timeout(300)
    assert [b["text"] for b in web.asked("/api/tts")]


INTERRUPTED = """(() => { const A = window.AudioContext; window.AudioContext = class extends A { constructor(...a) { super(...a); window.__x = this; this.gone = false; }
  get state() { return this.gone ? 'interrupted' : super.state; } resume() { if (window.__stuck) return Promise.reject(new Error('not now')); this.gone = false; return super.resume(); }
  cut() { this.gone = true; return super.suspend(); } }; })()"""


@pytest.mark.parametrize("back", ["the next reply", "in view again", "a touch"])
def test_the_voice_comes_back_after_an_iphone_cut_it(web, opened, back):
    """Fails where only a 'suspended' sound is resumed: after a lock or a call an iPhone says 'interrupted', and the reading never ends."""
    web.chat = lambda body: iter([text("Hello there."), DONE])
    web.over["POST /api/tts"] = lambda h: h.raw(_wav(2), "audio/wav")
    pg = opened(INTERRUPTED)
    pg.click("#snd")
    if back != "the next reply":
        pg.fill("#ask", "One")
        pg.keyboard.press("Enter")
        pg.wait_for_function("document.querySelector('#go').title === 'Stop speaking'")
        pg.wait_for_timeout(700)                                # the clip is being played
        pg.evaluate("window.__x.cut()")
        pg.wait_for_timeout(2500)
        assert pg.get_attribute("#go", "title") == "Stop speaking", "it hangs"
        if back == "a touch":
            pg.evaluate("window.__stuck = true; document.dispatchEvent(new Event('visibilitychange')); window.__stuck = false")
            pg.mouse.click(700, 5)
        else:
            pg.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    else:
        ask(pg, "One")
        pg.wait_for_function("document.querySelector('#go').title === 'Send'")
        pg.evaluate("window.__x.cut()")
        ask(pg, "Two")
    pg.wait_for_function("document.querySelector('#go').title === 'Send'", timeout=6000)


# ---------- 7: a dead connection ----------

def test_a_connection_that_went_silent_is_read_again(web, opened):
    """Fails where a connection that died without being closed is waited for without end."""
    web.chat = lambda body: words(60, .002)
    web.cuts = [(20, "silent"), None]
    pg = opened()
    pg.clock.install()
    ask(pg)
    pg.wait_for_function("document.querySelector('.say').textContent.includes('word5')")
    pg.clock.run_for(30000)
    assert not [1 for _, p, _ in web.log if "resume" in p], "two pings may be late"
    pg.clock.run_for(20000)
    for _ in range(40):
        pg.clock.run_for(500)
        pg.wait_for_timeout(20)
        if pg.get_attribute("#go", "title") == "Send":
            break
    assert pg.inner_text(".say").split() == [f"word{i}" for i in range(60)]


def test_stop_ends_a_request_the_web_server_never_answered(web, opened):
    """Fails where Stop before the first sign of the web server waits for that sign for ever."""
    web.over["POST /api/chat"] = lambda h: time.sleep(9)
    pg = opened()
    pg.fill("#ask", "Hello")
    pg.keyboard.press("Enter")
    pg.wait_for_function("document.querySelector('#go').title === 'Stop'")
    pg.click("#go")
    pg.wait_for_function("document.querySelector('#go').title === 'Send'", timeout=7500)
    assert "Stopped." in pg.inner_text("#log")


# ---------- 8, the vanished question, unsent text ----------

def test_a_conversation_that_could_not_be_loaded_is_tried_again(web, opened):
    """Fails where a page opened while the agent starts shows an empty conversation until it is reloaded."""
    web.chat = lambda body: iter([text("The answer."), DONE])
    pg = opened()
    ask(pg, "Where is it?")
    idle(pg)
    sid = list(web.sessions)[0]
    web.over[f"GET /api/sessions/{sid}"] = lambda h: h.js({"detail": "The agent is starting"}, 503)
    pg.reload()
    ready(pg)
    pg.wait_for_function("document.querySelector('#note').textContent.includes('keeps trying')")
    assert pg.locator(".msg").count() == 0
    web.over.clear()
    pg.wait_for_function("document.querySelector('#log').textContent.includes('The answer.')", timeout=9000)
    assert pg.locator(".msg").count() == 2


@pytest.mark.parametrize("before", [0, 1])
def test_a_question_nobody_has_any_more_waits_for_a_click(web, opened, before):
    """Fails where the web server forgot a request the agent never stored, and a reload drops the question without a word."""
    pg = opened()
    for _ in range(before):                                     # the same words were asked and answered before: that is not this question
        ask(pg, "What is new?")
        idle(pg)
    web.chat = lambda body: iter([60, DONE])
    ask(pg, "What is new?")
    pg.wait_for_timeout(200)
    web.tasks.clear()
    pg.reload()
    ready(pg)
    pg.wait_for_selector("#queue .q")
    assert pg.inner_text("#queue b") == "What is new?" and pg.locator(".msg").count() == 2 * before
    pg.reload()
    ready(pg)
    pg.wait_for_selector("#queue .q")
    assert pg.locator("#queue .q").count() == 1, "once"
    web.chat = lambda body: iter([text("Nothing."), DONE])
    pg.click("#queue button:has-text('Send')")
    pg.wait_for_function("document.querySelector('#log').textContent.includes('Nothing.')")
    idle(pg)
    assert pg.is_hidden("#queue")


@pytest.mark.parametrize("stored", [True, False], ids=["answered", "stopped"])
def test_a_question_that_is_there_or_was_stopped_does_not_come_back(web, opened, stored):
    """Fails where every forgotten request puts its question over the message box."""
    web.chat = lambda body: iter([1, text("Later."), DONE])
    pg = opened()
    ask(pg, "Slow one")
    pg.wait_for_timeout(100)
    flight = pg.evaluate("sessionStorage.getItem('ghost_dash_inflight')")
    if stored:
        idle(pg)
        web.tasks.clear()
    else:
        web.tasks["t1"]["cancelled"] = True
        pg.wait_for_timeout(1300)
        web.sessions.clear()
    pg.evaluate("f => sessionStorage.setItem('ghost_dash_inflight', f)", flight)
    pg.reload()
    ready(pg)
    pg.wait_for_timeout(300)
    assert pg.is_hidden("#queue")


def test_unsent_text_survives_a_reload_and_is_gone_once_sent(web, opened):
    """Fails where a phone drops the page in the background and the half-written message with it."""
    pg = opened()
    pg.fill("#ask", "A long\nmessage")
    pg.reload()
    ready(pg)
    assert pg.input_value("#ask") == "A long\nmessage"
    pg.keyboard.press("Escape")
    pg.focus("#ask")
    pg.keyboard.press("Enter")
    pg.wait_for_function("document.querySelector('.msg.bot')")
    idle(pg)
    pg.reload()
    ready(pg)
    assert pg.input_value("#ask") == "" and pg.locator(".msg.user").count() == 1
    pg.fill("#ask", "x")
    pg.fill("#ask", "")
    pg.reload()
    ready(pg)
    assert pg.input_value("#ask") == ""


def test_unsent_text_stays_with_its_conversation(web, opened):
    """Fails where text typed in one conversation stands in the box of another one."""
    web.sessions["a"], web.sessions["b"] = _history(1), _history(2)
    pg = opened()
    _open_first(pg, 2)
    pg.fill("#ask", "For the first")
    pg.click("#tab")
    pg.wait_for_selector("#slist [data-id=b].open")
    pg.wait_for_timeout(200)
    pg.click("#slist [data-id=b].open")
    pg.wait_for_function("document.querySelectorAll('#log .msg').length === 4")
    ready(pg)
    assert pg.input_value("#ask") == ""
    pg.reload()
    ready(pg)
    assert pg.input_value("#ask") == ""
    _open_first(pg, 2)
    assert pg.input_value("#ask") == "For the first"
    pg.click("#new")
    assert pg.input_value("#ask") == "For the first", "New chat: the same person goes on with it"
    pg.reload()
    ready(pg)
    assert pg.input_value("#ask") == "For the first"
    _open_first(pg, 2)
    assert pg.input_value("#ask") == "", "it went along"


@pytest.mark.parametrize("first,then", [("owner", "member"), ("member", "owner")])
def test_text_never_goes_from_a_member_to_the_owner_or_back(web, opened, first, then):
    """Fails where what was typed as one of them stands in the other's box; and where it is lost."""
    pg = opened()
    pg.select_option("#who", first)
    pg.fill("#ask", "Only here")
    pg.select_option("#who", then)
    pg.wait_for_function("t => document.body.classList.contains('guest') === (t === 'member')", arg=then)
    assert pg.input_value("#ask") == "" and pg.is_hidden("#queue")
    pg.reload()
    ready(pg)
    assert pg.input_value("#ask") == ""
    pg.click("#tab")
    pg.click("#slist .open:has-text('Only here')")              # the way back
    pg.wait_for_selector("#queue .q")
    assert pg.input_value("#who") == first and pg.inner_text("#queue b") == "Only here"
    ready(pg)
    assert pg.input_value("#ask") == "", "once, not in the box as well"


def test_a_changed_edit_survives_a_reload(web, opened):
    """Fails where the text of an edit is lost, or stands in the box as if it were a new message."""
    pg = opened()
    ask(pg, "First words")
    idle(pg)
    pg.fill("#ask", "my draft")
    pg.hover(".msg.user")
    pg.click(".msg.user [title='Edit and send again']")
    pg.fill("#ask", "Better words")
    pg.reload()
    ready(pg)
    pg.wait_for_selector("#queue .q")
    assert pg.input_value("#ask") == "my draft" and pg.inner_text("#queue b") == "Better words"
    pg.reload()
    ready(pg)
    assert pg.locator("#queue .q").count() == 1


# ---------- 9, 10, alerts ----------

HIDE = "v => { Object.defineProperty(document, 'hidden', {get: () => v, configurable: true}); document.dispatchEvent(new Event('visibilitychange')); }"
# a browser that can get alerts: every subscription has a new address
PUSH = """(() => { const w = window; w.__shown = []; w.__subs = 0; w.__asked = 0; let sub = null;
  w.Notification = class { static permission = '%s'; static async requestPermission() { w.__asked++; return this.permission = 'granted'; } }; w.PushManager = class {};
  const pushManager = { getSubscription: async () => sub, subscribe: async o => { const n = ++w.__subs; return sub = { options: { applicationServerKey: o.applicationServerKey.buffer }, unsubscribe: async () => { sub = null; }, toJSON: () => ({ endpoint: 'https://push.example.org/' + n }) }; } };
  const reg = { pushManager, addEventListener() {}, showNotification: async (t, o) => { if (w.__mute) throw new Error('no'); w.__shown.push(o.tag); } };
  Object.defineProperty(navigator, 'serviceWorker', { value: { ready: Promise.resolve(reg), register: async () => reg, getRegistration: async () => reg, addEventListener() {} } }); })()"""


def _vapid(web, **more):
    web.over["GET /api/push/vapid"] = lambda h: h.js({"enabled": True, "key": "BAAA", **more})


@pytest.mark.parametrize("allowed", ["none", "granted", "granted but failing"])
def test_a_reply_nobody_saw_is_not_said_to_have_arrived(web, opened, allowed):
    """Fails where a page out of sight takes the reply, tells nobody, and keeps the server from telling the phone."""
    web.chat = lambda body: iter([.6, text("Ready."), DONE])
    _vapid(web)
    web.over["POST /api/push/subscribe"] = lambda h: h.js({"ok": True})
    pg = opened("" if allowed == "none" else PUSH % "granted")
    pg.evaluate("window.__mute = %s" % ("true" if "failing" in allowed else "false"))
    ask(pg)
    pg.evaluate(HIDE, True)
    pg.wait_for_function("document.querySelector('.msg.bot .acts')")
    pg.wait_for_timeout(300)
    acks = [p for _, p, _ in web.log if "/ack/" in p and p.startswith("/api/chat")]
    if allowed == "granted":
        assert acks == ["/api/chat/ack/t1"] and pg.evaluate("window.__shown") == ["ghost-reply"]
        return
    assert acks == []
    pg.evaluate(HIDE, False)
    pg.wait_for_timeout(200)
    assert [p for _, p, _ in web.log if p.startswith("/api/chat/ack/")] == ["/api/chat/ack/t1"], "seen now"


def test_a_wrong_key_is_not_an_agent_that_is_away(web, opened):
    """Fails where a key that was changed on the server reads as "Agent offline"."""
    pg = opened()
    refuse = {f"{m} *": (lambda h: h.js({"detail": "Unauthorized"}, 401)) for m in ("GET", "POST")}
    web.over.update(refuse)
    pg.evaluate(HIDE, False)
    pg.wait_for_selector("#key-needed")
    pg.wait_for_timeout(5600)
    assert "?key=" in pg.inner_text("#key-needed") and "offline" not in pg.inner_text("body") and pg.is_hidden("#state")
    web.over.clear()
    pg.wait_for_function("!document.querySelector('#key-needed')", timeout=9000)
    assert pg.is_visible("#state")


def _row(pg):
    pg.click("#bell")
    pg.wait_for_function("!document.querySelector('#notices .push').textContent.includes('Checking')")
    pg.wait_for_timeout(200)
    return pg.inner_text("#notices .push")


@pytest.mark.parametrize("delivery,status,on", [("ok", 200, True), ("unknown", 200, True), (None, 200, True), ("refused", 200, False), ("ok", 400, False)])
def test_alerts_are_on_only_when_they_are(web, opened, delivery, status, on):
    """Fails where the row reads the browser's permission alone. ``None``: a server that does not know the field yet."""
    _vapid(web, **({"delivery": delivery} if delivery else {}))
    web.over["POST /api/push/subscribe"] = lambda h: h.js({"ok": True} if status == 200 else {"detail": "Malformed push subscription."}, status)
    pg = opened(PUSH % "granted")
    row = _row(pg)
    assert ("Alerts are on" in row) is on and ("do not get through" in row) is not on, row
    assert all("test" not in b for b in web.asked("/api/push/subscribe")), "no test alert at a page's load"


@pytest.mark.parametrize("answers,on,tests", [
    ([{"sent": True}], True, 1),
    ([None], True, 1),                                                                      # an older server
    ([{"sent": False, "reason": "The push service is down.", "stale": False}], False, 1),
    ([{"sent": False, "reason": "Old.", "stale": True}, {"sent": True}], True, 2),
    ([{"sent": False, "reason": "Old.", "stale": True}] * 3, False, 2),
])
def test_turning_alerts_on_sends_one_and_believes_its_result(web, opened, answers, on, tests):
    """Fails where "Alerts are on" follows a click though nothing arrives, or a dead address is tried without end."""
    left = list(answers)
    _vapid(web, delivery="unknown")

    def take(h):
        a = left.pop(0) if left and '"test": true' in json.dumps(web.asked("/api/push/subscribe")[-1]) else None
        h.js({"ok": True, **({"test": a} if a else {})})
    web.over["POST /api/push/subscribe"] = take
    pg = opened(PUSH % "default")
    pg.click("#bell")
    pg.click("#notices .push button")
    pg.wait_for_function("t => document.querySelector('#notices .push').textContent.includes(t)", arg="Alerts are on" if on else "do not get through")
    sent = [b for b in web.asked("/api/push/subscribe") if b.get("test") is True]
    assert len(sent) == tests and len({b["subscription"]["endpoint"] for b in sent}) == tests, "each time a new address"
