"""§5BD: what a browser step sets off is in its result: tabs, questions, files, late pages, refusals; keys, lists,
uploads and frames. The real tool and the real runner with this machine's Chromium, against an invented site."""
import asyncio
import re
import stat
import time

import pytest

from tests import _5bd_web as W
from tests._5bd_web import page

pytest.importorskip("playwright.async_api")

S = "http://shop.example.org"


async def _endless(w):
    w.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/zip\r\nContent-Disposition: attachment; filename=e.zip\r\n"
            b"Connection: close\r\n\r\n")
    while True:
        w.write(b"x" * 262144)
        await w.drain()


async def _picture_that_hangs(w):
    await asyncio.sleep(30)

page("/", """<title>Shop</title><h1>Home page of the shop</h1><a id=blank href=/other target=_blank>tab</a>
<a id=denied href=/denied>members</a> <a id=dl href=/file.csv>csv</a> <a id=conf href=/conf>conf</a>
<a id=page href=/fakepdf>pdf</a> <a id=endless href=/endless>all</a> <a id=late href=# onclick="setTimeout(()=>location='/other',400)">l</a>
<button id=api onclick="fetch('/api').then(()=>location='/other')">f</button>
<button id=del onclick="this.textContent=confirm('Delete order 7?')?'DELETED':'KEPT'">Delete</button>
<button id=again onclick="while(confirm('Again?'));this.textContent='STOPPED'">x</button>
<button id=ask onclick="this.textContent='hello '+prompt('Your name?')">n</button>
<iframe name=pay src=/frame width=400 height=200></iframe>
<select id=sel onchange="document.title='chose '+this.value"><option value=a>Small<option value=b>Large</select>
<form action=/results><input id=q name=q></form><form method=post action=/order><button id=order>Order</button></form>
<input type=file id=up onchange="document.title='got '+this.files[0].name">
<a id=gone href=http://nowhere.invalid/>gone</a>""")
page("/other", "<title>Other</title>text of the other page")
page("/api", "{}", ctype="application/json", delay=0.8)
page("/denied", "<title>403 Forbidden</title><h1>403 Forbidden</h1>nginx", status=403)
page("/order", "<title>Error</title>your order was NOT saved", status=500)
page("/file.csv", "a,b\n1,2\n", ctype="text/csv", headers={"Content-Disposition": "attachment; filename=orders.csv"})
page("/conf", "import os\n", ctype="text/plain", headers={"Content-Disposition": "attachment; filename=conftest.py"})
page("/fakepdf", "<!doctype html><html>please sign in</html>", ctype="application/pdf",
     headers={"Content-Disposition": "attachment; filename=bill.pdf"})
page("/endless", stream=_endless)
page("/frame", "<body>PRICE IN FRAME 42 EUR <button id=b onclick=\"this.textContent='PAID'\">Pay</button>")
page("/results", "<title>Results</title>search results")
page("/loud", "<title>Loud</title>news<script>confirm('Allow all?');setInterval(()=>confirm('Buy now?'),150);"
     "setTimeout(()=>window.open('/other'),200)</script><button id=b>b</button>")
page("/asks", "<title>A</title>q<script>document.title='answer '+confirm('Sure?')</script>")
page("/to-asks", "<a id=c href=/asks>c</a>")
page("/check", "<title>Just a moment...</title>Checking<script>setTimeout(()=>location='/other',1200)</script>")
page("/hanging", "<title>Article</title>the whole article<img src=/never>")
page("/never", stream=_picture_that_hangs)
page("/window", "<title>W</title><button id=o onclick=\"window.open('/closer')\">o</button><button id=n "
     "onclick=\"document.title='back here'\">n</button>")
page("/closer", "<title>Sign in</title><button id=x onclick='window.close()'>x</button>")
page("/late-text", "<title>Late</title><div id=a></div><script>setTimeout(()=>{a.textContent='3 days'},1500)</script>")
page("/long", "<title>Long</title><pre>" + "\n".join(f"TOTAL: row {i:05d}" for i in range(9000)) + "</pre>")


@pytest.fixture(scope="module")
def net():
    if not W.have_chromium():
        pytest.skip("no Chromium here")
    with W.Net() as n:
        yield n


@pytest.fixture
def web(net, tmp_path, monkeypatch):
    import ghost_agent.sandbox.egress_gate as eg
    from ghost_agent.tools import host_memo as HM
    from ghost_agent.tools.browser import tool_browser
    monkeypatch.setattr(eg, "network_refusal", lambda m: None)
    for d in (HM._HOST_FAILS, HM._LOADED, HM._REFUSED_SINCE):
        d.clear()
    ws = tmp_path / "ws"
    ws.mkdir()
    box = W.Box(ws)

    def call(operation, path=None, **kw):
        kw.setdefault("timeout_ms", 6000)
        if path is not None:
            kw["url"] = path if "://" in path else S + path
        return asyncio.run(tool_browser(operation=operation, sandbox_dir=ws, sandbox_manager=box,
                                        tor_proxy=net.tor, **kw))
    call.ws, call.box = ws, box
    call.steps = lambda path, *steps, **kw: call("interact", path, actions=list(steps), **kw)
    W.HITS.clear()
    return call


def click(sel, **kw):
    return {"action": "click", "selector": sel, **kw}


READ = {"action": "extract_text"}


# ── tabs, late pages ──

def test_a_tab_the_click_opened_is_followed_and_named(web):
    """Fails where the result shows the page before the click and says OK."""
    r = str(web("click", "/", selector="#blank"))
    assert "STATUS: OK" in r and "URL: " + S + "/other" in r and "text of the other page" in r
    assert f"NEW TAB: this opened {S}/other" in r
    r = str(web.steps("/", click("#blank"), READ))
    assert "TEXT: text of the other page" in r and "NEW TAB" in r


def test_a_tab_that_closes_itself_gives_the_page_before_it_back(web):
    """Fails where every step after a sign-in window that closed dies on a closed page."""
    r = str(web.steps("/window", click("#o"), click("#x"), click("#n")))
    assert "3 OK, 0 errors" in r and "THE TAB CLOSED" in r and "FINAL_TITLE: back here" in r


@pytest.mark.parametrize("sel", ["#late", "#api"])
def test_a_page_that_comes_late_is_the_page_that_is_read(web, sel):
    """Fails where a script that leaves the page 400 ms after the click, or after its own request, is missed."""
    assert "text of the other page" in str(web("click", "/", selector=sel))
    assert "TEXT: text of the other page" in str(web.steps("/", click(sel), READ))


def test_what_the_page_does_by_itself_is_named_and_not_followed(web):
    """Fails where a page's own popup takes the browser away, or its own question is answered yes."""
    r = str(web.steps("/loud", {"action": "sleep", "ms": 700}, click("#b"), READ))
    assert f"FINAL_URL: {S}/loud" in r and "TEXT: news" in r
    assert f"THE PAGE OPENED A TAB BY ITSELF: {S}/other" in r
    assert 'THE PAGE ASKED BY ITSELF: "Allow all?" and was answered: no' in r
    assert re.search(r'THE PAGE ASKED BY ITSELF \(\d+ times\): "Buy now\?" and was answered: no', r)
    assert "answered: yes" not in r


# ── questions ──

def test_a_question_after_a_click_is_answered_yes_and_said(web):
    r = str(web("click", "/", selector="#del"))
    assert "DELETED" in r and 'THE PAGE ASKED: "Delete order 7?" and was answered: yes' in r


def test_a_step_can_say_no_and_can_type_an_answer(web):
    r = str(web.steps("/", click("#del", dialog="dismiss"), click("#ask"),
                      {"action": "evaluate", "js": "ask.textContent"}, click("#ask", prompt_text="Elena"), READ))
    assert '"Delete order 7?" and was answered: no' in r and "KEPT" in r
    assert "hello null" in r and "dismissed" in r and "prompt_text" in r
    assert "hello Elena" in r and 'was answered: "Elena"' in r


def test_a_question_that_never_ends_ends(web):
    """Fails where `while (confirm(…))` is answered yes until the time is up."""
    t = time.monotonic()
    r = str(web("click", "/", selector="#again"))
    assert "STOPPED" in r and "(5 times)" in r and time.monotonic() - t < 5


def test_a_page_that_asks_on_load_after_a_click_is_told_no(web):
    r = str(web.steps("/to-asks", click("#c"), READ))
    assert "FINAL_TITLE: answer false" in r and "ASKED BY ITSELF" in r


# ── files ──

def test_a_file_behind_a_click_is_stored_beside_what_is_there(web):
    """Fails where the file is thrown away, replaces an existing one, or stays in the browser's folder."""
    (web.ws / "orders.csv").write_text("mine")
    r = str(web("click", "/", selector="#dl"))
    assert "STATUS: OK" in r and "FILE SAVED: SUCCESS: Downloaded" in r and "orders-2.csv" in r
    assert (web.ws / "orders.csv").read_text() == "mine"
    f = web.ws / "orders-2.csv"
    assert f.read_text() == "a,b\n1,2\n" and stat.S_IMODE(f.stat().st_mode) == 0o644
    left = [p for d in (".downloads", ".arriving") for p in (web.ws / ".browser_profile" / d).iterdir()]
    assert left == []
    from ghost_agent.utils.provenance import outside_file_source
    assert "download" in str(outside_file_source(f))


def test_a_file_from_a_click_passes_the_checks_of_a_download(web):
    """Fails where `conftest.py` lands under its own name, or a sign-in page passes for a PDF."""
    r = web("click", "/", selector="#conf")
    assert (web.ws / "conftest.py.download").exists() and not (web.ws / "conftest.py").exists()
    r = web("click", "/", selector="#page")
    assert "STATUS: PARTIAL" in str(r) and "HTML page" in str(r) and r.status.value == "partial"


def test_an_endless_file_is_stopped_at_the_limit(web):
    """Fails where a link to an endless file fills the disk (3 GB in 4 s) and reads OK."""
    t = time.monotonic()
    r = web("click", "/", selector="#endless", timeout_ms=20000)
    assert "FILE NOT SAVED" in str(r) and "50 MB" in str(r) and r.status.value == "partial"
    assert time.monotonic() - t < 15 and not list(web.ws.glob("e*"))
    assert not list((web.ws / ".browser_profile" / ".arriving").iterdir())


def test_a_dark_web_file_never_lands_in_the_workspace(web, monkeypatch):
    from ghost_agent.tools import quarantine as Q
    monkeypatch.setattr(Q, "is_darkweb_url", lambda u: "example.org" in str(u))
    r = str(web("click", "/", selector="#dl"))
    assert "FILE NOT SAVED" in r and "quarantine" in r and not list(web.ws.glob("*.csv"))
    assert not list((web.ws / ".browser_profile" / ".downloads").iterdir())


# ── refusals ──

@pytest.mark.parametrize("sel,code", [("#denied", 403), ("#order", 500)])
def test_a_step_that_led_to_an_error_page_is_not_ok(web, sel, code):
    """Fails where only a goto is looked at: a form answered 500 "NOT saved" read STATUS: OK, 2 OK."""
    r = web.steps("/", click(sel), READ)
    assert f"STATUS: BLOCKED (HTTP {code}" in str(r) and "may not have been saved" in str(r)
    assert r.status.value == "failed"
    r = web("click", "/", selector=sel)
    assert f"STATUS: BLOCKED (HTTP {code}" in str(r)


def test_one_refused_page_does_not_close_a_site_that_works(web):
    """Fails where a click on one members' page bans the whole site for six hours."""
    web.steps("/", click("#denied"), READ)
    web("click", "/", selector="#denied")
    web("navigate", "/denied")
    assert "Home page of the shop" in str(web("navigate", "/"))


def test_a_next_page_that_does_not_load_is_said(web):
    r = web.steps("/", click("#gone"), READ)
    assert "THE NEXT PAGE DID NOT LOAD: http://nowhere.invalid/" in str(r) and r.status.value == "partial"
    r = web("click", "/", selector="#gone")
    assert "STATUS: PARTIAL" in str(r)


# ── the same page in every operation ──

def test_interact_waits_like_navigate(web):
    """Fails where `goto` waits for the last picture, or takes a check that passes by itself for a refusal."""
    t = time.monotonic()
    r = str(web.steps(None, {"action": "goto", "url": S + "/hanging"}, READ))
    assert "TEXT: the whole article" in r and time.monotonic() - t < 5
    r = str(web.steps(None, {"action": "goto", "url": S + "/check"}, READ, timeout_ms=15000))
    assert "STATUS: OK" in r and "TEXT: text of the other page" in r


# ── keys, lists, uploads, frames ──

def test_a_key_a_list_and_a_frame(web):
    r = str(web.steps("/", {"action": "select", "selector": "#sel", "value": "Large"},
                      {"action": "evaluate", "js": "document.title"}, click("#b", frame="pay"),
                      {**READ, "frame": "iframe"}, {**READ, "frame": "/frame"},
                      {"action": "fill", "selector": "#q", "text": "kos"},
                      {"action": "press", "selector": "#q", "key": "Enter"}, READ))
    assert "8 OK, 0 errors" in r and 'VALUE: "chose b"' in r and r.count("PRICE IN FRAME 42 EUR PAID") == 2
    assert "TEXT: search results" in r and f"FINAL_URL: {S}/results?q=kos" in r


def test_a_wrong_list_value_or_frame_names_what_is_there(web):
    t = time.monotonic()
    r = str(web.steps("/", {"action": "select", "selector": "#sel", "value": "Huge"}, timeout_ms=2000))
    assert "Small; Large" in r
    r = str(web.steps("/", click("#b", frame="nothere"), timeout_ms=1500))
    assert "Frames here: pay" in r and time.monotonic() - t < 12


def test_text_in_a_frame_that_was_not_read_is_named(web):
    """Fails where the price in an iframe is missing from the text without a word."""
    for r in (web("navigate", "/"), web("extract_text", "/"), web.steps("/", READ)):
        assert "PRICE" not in str(r) and re.search(r"embedded frames: pay \(\d+ characters\)", str(r))
    assert "embedded frames" not in str(web("extract_text", "/", selector="h1"))


def test_an_upload_sends_the_workspace_file(web):
    (web.ws / "report.txt").write_text("hello")
    r = str(web.steps("/", {"action": "upload", "selector": "#up", "path": "report.txt"}))
    assert "FINAL_TITLE: got report.txt" in r and "on shop.example.org" in r and "report.txt" in r


# ── text ──

def test_following_next_reads_every_row(web):
    """Fails where the next offset is counted on the quoted text: 832 of 9,000 rows were never shown."""
    text, offset = "", 0
    for _ in range(12):
        r = str(web("extract_text", "/long", offset=offset, max_chars=40000))
        text += re.sub(r"(?m)^> ", "", r.split("--- TEXT ---\n", 1)[1])
        nxt = re.search(r"NEXT: offset=(\d+)", r)
        if not nxt:
            break
        offset = int(nxt[1])
    assert len(set(re.findall(r"row (\d{5})", text))) == 9000


def test_a_page_without_text_yet_says_so(web):
    for r in (web("navigate", "/late-text"), web("extract_text", "/late-text"), web.steps("/late-text", READ)):
        assert "NO TEXT YET" in str(r) and "networkidle" in str(r)
    assert "NO TEXT YET" not in str(web("navigate", "/other"))
    assert "NO TEXT YET" not in str(web("navigate", "/other", nav_text_chars=0))


def test_an_ordinary_click_is_not_slowed_much(web):
    """Fails where every click waits for a page that does not come: two clicks in a row take no settling time."""
    steps = [click("#sel")] * 12 + [{"action": "evaluate", "js": "performance.now()"}]
    r = str(web.steps("/other", {"action": "goto", "url": S + "/"}, *steps, timeout_ms=5000))
    ms = float(re.search(r"VALUE: ([\d.]+)", r)[1])
    assert ms < 12 * 250 + 1500
