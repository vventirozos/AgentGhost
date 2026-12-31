"""§5CB, step 3: the dashboard as the Mac app's two windows (`?view=chat`, `?view=cloud`), and the PDF viewer.
The app itself is played by a list that keeps what the page posts to it."""
import re
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from tests.browser_page import chromium  # noqa: E402,F401
from tests.test_5cb_live import KEY, ask, shown, site, w  # noqa: E402,F401

APP = "window.told=[]; window.webkit={messageHandlers:{ghost:{postMessage:o=>window.told.push(o)}}};"
PDF = b"%PDF-1.4\n1 0 obj<</Type/Catalog>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF"


def window(w, view, app=True, size=(700, 800), **ctx):
    c = w.b.new_context(viewport={"width": size[0], "height": size[1]}, **ctx)
    if app:
        c.add_init_script(APP)
    pg = c.new_page()
    pg.on("pageerror", lambda e: w.errors.append(str(e)))
    w.open_.append(c)
    pg.goto(f"{w.site}/dash?key={KEY}" + (f"&view={view}" if view else ""))
    pg.wait_for_function("window.__ready === true && sessionStorage.getItem('ghost_dash_current')", timeout=40_000)
    pg.wait_for_timeout(250)
    return pg


def sid(pg):
    return pg.evaluate("sessionStorage.getItem('ghost_dash_session')")


def told(pg, key):
    return pg.evaluate("k => window.told.filter(o => k in o).map(o => o[k])", key)


def wait_shown(pg, text):
    pg.wait_for_function("t => document.querySelector('#log').textContent.includes(t)", arg=text, timeout=10_000)


def test_the_chat_window_has_everything_but_the_cloud(w):  # noqa: F811
    pg = window(w, "chat")
    asked = pg.evaluate("performance.getEntriesByType('resource').map(r => r.name)")
    assert not [u for u in asked if "stage.js" in u or "/three" in u], "the 3D scene is not even loaded"
    assert pg.evaluate("document.querySelectorAll('body > canvas').length") == 0
    w.agent.let("hello")
    ask(pg, "hello")
    wait_shown(pg, "Re: hello")
    assert shown(pg) == [("user", "hello"), ("bot", "Re: hello")]
    assert "key=" not in pg.url and "view=chat" in pg.url, "a reload in the window keeps the view, and the key leaves the address"
    assert told(pg, "sid")[-1] == sid(pg)


def test_the_cloud_window_is_the_cloud_alone_and_follows(w):  # noqa: F811
    chat, cloud = window(w, "chat"), window(w, "cloud", size=(300, 300))
    assert cloud.evaluate("""['#chat', '#top', '#box'].map(s => document.querySelector(s)).filter(Boolean)
        .filter(e => { const c = getComputedStyle(e), r = e.getBoundingClientRect(); return c.display !== 'none' && c.visibility !== 'hidden' && r.width * r.height > 0 && +c.opacity > 0; }).map(e => e.id)""") == []
    w.agent.let("hello")
    ask(chat, "hello")
    wait_shown(cloud, "Re: hello")
    assert sid(chat) == sid(cloud)
    cloud.mouse.click(150, 150)
    assert told(cloud, "chat") == [True]
    assert "reading" not in cloud.evaluate("document.body.className"), "the scene does not step aside for a text nobody sees"
    assert told(chat, "chat") == []


def test_the_cloud_shows_the_conversation_it_is_told_to(w):  # noqa: F811
    w.agent.sessions["older-1"] = [{"role": "user", "content": "from last week"}, {"role": "assistant", "content": "yes"}]
    cloud = window(w, "cloud", size=(300, 300))
    cloud.evaluate("window.__dash.follow('older-1')")
    wait_shown(cloud, "from last week")
    assert sid(cloud) == "older-1" and told(cloud, "sid")[-1] == "older-1"
    cloud.evaluate("window.__dash.follow('../x')")
    cloud.wait_for_timeout(400)
    assert sid(cloud) == "older-1"


def test_the_apps_voice_moves_the_face_and_lets_go(w):  # noqa: F811
    cloud = window(w, "cloud", size=(300, 300))
    cloud.evaluate("window.__dash.voice('agent', .8)")
    assert cloud.evaluate("typeof window.__dash.voice") == "function"
    assert window(w, "", app=False).evaluate("typeof window.__dash.voice") == "undefined", "only the app's small window takes a level from outside"


def test_the_microphone_button_asks_the_app_and_never_records(w):  # noqa: F811
    pg = window(w, "chat")
    pg.evaluate("() => { window.used=0; if(navigator.mediaDevices) navigator.mediaDevices.getUserMedia=()=>{ window.used++; return Promise.reject(new Error('no')); }; }")
    pg.click("#mic")
    pg.wait_for_timeout(200)
    assert told(pg, "talk") == [True] and pg.evaluate("window.used") == 0


def test_stop_said_to_the_app_stops_the_request_of_the_page(w):  # noqa: F811
    pg = window(w, "chat")
    pg.evaluate("window.__dash.stop()")
    ask(pg, "a long one")
    wait_shown(pg, "Re:")
    pg.evaluate("window.__dash.stop()")
    pg.wait_for_function("!document.querySelector('#go').title.includes('Stop')", timeout=5000)
    assert ("POST", "/api/turn/cancel") in w.agent.seen


def test_escape_and_a_new_question_end_what_the_app_reads(w):  # noqa: F811
    pg = window(w, "chat")
    pg.keyboard.press("Escape")
    assert told(pg, "quiet") == [True]
    w.agent.let("hello")
    ask(pg, "hello")
    wait_shown(pg, "Re: hello")
    assert told(pg, "quiet") == [True, True]


def test_a_browser_that_opens_a_view_without_the_app_works_and_a_page_without_a_view_tells_nothing(w):  # noqa: F811
    pg = window(w, "chat", app=False)
    w.agent.let("hello")
    ask(pg, "hello")
    wait_shown(pg, "Re: hello")
    assert told(window(w, ""), "sid") == []
    assert "only" not in window(w, "other").evaluate("document.body.className").split(), "a view that does not exist is the whole page"


@pytest.fixture
def paper(w):  # noqa: F811
    """A window with a link to a PDF; `serve` says what the server gives for it."""
    def make(body=PDF, status=200, view="chat", **ctx):
        pg = window(w, view, **ctx)
        pg.route("**/api/download/**", lambda r: r.fulfill(status=status, body=body, content_type="application/octet-stream"))
        pg.evaluate("document.querySelector('#log').insertAdjacentHTML('beforeend', '<a id=doc href=\"/api/download/harbour%20report.pdf\">x</a>')")
        return pg
    return make


@pytest.mark.parametrize("view", ["", "chat"])
def test_a_pdf_opens_in_the_page_and_can_be_saved(paper, view):
    pg = paper(view=view)
    if not pg.evaluate("navigator.pdfViewerEnabled"):
        pg.evaluate("Object.defineProperty(navigator, 'pdfViewerEnabled', {value: true})")
    pg.evaluate("document.querySelector('#doc').click()")
    pg.wait_for_function("document.querySelector('#pdf').open && !document.querySelector('#pdf iframe').hidden", timeout=5000)
    assert pg.evaluate("document.querySelector('#pdf b').textContent") == "harbour report.pdf"
    assert pg.evaluate("fetch(document.querySelector('#pdf iframe').src).then(r => r.blob()).then(b => b.type)") == "application/pdf"
    with pg.expect_download() as d:
        pg.click("#pdf [data-save]")
    assert d.value.suggested_filename == "harbour report.pdf" and Path(d.value.path()).read_bytes() == PDF
    src = pg.evaluate("document.querySelector('#pdf iframe').src")
    pg.keyboard.press("Escape")
    pg.wait_for_function("!document.querySelector('#pdf').open")
    pg.wait_for_function("!document.querySelector('#pdf iframe').hasAttribute('src')")
    assert pg.evaluate("u => fetch(u).then(() => 'there', () => 'gone')", src) == "gone", "a closed document leaves the memory"


@pytest.mark.parametrize("body, status, says", [(b"<h1>hi</h1><script>parent.x=1</script>", 200, "not a PDF"), (b"no", 404, "HTTP 404")])
def test_what_is_no_pdf_is_never_put_in_the_frame(paper, body, status, says):
    pg = paper(body, status)
    pg.evaluate("Object.defineProperty(navigator, 'pdfViewerEnabled', {value: true})")
    pg.evaluate("document.querySelector('#doc').click()")
    pg.wait_for_function("t => document.querySelector('#pdf p').textContent.includes(t)", arg=says, timeout=5000)
    assert pg.evaluate("document.querySelector('#pdf iframe').hasAttribute('src')") is False


def test_a_phone_downloads_a_pdf_as_before(paper):
    pg = paper(view="", size=(390, 800), has_touch=True, is_mobile=True)
    pg.evaluate("Object.defineProperty(navigator, 'pdfViewerEnabled', {value: true})")
    with pg.expect_download() as d:
        pg.evaluate("document.querySelector('#doc').click()")
    assert d.value.suggested_filename == "harbour report.pdf"
    assert not pg.evaluate("document.querySelector('#pdf').open")


def test_a_document_closed_before_it_came_does_not_come_back(paper):
    pg = paper()
    held = []
    pg.unroute("**/api/download/**")
    pg.route("**/api/download/**", lambda r: held.append(r))
    pg.evaluate("Object.defineProperty(navigator, 'pdfViewerEnabled', {value: true})")
    pg.evaluate("document.querySelector('#doc').click()")
    pg.wait_for_function("document.querySelector('#pdf').open")
    pg.wait_for_timeout(200)
    pg.keyboard.press("Escape")
    pg.wait_for_function("!document.querySelector('#pdf').open")
    held[0].fulfill(status=200, body=PDF)
    pg.wait_for_timeout(300)
    assert not pg.evaluate("document.querySelector('#pdf iframe').hasAttribute('src')")


def test_the_app_and_the_page_name_the_same_messages():
    root = Path(__file__).parents[1] / "interface"
    page = "".join((root / "static/dash" / f).read_text() for f in ("ui.js", "stage.js"))
    swift = (root / "externals/screen_app/Sources/Windows.swift").read_text()
    sent = set(re.findall(r"app\??\.?\(\{(\w+)", page))
    assert sent == set(re.findall(r'o\["(\w+)"\]', swift)) == {"sid", "reading", "talk", "quiet", "chat"}
    calls = set(re.findall(r'run\("(\w+)\?\.\(', swift))
    assert calls == {"follow", "hush", "stop", "voice"}
