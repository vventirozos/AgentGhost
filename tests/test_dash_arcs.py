"""The dashboard's two arcs (operator 12-22): the boxes never leave their places and the chat fits between them, the first
reply moves the focus from the cloud to the chat, cards open only when asked for, and what Ghost made can be put away."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_interface_dash_sessions as H  # noqa: E402
from test_interface_dash_sessions import _box, _frame, _hover, _live_stream, _run_steps, browser, page  # noqa: E402,F401

DASH = Path(__file__).resolve().parents[1] / "interface" / "static" / "dash"
READING = "document.body.classList.contains('reading')"
CARD = "document.querySelector('.tile header b')?.textContent"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("w, h", [(800, 700), (900, 800), (1280, 600), (1440, 600), (1280, 650), (1100, 700), (1280, 720), (1440, 900), (1920, 1080), (2560, 1440), (3440, 1440)])
def test_the_arcs_hold_twelve_boxes_clear_of_each_other_and_of_the_chat(w, h):
    src = (DASH / "stage.js").read_text()
    arcs = re.search(r"\nfunction arcs\(u,cy\)\{.*?\n\}\n", src, re.S).group(0)
    unit = re.search(r"const unitS=(\(\)=>.*?);", src).group(1)
    spread = re.search(r"SPREAD=([\d.]+)", src).group(1)
    out = subprocess.run([shutil.which("node"), "-e", f"""
const W={w},H={h},SPREAD={spread}; let HALF=0,chat=0; const document={{documentElement:{{style:{{setProperty:(k,v)=>chat=parseFloat(v)}}}}}};
const cubes=[...Array(12).keys()].map(i=>({{right:i<6,t:1-(i<6?i:11-i)/2.5,pos:{{set(x,y){{this.x=x;this.y=y;}}}}}}));
{arcs}
const u=({unit})(), cy=(H-132)/2+6; arcs(u,cy); console.log(JSON.stringify({{chat,px:HALF*u,at:cubes.map(c=>[W/2+c.pos.x*u,cy-c.pos.y*u])}}));"""],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr[:1500]
    d = json.loads(out.stdout)
    wide, tall = d["px"] * 1.42, d["px"] * 1.64
    for x, y in d["at"]:
        assert wide <= x <= w - wide and tall <= y and y + tall + 42 <= h, "on the screen, with the two lines under it"
        assert abs(x - w / 2) - wide >= d["chat"] / 2, "beside the chat, not on it"
    for side in (d["at"][:6], d["at"][6:][::-1]):
        ys = [y for _, y in side]
        assert min(b - a for a, b in zip(ys, ys[1:])) >= 2 * tall + 20, "a name fits under each box"
        xs = [abs(x - w / 2) for x, _ in side]
        assert xs[0] < xs[1] < xs[2] and xs[3] > xs[4] > xs[5], "half an ellipse, bowed outward"
    assert d["chat"] >= 480


def _answer(page, text):
    page.evaluate("t => window.__push(t)", "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\ndata: [DONE]\n\n")
    page.evaluate("window.__end()")
    page.wait_for_function("document.querySelector('#go').title === 'Send'")


def _ask(page, text):
    page.evaluate("window.__push = null")
    page.fill("#ask", text)
    page.keyboard.press("Enter")
    page.wait_for_function("!!window.__push && document.querySelector('#go').title === 'Stop'")


def test_the_first_reply_moves_the_focus_from_the_cloud_to_the_chat(page):
    _live_stream(page)
    assert page.evaluate(READING) is False
    page.click("#more")
    assert page.evaluate(READING) is False                               # there is no conversation to show yet
    _ask(page, "One")
    assert page.evaluate(READING) is False
    _answer(page, "First.")
    assert page.evaluate(READING) is True
    _ask(page, "Two")
    assert page.evaluate(READING) is True                                # the work goes on behind the chat
    page.click("#more")
    assert page.evaluate(READING) is False                               # unless the owner looks at the cloud
    _answer(page, "Second.")
    assert page.evaluate(READING) is True
    page.click("#new")
    assert page.evaluate(READING) is False


def test_no_card_opens_by_itself_and_moving_to_another_box_keeps_the_new_card(page):
    push = _run_steps(page)
    push(seq=1, tools={"execute": 1, "web_search": 1}, label="Working on it", running=True)
    assert _box(page, "Code Sandbox") == _box(page, "Web Search") == "Working on it"
    page.wait_for_timeout(300)
    assert page.locator(".tile").count() == 0
    _hover(page, "Web Search")
    page.wait_for_function(CARD + " === 'Web Search'")
    _hover(page, "Code Sandbox")
    page.wait_for_function(CARD + " === 'Code Sandbox' && document.querySelectorAll('.tile').length === 1")
    page.wait_for_timeout(1200)                                          # the pointer rests: the card stays
    assert page.evaluate(CARD) == "Code Sandbox"
    page.click(".tile .x")
    page.wait_for_function("!document.querySelector('.tile')")
    page.wait_for_timeout(500)
    assert page.locator(".tile").count() == 0                            # and does not come back by itself


def test_esc_closes_the_card_before_it_leaves_the_chat(page):
    _live_stream(page)
    _ask(page, "One")
    _answer(page, "First.")
    page.evaluate("window.__click('Files')")
    page.wait_for_selector(".tile")
    assert "Not used since this page was opened" in page.inner_text(".tile")
    page.keyboard.press("Escape")
    page.wait_for_function("!document.querySelector('.tile')")
    assert page.evaluate(READING) is True
    page.keyboard.press("Escape")
    assert page.evaluate(READING) is False


def test_a_stopped_tool_says_so_and_goes_dark(page):
    push = _run_steps(page)
    push(seq=1, tools={"execute": 1}, label="A long job", running=True)
    _box(page, "Code Sandbox")
    page.click("#go")
    assert _box(page, "Code Sandbox", on=False) == "Stopped"


def test_a_picture_can_be_put_away_brought_back_and_opened(page):
    page.route("**/api/download/*.png*", lambda r: r.fulfill(body=bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360f8cfc000000301010018dd8db00000000049454e44ae426082"),
        content_type="image/png"))
    _live_stream(page)
    _ask(page, "Draw")
    push = lambda t: page.evaluate("t => window.__push(t)", "data: " + json.dumps({"choices": [{"delta": {"content": t}}]}) + "\n\n")
    push("Here:\n\n![a](/api/download/a.png)\n\nmore")
    page.wait_for_selector(".made img[src^='blob:']")
    page.click(".made > .x")
    assert page.is_hidden(".made img") and "a.png" in page.inner_text(".made .back")
    push(" text after it")                                               # the reply is drawn again: it stays put away
    page.wait_for_function("document.querySelector('.msg.bot .say').textContent.includes('text after it')")
    assert page.is_hidden(".made img")
    _answer(page, " end")
    assert page.is_hidden(".made img")
    page.click(".made .back")
    assert page.is_visible(".made img")
    page.click(".made img")
    assert page.evaluate("document.querySelector('#view').open && document.querySelector('#view img').src === document.querySelector('.made img').src")
    page.keyboard.press("Escape")
    page.wait_for_function("!document.querySelector('#view').open")
    assert page.evaluate(READING) is True                                # Esc closed the picture, not the chat
    page.click(".made > .x")
    _ask(page, "Again")
    _answer(page, "![a](/api/download/a.png)")                           # a new picture under the same name starts open
    page.wait_for_function("document.querySelectorAll('.made').length === 2")
    assert page.evaluate("[...document.querySelectorAll('.made')].map(e => e.classList.contains('shut'))") == [True, False]


def test_a_second_click_closes_a_kept_card_under_the_resting_pointer(page):
    push = _run_steps(page)
    push(seq=1, tools={"execute": 1}, label="Working", running=True)
    _hover(page, "Code Sandbox")
    page.wait_for_selector(".tile")
    page.evaluate("window.__click('Code Sandbox')")
    page.evaluate("window.__click('Code Sandbox')")
    page.wait_for_function("!document.querySelector('.tile')")
    page.wait_for_timeout(700)
    assert page.locator(".tile").count() == 0
    _hover(page, None)
    _hover(page, "Code Sandbox")                                         # coming back opens it again
    page.wait_for_selector(".tile")


PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360f8cfc000000301010018dd8db00000000049454e44ae426082")


def test_a_percent_sign_in_a_file_name_does_not_stop_the_page(page):
    page.route("**/api/download/**", lambda r: r.fulfill(body=PNG, content_type="image/png"))
    _live_stream(page)
    _ask(page, "Draw")
    _answer(page, "Done: ![G](/api/download/growth_50%.png)")
    page.wait_for_selector(".made img[src^='blob:']")
    assert "Done:" in page.inner_text(".msg.bot .say")


def test_a_picture_can_be_hidden_while_the_reply_is_still_written(page):
    page.route("**/api/download/**", lambda r: r.fulfill(body=PNG, content_type="image/png"))
    _live_stream(page)
    _ask(page, "Draw")
    page.evaluate("""() => { const say = t => window.__push('data: ' + JSON.stringify({choices: [{delta: {content: t}}]}) + '\\n\\n');
        say('![a](/api/download/a.png)\\n\\n'); window.__talk = setInterval(() => say('.'), 30); }""")
    page.wait_for_selector(".made img[src^='blob:']")
    page.wait_for_timeout(1300)                                          # the chat has slid into its place
    for n in range(4):
        page.locator(".made > .x" if n % 2 == 0 else ".made .back").click(delay=250)
        assert page.is_hidden(".made img") is (n % 2 == 0), n
    page.evaluate("clearInterval(window.__talk)")


def test_a_picture_in_a_link_hides_without_following_it(page):
    asked = []
    page.route("**/api/download/**", lambda r: (asked.append(r.request.url), r.fulfill(body=PNG, content_type="image/png")))
    _live_stream(page)
    _ask(page, "Draw")
    _answer(page, "[![a](/api/download/a.png)](/api/download/b.png)")
    page.wait_for_selector(".made img[src^='blob:']")
    page.click(".made > .x")
    assert page.is_hidden(".made img") and not [u for u in asked if "b.png" in u]


def test_an_icon_of_the_page_is_not_empty_space(browser):
    """The real scene: a button that draws its icon anew during the click left the hit icon outside every panel, and the
    click counted as one on empty space. The arrow swapped the view twice, the speaker and the bell once."""
    ctx = browser.new_context(viewport={"width": 800, "height": 480}, service_workers="block")
    pg, agent = ctx.new_page(), H.Agent()
    pg.set_default_timeout(25000)
    pg.route("**/*", agent.route)
    pg.route("**/static/dash/stage.js*", lambda r: r.fulfill(body=(DASH / "stage.js").read_text(), content_type="text/javascript"))
    # software rendering takes every core it gets: four frames a second are enough here
    pg.add_init_script("window.requestAnimationFrame = f => setTimeout(() => f(performance.now()), 250)")
    pg.goto("http://localhost/dash")
    pg.wait_for_function("window.__ready")
    if pg.locator(".l").count() != 12:
        pytest.skip("no WebGL here: " + pg.inner_text("#nogl"))
    _live_stream(pg)
    _ask(pg, "One")
    _answer(pg, "First.")
    assert pg.evaluate(READING) is True
    for button, after in (("#snd", True), ("#bell", True), ("#bell", True), ("#more", False), ("#more", True)):
        r = pg.evaluate("s => { const r = document.querySelector(s + ' svg').getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }", button)
        pg.mouse.click(*r)
        assert pg.evaluate(READING) is after, button
    pg.mouse.click(*pg.evaluate("(() => { const r = document.querySelector('#log').getBoundingClientRect(); return [r.x + 4, r.y + 60]; })()"))
    assert pg.evaluate(READING) is False                                 # empty space does swap
    ctx.close()


def test_a_link_that_closes_late_gets_the_click_of_its_picture(page):
    page.route("**/api/download/**", lambda r: r.fulfill(body=PNG, content_type="image/png"))
    _live_stream(page)
    _ask(page, "Draw")
    page.evaluate("t => window.__push(t)", "data: " + json.dumps({"choices": [{"delta": {"content": "[![a](/api/download/a.png)"}}]}) + "\n\n")
    page.wait_for_selector(".made img[src^='blob:']")
    _answer(page, "](/api/download/growth_50%.csv)")
    page.wait_for_selector("a .made img")
    page.wait_for_timeout(1300)
    with page.expect_download() as d:
        page.click(".made img")
    assert "growth_50" in d.value.suggested_filename
    assert page.evaluate("document.querySelector('#view').open") is False


def test_a_right_click_on_a_picture_does_not_hold_the_reply(page):
    page.route("**/api/download/**", lambda r: r.fulfill(body=PNG, content_type="image/png"))
    _live_stream(page)
    _ask(page, "Draw")
    push = lambda t: page.evaluate("t => window.__push(t)", "data: " + json.dumps({"choices": [{"delta": {"content": t}}]}) + "\n\n")
    push("![a](/api/download/a.png)\n\n")
    page.wait_for_selector(".made img[src^='blob:']")
    page.wait_for_timeout(1300)
    page.hover(".made img")
    page.mouse.down(button="right")                                      # the system's menu takes the release
    push("new words")
    page.wait_for_function("document.querySelector('.msg.bot .say').textContent.includes('new words')", timeout=3000)


def test_a_step_picture_that_failed_once_is_asked_for_again(page):
    n = []
    page.route("**/api/download/**", lambda r: (n.append(1), r.fulfill(status=503) if len(n) == 1 else r.fulfill(body=PNG, content_type="image/png")))
    push = _run_steps(page)
    push(seq=1, tools={"image_generation": 1}, label="Painting", running=True)
    push(seq=1, tools={"image_generation": 1}, summary="1 picture", none="off", results=[{"tool": "image_generation", "kind": "picture", "path": "/api/download/a.png"}])
    page.wait_for_timeout(400)
    push(seq=2, tools={"execute": 1}, label="Next", running=True)
    page.wait_for_selector(".steps img[src^='blob:']", state="attached")


def test_what_a_person_reads_is_not_red():
    """"the red wording of the interface looks like errors": red is for the cloud and for what failed."""
    css = re.search(r"<style>(.*?)</style>", (DASH / "index.html").read_text(), re.S).group(1)
    failure = re.compile(r"bad|\.err|\.del\b|sure|failed|#state\.off")
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        for r, g, b in re.findall(r"(?<![-\w])color:#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})", body):
            r, g, b = int(r, 16), int(g, 16), int(b, 16)
            assert r - g < 70 or failure.search(sel), (sel.strip(), body)
