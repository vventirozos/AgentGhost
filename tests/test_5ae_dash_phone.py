"""§5AE, §5AF: the dashboard on a phone. The real page and the real scene, on a touch screen, held upright and on its side."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_interface_dash_sessions as H  # noqa: E402
from test_dash_arcs import _answer, _ask  # noqa: E402
from test_interface_dash_sessions import _live_stream, browser  # noqa: E402,F401

DASH = Path(__file__).resolve().parents[1] / "interface" / "static" / "dash"
W, FULL, SEEN = 393, 695, 365      # an iPhone, measured: the page, and what the keyboard leaves of it

# The scene's own clock (drawn in software it is far slower than the real one), and what stands where. Places are inside what is seen.
HOOK = """
window.__pass = secs => { for (let t = 0; t < secs; t += .05) step(.05); };
window.__mark = () => { ui = { ...ui, marked: () => true }; }; window.__glow = () => Math.max(...cubes.map(c => c.on));
window.__pull = name => { const i = cubes.findIndex(c => c.name === name), c = U.uHue.value[i]; return { pull: U.uPull.value[i], red: c.r / (c.r + c.g + c.b) }; };
window.__shown = () => cubes.some(c => c.g.visible || c.halo.visible); window.__shape = () => cloud.stats().shape; window.__threads = () => cubes.some(c => c.beam.some(o => o.visible));
window.__work = (name, on = true) => { const i = cubes.findIndex(c => c.name === name); on === 'fails' ? stop(i, '', true) : on ? start(i, '') : stop(i, '', false); };
// the light of the cloud in its left and in its right half, as shares of red, green and blue
window.__light = () => { composer.render(); const g = renderer.getContext(), w = g.drawingBufferWidth, h = g.drawingBufferHeight, px = new Uint8Array(w * h * 4), k = h / H, half = [[0, 0, 0], [0, 0, 0]];
  g.readPixels(0, 0, w, h, g.RGBA, g.UNSIGNED_BYTE, px); const R = 1.7 * unit;
  for (let y = Math.max(0, Math.round((H - CY - R) * k)); y < Math.min(h, (H - CY + R) * k); y++) for (let x = Math.round((W / 2 - R) * k); x < (W / 2 + R) * k; x++) { const i = (y * w + x) * 4, t = half[x < w / 2 ? 0 : 1]; if (px[i] + px[i + 1] + px[i + 2] > 150) for (const j of [0, 1, 2]) t[j] += px[i + j]; }
  return half.map(t => { const n = t[0] + t[1] + t[2] || 1; return t.map(v => v / n); }); };
window.__over = () => over; window.__height = () => CY; window.__quiet = () => { moved = -1e9; }; window.__moving = () => performance.now() - moved < 3000;
window.__scene = () => { __pass(4); const w = cubes[0].halo.scale.x; return { boxes: cubes.map(c => ({ name: c.name, right: c.right, shown: c.g.visible, ...c.box })),
  cloud: { y: CY, r: 1.7 * unit }, H, dim: U.uDim.value, fade: U.uFade.value, halo: w, land: cubes.map((c, i) => U.uAnchor.value[i].toArray()), phone: document.body.className }; };
"""
# What a phone's keyboard does to the page. The page keeps its height; what is seen of it shrinks and may slide down over it. `safari`:
# innerHeight shrinks with it and an element's place is told from the top of what is seen, not of the page.
KEYBOARD = """([seen, slid, safari]) => { const G = window.__G ??= Element.prototype.getBoundingClientRect, set = (o, k, v) => Object.defineProperty(o, k, { get: () => v, configurable: true });
  Element.prototype.getBoundingClientRect = function () { const b = G.call(this); return safari ? new DOMRect(b.x, b.y - slid, b.width, b.height) : b; };
  set(visualViewport, 'height', seen); set(visualViewport, 'offsetTop', slid); if (safari) { set(window, 'innerHeight', seen); dispatchEvent(new Event('resize')); }
  visualViewport.dispatchEvent(new Event('resize')); visualViewport.dispatchEvent(new Event('scroll')); }"""
PLACE = """q => { const b = (window.__G ?? Element.prototype.getBoundingClientRect).call(document.querySelector(q)), o = visualViewport.offsetTop; return { top: b.top - o, bottom: b.bottom - o, left: b.left, right: b.right }; }"""


STILL = "document.querySelector('.tile').getAnimations().length === 0"


@pytest.fixture
def phone(browser):
    pages = []

    def make(width=W, height=FULL, touch=True, webgl=True, seed=""):
        ctx = browser.new_context(viewport={"width": width, "height": height}, is_mobile=touch, has_touch=touch, service_workers="block")
        pg, pg_agent = ctx.new_page(), H.Agent()
        pg.set_default_timeout(20000)
        pg.agent, pg.bad = pg_agent, []
        pg.on("pageerror", lambda e: pg.bad.append(str(e)))
        pg.on("console", lambda m: pg.bad.append(m.text) if "WebGLProgram" in m.text else None)      # a shader that does not compile says so only here
        pg.route("**/*", pg_agent.route)
        pg.route("**/static/dash/stage.js*", lambda r: r.fulfill(body=(DASH / "stage.js").read_text() + HOOK, content_type="text/javascript"))
        pg.add_init_script("window.requestAnimationFrame = f => setTimeout(() => f(performance.now()), 200);")
        if not webgl:
            pg.add_init_script("HTMLCanvasElement.prototype.getContext = () => null;")
        pg.goto("http://localhost/dash" + seed)
        pg.wait_for_function("window.__ready")
        if webgl and not pg.evaluate("!!window.__scene"):
            why = pg.inner_text("#nogl")
            if pg.evaluate("!!document.createElement('canvas').getContext('webgl2')"):
                pytest.fail("the scene did not start: " + why)
            pytest.skip("no WebGL here: " + why)
        pages.append((ctx, pg))
        return pg
    yield make
    for ctx, pg in pages:
        bad = pg.bad
        ctx.close()
        assert not bad, bad[0][:600]


def _reply(pg, text="Here is a reply."):
    _live_stream(pg)
    _ask(pg, "One")
    _answer(pg, text)
    pg.wait_for_function("document.body.classList.contains('reading')")


def _thinking(phone, **more):
    """A narrow window with a mouse, a turn that runs, the pointer on the cloud: the one card there is without boxes."""
    pg = phone(touch=False, **more)
    _live_stream(pg)
    _ask(pg, "One")
    pg.mouse.move(W / 2, pg.evaluate("__scene()")["cloud"]["y"])
    pg.wait_for_selector(".tile")
    pg.wait_for_function(STILL)
    return pg


def _middle(b):
    return b["x"] + b["w"] / 2, b["y"] + b["h"] / 2


@pytest.mark.parametrize("width, height", [(320, 568), (W, FULL), (430, 932)])
def test_the_cloud_has_the_page_to_itself(phone, width, height):
    pg = phone(width, height)
    s, line, bar = pg.evaluate("__scene()"), pg.evaluate(PLACE, "#caption"), pg.evaluate(PLACE, "#tab")
    assert not any(b["shown"] for b in s["boxes"])
    assert bar["bottom"] < s["cloud"]["y"] - s["cloud"]["r"] and s["cloud"]["y"] + s["cloud"]["r"] < line["top"]
    assert s["cloud"]["r"] > width * .3
    assert pg.evaluate("document.documentElement.scrollWidth") <= width


def test_a_tool_shows_as_its_shape_and_its_colour_all_over_the_cloud(phone):
    red = phone(seed="?seed=7")
    red.evaluate("__pass(2)")
    before = red.evaluate("__light()")
    assert all(r > .55 for r, _, _ in before), before
    red.evaluate("__work('Code Sandbox')")                                   # teal, from the left
    red.evaluate("__pass(3)")
    left, right = red.evaluate("__light()")
    assert left[0] < .42 and right[0] < .42, (before, left, right)
    assert red.evaluate("__shape()"), "an icon"
    assert not red.evaluate("__shown()")
    assert not red.evaluate("__threads()"), "threads that lead to nothing"
    red.evaluate("__work('Code Sandbox', false)")
    red.evaluate("__pass(14)")
    assert red.evaluate("__shape()") == ""
    for now, was in zip(red.evaluate("__light()"), before):
        assert now == pytest.approx(was, abs=.08), "red again"


def test_two_tools_at_once_blend_and_a_failure_turns_the_cloud_red(phone):
    pg = phone(seed="?seed=7")                       # another cloud at every load has other shares of colour
    seen = {}
    for name in ("Files", "Code Sandbox"):
        pg.evaluate("n => { __work(n); __pass(3); }", name)
        seen[name] = pg.evaluate("__light()")
        pg.evaluate("n => { __work(n, false); __pass(14); }", name)
    pg.evaluate("() => { __work('Files'); __work('Code Sandbox'); __pass(3); }")
    both = pg.evaluate("__light()")
    for half in (0, 1):
        lo, hi = sorted(seen[n][half][2] for n in seen)      # how blue: orange and teal are far apart in it
        assert lo + .02 < both[half][2] < hi - .02, (seen, both)
    pg.evaluate("() => { __work('Files', false); __work('Code Sandbox', false); __pass(14); }")
    pg.evaluate("() => { __work('Files'); __pass(3); __work('Files', 'fails'); __pass(1.5); }")
    failed = pg.evaluate("__pull('Files')")
    assert failed["pull"] > .8 and failed["red"] > .6, "it stays, in red, for a moment"


def test_nothing_is_left_of_the_boxes_for_a_keyboard_a_reader_or_the_battery(phone):
    pg = phone()
    _reply(pg)
    assert pg.evaluate("[...document.querySelectorAll('.l')].every(e => !e.offsetParent && !e.getClientRects().length)")
    pg.evaluate("__mark()")
    pg.evaluate("__pass(8)")
    assert pg.evaluate("__glow()") < .03, "a box nobody sees keeps the page drawing at full speed"


def test_on_a_desktop_the_colour_stays_where_the_threads_arrive(phone):
    pg = phone(1000, 600, touch=False, seed="?seed=7")
    pg.evaluate("__pass(2)")
    before = pg.evaluate("__light()")
    pg.evaluate("__work('Code Sandbox')")
    pg.evaluate("__pass(3)")
    left, right = pg.evaluate("__light()")
    assert left[0] < before[0][0] - .06 and right[0] > .47, (before, left, right)
    assert pg.evaluate("__threads()")
    assert all(b["shown"] for b in pg.evaluate("__scene()")["boxes"])


def test_beside_a_reply_all_of_it_keeps_its_place_and_steps_back_behind_the_text(phone):
    pg = phone()
    before = pg.evaluate("__scene()")
    _reply(pg)
    after = pg.evaluate("__scene()")
    assert before["dim"] == before["fade"] == 1
    assert after["dim"] < .6 and after["fade"] < .6
    assert abs(after["cloud"]["y"] - before["cloud"]["y"]) < 1 and abs(after["cloud"]["r"] - before["cloud"]["r"]) < 1
    pg.wait_for_function("getComputedStyle(document.querySelector('#log')).transform === 'none'")      # it has slid in
    log = pg.evaluate(PLACE, "#log")
    assert log["top"] < 60 and log["bottom"] > FULL - 130, "the conversation has the whole height"
    assert log["right"] - log["left"] > W - 30


def test_an_idle_box_steps_back_further_than_one_that_was_used(phone):
    """The pixels: what a box looks like behind the text, in a small window on a computer."""
    pg = phone(734, 343, touch=False)
    code = """([name, on, dim]) => { const c = cubes.find(c => c.name === name); c.u.uOn.value = on; U.uDim.value = dim; const g = renderer.getContext(), r = renderer.getPixelRatio(), b = c.box; renderer.setRenderTarget(null);
      for (const o of [...world.children]) o.userData.was = o.visible, o.visible = o === c.g; const bg = scene.background; renderer.render(scene, camera);
      const w = Math.round(b.w * r), h = Math.round(b.h * r), px = new Uint8Array(w * h * 4); g.readPixels(Math.round(b.x * r), Math.round((H - b.y - b.h) * r), w, h, g.RGBA, g.UNSIGNED_BYTE, px);
      for (const o of world.children) o.visible = o.userData.was; let s = 0; for (let i = 0; i < px.length; i += 4) s += px[i] + px[i + 1] + px[i + 2]; return s / w / h; }"""
    pg.route("**/static/dash/stage.js*", lambda r: r.fulfill(body=(DASH / "stage.js").read_text() + HOOK + f"\nwindow.__look = {code};", content_type="text/javascript"))
    pg.reload()
    pg.wait_for_function("window.__ready")
    pg.evaluate("__scene()")
    look = {(on, dim): pg.evaluate("a => __look(a)", ["Files", on, dim]) for on in (0, .34, 1) for dim in (1, .45)}
    empty = pg.evaluate("a => __look(a)", ["Files", 0, 0])
    kept = {on: (look[on, .45] - empty) / (look[on, 1] - empty) for on in (0, .34, 1)}
    assert kept[0] < .35 < kept[1] < .8, kept
    assert kept[.34] > kept[0]


@pytest.mark.parametrize("slid, safari", [(0, False), (330, False), (0, True), (150, True), (330, True)])
@pytest.mark.parametrize("beside", [False, True], ids=["cloud", "reply"])
def test_with_the_keyboard_open_everything_is_laid_out_in_what_is_left(phone, beside, slid, safari):
    pg = phone()
    if beside:
        _reply(pg)
    before = pg.evaluate("__scene()")
    pg.evaluate(KEYBOARD, [SEEN, slid, safari])
    pg.wait_for_function("document.body.classList.contains('typing')")
    s = pg.evaluate("__scene()")
    box, bar, chat, canvas = (pg.evaluate(PLACE, q) for q in ("#composer", "#tab", "#chat", "body>canvas"))
    assert SEEN - 20 < box["bottom"] <= SEEN, "right above the keyboard"
    assert abs(bar["top"] - 10) < 2 and abs(canvas["top"]) < 1
    assert bar["bottom"] <= chat["top"] < 70 and abs(chat["bottom"] - SEEN) < 2
    assert not any(b["shown"] for b in s["boxes"]), "no boxes on a phone"
    room = box["top"] - bar["bottom"]
    assert s["cloud"]["r"] * 2 > room * .45, "a speck: the room was measured wrong"
    assert s["cloud"]["y"] - s["cloud"]["r"] > bar["bottom"] - 8 and s["cloud"]["y"] + s["cloud"]["r"] < box["top"]
    # more lines: the message box grows upwards
    pg.evaluate("() => { const a = document.querySelector('#ask'); a.value = 'one\\ntwo\\nthree\\nfour'; a.dispatchEvent(new Event('input', { bubbles: true })); }")
    pg.wait_for_function("h => document.querySelector('#composer').offsetHeight > h + 30", arg=box["bottom"] - box["top"])
    grown = pg.evaluate(PLACE, "#composer")
    assert abs(grown["bottom"] - box["bottom"]) < 2
    pg.wait_for_function("r => __scene().cloud.r < r - 5", arg=s["cloud"]["r"])      # and the cloud makes room for them
    pg.evaluate("() => { const a = document.querySelector('#ask'); a.value = ''; a.dispatchEvent(new Event('input', { bubbles: true })); }")
    pg.evaluate(KEYBOARD, [FULL, 0, safari])
    pg.wait_for_function("!document.body.classList.contains('typing')")
    after = pg.evaluate("__scene()")
    assert after["cloud"] == pytest.approx(before["cloud"], abs=1)


def test_zooming_in_with_two_fingers_is_not_a_keyboard(phone):
    pg = phone()
    before = pg.evaluate("__scene()")
    pg.evaluate("Object.defineProperty(visualViewport, 'scale', { get: () => 2, configurable: true })")
    pg.evaluate(KEYBOARD, [FULL / 2, 100, False])
    pg.wait_for_timeout(300)
    after = pg.evaluate("__scene()")
    assert "typing" not in after["phone"] and after["cloud"] == before["cloud"]


def test_the_card_of_the_thinking_opens_above_the_message_box(phone):
    pg = _thinking(phone)
    card, ask = pg.evaluate(PLACE, ".tile"), pg.evaluate(PLACE, "#composer")
    assert card["left"] == 12 and card["right"] == W - 12 and 0 < ask["top"] - card["bottom"] < 60


def test_a_tap_where_a_box_stands_on_a_desktop_is_a_tap_on_nothing(phone):
    pg = phone()
    _reply(pg)
    pg.touchscreen.tap(200, 90)
    pg.wait_for_function("!document.body.classList.contains('reading')")
    pg.evaluate("__scene()")
    pg.touchscreen.tap(30, 300)
    pg.wait_for_timeout(300)
    assert not pg.query_selector(".tile")


def test_taps_go_between_the_cloud_and_the_conversation(phone):
    pg = phone()
    _reply(pg)
    pg.evaluate("__scene()")
    read = "document.body.classList.contains('reading')"
    pg.touchscreen.tap(200, 90)                      # an empty place of the conversation
    pg.wait_for_function("!" + read)
    s = pg.evaluate("__scene()")
    pg.touchscreen.tap(W / 2, s["cloud"]["y"])
    pg.wait_for_function(read)
    pg.evaluate("__scene()")
    pg.evaluate(KEYBOARD, [SEEN, 0, False])
    pg.wait_for_function("document.body.classList.contains('typing')")
    pg.touchscreen.tap(200, 66)                      # only puts the keyboard away
    pg.wait_for_timeout(300)
    assert pg.evaluate(read) is True


@pytest.mark.parametrize("safari", [True, False])
def test_a_tap_on_the_cloud_is_found_while_the_page_has_slid_up(phone, safari):
    pg = phone()
    _reply(pg)
    pg.touchscreen.tap(200, 90)
    pg.wait_for_function("!document.body.classList.contains('reading')")
    pg.evaluate(KEYBOARD, [SEEN, 330, safari])
    pg.wait_for_function("document.body.classList.contains('typing')")
    pg.evaluate("__scene()")
    y = pg.evaluate("__scene()")["cloud"]["y"]
    move = "y => { document.body.dispatchEvent(new PointerEvent('pointermove', { clientX: innerWidth / 2, clientY: y, pointerType: 'mouse', bubbles: true })); return window.__over(); }"
    # a pointer's place is told as an element's is: from the top of what is seen, or of the page
    down = 0 if safari else 330
    assert pg.evaluate(move, y + down) == 12 and pg.evaluate(move, y + down - 150) == -1


@pytest.mark.parametrize("row", ["files", "waiting", "editing"])
def test_nothing_covers_what_stands_above_the_message_box(phone, row):
    pg = phone()
    if row == "files":
        what = "#chips"
        pg.set_input_files("#pick", [{"name": f"notes-{i}.txt", "mimeType": "text/plain", "buffer": b"x"} for i in range(9)])
    elif row == "waiting":
        what = "#queue"
        _live_stream(pg)
        _ask(pg, "One")
        pg.fill("#ask", "And another thing")
        pg.keyboard.press("Enter")
    else:
        what = "#edit"
        _reply(pg)
        pg.tap(".msg.user .acts button >> nth=-1")
        pg.wait_for_function("document.querySelector('#edit').offsetHeight > 0")
        pg.tap("#more")                              # to the cloud
    pg.wait_for_function("q => document.querySelector(q).offsetHeight > 0", arg=what)
    pg.wait_for_timeout(400)
    s, line, top = pg.evaluate("__scene()"), pg.evaluate(PLACE, "#caption"), pg.evaluate(PLACE, what)["top"]
    note = pg.evaluate("document.querySelector('#note').offsetHeight")      # a passing note lifts the line, and moves nothing else
    assert line["top"] <= top
    if row == "files":
        assert pg.evaluate("document.querySelector('#chips').offsetHeight") < FULL * .27
    assert s["cloud"]["y"] + s["cloud"]["r"] < line["top"] + note


def test_the_card_stays_clear_of_files_that_are_added(phone):
    pg = _thinking(phone)
    pg.set_input_files("#pick", [{"name": f"notes-{i}.txt", "mimeType": "text/plain", "buffer": b"x"} for i in range(4)])
    pg.wait_for_function("document.querySelector('#chips').offsetHeight > 0")
    pg.wait_for_timeout(400)
    assert pg.evaluate(PLACE, ".tile")["bottom"] < pg.evaluate(PLACE, "#chips")["top"]


def test_a_passing_note_moves_nothing_but_an_open_card(phone):
    pg = _thinking(phone)
    before = pg.evaluate("__height()")
    pg.evaluate("document.querySelector('#note').style.minHeight = '20px'")
    pg.wait_for_function(STILL)
    pg.wait_for_function("document.querySelector('#note').offsetHeight > 10")
    pg.wait_for_timeout(300)                         # not __scene(): the page's own clock takes the note away
    assert pg.evaluate("__height()") == before
    assert pg.evaluate(PLACE, ".tile")["bottom"] < pg.evaluate(PLACE, "#note")["top"]


def test_the_scene_wakes_up_for_the_keyboard(phone):
    pg = phone()
    pg.evaluate("__quiet()")
    assert pg.evaluate("__moving()") is False
    pg.evaluate(KEYBOARD, [SEEN, 0, False])
    pg.wait_for_function("document.body.classList.contains('typing')")
    assert pg.evaluate("__moving()"), "at rest it is drawn only a few times a second"


@pytest.mark.parametrize("width", [320, 360, 393])
def test_the_warning_that_the_agent_is_away_covers_no_button(phone, width):
    pg = phone(width, 640)
    pg.evaluate("() => { const s = document.querySelector('#state'); s.hidden = false; s.className = 'off'; s.innerHTML = '<i></i>Agent offline'; }")
    assert pg.evaluate(PLACE, "#new")["right"] <= pg.evaluate(PLACE, "#state")["left"]


def test_what_a_finger_needs(phone):
    pg = phone()
    _reply(pg)
    size = "q => parseFloat(getComputedStyle(document.querySelector(q)).fontSize)"
    for q in ("#ask", "#sfind", "dialog input", "dialog textarea"):
        assert pg.evaluate(size, q) >= 16, f"{q}: an iPhone zooms the page into a smaller one"
    for q in ("#go", "#mic", "#snd", "#plus"):
        b = pg.evaluate(PLACE, q)
        assert b["right"] - b["left"] >= 40 and b["bottom"] - b["top"] >= 40, q
    see = "q => [...document.querySelectorAll(q)].map(e => +getComputedStyle(e).opacity)"
    acts = pg.evaluate(see, ".msg .acts")
    assert len(acts) == 2 and min(acts) == 1, "there is no pointer to rest on a message"
    pg.tap("#tab")
    pg.wait_for_selector("#slist .del")
    pg.wait_for_timeout(400)
    assert min(pg.evaluate(see, "#slist .del")) > .5
    drawer = pg.evaluate(PLACE, "#drawer")
    assert drawer["left"] >= 0 and drawer["right"] <= W


def test_turned_or_widened_the_page_is_the_desktop_again(phone):
    fresh = phone(1280, 800, touch=False)
    want = fresh.evaluate("__scene()")
    _reply(fresh)
    assert fresh.evaluate("__scene()")["dim"] == want["dim"] == 1, "on a desktop nothing is written over the boxes"
    fresh.goto("about:blank")                        # two scenes drawn in software at once are slow
    pg = phone(W, 800, touch=False)
    pg.evaluate(KEYBOARD, [SEEN, 0, False])
    pg.wait_for_function("document.body.classList.contains('typing')")
    pg.evaluate("__scene()")
    pg.set_viewport_size({"width": 1280, "height": 800})
    pg.evaluate("delete visualViewport.height")
    pg.wait_for_function("!document.body.classList.contains('phone')")
    got = pg.evaluate("__scene()")
    assert got["halo"] == want["halo"] == 3.6 and got["dim"] == 1 and "typing" not in got["phone"]
    assert got["cloud"] == pytest.approx(want["cloud"], abs=.5)
    for a, b in zip(got["boxes"], want["boxes"]):
        assert a["shown"] and abs(a["x"] - b["x"]) < 2 and abs(a["y"] - b["y"]) < 2
    for b, (x, y, _) in zip(got["boxes"], got["land"]):
        off = got["cloud"]["y"] - _middle(b)[1]
        assert (x > 0) is b["right"] and (abs(off) < 60 or (y > 0) == (off > 0))
    assert sum(got["land"], []) == pytest.approx(sum(want["land"], []))


SIDE = [(844, 390), (734, 331), (568, 230), (932, 380)]      # the second: an iPhone without the strips beside its notch


@pytest.mark.parametrize("width, height", SIDE)
def test_on_its_side_a_phone_shows_the_cloud_and_no_boxes_either(phone, width, height):
    pg = phone(width, height)
    s, ask = pg.evaluate("__scene()"), pg.evaluate(PLACE, "#composer")
    assert "phone" in s["phone"] and "typing" not in s["phone"]
    assert not any(b["shown"] for b in s["boxes"]) and not pg.evaluate("__threads()")
    assert ask["bottom"] <= height and ask["bottom"] - ask["top"] < 60, "one line, not two"
    assert ask["right"] - ask["left"] <= 720 and abs(ask["left"] + ask["right"] - width) < 2
    assert s["cloud"]["y"] - s["cloud"]["r"] >= 0 and s["cloud"]["y"] + s["cloud"]["r"] <= ask["top"]
    assert s["cloud"]["r"] > height * .15
    middle = [(b["top"] + b["bottom"]) / 2 for b in (pg.evaluate(PLACE, "#ask"), pg.evaluate(PLACE, "#mic"))]
    assert abs(middle[0] - middle[1]) < 2, "the words stand level with the buttons"
    pg.tap("#plus")
    menu = pg.evaluate(PLACE, "#files")
    assert menu["top"] >= 0 and menu["bottom"] <= ask["bottom"]
    pg.tap("#plus")
    pg.tap("#tab")
    drawer = pg.evaluate(PLACE, "#drawer")
    assert drawer["left"] >= 0 and drawer["right"] < width * .65 and drawer["bottom"] <= height


@pytest.mark.parametrize("slid, safari", [(0, False), (190, False), (190, True)])
@pytest.mark.parametrize("beside", [False, True], ids=["cloud", "reply"])
def test_on_its_side_the_message_box_stands_above_the_keyboard(phone, beside, slid, safari):
    pg = phone(844, 331)
    if beside:
        _reply(pg)
        assert pg.evaluate("__scene()")["dim"] < .6, "behind the text"
        pg.wait_for_function("getComputedStyle(document.querySelector('#log')).transform === 'none'")      # it has slid in
    pg.evaluate(KEYBOARD, [141, slid, safari])
    pg.wait_for_function("document.body.classList.contains('typing')")
    ask, log = pg.evaluate(PLACE, "#composer"), pg.evaluate(PLACE, "#log" if beside else "#caption")
    assert 0 <= ask["top"] and 141 - 12 < ask["bottom"] <= 141, ask
    assert not pg.is_visible("#tab") and not pg.is_visible("#bell"), "no room for them"
    if beside:
        assert log["top"] < 20 and log["bottom"] - log["top"] > 40, log
    s = pg.evaluate("__scene()")
    assert s["cloud"]["r"] > 0 and s["cloud"]["y"] - slid * safari < 141


def test_on_its_side_a_session_can_be_searched_for(phone):
    pg = phone(734, 331)
    pg.agent.sessions.update({f"s{n}": [{"role": "user", "content": f"Talk number {n}"}] for n in range(9)})
    pg.tap("#tab")
    pg.wait_for_selector("#sfind")
    pg.tap("#sfind")
    pg.evaluate(KEYBOARD, [141, 0, False])
    pg.wait_for_function("document.body.classList.contains('typing')")
    pg.keyboard.type("haiku")
    pg.wait_for_function("n => document.querySelectorAll('#slist li').length === n", arg=len(pg.agent.sessions) - 1)
    assert pg.input_value("#sfind") == "haiku"
    drawer, find, row = (pg.evaluate(PLACE, q) for q in ("#drawer", "#sfind", "#slist li"))
    assert 0 <= drawer["top"] and drawer["bottom"] <= 141 and find["bottom"] < row["bottom"] <= 141, "the first one found is there to tap"


@pytest.mark.parametrize("beside", [False, True], ids=["cloud", "reply"])
def test_on_its_side_an_earlier_message_is_edited_above_the_keyboard(phone, beside):
    pg = phone(734, 331)
    _reply(pg)
    pg.tap(".msg.user .acts button >> nth=-1")
    pg.wait_for_function("document.querySelector('#edit').offsetHeight > 0")
    if not beside:
        pg.tap("#more")
        pg.wait_for_function("!document.body.classList.contains('reading')")
    pg.evaluate(KEYBOARD, [141, 0, False])
    pg.wait_for_function("document.body.classList.contains('typing')")
    ask, edit = pg.evaluate(PLACE, "#composer"), pg.evaluate(PLACE, "#edit")
    assert edit["top"] >= 0 and edit["bottom"] <= ask["top"] and ask["bottom"] <= 141


def test_a_very_small_phone_held_upright_is_not_on_its_side(phone):
    pg = phone(320, 460)
    ask = pg.evaluate(PLACE, "#ask")
    assert ask["right"] - ask["left"] > 250, "a line of its own"
    pg.tap("#tab")
    drawer = pg.evaluate(PLACE, "#drawer")
    assert drawer["left"] >= 0 and drawer["right"] <= 320


def test_on_its_side_a_tap_goes_between_the_cloud_and_the_conversation(phone):
    pg = phone(734, 331)
    _reply(pg)
    pg.wait_for_function("getComputedStyle(document.querySelector('#log')).transform === 'none'")
    pg.touchscreen.tap(200, 64)
    pg.wait_for_function("!document.body.classList.contains('reading')")
    pg.touchscreen.tap(734 / 2, pg.evaluate("__scene()")["cloud"]["y"])
    pg.wait_for_function("document.body.classList.contains('reading')")


def test_turning_the_phone_there_and_back_leaves_nothing_behind(phone):
    pg = phone()
    before = pg.evaluate("__scene()")
    pg.set_viewport_size({"width": 734, "height": 331})
    pg.wait_for_function("__scene().H === 331")
    pg.evaluate(KEYBOARD, [141, 0, False])
    pg.wait_for_function("document.body.classList.contains('typing')")
    pg.set_viewport_size({"width": W, "height": FULL})
    pg.evaluate("() => { delete visualViewport.height; delete visualViewport.offsetTop; visualViewport.dispatchEvent(new Event('resize')); }")
    pg.wait_for_function(f"__scene().H === {FULL} && !document.body.classList.contains('typing')")
    after = pg.evaluate("__scene()")
    assert after["cloud"] == pytest.approx(before["cloud"], abs=.5) and after["phone"] == before["phone"]


def test_a_long_draft_is_all_there_after_a_turn(phone):
    pg = phone()
    pg.fill("#ask", "Please look at the disk and at the memory of the server, " * 2)
    high = pg.evaluate("document.querySelector('#ask').offsetHeight")
    pg.set_viewport_size({"width": 734, "height": 331})
    pg.wait_for_function("h => { const a = document.querySelector('#ask'); return a.offsetHeight < 60 && a.offsetHeight < h && a.scrollHeight <= a.clientHeight + 1; }", arg=high)
    pg.set_viewport_size({"width": W, "height": FULL})
    pg.wait_for_function("h => document.querySelector('#ask').offsetHeight === h", arg=high)


def test_a_turn_that_is_told_before_the_page_has_its_new_size(phone):
    pg = phone()
    # Safari may say "resize" while the page still has its old size, and nothing after that
    pg.add_init_script("addEventListener('resize', e => e.stopImmediatePropagation(), true);")
    pg.reload()
    pg.wait_for_function("window.__ready")
    pg.set_viewport_size({"width": 734, "height": 331})
    pg.wait_for_function("[...document.querySelectorAll('canvas')].some(c => c.clientWidth === 734 && c.clientHeight === 331)", timeout=6000)
    assert "phone" in pg.evaluate("__scene()")["phone"]


@pytest.mark.parametrize("width, height, touch", [(W, FULL, True), (734, 331, True), (1000, 600, False)])
def test_no_browser_enlarges_the_text_by_itself(phone, width, height, touch):
    pg = phone(width, height, touch=touch)
    assert pg.evaluate("getComputedStyle(document.documentElement).webkitTextSizeAdjust") == "100%"
    if touch:
        assert pg.evaluate("parseFloat(getComputedStyle(document.querySelector('#ask')).fontSize)") >= 16, "or an iPhone zooms in on it"


def test_a_short_window_on_a_computer_keeps_the_size_of_its_boxes(phone):
    pg = phone(1280, 420, touch=False)
    assert pg.evaluate("__scene()")["boxes"][0]["w"] > 40
    pg = phone(900, 420, touch=False)                # narrow too: a mouse is not a phone
    assert "phone" not in pg.evaluate("__scene()")["phone"] and pg.is_visible("#tab")


def test_with_little_room_a_menu_and_a_card_keep_their_upper_edge_on_the_page(phone):
    pg = _thinking(phone)
    pg.set_input_files("#pick", [{"name": f"notes-{i}.txt", "mimeType": "text/plain", "buffer": b"x"} for i in range(4)])
    pg.wait_for_function("document.querySelector('#chips').offsetHeight > 0")
    pg.wait_for_timeout(300)
    pg.evaluate("() => { const d = document.createElement('div'); d.style.height = '900px'; document.querySelector('.tile').append(d); }")
    pg.evaluate(KEYBOARD, [SEEN, 0, False])
    pg.wait_for_function("document.body.classList.contains('typing')")
    pg.wait_for_function(STILL)
    assert pg.evaluate(PLACE, ".tile")["top"] >= pg.evaluate(PLACE, "#tab")["bottom"] - 1
    pg.evaluate(KEYBOARD, [300, 0, False])
    pg.wait_for_function("document.querySelector('#composer').getBoundingClientRect().bottom <= 300")
    pg.evaluate("document.querySelector('#plus').click()")
    assert pg.evaluate(PLACE, "#files")["top"] >= 0


def test_a_phone_that_cannot_draw_the_cloud_still_has_the_whole_chat(phone):
    pg = phone(webgl=False)
    chat, ask = pg.evaluate(PLACE, "#chat"), pg.evaluate(PLACE, "#composer")
    assert chat["top"] < 70 and ask["bottom"] <= FULL
    _reply(pg, "Without a picture.")
    assert "Without a picture." in pg.inner_text("#log")
