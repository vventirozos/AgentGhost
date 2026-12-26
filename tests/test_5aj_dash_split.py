"""§5AJ: the dashboard without its boxes. On a computer the cloud stands free in the middle, Ghost's replies on its left and what was asked
on its right; in a narrow window and on a phone the conversation lies over the cloud. The real page and the real scene."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_interface_dash_sessions as H  # noqa: E402
from test_5ae_dash_phone import phone  # noqa: E402,F401
from test_dash_arcs import _answer, _ask  # noqa: E402
from test_interface_dash_sessions import _frame, _live_stream, browser  # noqa: E402,F401

READING = "document.body.classList.contains('reading')"
SLID = "getComputedStyle(document.querySelector('#log')).transform === 'none'"
LONG = "\n\n".join(f"Paragraph {n}. The boat leaves at ten past eight and the wind is calm until four in the afternoon." for n in range(1, 25))
MSGS = """() => [...document.querySelectorAll('#log > .msg')].map(e => { const b = e.getBoundingClientRect();
  return { mine: e.classList.contains('user'), left: b.left, right: b.right, top: b.top, bottom: b.bottom }; })"""


@pytest.fixture
def desk(phone):  # noqa: F811
    def make(width=1400, height=700, **more):
        pg = phone(width, height, touch=False, **more)
        _live_stream(pg)
        return pg
    return make


def _say(pg, asked, answer):
    _ask(pg, asked)
    _answer(pg, answer)
    pg.wait_for_function(READING + " && " + SLID)


@pytest.mark.parametrize("width, height", [(1160, 700), (1512, 860), (2560, 1300)])
def test_replies_stand_left_of_the_cloud_and_questions_right_of_it(desk, width, height):
    pg = desk(width, height)
    _say(pg, "hello", "word " * 150)
    s = pg.evaluate("__scene()")
    asked, reply = pg.evaluate(MSGS)
    assert asked["mine"] and not reply["mine"]
    assert abs(asked["top"] - reply["top"]) < 2, "side by side"
    assert reply["left"] < 50 and width - asked["right"] < 50, "at the edges, also a single word"
    r = s["cloud"]["r"]
    assert reply["right"] < width / 2 - r * .75 and asked["left"] > width / 2 + r * .75, "the middle is the cloud's"
    assert reply["right"] - reply["left"] > min(880, width * .33), "wide enough to read"
    assert s["fade"] == 1, "nothing is written over the cloud: it is not dimmed"
    assert r > height * .25


def test_a_short_conversation_starts_above_the_message_box(desk):
    pg = desk()
    _say(pg, "hello", "Hi.")
    last = pg.evaluate(MSGS)[-1]
    assert 0 < pg.evaluate("document.querySelector('#composer').getBoundingClientRect().top") - last["bottom"] < 60


def test_a_message_that_was_waiting_or_came_twice_keeps_to_its_row(desk):
    pg = desk()
    for n in range(3):
        _say(pg, f"Question {n}", f"Answer {n}")
    m = pg.evaluate(MSGS)
    assert [x["mine"] for x in m] == [True, False] * 3
    tops = [x["top"] for x in m]
    assert all(abs(tops[i] - tops[i + 1]) < 2 for i in (0, 2, 4)) and tops[0] < tops[2] < tops[4]


def test_beside_a_long_question_the_reply_is_in_view_and_no_row_covers_another(desk):
    pg = desk()
    _say(pg, LONG, "The short answer.")
    ask, reply = pg.evaluate(MSGS)
    assert ask["bottom"] - ask["top"] < 330, "folded"
    assert 50 < reply["top"] < 640
    pg.click(".long .all")
    assert pg.inner_text(".long .all") == "Show less"
    _say(pg, "One more", "word " * 900)
    _say(pg, "And one", "The end.")
    walk = pg.evaluate("""async () => { const log = document.querySelector('#log'), V = log.getBoundingClientRect(), bad = []; let long = 0;
      for (let y = 0; y <= log.scrollHeight - log.clientHeight; y += 70) { log.scrollTop = y; await new Promise(r => setTimeout(r, 40));
        const m = [...log.children].map(e => ({ row: +e.style.gridRow, mine: e.classList.contains('user'), b: e.getBoundingClientRect() }));
        for (const a of m) for (const c of m) { if (a === c) continue;
          if (a.mine === c.mine && a.row < c.row && a.b.bottom > c.b.top + 1) bad.push(['over', y, a.row, c.row]);
          if (a.row === c.row && a.b.height < c.b.height) { if (a.b.top < c.b.top - 1 || a.b.bottom > c.b.bottom + 1) bad.push(['out of its row', y, a.row]);
            if (c.b.top < V.top && c.b.bottom > V.top + a.b.height + 30) { long++; if (a.b.top < V.top) bad.push(['out of view', y, a.row]); } } } }
      return { bad, long }; }""")
    assert walk["long"] > 10 and not walk["bad"], walk["bad"][:5]


@pytest.mark.parametrize("width", [1000, 393])
def test_a_window_made_narrower_puts_every_question_above_its_reply(desk, width):
    pg = desk()
    for n in range(4):
        _say(pg, f"Question {n}", "word " * 500)
    assert pg.locator(".pin").count() == 4
    pg.set_viewport_size({"width": width, "height": 700})
    pg.wait_for_function("!document.body.classList.contains('split') && !document.querySelector('.pin')")
    m = pg.evaluate(MSGS)
    assert all(a["bottom"] <= b["top"] for a, b in zip(m, m[1:]))
    pg.set_viewport_size({"width": 1400, "height": 700})
    pg.wait_for_function("document.querySelectorAll('.pin').length === 4")


def test_an_opened_message_beside_a_longer_reply_can_be_read_to_its_end(desk):
    pg = desk()
    _say(pg, LONG + LONG, "word " * 3500)
    pg.evaluate("document.querySelector('#log').scrollTop = 0")
    pg.click(".long .all")
    ask, reply = pg.evaluate(MSGS)
    assert 700 < ask["bottom"] - ask["top"] < (reply["bottom"] - reply["top"]) - 900
    pg.evaluate("h => document.querySelector('#log').scrollTop = h", ask["bottom"] - ask["top"])
    pg.wait_for_timeout(150)
    less, view = (pg.evaluate("q => { const b = document.querySelector(q).getBoundingClientRect(); return [b.top, b.bottom]; }", q) for q in (".long .all", "#log"))
    assert view[0] < less[0] and less[1] < view[1], "its end stays in view beside the reply"


def test_scrolling_a_long_conversation_changes_only_what_is_at_the_edge(desk):
    pg = desk()
    pg.evaluate("""() => { const log = document.querySelector('#log'); for (let n = 0; n < 150; n++) for (const who of ['user', 'bot']) {
      const e = document.createElement('div'); e.className = 'msg ' + who; e.textContent = who === 'bot' ? 'word '.repeat(200) : 'Question ' + n; log.append(e); } }""")
    pg.wait_for_function("document.querySelectorAll('.pin').length === 150")
    pg.evaluate("document.querySelector('#log').scrollTop = 9000")
    pg.wait_for_timeout(200)
    changed = pg.evaluate("""async () => { const log = document.querySelector('#log'); let n = 0; const m = new MutationObserver(l => n += l.length);
      m.observe(log, { subtree: true, attributes: true, attributeFilter: ['style', 'class'] }); log.scrollTop += 40; await new Promise(r => setTimeout(r, 300)); return n; }""")
    assert changed < 6, "every older message is laid out again at each scroll"


@pytest.mark.parametrize("height", [600, 330])
def test_a_card_never_covers_its_own_dot_nor_the_message_box(desk, height):
    pg = desk(1200, height)
    _ask(pg, "One")
    for n in range(9):
        pg.evaluate("t => window.__push(t)", _frame(seq=n, tools={"execute": 1}, summary=f"Ran the command number {n} and looked at what it printed"))
    _answer(pg, "word " * 90)
    pg.wait_for_function(SLID)
    dot = pg.locator('.fold .dot[data-tool="Code Sandbox"]')
    dot.click()
    pg.wait_for_selector(".tile.tip")
    pg.wait_for_timeout(250)
    card, at, ask = (pg.evaluate("q => { const b = document.querySelector(q).getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; }", q) for q in (".tile.tip", ".fold .dot", "#composer"))
    assert card[0] >= at[2] or card[2] <= at[0] or card[1] >= at[3] or card[3] <= at[1], (card, at)
    assert card[3] <= ask[1] and card[1] >= 50
    pg.keyboard.press("Escape")
    pg.wait_for_timeout(500)
    assert not pg.query_selector(".tile")


def test_a_long_message_is_folded_on_a_phone_too_and_copied_whole(phone):  # noqa: F811
    pg = phone()
    _live_stream(pg)
    _say(pg, LONG, "Ok.")
    ask, reply = pg.evaluate(MSGS)
    assert ask["bottom"] - ask["top"] < 330 and reply["top"] > 0
    assert LONG.split("\n")[-1] in pg.evaluate("document.querySelector('.long').textContent"), "folded, not cut"
    assert not pg.locator(".msg.bot .long").count()


def test_esc_and_a_click_leave_the_conversation_where_it_is(desk):
    pg = desk()
    _say(pg, "hello", "Hi.")
    assert not pg.is_visible("#more"), "there is nothing to swap"
    _say(pg, "more", "word " * 900)
    pg.evaluate("document.querySelector('#log').scrollTop = 300")
    pg.wait_for_timeout(200)
    for at in ((700, 300), (300, 120), (1300, 200)):
        pg.mouse.click(*at)
        assert pg.evaluate(READING) is True
    assert pg.evaluate("document.querySelector('#log').scrollTop") == 300, "and where one was reading"
    pg.keyboard.press("Escape")
    assert pg.evaluate(READING) is True
    pg.click("#new")
    assert pg.evaluate(READING) is False


def test_the_first_question_is_beside_the_cloud_at_once(desk):
    pg = desk()
    _ask(pg, "hello")
    pg.wait_for_function(READING + " && " + SLID, timeout=5000)
    (asked, *_) = pg.evaluate(MSGS)
    assert asked["mine"] and 1400 - asked["right"] < 50 and pg.is_visible(".msg.user")
    _answer(pg, "Hi.")


def test_a_narrow_window_has_the_text_over_the_cloud_and_a_way_to_hide_it(desk):
    pg = desk(1000, 700)
    _say(pg, "hello", "Hi.")
    s = pg.evaluate("__scene()")
    assert "split" not in s["phone"] and s["fade"] < .6
    ask, reply = pg.evaluate(MSGS)
    assert reply["top"] >= ask["bottom"], "one under the other"
    pg.click("#more")
    assert pg.evaluate(READING) is False
    pg.set_viewport_size({"width": 1400, "height": 700})
    pg.wait_for_function(READING, timeout=6000)      # with room for both sides it is back
    pg.set_viewport_size({"width": 1000, "height": 700})
    pg.wait_for_function("!document.body.classList.contains('split')")
    pg.mouse.click(30, 300)
    pg.keyboard.press("Escape")
    assert pg.evaluate(READING) is False or pg.is_visible("#more")


@pytest.mark.parametrize("width", [1200, 1000])
def test_esc_stops_the_voice_and_only_the_voice(browser, width):  # noqa: F811
    from test_5ac_dash_face import _tone
    ctx = browser.new_context(viewport={"width": width, "height": 700}, service_workers="block")
    pg, agent = ctx.new_page(), H.Agent()
    pg.set_default_timeout(20000)
    pg.route("**/*", agent.route)
    pg.route("**/api/tts", lambda r: r.fulfill(body=_tone(), content_type="audio/wav"))
    pg.add_init_script("localStorage.setItem('ghost_dash_sound', '1')")
    pg.goto("http://localhost/dash")
    pg.wait_for_function("window.__ready")
    _live_stream(pg)
    _ask(pg, "One")
    push = lambda t: pg.evaluate("t => window.__push(t)", "data: " + json.dumps({"choices": [{"delta": {"content": t}}]}) + "\n\n")
    push("Here is the first sentence of the reply. And the second one. ")
    pg.wait_for_function("document.querySelector('.msg.bot canvas') && !document.querySelector('.msg.bot canvas').hidden")
    pg.keyboard.press("Escape")
    pg.wait_for_function("document.querySelector('.msg.bot canvas').hidden")
    assert pg.evaluate("document.querySelector('#go').title") == "Stop", "the reply goes on"
    push("And a third one that is not read. ")
    pg.wait_for_function("document.querySelector('.msg.bot .say').textContent.includes('third')")
    pg.wait_for_timeout(500)
    assert pg.evaluate("document.querySelector('.msg.bot canvas').hidden"), "quiet for the rest of this reply"
    _answer(pg, "End.")
    assert "first sentence" in pg.inner_text(".msg.bot .say") and pg.evaluate(READING) is True
    pg.keyboard.press("Escape")
    assert pg.evaluate(READING) is True
    _ask(pg, "Two")
    push("The next reply is read aloud again. ")
    pg.wait_for_function("!document.querySelector('.msg.bot:last-child canvas').hidden")
    pg.keyboard.press("Escape")
    pg.wait_for_function("document.querySelector('.msg.bot:last-child canvas').hidden")
    assert pg.evaluate(READING) is True
    ctx.close()


def test_the_pointer_on_the_cloud_shows_the_thinking_beside_a_reply_and_under_the_text_it_does_not(desk):
    pg = desk()
    _ask(pg, "One")
    pg.evaluate("t => window.__push(t)", _frame(seq=1, tools={"execute": 1}, summary="Ran a command", thinking="Look at the disk first."))
    _answer(pg, "Done.")
    pg.wait_for_function(SLID)
    y = pg.evaluate("__scene()")["cloud"]["y"]
    pg.mouse.move(700, y)
    pg.wait_for_selector(".tile.mind")
    assert "Look at the disk first." in pg.inner_text(".tile.mind")
    pg.mouse.move(700, 5)
    pg.wait_for_function("!document.querySelector('.tile')")
    assert pg.evaluate("__over()") == -1
    pg.mouse.move(*pg.evaluate("(() => { const b = document.querySelector('.msg.bot .say').getBoundingClientRect(); return [b.x + 5, b.y + 5]; })()"))
    assert pg.evaluate("__over()") == -1
    pg.set_viewport_size({"width": 1000, "height": 700})
    pg.wait_for_function("!document.body.classList.contains('split')")
    pg.evaluate("__scene()")
    pg.mouse.move(500, 250)
    pg.wait_for_timeout(500)
    assert pg.evaluate("__over()") == -1 and not pg.query_selector(".tile")


def test_a_dot_is_tapped_on_a_phone(phone):  # noqa: F811
    pg = phone()
    _live_stream(pg)
    _ask(pg, "One")
    pg.evaluate("t => window.__push(t)", _frame(seq=1, tools={"execute": 1, "web_search": 1}, summary="Ran and searched"))
    _answer(pg, "Done.")
    pg.wait_for_function(READING + " && " + SLID)
    a, b = pg.evaluate("[...document.querySelectorAll('.fold .dot')].map(e => { const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })")
    assert b[0] - a[0] >= 22, "a finger hits the one it means"
    pg.touchscreen.tap(a[0], a[1] + 10)
    pg.wait_for_selector(".tile.tip")
    card, ask = (pg.evaluate("q => { const r = document.querySelector(q).getBoundingClientRect(); return [r.left, r.right, r.top, r.bottom]; }", q) for q in (".tile.tip", "#composer"))
    assert card[0] == 12 and card[1] == 393 - 12 and card[3] < ask[2]
    pg.wait_for_timeout(700)
    assert pg.locator(".tile.tip").count() == 1, "it stays when the finger has gone"
    pg.touchscreen.tap(200, 90)
    pg.wait_for_function("!document.querySelector('.tile')")


def test_an_iphone_is_told_that_the_cloud_can_be_tapped(phone):  # noqa: F811
    """Safari there sends no click for a touch on something nobody listens to: the cloud hid the conversation and did not bring it back."""
    pg = phone()
    pg.add_init_script("""const add = EventTarget.prototype.addEventListener; window.__taps = [];
      EventTarget.prototype.addEventListener = function (t, ...a) { if (t === 'click') window.__taps.push(this); return add.call(this, t, ...a); };""")
    pg.reload()
    pg.wait_for_function("window.__ready")
    assert pg.evaluate("window.__taps.includes(document.querySelector('body > canvas'))")


TABLE = ("| Place | Address | Opens | Closes | Telephone | What people say about it |\n|---|---|---|---|---|---|\n"
         "| The blue house | 3 Upper road | 18:00 | 01:00 | 555 0102 | Small and loud, and very friendly to children on Sundays |\n")
NUMBERS = "| Month | Visitors | Boats |\n|---|---|---|\n| Jan | 120 | 14 |\n| Feb | 180 | 18 |\n| Mar | 260 | 25 |\n| Apr | 410 | 38 |\n"


@pytest.mark.parametrize("width, height", [(1170, 700), (1512, 860), (393, 695)])
def test_tables_code_and_charts_stay_in_their_column(phone, width, height):  # noqa: F811
    pg = phone(width, height, touch=width < 500)
    _live_stream(pg)
    _say(pg, "All", f"{NUMBERS}\n{TABLE}\n```python\n{'x = 1; ' * 60}\n```\n\nhttps://ferries.example/{'long/' * 30}")
    pg.wait_for_selector(".say .chart svg")
    got = pg.evaluate("""() => { const say = document.querySelector('.msg.bot .say'), S = say.getBoundingClientRect(), log = document.querySelector('#log');
      return { over: [...say.children].filter(e => { const b = e.getBoundingClientRect(); return b.right > S.right + 1 || b.left < S.left - 1; }).map(e => e.tagName), side: log.scrollWidth - log.clientWidth, say: say.scrollWidth - say.clientWidth,
        words: [...say.querySelectorAll('table')].at(-1).querySelector('td:last-child').offsetWidth }; }""")
    assert got["over"] == [] and got["side"] <= 0 and got["say"] <= 0, got
    assert got["words"] >= 180, "a cell of text is not squeezed to a word a line"


def test_a_chart_is_drawn_for_the_room_it_has(desk):
    pg = desk(1200, 700)
    _say(pg, "All", NUMBERS)
    pg.wait_for_selector(".say .chart svg")
    size = "(() => { const s = document.querySelector('.say .chart svg'); return s.getBoundingClientRect().width / s.viewBox.baseVal.width; })()"
    assert .93 < pg.evaluate(size) < 1.12, "its labels are as large as they were meant"
    before = pg.evaluate("document.querySelector('.say .chart svg').viewBox.baseVal.width")
    pg.set_viewport_size({"width": 1000, "height": 700})
    pg.wait_for_function("w => document.querySelector('.say .chart svg').viewBox.baseVal.width > w + 50", arg=before)
    assert .93 < pg.evaluate(size) < 1.2


def test_the_row_at_the_top_is_quiet_until_it_is_needed(desk):
    pg = desk()
    look = "q => { const c = getComputedStyle(document.querySelector(q)), m = s => Math.max(...s.match(/[\\d.]+/g).slice(0, 3)); return { bg: c.backgroundColor, light: m(c.color) }; }"
    pg.mouse.move(700, 300)
    pg.wait_for_timeout(400)
    for q in ("#tab", "#new", "#bell"):
        s = pg.evaluate(look, q)
        assert s["bg"] == "rgba(0, 0, 0, 0)" and 90 < s["light"] < 170, (q, s)
    pg.hover("#new")
    pg.wait_for_function(f"({look})('#new').light > 210")
    pg.evaluate("document.querySelector('#bell').append(document.createElement('b'))")      # something new
    pg.wait_for_function(f"({look})('#bell').light > 210")


def test_the_home_screen_shows_the_ghost(phone):  # noqa: F811
    """§5AM: without an icon named in the page an iPhone may put a letter or a small picture of the page on its home screen."""
    pg = phone()
    href, title = pg.evaluate("[document.querySelector('link[rel=apple-touch-icon]').getAttribute('href'), document.querySelector('meta[name=apple-mobile-web-app-title]').content]")
    assert title == "Ghost"
    assert href.startswith("/static/") and "?" not in href, "Safari has skipped icons with a query"
    png = (Path(H.__file__).resolve().parents[1] / "interface" / href.lstrip("/")).read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and int.from_bytes(png[16:20], "big") == int.from_bytes(png[20:24], "big") == 180
