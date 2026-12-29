"""§5BD, second round: what belongs to a step and what does not, a click that was done and got no answer, the tab a step
works in, several files at once. The real tool and the real runner with this machine's Chromium, an invented site."""
import asyncio
import gzip
import json
import os
import re
import time

import pytest

from tests import _5bd_web as W
from tests._5bd_web import page
from tests.test_5bd_browser_steps import READ, S, click, net, web  # noqa: F401 — the fixtures

ASK = "document.getElementById('out').textContent=confirm('Cancel your subscription?')?'CANCELLED':'kept'"


async def _no_answer(w):
    await asyncio.sleep(40)


async def _drip(w):
    w.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/zip\r\nContent-Disposition: attachment; filename=drip.zip\r\n"
            b"Connection: close\r\n\r\n")
    while True:
        w.write(b"x" * 1000)
        await w.drain()
        await asyncio.sleep(0.1)


def _big(name):
    """30 MB, of which the last byte takes its time: two of them are under way together."""
    async def send(w):
        w.write(f"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: 30000000\r\n"
                f"Content-Disposition: attachment; filename={name}\r\nConnection: close\r\n\r\n".encode())
        w.write(b"z" * 29_999_999)
        await w.drain()
        await asyncio.sleep(1.2)
        w.write(b"z")
        await w.drain()
    return send


page("/timer", f"""<title>T</title><button id=b>b</button><p id=out>-</p><button id=slow disabled>s</button>
<script>setTimeout(()=>{{{ASK};window.open('/other')}},1500);setTimeout(()=>slow.disabled=false,2500)</script>""")
page("/orders", """<title>Orders</title><form method=post action=/deleted><button id=del
onclick="return confirm('Delete order 7?')">Delete</button></form><button id=answered
onclick="fetch('/saved').then(()=>document.title='answer '+confirm('Save it?'))">Save</button><button id=freeze
onclick="fetch('/bought');setTimeout(()=>{const t=Date.now();while(Date.now()-t<12000);},100)">f</button>""")
page("/deleted", stream=_no_answer)
page("/saved", "{}", ctype="application/json", delay=1.2)
page("/opener", "<title>O</title><button id=buy onclick=\"fetch('/bought');window.open('/self')\">Buy</button>order page")
page("/bought", "{}")
page("/self", "<title>Self</title>x<script>setTimeout(()=>close(),30)</script>")
page("/form", """<title>Form</title><form action=/sent><input id=n name=n><button id=go>Send</button></form>
<a id=terms href=/terms target=_blank>Terms</a><a id=both href=# onclick="window.open('/advert');location='/order-page'">b</a>
<a id=two href=# onclick="window.open('/advert');window.open('/terms')">t</a>""")
page("/terms", "<title>Terms</title>the terms<button id=x onclick='window.close()'>x</button>")
page("/advert", "<title>Advert</title>an advert")
page("/order-page", "<title>Order page</title>your order")
page("/sent", "<title>Sent</title>your form was sent")
page("/app", "<title>App</title><button id=b>go</button><p id=out></p><img src=/pic><script>"
     "onload=()=>{b.onclick=()=>out.textContent='STARTED'}</script>")
page("/pic", "x", ctype="image/png", delay=1.0)
page("/tracker", "<title>Tr</title><button id=b onclick=\"fetch('/hangs')\">b</button>")
page("/hangs", stream=_no_answer)
page("/tracked", "<title>Tk</title><button id=b onclick=\"fetch('http://count-example.org/hangs',{mode:'no-cors'})"
     "\">b</button>")
page("/boxless", "<title>Bx</title><button id=b style='display:contents' onclick=\"document.title='HIT'\">b</button>")
page("/both", "<title>B</title><script>confirm('Go on?')</script><button id=b onclick=\"document.title='answer '+"
     "confirm('Go on?')\">b</button>")
page("/frames", "<title>F</title>text" + "".join(
    f"<iframe name=f{i} src=/{u} width=300 height=90></iframe>" for i, u in enumerate(["hangs", "inframe", "hangs"])))
page("/inframe", "<body>price 42")
page("/choice", "<title>C</title><select id=s onchange=\"document.title='chose '+this.value\"><option value=9>-"
     "<option value=0>1<option value=1>2</select>")
page("/files", """<title>Files</title><button id=many onclick="for(let i=0;i<10;i++)save('/part'+i)">m</button>
<button id=two onclick="save('/big0');setTimeout(()=>save('/big1'),150)">t</button>
<button id=notes onclick="for(let i=0;i<10;i++)alert('note '+i);confirm('Go on?');save('/part1')">n</button>
<button id=drip onclick="save('/drip')">d</button><a id=gz href=/table.csv.gz>g</a><a id=login href=/data.gz>l</a><a id=plain href=/data.dat.gz>p</a>
<a id=away href=/part1 onclick="setTimeout(()=>location='/other',300)">a</a>
<script>function save(u){const a=document.createElement('a');a.href=u;a.download='';document.body.append(a);a.click()}
</script>""")
for _i in range(10):
    page(f"/part{_i}", f"a,b\n{_i},2\n", ctype="text/csv",
         headers={"Content-Disposition": f"attachment; filename=part{_i}.csv"})
for _i in range(2):
    page(f"/big{_i}", stream=_big(f"big{_i}.bin"))
page("/drip", stream=_drip)
page("/table.csv.gz", gzip.compress(b"id,name\n1,Elena\n"), ctype="text/csv", headers={
    "Content-Encoding": "gzip", "Content-Disposition": "attachment; filename=table.csv.gz"})
page("/data.gz", gzip.compress(b"<!doctype html><html>please sign in</html>"), ctype="application/octet-stream",
     headers={"Content-Disposition": "attachment; filename=data.gz"})
page("/data.dat.gz", gzip.compress(b"<!doctype html><html>please sign in</html>"), headers={
    "Content-Encoding": "gzip", "Content-Disposition": "attachment; filename=data.dat.gz"})
page("/events", """<title>E</title><button id=a>a</button><button id=c>c</button><input id=i><p id=late></p><script>n={};
for(const e of ['pointerdown','pointerup','pointermove','pointerover','mousedown','mouseup','mousemove','mouseover','click',
'dblclick','keydown','keyup','keypress','focusin','input'])addEventListener(e,()=>{n[e]=(n[e]||0)+1},true)</script>""")
page("/busy", """<title>B</title><button id=b onclick="const t=Date.now();while(Date.now()-t<4000);this.textContent='DONE'">b
</button><button id=x onclick="const r=new XMLHttpRequest();r.open('GET','/four',false);r.send();this.textContent='SAVED'">x
</button>""")
page("/four", "{}", ctype="application/json", delay=4.0)
page("/shop", """<title>Shop</title><form action=/ordered><button type=submit>Order</button></form>
<a id=in href=/slow-login target=_blank>sign in</a>""")
page("/slow-login", """<title>Login</title><div id=d>…</div><script>setTimeout(()=>{d.innerHTML=
'<button type=submit onclick="this.textContent=\\'SIGNED IN\\'">Go</button>'},2500)</script>""")
page("/ordered", "<title>Ordered</title>ORDER PLACED")
page("/drive", "<title>D</title>the news<iframe src=/part1></iframe><script src=/slow.js></script>")
page("/slow.js", "1", ctype="text/javascript", delay=1.2)
page("/redrawn", """<title>R</title><div id=h><input id=i disabled><select id=s disabled><option>-</select></div><script>
setTimeout(()=>{h.innerHTML='<input id=i><select id=s><option value=a>A<option value=b>B</select>'},1200)</script>""")
page("/export", """<title>X</title><button id=e onclick="fetch('/four').then(()=>{const a=document.createElement('a');
a.href=window.URL.createObjectURL(new Blob(['x,y']));a.download='export.csv';a.click()})">e</button>""")
page("/covered", """<title>C</title><style>#o{position:fixed;inset:0}#m{position:absolute;animation:a .6s 1}@keyframes a{from{left:0}to{left:300px}}</style><button id=m
onclick="this.textContent='HIT'">m</button><div id=host style="padding-top:100px"></div><div id=wc style="display:inline-block">
</div><div id=o></div><script>wc.attachShadow({mode:'open'}).innerHTML='<button>w</button>';wc.onclick=()=>wc.title='OWN';
setTimeout(()=>document.title='answer '+confirm('Cancel your subscription?'),800);host.attachShadow({mode:'open'}).innerHTML='<button id=in>s</button>';host.shadowRoot.getElementById('in').onclick=
e=>e.target.textContent='SHADOW';setTimeout(()=>o.remove(),1300)</script>""")


def _asked(path):
    return [p for p, _h in W.HITS].count(path)


# ── what belongs to a step ──

@pytest.mark.parametrize("steps", [
    [click("#b"), {"action": "sleep", "ms": 2200}, READ],
    [click("#slow"), READ],                                           # the timer asks while the click waits
])
def test_a_timers_question_is_no_consequence_of_a_step(web, steps):  # noqa: F811
    """Fails where a step owns what the page does through the next `sleep`, or before its click happened: the page's
    own "Cancel your subscription?" was answered yes and its popup followed."""
    r = str(web.steps("/timer", *steps))
    assert "kept" in r and "CANCELLED" not in r and f"FINAL_URL: {S}/timer" in r
    assert 'ASKED BY ITSELF: "Cancel your subscription?" and was answered: no' in r


def test_a_question_after_the_steps_own_request_is_the_steps(web):  # noqa: F811
    """Fails where a question that comes with the answer to the click's request, after 1.2 s, is told no."""
    r = str(web.steps("/orders", click("#answered"), READ))
    assert "FINAL_TITLE: answer true" in r and 'THE PAGE ASKED: "Save it?" and was answered: yes' in r


def test_the_clicks_question_is_answered_though_the_page_asked_the_same_before(web):  # noqa: F811
    """Fails where a question that was also asked on load is told no when the click asks it."""
    r = str(web.steps("/both", click("#b"), READ))
    assert "FINAL_TITLE: answer true" in r and "ASKED BY ITSELF" in r


# ── a click that was done ──

@pytest.mark.parametrize("how", ["click", "interact"])
def test_a_click_that_was_sent_is_not_a_click_that_failed(web, how):  # noqa: F811
    """Fails where a POST without an answer reads "never became clickable": it was sent, the question answered yes,
    and the text invited a second deletion."""
    t = time.monotonic()
    r = (web("click", "/orders", selector="#del", timeout_ms=4000) if how == "click" else
         web.steps("/orders", click("#del"), READ, timeout_ms=4000))
    assert _asked("/deleted") == 1 and "never became" not in str(r) and time.monotonic() - t < 25
    assert '"Delete order 7?" and was answered: yes' in str(r) and r.status.value == "partial"
    assert "WAS done" in str(r) and "twice" in str(r) and f"{S}/deleted" in str(r)
    assert "only what followed failed" not in str(r)                  # what is missing is named: the answer


def test_a_page_that_freezes_after_the_click_does_not_hide_the_click(web):  # noqa: F811
    """Fails where the click was done, the page cannot be read any more, and the result reads as a failed click."""
    r = web("click", "/orders", selector="#freeze", timeout_ms=5000)
    assert _asked("/bought") == 1 and "THE CLICK WAS DONE, only what followed failed" in str(r)
    assert r.status.value == "partial"


def test_a_click_runs_once_though_its_page_closes_itself(web):  # noqa: F811
    """Fails where the error of a page that closed itself is taken for a browser that did not start: a second run."""
    for _ in range(3):
        W.HITS.clear()
        web.box.said.clear()
        r = str(web("click", "/opener", selector="#buy"))
        assert _asked("/bought") == 1 and len(web.box.said) == 1
        assert "STATUS: ERROR" not in r and "order page" in r


@pytest.mark.parametrize("said,runs", [
    ("TargetClosedError: BrowserType.launch_persistent_context: Target page, context or browser has been closed", 2),
    ("TargetClosedError: Page.title: Target page, context or browser has been closed", 1),
])
def test_only_a_browser_that_did_not_start_is_started_again(web, monkeypatch, said, runs):  # noqa: F811
    from ghost_agent.tools import browser as BT
    n = []

    async def quick(_s):
        return None
    monkeypatch.setattr(BT.asyncio, "sleep", quick)
    monkeypatch.setattr(BT, "_parse_runner_output", lambda *_a: (n.append(1), (False, {"error": said}))[1])
    web.box.execute = lambda *a, **k: ("", 0)
    web("click", "/opener", selector="#buy")
    assert len(n) == runs


def test_a_page_sees_each_event_of_a_step_once(web):  # noqa: F811
    """Fails where the wait for the button sends the page a click of its own: a listener on `window` counted two."""
    count = {"action": "evaluate", "js": "n"}

    def seen(step):
        r = str(web.steps("/events", step, count))
        return json.loads(re.search(r"VALUE: ({.*})", r)[1])
    move = {"pointermove": 1, "mousemove": 1, "pointerover": 1, "mouseover": 1, "focusin": 1}
    assert seen(click("#a")) == {**move, "pointerdown": 1, "mousedown": 1, "pointerup": 1, "mouseup": 1, "click": 1}
    assert seen({"action": "dblclick", "selector": "#c"}) == {
        **move, "pointerdown": 2, "mousedown": 2, "pointerup": 2, "mouseup": 2, "click": 2, "dblclick": 1}
    assert seen({"action": "fill", "selector": "#i", "text": "Kos"}) == {"focusin": 1, "input": 1}
    assert seen({"action": "press", "selector": "#i", "key": "k"}) == {
        "focusin": 1, "input": 1, "keydown": 1, "keypress": 1, "keyup": 1}


def test_a_click_waits_for_what_moves_and_what_covers(web):  # noqa: F811
    """Fails where the click lands on a cover or beside a moving button, is long in coming to one in a shadow root, or
    owns the question a timer asks while the click still waits for the cover to go."""
    t = time.monotonic()
    r = str(web.steps("/covered", click("#m"), click("#in"), click("#wc"), {"action": "evaluate", "js":
                      "wc.title + ' ' + m.textContent + ' ' + host.shadowRoot.getElementById('in').textContent"}))
    assert "OWN HIT SHADOW" in r and "FINAL_TITLE: answer false" in r and time.monotonic() - t < 6


@pytest.mark.parametrize("sel,says", [("#b", "DONE"), ("#x", "SAVED")])
def test_a_handler_that_takes_its_time_is_no_error(web, sel, says):  # noqa: F811
    """Fails where a click whose handler works for 4 s, or asks the server and waits, ends after 3 s as an error."""
    r = web("click", "/busy", selector=sel, timeout_ms=15000)
    assert "STATUS: OK" in str(r) and says in str(r)
    assert "2 OK, 0 errors" in str(web.steps("/busy", click(sel), READ, timeout_ms=15000))


def test_an_unknown_key_was_not_pressed(web):  # noqa: F811
    r = str(web.steps("/events", {"action": "press", "selector": "#i", "key": "Entr"}))
    assert "Unknown key" in r and "WAS done" not in r


def test_the_page_of_a_goto_is_not_the_late_page_of_a_click(web):  # noqa: F811
    page("/to-never", "<title>L</title><a id=a href=/deleted>x</a>")
    r = str(web.steps("/to-never", click("#a"), {"action": "goto", "url": S + "/other"}, READ, timeout_ms=2000))
    assert "CAME LATE" not in r and "HAS NOT ANSWERED" in r and "text of the other page" in r


def test_a_field_the_page_draws_anew_is_filled(web):  # noqa: F811
    """Fails where the disabled field is held on to while the page puts a new one in its place."""
    pick = {"action": "select", "selector": "#s", "value": "b"}
    r = str(web.steps("/redrawn", {"action": "fill", "selector": "#i", "text": "Elena"}, pick,
                      {"action": "evaluate", "js": "i.value + ' ' + s.value"}))
    assert "Elena b" in r and "0 errors" in r
    assert "0 errors" in str(web.steps("/redrawn", pick))


# ── the tab a step works in ──

def test_the_step_after_a_terms_tab_works_on_the_form(web):  # noqa: F811
    """Fails where [fill, click "Terms" (a new tab), click "Send"] looks for "Send" on the terms."""
    r = str(web.steps("/form", {"action": "fill", "selector": "#n", "text": "Elena"}, click("#terms"), click("#go"),
                      READ))
    assert _asked("/sent?n=Elena") == 1 and "TEXT: your form was sent" in r
    assert "BACK TO THE TAB BEFORE: '#go' is not on " + S + "/terms" in r


def test_a_slow_sign_in_tab_gets_the_click_that_is_meant_for_it(web):  # noqa: F811
    """Fails where the browser goes back too early: the shop's own form was sent instead of the sign-in."""
    r = str(web.steps("/shop", click("#in"), click("button[type=submit]"), READ))
    assert _asked("/ordered") == 0 and "SIGNED IN" in r


def test_a_page_that_moved_on_itself_stays_the_page(web):  # noqa: F811
    """Fails where an advert opened beside the page the click led to takes its place."""
    r = str(web("click", "/form", selector="#both"))
    assert "TITLE: Order page" in r and f"NEW TAB: this also opened {S}/advert, the browser is not on it" in r


def test_only_the_last_of_several_tabs_is_the_one_the_browser_is_on(web):  # noqa: F811
    r = str(web("click", "/form", selector="#two"))
    assert r.count("the browser is on it now") == 1 and f"opened {S}/terms, and the browser is on it now" in r
    assert f"also opened {S}/advert" in r


def test_a_closed_tab_gives_way_to_the_one_it_came_from(web):  # noqa: F811
    """Fails where the last tab in the list (the page's own popup) is taken for the one before."""
    page("/with-popup", "<title>Main</title>main<a id=t href=/terms target=_blank>t</a>"
         "<script>setTimeout(()=>window.open('/advert'),700)</script>")
    r = str(web.steps("/with-popup", click("#t"), {"action": "sleep", "ms": 1200}, click("#x"), READ))
    assert "FINAL_TITLE: Main" in r and f"back on {S}/with-popup" in r


# ── waiting ──

def test_a_click_after_goto_finds_a_page_that_has_loaded(web):  # noqa: F811
    """Fails where the click comes before the page's `load`, when nothing listens to it yet."""
    r = str(web("interact", actions=[{"action": "goto", "url": S + "/app"}, click("#b"), READ]))
    assert "STARTED" in r


def test_a_request_that_hangs_does_not_slow_every_click(web):  # noqa: F811
    """Fails where each click waits 3 s for a tracker: 20 s for six clicks."""
    t = time.monotonic()
    r = str(web.steps("/tracker", *[click("#b")] * 6, READ))
    assert "7 OK, 0 errors" in r and time.monotonic() - t < 11


def test_a_trackers_hanging_request_does_not_hold_the_last_click(web):  # noqa: F811
    """Fails where a single click waits 10 s for a request to another site; the page's own site may be making a file."""
    t = time.monotonic()
    r = str(web("click", "/tracked", selector="#b", timeout_ms=15000))
    assert "ERR" not in r and any("/hangs" in str(h) for h in W.HITS) and time.monotonic() - t < 8


def test_an_element_without_a_box_is_clicked_at_once(web):  # noqa: F811
    """Fails where `display: contents` reads as "not shown" until the time is up."""
    t = time.monotonic()
    r = str(web.steps("/boxless", click("#b"), READ, timeout_ms=15000))
    assert "HIT" in r and time.monotonic() - t < 8


def test_frames_are_read_together_and_a_silent_one_is_named(web):  # noqa: F811
    """Fails where one advert frame that never answers costs the reader the frames after it, or is not mentioned."""
    t = time.monotonic()
    r = str(web.steps("/frames", {"action": "wait_for_selector", "selector": "iframe[name=f1]"}, READ,
                      wait_until="commit"))
    assert re.search(r"f1 \(\d+ characters\)", r) and r.count("(not loaded yet, could not be read)") == 2
    assert time.monotonic() - t < 15


def test_a_list_takes_the_value_before_the_text(web):  # noqa: F811
    """Fails where `value: "1"` chooses the entry that shows 1 and has the value 0."""
    pick = {"action": "select", "selector": "#s"}
    assert "FINAL_TITLE: chose 1" in str(web.steps("/choice", {**pick, "value": "1"}))
    assert "FINAL_TITLE: chose 1" in str(web.steps("/choice", {**pick, "value": "2"}))


# ── files ──

def _here(web):  # noqa: F811
    return sorted(p.name for p in web.ws.iterdir() if p.is_file() and not p.name.startswith("."))


def test_a_click_that_sends_many_files_says_which_are_here(web):  # noqa: F811
    """Fails where all files are taken and "… and 52 more" counts files that are not there. Chromium itself stops
    after ten."""
    r = web("click", "/files", selector="#many")
    left = re.search(r"FILES NOT SAVED: 2 more \(([^)]*)\)", str(r))[1].split(", ")      # they come in any order
    assert len(_here(web)) == 8 == str(r).count("FILE SAVED") and r.status.value == "partial"
    assert sorted(_here(web) + left) == sorted(f"part{i}.csv" for i in range(10))


def test_each_file_is_measured_on_its_own_and_both_come(web):  # noqa: F811
    """Fails where two files of 30 MB are each called larger than 50 MB, or the second one is not waited for."""
    r = str(web("click", "/files", selector="#two", timeout_ms=20000))
    assert _here(web) == ["big0.bin", "big1.bin"] and "NOT SAVED" not in r


def test_all_files_together_have_a_limit(web, monkeypatch):  # noqa: F811
    """Fails where eight files below their own limit may fill the disk; the newest gives way."""
    from ghost_agent.tools import browser as BT
    small = BT._runner_script().replace("200_000_000", "40_000_000")
    monkeypatch.setattr(BT, "_runner_script", lambda: small)
    r = web("click", "/files", selector="#two", timeout_ms=20000)
    assert _here(web) == ["big0.bin"] and "together larger than 40 MB" in str(r) and r.status.value == "partial"


def test_messages_do_not_hide_a_file_or_a_question(web):  # noqa: F811
    """Fails where the ninth thing that happened is only counted, whatever it is."""
    r = str(web("click", "/files", selector="#notes"))
    assert "FILE SAVED" in r and _here(web) == ["part1.csv"] and "and 2 more like it" in r
    assert '"Go on?" and was answered: yes' in r


def test_a_file_that_never_ends_is_said_to_be_slow(web):  # noqa: F811
    """Fails where the page took half of the call's time: the file was cut off with the call and read as a broken
    connection, "one more try may work"."""
    page("/slow-page", "<title>Slow</title><a id=drip href=/drip>d</a>", delay=2.0)
    r = web("click", "/slow-page", selector="#drip", timeout_ms=5000)
    assert re.search(r"FILE NOT SAVED: 'drip.zip' .*had not arrived after \d+ s", str(r)) and r.status.value == "partial"


@pytest.mark.parametrize("how", ["navigate", "interact"])
def test_an_address_that_is_a_file_is_saved_as_asked(web, how):  # noqa: F811
    """Fails where Ghost's own goto to a file reads as something the page did by itself."""
    r = str(web(how, "/part1") if how == "navigate" else web("interact", actions=[{"action": "goto", "url": S + "/part1"}]))
    assert "FILE SAVED" in r and "BY ITSELF" not in r and _here(web) == ["part1.csv"] and "STATUS: OK" in r


@pytest.mark.parametrize("how", ["navigate", "interact"])
def test_a_file_an_iframe_starts_is_not_the_file_of_the_goto(web, how):  # noqa: F811
    """Fails where a page that sends a file by itself while it loads has it saved as if Ghost had asked for it."""
    r = str(web(how, "/drive") if how == "navigate" else
            web("interact", actions=[{"action": "goto", "url": S + "/drive"}, READ]))
    assert list((web.ws / ".browser_profile" / ".downloads").iterdir()) == []
    assert _here(web) == [] and "THE PAGE STARTED A DOWNLOAD BY ITSELF: 'part1.csv'" in r and "the news" in r


@pytest.mark.parametrize("steps", [None, [click("#e"), {"action": "sleep", "ms": 5000}, READ]])
def test_an_export_that_takes_four_seconds_arrives(web, steps):  # noqa: F811
    """Fails where the file is lost because the server took longer than a question is waited for."""
    r = str(web.steps("/export", *steps, timeout_ms=15000) if steps else
            web("click", "/export", selector="#e", timeout_ms=15000))
    assert _here(web) == ["export.csv"] and "FILE SAVED" in r


def test_a_read_does_not_wait_for_the_last_picture(web):  # noqa: F811
    """Fails where a mere read after goto waits for the page's `load`; a click does."""
    t = time.monotonic()
    r = str(web("interact", actions=[{"action": "goto", "url": S + "/hanging"}, READ]))
    assert "the whole article" in r and time.monotonic() - t < 2.8


def test_a_gz_the_browser_unpacked_is_named_as_unpacked(web):  # noqa: F811
    """Fails where a file that was packed only for the way is called packed, or "plain text, not a .gz file"."""
    r = str(web("click", "/files", selector="#gz"))
    assert (web.ws / "table.csv.gz").read_bytes() == b"id,name\n1,Elena\n"
    assert "it is NOT packed" in r and "FILE SAVED: SUCCESS" in r and "STATUS: OK" in r


def test_a_packed_sign_in_page_is_not_the_file(web):  # noqa: F811
    r = web("click", "/files", selector="#login")
    assert "HTML page, packed" in str(r) and r.status.value == "partial"
    r = web("click", "/files", selector="#plain")                     # packed only for the way
    assert "HTML page" in str(r) and r.status.value == "partial"


def test_a_dark_web_file_is_known_by_the_page_it_came_from(web, monkeypatch):  # noqa: F811
    """Fails where the browser is on another page by the time the file is stored."""
    from ghost_agent.tools import quarantine as Q
    monkeypatch.setattr(Q, "is_darkweb_url", lambda u: str(u).endswith("/files"))
    r = str(web.steps("/files", click("#many"), {"action": "goto", "url": S + "/other"}))
    assert _here(web) == [] and "quarantine" in r


# ── the site memory, through the tool ──

def test_a_site_that_refuses_is_not_cleared_by_being_asked(web):  # noqa: F811
    """Fails where `interact` clears the site's record before the page is judged: a refusing site was dialled again
    and again; or where a site that once worked is never closed."""
    from ghost_agent.tools import host_memo as HM
    for _ in range(3):
        web("interact", actions=[{"action": "goto", "url": S + "/denied"}, READ])
        if HM._dead_host_notice(S + "/"):
            break
    W.HITS.clear()
    web("interact", actions=[{"action": "goto", "url": S + "/denied"}, READ])
    assert _asked("/denied") == 0


# ── the runner's own rules ──

@pytest.mark.parametrize("given,used", [
    ("socks5h://127.0.0.1:9050/", "socks5://127.0.0.1:9050"),
    ("socks5://elena:word@127.0.0.1:9050", "socks5://127.0.0.1:9050"),
    ("SOCKS5H://[::1]:9050", "socks5://[::1]:9050"),
])
def test_the_proxy_is_given_as_chromium_reads_it(given, used):
    """Fails where a slash or a name and password makes Chromium refuse the proxy: no page at all."""
    from ghost_agent.tools import browser_runner as BR
    assert f"--proxy-server={used}" in BR._proxy_args(given, [])


def test_the_profile_is_no_page_in_any_case_of_letters(tmp_path, monkeypatch):
    from ghost_agent.tools import browser_runner as BR
    (tmp_path / ".browser_profile").mkdir()
    monkeypatch.setattr(BR, "_PROFILE_DIR", str(tmp_path / ".browser_profile"))
    assert BR._file_escapes_sandbox(f"{tmp_path}/.Browser_PROFILE/.session_logins", str(tmp_path))
    assert not BR._file_escapes_sandbox(f"{tmp_path}/mine.html", str(tmp_path))


def test_half_written_logins_are_removed_at_the_start(web):  # noqa: F811
    prof = web.ws / ".browser_profile"
    prof.mkdir()
    (prof / ".session_logins.123").write_text("old")
    web("navigate", "/other")
    assert not (prof / ".session_logins.123").exists()


def test_files_are_stored_before_the_next_call_may_start(web, monkeypatch):  # noqa: F811
    """Fails where the next call empties the browser's folder while this one still has to take its file out."""
    from ghost_agent.tools import browser as BT
    held, real = [], BT.land_files

    async def land(*a):
        held.append(BT._BROWSER_PROFILE_LOCK.locked())
        return await real(*a)
    monkeypatch.setattr(BT, "land_files", land)
    web("click", "/", selector="#dl")
    assert held == [True] and os.path.exists(web.ws / "orders.csv")
