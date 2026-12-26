"""§5AC: the dashboard's cloud gathers into a face while Ghost speaks, and is another cloud at every load.

The cloud runs under node with the real three.js; the last test drives the real page and scene in Chromium."""
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_interface_dash_sessions as H  # noqa: E402
from test_dash_arcs import _answer, _ask  # noqa: E402
from test_interface_dash_sessions import _live_stream, browser  # noqa: E402,F401

DASH = Path(__file__).resolve().parents[1] / "interface" / "static" / "dash"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
NODES, COLUMNS = 1500, 17


def _served(name):
    """A file of the dashboard as the web server hands it to a browser."""
    from test_interface_dash import _client
    reply = _client().get("/static/dash/" + name)
    assert reply.status_code == 200, name
    return reply.content


def _cloud(tmp_path, body, face="file", seed="7"):
    """Run `body` against the real cloud.js. face: what the request for face.bin gives. Frames are 1/20 s."""
    three = DASH.parent / "vendor" / "three" / "three.module.js"
    (tmp_path / "cloud.mjs").write_text((DASH / "cloud.js").read_text().replace("from 'three'", f"from '{three.as_uri()}'"))
    (tmp_path / "t.mjs").write_text("""
import { readFileSync } from 'node:fs';
const FACE = %s, bin = readFileSync(%s);
globalThis.location = { search: %s };
globalThis.fetch = async (u) => { if (!String(u).includes('face.bin')) throw new Error('unexpected ' + u);
  if (FACE === 'hangs') return new Promise(() => {});
  if (FACE === 'gone') return new Response('no', { status: 404 });
  return new Response(FACE === 'cut' ? bin.subarray(0, 5000) : bin); };
const t0 = performance.now();
const { createCloud, N } = await import('./cloud.mjs');
const waited = performance.now() - t0;
const U = { uT:{value:0}, uAnchor:{value:[]}, uPull:{value:[]}, uHue:{value:[]} }, meshes = [], c = createCloud({ add(o){ meshes.push(o); } }, U, [], 1), log = [];
// let `secs` pass; every frame's state goes to log
const run = (secs, o = {}) => { for (let f = 0; f < Math.round(secs * 20); f++) { U.uT.value += .05;
  c.step(.05, { busy:0, think:0, voice:0, hist:new Float32Array(97), out:false, vol:0, speaks:false, mouth:0, ...o }); log.push({ ...c.stats(), face: U.uFace.value }); } return c.stats(); };
const nodes = () => Array.from({ length: N }, (_, i) => Array.from(U.uPos.value.image.data.subarray(i * 4, i * 4 + 3)));
const speak = { speaks:true, mouth:.8, bright:.5 };
const say = o => console.log(JSON.stringify(o));
%s""" % (json.dumps(face), json.dumps(str(DASH / "face.bin")), json.dumps(f"?seed={seed}" if seed else ""), body))
    out = subprocess.run(["node", str(tmp_path / "t.mjs")], capture_output=True, text=True, timeout=100)
    assert out.returncode == 0, out.stderr[-1500:]
    return json.loads(out.stdout)


@needs_node
def test_the_face_is_there_only_while_ghost_speaks(tmp_path):
    got = _cloud(tmp_path, """
const before = run(2).shape, on = run(4, speak), gap = run(.8), again = run(1, speak), n = log.length, after = run(5);
say({ before, on, gap, again, after, last: U.uFace.value, listening: run(3, { voice:.8, vol:1 }).shape, over: run(6, { speaks:true, voice:.8 }) });""")
    assert got["before"] == ""
    assert got["on"]["shape"] == "face" and got["on"]["morph"] == 1
    assert got["gap"]["shape"] == "face" and got["gap"]["morph"] == 1, "the pause between two sentences does not take it apart"
    assert got["after"]["shape"] == "" and got["last"] == 0
    assert got["listening"] == "", "the owner's own voice makes no face"
    assert got["over"]["shape"] == "face" and got["over"]["mouth"][0] < .01, "a sound over the reading: the face stays, its mouth rests"


@needs_node
def test_a_tool_called_while_ghost_speaks_shows_its_icon_and_the_face_comes_back(tmp_path):
    got = _cloud(tmp_path, """
run(4, speak); c.form('book', () => true); run(12, speak);
const seen = []; for (const s of log) if (s.morph > .95 && s.shape !== seen.at(-1)) seen.push(s.shape); say(seen);""")
    assert got == ["face", "book", "face"]


@needs_node
def test_the_eyes_open_with_the_face_and_never_blink(tmp_path):
    got = _cloud(tmp_path, "run(60, speak); const open = log.findIndex(s => s.shut === 0); run(1.6); say({ open, start: log[0].shut, later: Math.max(...log.slice(open, 1200).map(s => s.shut)), early: log.slice(0, open).some(s => s.morph < .96 && s.shut < 1), end: c.stats().shut });")
    assert got["start"] == 1 and not got["early"], "closed while the face forms"
    assert 0 < got["open"] < 80 and got["later"] == 0
    assert got["end"] == 1, "closed again when the voice is over"


@needs_node
def test_the_mouth_follows_loudness_and_tone(tmp_path):
    got = _cloud(tmp_path, """
run(4, speak); const at = o => run(1.5, { speaks:true, bright:.5, ...o }).mouth;
say({ quiet: at({ mouth:0 }), soft: at({ mouth:.4 }), loud: at({ mouth:1 }), oo: at({ mouth:1, bright:0 }), ee: at({ mouth:1, bright:1 }) });""")
    (quiet, soft, loud, oo, ee) = (got[k] for k in ("quiet", "soft", "loud", "oo", "ee"))
    assert quiet[0] < .01 < soft[0] < loud[0]
    assert oo[1] > .5 > loud[1] and ee[2] > .4 > oo[2] and ee[1] < .01


@needs_node
def test_the_lips_really_part(tmp_path):
    """Moved nodes, not only numbers: the same face with the mouth shut and open, in the shape's own order."""
    got = _cloud(tmp_path, """
const low = () => { const d = U.uPos.value.image.data; return Array.from({ length: N }, (_, i) => d[(N + i) * 4 + 1]); };
run(6, { speaks:true, mouth:0 }); const a = low(); run(1, { speaks:true, mouth:1 }); const b = low(); say(a.map((y, i) => b[i] - y));""")
    assert min(got) < -.1, "the lower lip goes down"
    assert sum(1 for d in got if d < -.1) > 40 and sum(1 for d in got if abs(d) < .06) > 700, "and the rest of the face stays"


@needs_node
@pytest.mark.parametrize("face", ["gone", "cut", "hangs"])
def test_without_the_face_file_the_cloud_works_as_before(tmp_path, face):
    got = _cloud(tmp_path, "run(4, speak); const quiet = c.stats(); c.form('globe', () => true); say({ quiet: quiet.shape, tool: run(1.5, speak).shape, waited, ok: nodes().flat().every(Number.isFinite) });", face)
    assert got["quiet"] == "" and got["tool"] == "globe" and got["ok"]
    assert got["waited"] < 3000, "the chat waits for the scene: a file that never comes must not hold it"


@needs_node
def test_every_load_has_another_cloud_and_a_seed_brings_one_back(tmp_path):
    first, second = (_cloud(tmp_path, "run(.1); say(nodes());", seed="") for _ in range(2))
    a, b, c = (_cloud(tmp_path, "run(.1); say(nodes());", seed=s) for s in ("41", "41", "42"))
    assert a == b and a != c and first != second

    def outline(nodes):      # which cells of a coarse picture the cloud covers
        return {(round(x * 2), round(y * 2)) for x, y, _ in nodes}
    assert len(outline(first) ^ outline(second)) > 4, "another shape, not the same one with other dots"


@needs_node
def test_no_seed_gives_a_cloud_that_leaves_its_place_or_falls_to_bits(tmp_path):
    sizes = []
    for seed in range(1, 13):
        nodes = _cloud(tmp_path, "run(1); say(nodes());", seed=str(seed * 7919))
        r = [math.hypot(x, y, z) for x, y, z in nodes]
        sizes.append(max(r))
        assert all(map(math.isfinite, r)) and max(r) < 3.3, f"seed {seed * 7919}: reaches the boxes"
        assert max(x for x, _, _ in nodes) - min(x for x, _, _ in nodes) > 2, f"seed {seed * 7919}: a speck"
    assert max(sizes) - min(sizes) > .05


@needs_node
def test_the_light_goes_to_the_features_and_no_thread_shuts_the_mouth(tmp_path):
    got = _cloud(tmp_path, """
const row = k => Array.from({ length: N }, (_, i) => U.uPos.value.image.data[(2 * N + i) * 4 + k]);
run(5, speak); const face = { x: row(0), y: row(1), z: row(2) }; run(5); c.form('globe', () => true); run(2);
const aE = meshes[0].geometry.attributes.aE.array, threads = []; for (let i = 0; i < aE.length; i += 4) if (aE[i + 3] === 13) threads.push([aE[i], aE[i + 1]]);
say({ face, globe: { x: row(0), z: row(2) }, threads });""")
    rows = list(struct.iter_unpack("<17h", _served("face.bin")))
    face = got["face"]
    assert all(abs(y - r[12] / 32000) < 1e-4 for y, r in zip(face["y"], rows)), "by place: how much of a feature"
    assert sorted(round(x, 3) for x in face["x"]) == sorted(round(y, 3) for y in face["y"]), "the same, by node"
    assert face["z"] != face["x"] and max(face["z"]) > .3, "the outline is kept for the dark body"
    assert got["globe"]["x"] == got["globe"]["z"], "and lights the other shapes and the cloud as before"
    assert len(got["threads"]) > 2000
    opening = [abs(rows[int(a)][4] - rows[int(b)][4]) / 8000 for a, b in got["threads"]]
    assert max(opening) < .05, "lip to lip"


def test_the_face_file_is_whole_and_its_licence_is_with_it():
    raw = _served("face.bin")
    assert len(raw) == NODES * COLUMNS * 2
    rows = list(struct.iter_unpack("<17h", raw))
    assert sum(r[16] for r in rows) == 36 and {r[16] for r in rows} == {0, 1}      # the irises
    text = _served("face.bin.LICENSE.txt").decode()
    assert "GNM" in text and "Apache License" in text and "is changed" in text


def _tone(hz=300, secs=60, rate=16000):      # long: on a busy machine a frame moves the scene by far less than the time it took
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * hz * i / rate))) for i in range(rate)) * secs)
    return out.getvalue()


@pytest.mark.parametrize("hz", [300, 2500], ids=["low", "high"])
def test_a_reply_read_aloud_shows_the_face_on_the_real_page(browser, hz):
    """The whole way: the reply's sound, its loudness and tone, the scene, the cloud."""
    ctx = browser.new_context(viewport={"width": 800, "height": 480}, service_workers="block")
    pg, agent = ctx.new_page(), H.Agent()
    pg.set_default_timeout(25000)
    shader = []      # one that does not compile only says so in the console, and draws nothing
    pg.on("console", lambda m: shader.append(m.text) if "WebGLProgram" in m.text else None)
    pg.route("**/*", agent.route)
    pg.route("**/static/dash/stage.js*", lambda r: r.fulfill(body=(DASH / "stage.js").read_text() + "\nwindow.__cloud = cloud.stats; window.__idle = () => { moved = -1e9; voiceWho = null; U.uVol.value = 0; return !moving(); }; window.__pass = secs => { for (let t = 0; t < secs; t += .05) step(.05); return window.__cloud(); };", content_type="text/javascript"))
    # somebody makes a loud sound while window.__over is set; the rest of ui.js is the real one
    ui, hears = (DASH / "ui.js").read_text(), "else if(C.capturing()){ who='user';"
    assert ui.count(hears) == 1
    ui = ui.replace(hears, "else if(window.__over){ who='user'; level=1; } " + hears)
    pg.route("**/static/dash/ui.js*", lambda r: r.fulfill(body=ui, content_type="text/javascript"))
    faces, said = [], []
    pg.on("request", lambda q: faces.append(q.url) if "face.bin" in q.url else None)
    pg.on("console", lambda m: said.append(m.text) if "preload" in m.text else None)
    pg.route("**/api/tts", lambda r: r.fulfill(body=_tone(hz), content_type="audio/wav"))
    pg.add_init_script("window.requestAnimationFrame = f => setTimeout(() => f(performance.now()), 200);"
                       f"localStorage.setItem('ghost_dash_sound', '1');")
    pg.goto("http://localhost/dash")
    pg.wait_for_function("window.__ready")
    if not pg.evaluate("typeof window.__fps === 'number'"):
        pytest.skip("no WebGL here: " + pg.inner_text("#nogl"))
    _live_stream(pg)
    _ask(pg, "One")
    pg.evaluate("t => window.__push(t)", "data: " + json.dumps({"choices": [{"delta": {"content": "Here is the first sentence of the reply. "}}]}) + "\n\ndata: [DONE]\n\n")
    pg.evaluate("window.__end()")
    # the scene's own clock: drawn in software it runs several times slower than the real one
    pg.wait_for_function("(() => { const s = window.__pass(1); return s.shape === 'face' && s.morph > .5 && s.mouth[0] > .3 && (" + ("s.mouth[1] > .2" if hz < 1000 else "s.mouth[1] < .05 && s.mouth[2] > .3") + "); })()")
    assert pg.evaluate("(window.__over = true, window.__pass(4).shape)") == "face", "a sound over the reading"
    assert pg.evaluate("window.__cloud().mouth[0]") < .05, "the mouth is Ghost's, not of who speaks"
    pg.evaluate("window.__over = false")
    pg.click('#go')                                                  # stop speaking: the face falls apart at full speed, then the page rests
    assert pg.evaluate("[window.__cloud().shape, window.__idle()]") == ["face", False]
    assert pg.evaluate("[window.__pass(6).shape, window.__idle()]") == ["", True]
    assert not shader, shader[0][:600]
    assert len(faces) == 1 and not said, "asked for early, once"
    ctx.close()


PASS = """
window.__pass = secs => { for (let t = 0; t < secs; t += .05) step(.05); return { ...cloud.stats(), wave: U.uVol.value }; };
window.__face = secs => { let on = 0; for (let t = 0; t < secs; t += .05) { step(.05); const s = cloud.stats(); if (s.shape === 'face' && s.morph > .9) on += .05; } return on; };
window.__mouth = secs => { const open = []; for (let t = 0; t < secs; t += .05) { step(.05); open.push(cloud.stats().mouth[0]); } return [Math.min(...open), Math.max(...open)]; };
"""


@pytest.fixture
def silent(browser):
    """The real page with the speaker button off, on a computer or a phone, its reply still being written."""
    made = []

    def make(size=(1000, 600), sound=0, calm=False):
        ctx = browser.new_context(viewport={"width": size[0], "height": size[1]}, service_workers="block", reduced_motion="reduce" if calm else "no-preference")
        pg, agent, pg_bad = ctx.new_page(), H.Agent(), []
        pg.set_default_timeout(25000)
        pg.on("pageerror", lambda e: pg_bad.append(str(e)))
        pg.route("**/*", agent.route)
        pg.route("**/static/dash/stage.js*", lambda r: r.fulfill(body=(DASH / "stage.js").read_text() + PASS, content_type="text/javascript"))
        pg.route("**/api/tts", lambda r: r.abort() if not sound else None)      # with sound: a voice that takes for ever to come
        # few frames of its own: the tests step the scene's clock
        pg.add_init_script("window.requestAnimationFrame = f => setTimeout(() => f(performance.now()), 200);"
                           f"localStorage.setItem('ghost_dash_sound', '{sound}');")
        pg.goto("http://localhost/dash")
        pg.wait_for_function("window.__ready")
        if not pg.evaluate("!!window.__pass"):
            if pg.evaluate("!!document.createElement('canvas').getContext('webgl2')"):
                pytest.fail("the scene did not start: " + pg.inner_text("#nogl"))
            pytest.skip("no WebGL here")
        made.append((ctx, pg_bad))
        _live_stream(pg)
        _ask(pg, "One")
        assert pg.evaluate("__pass(3).shape") == "", "no face while Ghost only thinks"
        return pg
    yield make
    for ctx, bad in made:
        ctx.close()
        assert not bad, bad[0][:600]


def _write(pg, text):
    pg.evaluate("t => window.__push(t)", "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n")
    pg.wait_for_timeout(150)


@pytest.mark.parametrize("size", [(1000, 600), (393, 695)], ids=["computer", "phone"])
def test_the_face_is_there_without_a_voice_for_as_long_as_the_reply_is_written(silent, size):
    pg = silent(size)
    for n in range(6):
        _write(pg, f"Sentence number {n} of the reply. ")
        s = pg.evaluate("__pass(2)")
        assert n == 0 or s["shape"] == "face" and s["morph"] == 1, n
        assert s["wave"] < .01, "a wave of a sound that is not there"
    pg.evaluate("window.__push('data: [DONE]\\n\\n'); window.__end()")
    pg.wait_for_function("document.querySelector('#go').title === 'Send'")
    assert pg.evaluate("__pass(8).shape") == ""


def test_a_reply_of_one_word_shows_the_face_long_enough_to_be_seen(silent):
    pg = silent()
    _answer(pg, "Hello!")
    assert pg.evaluate("__pass(2.5)")["morph"] == 1
    low, high = pg.evaluate("__mouth(1)")
    assert high > .08 and high - low > .05, "the lips move a little"
    assert high < .5, "but nobody shouts"
    assert pg.evaluate("__pass(1)")["shape"] == "face"
    assert pg.evaluate("__pass(6)")["shape"] == ""


def test_the_lips_rest_while_the_voice_is_on_its_way_and_with_less_motion(silent):
    pg = silent(sound=1)
    _write(pg, "Here is the first sentence of the reply. ")
    assert pg.evaluate("__pass(3)")["shape"] == "face"
    assert pg.evaluate("__mouth(1)")[1] < .02, "they would speak before the voice does"
    pg = silent(calm=True)
    _write(pg, "Here is the first sentence of the reply. ")
    assert pg.evaluate("__mouth(3)")[1] < .02


def test_the_face_goes_when_the_reply_is_stopped_or_left(silent):
    pg = silent()
    _write(pg, "Here is the first sentence of the reply. ")
    assert pg.evaluate("__pass(2)")["shape"] == "face"
    pg.click("#go")
    pg.wait_for_function("document.querySelector('#go').title === 'Send'")
    assert pg.evaluate("__pass(2.4)")["shape"] == ""


def test_a_new_chat_does_not_take_the_face_of_the_last_reply_with_it(silent):
    pg = silent()
    _answer(pg, "Hello!")
    assert pg.evaluate("__pass(2)")["shape"] == "face"
    pg.click("#new")
    assert pg.evaluate("__pass(2.4)")["shape"] == ""


def _tool(pg, seq, tool, done):
    pg.evaluate("t => window.__push(t)", H._frame(seq=seq, tools={tool: 1}, running=not done))
    pg.wait_for_timeout(120)



def test_after_quick_tools_the_face_still_has_its_time(silent):
    pg = silent()
    for n, tool in enumerate(("web_search", "file_system", "execute", "recall")):
        _tool(pg, n, tool, False)
        _tool(pg, n, tool, True)
    _answer(pg, "Done.")
    assert pg.evaluate("__face(16)") > 2.5


def test_words_before_a_tool_do_not_use_up_the_face_of_the_answer(silent):
    pg = silent()
    _write(pg, "Let me check. ")
    pg.evaluate("__pass(2)")
    _tool(pg, 1, "execute", False)
    pg.evaluate("__pass(3)")
    assert pg.evaluate("__pass(4)")["shape"] != "face", "a tool is at work, nobody replies"
    _tool(pg, 1, "execute", True)
    pg.evaluate("__pass(4)")
    _answer(pg, "Done.")
    assert pg.evaluate("__face(16)") > 2.5


def test_a_reply_that_ended_while_nobody_looked_is_not_acted_out_later(silent):
    pg = silent()
    _answer(pg, "Hello!")
    pg.evaluate("document.dispatchEvent(new Event('visibilitychange', { bubbles: true }))")      # the page is in front again
    assert pg.evaluate("__pass(3)")["shape"] == ""


def test_the_lips_move_when_the_voice_failed(silent):
    pg = silent(sound=1)
    pg.unroute("**/api/tts")
    pg.route("**/api/tts", lambda r: r.fulfill(status=500, body="no"))
    _write(pg, "Here is the first sentence of the reply. And here is the second one. ")
    pg.wait_for_function("document.querySelector('#note').textContent.includes('voice did not work')")
    _write(pg, "more ")
    pg.evaluate("__pass(2)")
    assert pg.evaluate("__mouth(1)")[1] > .05


def test_an_answer_that_is_taken_back_takes_the_face_along(silent):
    pg = silent()
    _write(pg, "Here is the first sentence of the reply. ")
    assert pg.evaluate("__pass(2)")["shape"] == "face"
    pg.evaluate("t => window.__push(t)", "data: " + json.dumps({"ghost": {"retract": True}, "choices": []}) + "\n\n")
    pg.wait_for_timeout(150)
    assert pg.evaluate("__pass(2.4)")["shape"] == ""
