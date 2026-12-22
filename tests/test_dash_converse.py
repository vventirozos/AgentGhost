"""Hands-free conversation on the dashboard (2026-12-22): converse.js alone under node with a made-up microphone and
clock, then the real page in Chromium. Each test names a world where it would fail. All text is fictional."""
import json
import re
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_interface_dash_sessions import Agent, STATIC, browser, page as _page  # noqa: E402,F401

HARNESS = """
import { createConversation, isEcho, to16k, TALK } from %s;
const log = [], asked = []; let speaking = false, working = false, deaf = false, answers = [], pending = null, onFrame, onLost, closed = 0, tag = 0; const infos = [];
const c = createConversation({
  openMic: async (f, l) => { onFrame = f; onLost = l; return { name: 'Desk Mic', close() { closed++; } }; },
  hear: (wav) => { asked.push((wav.byteLength - 44) / 32); return pending ? new Promise((y, n) => { pending = { y, n }; }) : Promise.resolve(answers.length ? answers.shift() : { text: 'hello there.', ended: true }); },
  speaking: () => speaking, working: () => working, deaf: () => deaf,
  speech: () => { log.push('speech'); return ++tag; }, nothing: () => log.push('nothing'), words: (t, i) => { log.push('words:' + t); infos.push(i); },
  dead: (n) => log.push('dead:' + n),
  error: (e, s, sofar) => log.push('error:' + e.message + (s ? ':start' : '') + (sofar ? ':' + sofar : '')), closed: (w) => log.push('closed:' + w) }, globalThis.OPT || {});
const tick = () => new Promise((r) => setTimeout(r));
const sound = async (ms, level) => { for (let t = 0; t < ms; t += 32) { onFrame(new Float32Array(512).fill(level), 16000); await tick(); } };
// speech dips between its sounds; a machine does not
const talk = async (ms, l = .1) => { for (let t = 0; t < ms; t += 320) { await sound(Math.min(288, ms - t), l); if (ms - t > 288) await sound(32, .002); } }, quiet = (ms) => sound(ms, .001);
await c.open(); if (!globalThis.OPT.early) await quiet(320);
"""


def node(script, opt=None):
    code = "globalThis.OPT = %s;" % json.dumps(opt or {}) + HARNESS % json.dumps((STATIC / "dash" / "converse.js").as_uri()) + script + "\nconsole.log(JSON.stringify({log, asked, closed, infos}));process.exit(0);"
    done = subprocess.run(["node", "--input-type=module", "-e", code],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_finished_sentence_goes_out_after_a_short_silence():
    out = node("await talk(1000); await quiet(620); log.push('|'); await quiet(200);")
    assert out["log"] == ["speech", "|", "words:hello there."]
    assert len(out["asked"]) == 1 and out["asked"][0] > 1000 + 300, "the first word and the pause are in the clip"


def test_an_unfinished_one_waits_longer():
    out = node("answers = [{text: 'send an email to', ended: false}]; await talk(1000); await quiet(1700); log.push('|'); await quiet(250);")
    assert out["log"] == ["speech", "|", "words:send an email to"]


def test_a_server_that_cannot_tell_waits_the_longer_time():
    out = node("answers = [{text: 'hello.'}]; await talk(1000); await quiet(1000); log.push('|'); await quiet(1000);")
    assert out["log"] == ["speech", "|", "words:hello."]


def test_going_on_after_a_pause_is_one_message():
    out = node("answers = [{text: 'send an email.', ended: true}, {text: 'send an email to Markos.', ended: true}];"
               "await talk(800); await quiet(500); await talk(800); await quiet(900);")
    assert out["log"] == ["speech", "words:send an email to Markos."]


def test_an_answer_that_comes_after_they_went_on_is_not_used():
    out = node("pending = true; await talk(800); await quiet(400); const first = pending; await talk(600);"
               "pending = null; answers = [{text: 'all of it.', ended: true}]; first.y({text: 'half', ended: true}); await quiet(900);")
    assert out["log"] == ["speech", "words:all of it."]


def test_a_long_talk_is_not_written_down_again_at_every_pause():
    out = node("answers = [{text: 'part one', ended: false}, {text: 'part two.', ended: true}];"
               "await talk(1300); await quiet(500); await talk(600); await quiet(900);", {"partMs": 1000})
    assert out["log"] == ["speech", "words:part one part two."]
    assert out["asked"][1] < out["asked"][0]


def test_talk_without_any_pause_is_written_down_in_stretches():
    out = node("answers = [{text: 'one', ended: false}, {text: 'two', ended: false}, {text: 'three.', ended: true}];"
               "await talk(4500); await quiet(900);", {"maxMs": 2000})
    assert out["log"] == ["speech", "words:one two three."]


def test_a_click_asks_nobody_and_noise_with_no_words_is_nothing():
    out = node("await sound(64, .1); await quiet(500); log.push('|'); answers = [{text: ''}]; await talk(700); await quiet(500);")
    assert out["log"] == ["|", "speech", "nothing"] and len(out["asked"]) == 1


def test_a_fan_that_starts_does_not_hold_the_microphone_for_good():
    """Steady noise above the bar: once it proved wordless it is the room, and speech over it is heard."""
    out = node("answers = [{text: ''}, {text: 'over the fan.', ended: true}]; await sound(2300, .02); log.push('|'); await sound(600, .02);"
               "await sound(900, .15); await sound(1000, .02);", {"maxMs": 2000})
    assert out["log"] == ["speech", "nothing", "|", "speech", "words:over the fan."]


def test_over_a_reply_it_takes_more_to_interrupt_and_a_deaf_page_does_not_listen():
    out = node("speaking = true; await sound(600, .005); await talk(200); await quiet(400); log.push('|'); deaf = true; await talk(1000); log.push('|');"
               "deaf = false; await talk(400);")
    assert out["log"] == ["|", "|", "speech"]


def test_ending_it_sends_what_was_said_and_escape_does_not():
    out = node("await talk(900); await c.close(true);")
    assert out["log"] == ["speech", "closed:owner", "words:hello there."] and len(out["asked"]) == 1 and out["closed"] == 1
    out = node("await talk(900); await c.close(); await quiet(2000);")
    assert out["log"] == ["speech", "closed:owner"] and not out["asked"] and out["closed"] == 1


def test_words_in_flight_do_not_arrive_after_it_ended():
    out = node("pending = true; await talk(800); await quiet(400); const p = pending; await c.close(); p.y({text: 'late.', ended: true}); await tick();")
    assert out["log"] == ["speech", "closed:owner"]


def test_a_transcriber_that_fails_says_so_and_the_next_sentence_works():
    out = node("pending = true; await talk(800); await quiet(400); const p = pending; pending = null; p.n(new Error('down')); await quiet(300); await talk(800); await quiet(900);")
    assert out["log"] == ["speech", "error:down", "speech", "words:hello there."]


def test_it_closes_by_itself_only_when_nobody_needs_it():
    out = node("working = true; await quiet(1500); log.push('|'); working = false; await quiet(1200);", {"idleMs": 1000})
    assert out["log"] == ["|", "closed:idle"] and out["closed"] == 1


def test_the_echo_of_the_reply_is_known_and_a_real_answer_is_not():
    code = "import { isEcho } from %s; const s = 'It will be sunny tomorrow, and you can leave the umbrella at home.'; console.log(JSON.stringify([" % json.dumps((STATIC / "dash" / "converse.js").as_uri())
    code += "isEcho('sunny tomorrow and you can leave', s), isEcho('what about the day after tomorrow', s), isEcho('home at', s), isEcho('', s), isEcho('a small', s), isEcho('can you leave me the umbrella tomorrow', s)]))"
    out = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [True, False, False, False, False, False]


# ───────────────────────── after the review ─────────────────────────

def test_someone_who_already_talks_when_the_microphone_opens_is_heard():
    for loud in (.008, .03, .1):
        out = node(f"await talk(1200, {loud}); await quiet(900);", {"early": 1})
        assert out["log"] == ["speech", "words:hello there."], loud
        assert out["asked"][0] > 1200 + 250, "from the first moment on"


def test_a_microphone_that_gives_only_zeros_is_named_once_and_a_quiet_room_is_not():
    """The microphone of a closed laptop opens without an error and delivers zeros."""
    assert node("await sound(9000, 0);", {"early": 1})["log"] == ["dead:Desk Mic"]
    assert node("await sound(3000, 0); await sound(64, .0005); await sound(6000, 0);", {"early": 1})["log"] == []


def test_a_long_talk_survives_a_transcriber_that_fails_late():
    out = node("answers = [{text: 'part one', ended: false}]; await talk(1300); await quiet(500); await talk(300); pending = true; await quiet(500); pending.n(new Error('down')); await tick();",
               {"partMs": 1000})
    assert out["log"] == ["speech", "error:down:part one"]


def test_a_microphone_that_goes_away_still_sends_what_was_said():
    assert node("await talk(900); onLost(); await tick();")["log"] == ["speech", "closed:lost", "words:hello there."]


def test_a_microphone_that_falls_silent_is_noticed_and_a_busy_page_is_not_blamed():
    out = node("await talk(900); c.tick(30); log.push('|'); await talk(64); for (let i = 0; i < 100; i++) c.tick(.05); await tick();")
    assert out["log"] == ["speech", "|", "closed:lost", "words:hello there."]


def test_a_machine_that_starts_during_a_sentence_does_not_hold_it():
    out = node("await talk(900); await sound(4900, .03);")
    assert out["log"] == ["speech", "words:hello there."]


def test_words_know_what_they_were_said_over():
    """A sound that began just before the reply ended is still over it; and how long the voice went on is told."""
    out = node("speaking = true; await sound(200, .1); speaking = false; await sound(100, .1); await quiet(900); await quiet(600); await talk(1000); await quiet(900);")
    assert [(i["over"], i["after"] < 500, i["tag"]) for i in out["infos"]] == [(True, True, 1), (False, False, 2)]
    out = node("speaking = true; await quiet(300); speaking = false; await quiet(230); await talk(600); await quiet(900);")
    assert [i["over"] for i in out["infos"]] == [False], "an answer right after the reply is not over it"


# ───────────────────────── the page ─────────────────────────

MIC = """export async function openMic(onFrame, onLost) { if (window.__deny) throw Object.assign(new Error('no'), {name: 'NotAllowedError'});
  window.__mic = {onFrame, onLost, open: true}; return {close() { window.__mic.open = false; }, name: 'Desk Mic'}; }"""


@pytest.fixture
def page(_page):
    p, a = _page, _page.agent
    a.stt, a.heard, a.spoken = [], [], []

    def stt(route):
        a.heard.append(route.request.post_data_buffer)
        route.fulfill(body=json.dumps(a.stt.pop(0) if a.stt else {"text": "", "ended": False}), content_type="application/json")

    def tts(route):
        a.spoken.append(json.loads(route.request.post_data)["text"])
        rate, n = 8000, 8000 * 6
        head = b"RIFF" + struct.pack("<I", 36 + n * 2) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", n * 2)
        route.fulfill(body=head + b"\x00\x10" * n, content_type="audio/wav")
    p.route("**/api/stt", stt)
    p.route("**/api/tts", tts)
    p.route("**/static/dash/mic.js*", lambda r: r.fulfill(body=MIC, content_type="text/javascript"))
    p.reload()
    p.wait_for_function("window.__ready")
    p.evaluate("""() => { window.__sound = (ms, level) => { for (let t = 0; t < ms; t += 32) window.__mic.onFrame(new Float32Array(512).fill(level), 16000); };
      const A = AudioContext.prototype, s = A.suspend, r = A.resume; window.__audio = []; A.suspend = function () { window.__audio.push('pause'); return s.call(this); }; A.resume = function () { window.__audio.push('go'); return r.call(this); }; }""")
    return p


def _start(p):
    p.click("#mic")
    p.wait_for_function("window.__mic?.open && document.querySelector('#mic').classList.contains('live')")
    p.evaluate("__sound(320, .001)")


def _say(p, text, ended=True):
    p.agent.stt.append({"text": text, "ended": ended})
    n = len(p.agent.heard)
    p.evaluate("__sound(900, .1); __sound(400, .001)")
    for _ in range(100):
        if len(p.agent.heard) > n:
            break
        p.wait_for_timeout(20)
    p.wait_for_timeout(120)
    p.evaluate("__sound(1600, .001)")


def _until(p, what, tries=150):
    for _ in range(tries):
        if what():
            return
        p.wait_for_timeout(20)
    raise AssertionError("it did not happen")


def test_a_conversation_goes_back_and_forth_without_the_button(page):
    _start(page)
    _say(page, "What is the weather in Kos?")
    _until(page, lambda: len(page.agent.chats) == 1)
    assert b'name="turn"' in page.agent.heard[0] and page.agent.chats[0]["messages"][-1]["content"] == "What is the weather in Kos?"
    page.agent.answer("It is sunny.")
    _until(page, lambda: page.agent.spoken == ["It is sunny."])       # spoken although the speaker button is off
    assert page.evaluate("__mic.open")
    _say(page, "And tomorrow?")
    _until(page, lambda: len(page.agent.chats) == 2)
    assert page.evaluate("__audio").count("pause") >= 1


def test_noise_over_a_reply_pauses_it_and_lets_it_go_on(page):
    _start(page)
    _say(page, "Tell me a story.")
    _until(page, lambda: page.agent.chats)
    page.agent.answer("Once there was a lighthouse.")
    page.wait_for_function("document.querySelector('#go').title === 'Stop speaking'")
    page.wait_for_timeout(300)                                         # the clip is loaded and plays
    page.evaluate("window.__audio.length = 0")
    _say(page, "")
    assert page.evaluate("__audio") == ["pause", "go"]
    assert page.get_attribute("#go", "title") == "Stop speaking" and len(page.agent.chats) == 1


def test_the_reply_heard_back_from_the_loudspeakers_is_not_a_message(page):
    _start(page)
    _say(page, "Tell me a story.")
    _until(page, lambda: page.agent.chats)
    page.agent.answer("Once there was a lighthouse on a small island.")
    page.wait_for_function("document.querySelector('#go').title === 'Stop speaking'")
    page.wait_for_timeout(200)
    for _ in range(3):
        page.agent.stt.append({"text": "there was a lighthouse", "ended": True})
        n = len(page.agent.heard)
        page.evaluate("__sound(420, .1); __sound(400, .001)")           # it ends as the reply is paused
        _until(page, lambda: len(page.agent.heard) > n)
        page.wait_for_timeout(100)
        page.evaluate("__sound(1600, .001)")
    page.wait_for_function("document.querySelector('#note').textContent.includes('loudspeakers')")
    assert page.locator("#queue .q").count() == 1 and "own voice" in page.text_content("#queue")      # a real short answer is one click away
    n = len(page.agent.heard)
    page.evaluate("__sound(1500, .1); __sound(900, .001)")             # three times is enough: not again during this reply
    page.wait_for_timeout(200)
    assert len(page.agent.heard) == n and len(page.agent.chats) == 1


def test_stop_said_over_a_reply_ends_the_speech_and_is_no_message(page):
    _start(page)
    _say(page, "Tell me a story.")
    _until(page, lambda: page.agent.chats)
    page.agent.answer("Once there was a lighthouse.")
    page.wait_for_function("document.querySelector('#go').title === 'Stop speaking'")
    _say(page, "Stop.")
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    assert len(page.agent.chats) == 1 and page.evaluate("__mic.open")


def test_words_said_while_ghost_works_are_added_to_the_request(page):
    _start(page)
    _say(page, "Plan a trip.")
    _until(page, lambda: page.agent.chats)
    _say(page, "By train.")
    _until(page, lambda: page.agent.inbox)
    assert page.agent.inbox[0]["text"] == "By train." and len(page.agent.chats) == 1


def test_words_belong_to_the_conversation_they_were_said_in(page):
    """The button ends the conversation in the middle of a sentence, and another one is opened before the words are back."""
    held = []
    page.unroute("**/api/stt")
    page.route("**/api/stt", lambda r: held.append(r))
    _start(page)
    page.evaluate("__sound(900, .1)")
    page.click("#mic")
    _until(page, lambda: held)
    page.click("#new")
    held[0].fulfill(body=json.dumps({"text": "Only for the old one."}), content_type="application/json")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('another conversation')")
    assert not page.agent.chats


def test_a_new_chat_and_escape_close_the_microphone(page):
    _start(page)
    page.click("#new")
    assert not page.evaluate("__mic.open") and page.get_attribute("#mic", "aria-pressed") == "false"
    _start(page)
    page.evaluate("__sound(900, .1)")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    assert not page.evaluate("__mic.open") and not page.agent.heard


def test_the_page_names_the_microphone_and_says_when_it_is_silent(page):
    page.click("#mic")
    page.wait_for_function("document.querySelector('#note').textContent.includes('(Desk Mic)')")
    page.evaluate("__sound(4200, 0)")
    page.wait_for_function("document.querySelector('#note').textContent.startsWith('Desk Mic gives only silence')")
    assert page.evaluate("__mic.open")


def test_no_permission_is_said_and_the_button_works_again(page):
    page.evaluate("window.__deny = true")
    page.click("#mic")
    page.wait_for_function("document.querySelector('#note').textContent.includes('No microphone access')")
    assert page.get_attribute("#mic", "aria-pressed") == "false"
    page.evaluate("window.__deny = false")
    _start(page)


def test_words_said_while_a_message_is_edited_wait_over_the_composer(page):
    _start(page)
    _say(page, "One.")
    _until(page, lambda: page.agent.chats)
    page.agent.answer("a1")
    page.wait_for_function("document.querySelector('#go').title === 'Stop speaking'")
    page.hover(".msg.user")
    page.click("[title='Edit and send again']")
    _say(page, "Something else entirely.")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('Something else entirely.')")
    assert len(page.agent.chats) == 1 and page.input_value("#ask") == "One."


def test_holding_the_button_records_one_message(page):
    page.evaluate("""() => { const t = {stop() {}};
      navigator.mediaDevices.getUserMedia = async () => ({getTracks: () => [t]});
      window.MediaRecorder = class { constructor() { this.mimeType = 'audio/webm'; } static isTypeSupported() { return true; }
        start() {} stop() { setTimeout(() => { this.ondataavailable({data: new Blob(['x'])}); this.onstop(); }); } };
      AudioContext.prototype.createMediaStreamSource = () => ({connect() {}, disconnect() {}}); }""")
    page.agent.stt.append({"text": "One message."})
    page.hover("#mic")
    page.mouse.down()
    page.wait_for_function("document.querySelector('#note').textContent.includes('Let go to send')")
    page.mouse.up()
    _until(page, lambda: page.agent.chats)
    assert b'name="turn"' not in page.agent.heard[0] and not page.evaluate("!!window.__mic")
    page.agent.answer("ok")
    page.wait_for_timeout(150)
    _start(page)                                                       # the long press did not eat the next click


STREAM = """() => { const real = window.fetch, enc = new TextEncoder(); window.__chats = 0;
  window.fetch = (u, o) => { if (!/api\\/chat$/.test(String(u))) return real(u, o); window.__chats++; window.__last = JSON.parse(o.body).messages.at(-1).content;
    const body = new ReadableStream({start(c) { window.__write = (t) => c.enqueue(enc.encode('data: ' + JSON.stringify({choices: [{delta: {content: t}}]}) + '\\n\\n'));
      window.__frame = (g) => c.enqueue(enc.encode('data: ' + JSON.stringify({choices: [], ghost: g}) + '\\n\\n'));
      window.__end = () => { c.enqueue(enc.encode('data: [DONE]\\n\\n')); c.close(); }; }});
    return Promise.resolve(new Response(body, {headers: {'content-type': 'text/event-stream', 'X-Task-ID': 't1'}})); }; }"""


def _streaming(p):
    p.evaluate(STREAM)
    _start(p)
    _say(p, "Tell me a story.")
    p.wait_for_function("window.__chats === 1")
    p.evaluate("__write('Once there was a lighthouse. It stood on an island. ')")
    _until(p, lambda: p.agent.spoken)
    p.wait_for_timeout(200)


def _writes_on(p):
    n = len(p.agent.spoken)
    p.evaluate("__write('The keeper was old. He had a dog. They ate fish. The dog was called Argo. It was winter. ')")
    p.wait_for_timeout(400)
    return p.agent.spoken[n:]


def test_an_interrupted_reply_stays_silent_while_it_is_still_written(page):
    _streaming(page)
    _say(page, "Make it shorter.")
    _until(page, lambda: page.agent.inbox)
    page.wait_for_timeout(200)
    assert _writes_on(page) == []


RECORDER = """() => { navigator.mediaDevices.getUserMedia = async () => ({getTracks: () => [{stop() {}}]});
  window.MediaRecorder = class { constructor() { this.mimeType = 'audio/webm'; } static isTypeSupported() { return true; } start() {} stop() { this.ondataavailable({data: new Blob(['x'])}); this.onstop(); } };
  AudioContext.prototype.createMediaStreamSource = () => ({connect() {}, disconnect() {}});
  window.__plays = 0; const s = AudioBufferSourceNode.prototype.start; AudioBufferSourceNode.prototype.start = function () { window.__plays++; return s.call(this); }; }"""


@pytest.mark.parametrize("how", ["hold", "escape"])
def test_a_reply_that_has_not_started_is_still_read_aloud(page, how):
    page.evaluate(STREAM)
    page.evaluate(RECORDER)
    page.click("#snd")
    if how == "escape":
        _start(page)
    page.fill("#ask", "Tell me a story.")
    page.press("#ask", "Enter")
    page.wait_for_function("window.__chats === 1")
    if how == "hold":
        page.hover("#mic")
        page.mouse.down()
        page.wait_for_function("document.querySelector('#note').textContent.includes('Let go to send')")
        page.evaluate("__write('Once there was a lighthouse. It stood on an island. ')")
        _until(page, lambda: page.agent.spoken)
        page.wait_for_timeout(200)
        assert page.evaluate("__plays") == 0, "not while the message is recorded"
        page.keyboard.press("Escape")
        page.mouse.up()
    else:
        page.keyboard.press("Escape")
        page.evaluate("__write('Once there was a lighthouse. It stood on an island. ')")
    page.wait_for_function("window.__plays > 0")


def test_an_interruption_between_two_spoken_parts_silences_the_rest(page):
    page.route("**/api/tts", lambda r: (page.agent.spoken.append(1), r.fulfill(status=500, body="{}")))      # nothing left to play
    _streaming(page)
    _say(page, "Make it shorter.")
    _until(page, lambda: page.agent.inbox)
    assert _writes_on(page) == []


def test_a_clip_that_arrives_while_someone_speaks_waits(page):
    held = []
    page.unroute("**/api/tts")
    page.route("**/api/tts", lambda r: held.append(r))
    page.evaluate(STREAM)
    _start(page)
    _say(page, "Tell me a story.")
    page.wait_for_function("window.__chats === 1")
    page.evaluate("__write('Once there was a lighthouse. It stood on an island. ')")
    _until(page, lambda: held)
    page.evaluate("__sound(600, .1); window.__audio.length = 0")
    rate, n = 8000, 8000
    held[0].fulfill(body=b"RIFF" + struct.pack("<I", 36 + n * 2) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
                    + b"data" + struct.pack("<I", n * 2) + b"\x00\x10" * n, content_type="audio/wav")
    page.wait_for_timeout(300)
    assert "go" not in page.evaluate("__audio")


def test_escape_silences_a_reply_that_is_still_written(page):
    _streaming(page)
    page.keyboard.press("Escape")
    assert _writes_on(page) == []


def test_holding_the_button_silences_a_reply_that_is_still_written(page):
    _streaming(page)
    page.click("#mic")
    page.evaluate("""() => { navigator.mediaDevices.getUserMedia = async () => ({getTracks: () => [{stop() {}}]});
      window.MediaRecorder = class { constructor() { this.mimeType = 'audio/webm'; } static isTypeSupported() { return true; } start() {} stop() { this.ondataavailable({data: new Blob(['x'])}); this.onstop(); } };
      AudioContext.prototype.createMediaStreamSource = () => ({connect() {}, disconnect() {}}); }""")
    page.hover("#mic")
    page.mouse.down()
    page.wait_for_function("document.querySelector('#note').textContent.includes('Let go to send')")
    assert _writes_on(page) == []
    page.mouse.up()


def test_an_answer_in_the_words_of_the_reply_is_sent(page):
    _start(page)
    _say(page, "Book a ferry.")
    _until(page, lambda: page.agent.chats)
    page.agent.answer("Do you want the morning ferry or the evening ferry?")
    page.wait_for_function("document.querySelector('#go').title === 'Stop speaking'")
    page.wait_for_timeout(300)
    _say(page, "The evening ferry.")
    _until(page, lambda: len(page.agent.chats) == 2)


def test_old_words_do_not_follow_into_a_conversation_that_already_speaks(page):
    held = []
    page.unroute("**/api/stt")
    page.route("**/api/stt", lambda r: held.append(r))
    _start(page)
    page.evaluate("__sound(900, .1)")
    page.click("#mic")
    _until(page, lambda: held)
    page.click("#new")
    _start(page)
    page.evaluate("__sound(600, .1)")                                   # the new conversation has its own speech now
    held[0].fulfill(body=json.dumps({"text": "Only for the old one."}), content_type="application/json")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('another conversation')")
    assert not page.agent.chats


def test_words_waiting_for_their_silence_are_kept_when_a_new_chat_opens(page):
    _start(page)
    page.agent.stt.append({"text": "Remind me to", "ended": False})
    page.evaluate("__sound(900, .1); __sound(400, .001)")
    _until(page, lambda: page.agent.heard)
    page.wait_for_timeout(150)
    page.click("#new")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('Remind me to')")
    assert not page.agent.chats and not page.evaluate("__mic.open")


def test_a_real_microphone_reaches_the_transcriber(tmp_path):
    """The real mic.js and its audio thread, with Chromium's made-up microphone playing 1.2 s of tone, then silence.
    A real local server: Playwright cannot answer for the audio thread's own file."""
    f, rate = tmp_path / "tone.wav", 48000
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", 9000 if (i // 80) % 2 else -9000) if rate < i < rate * 2.2 else b"\0\0" for i in range(rate * 6)))
    prog = tmp_path / "mic.py"
    prog.write_text(MIC_PROGRAM)
    done = subprocess.run([sys.executable, str(prog), str(STATIC), str(f)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-800:]
    seconds, loud, quiet_after = json.loads(done.stdout.strip().splitlines()[-1])
    assert 4 < seconds < 5.5 and loud > .5 and quiet_after


# its own process: this module's browser has no microphone, and Playwright allows one loop per thread
MIC_PROGRAM = """
import http.server, json, sys, threading
from pathlib import Path
from playwright.sync_api import sync_playwright
STATIC, tone = Path(sys.argv[1]), sys.argv[2]
PAGE = b'''<script type=module>import { openMic } from '/static/dash/mic.js';
window.go = async () => { let n = 0, loud = 0, rate = 0; const nap = (ms) => new Promise((r) => setTimeout(r, ms));
  const m = await openMic((s, r) => { n += s.length; rate = r; if (Math.max(...s) > .01) loud += s.length; }, () => {});
  await nap(5000); m.close(); const at = n; await nap(300); return [at / rate, loud / rate, n === at]; }; window.ok = 1;</script>'''
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        js = self.path.startswith('/static/')
        body = (STATIC / self.path[8:].split('?')[0]).read_bytes() if js else PAGE
        self.send_response(200); self.send_header('Content-Type', 'text/javascript' if js else 'text/html'); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(args=['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', '--use-file-for-fake-audio-capture=' + tone,
                                '--autoplay-policy=no-user-gesture-required', '--disable-audio-output'])
    pg = b.new_page(); pg.goto('http://localhost:%d/' % srv.server_port); pg.wait_for_function('window.ok', timeout=8000)
    print(json.dumps(pg.evaluate('go()')))
"""


def test_the_new_files_are_loaded_by_one_name_each():
    """Two different ?v= of one module are two copies of its state."""
    seen = {}
    for f in (STATIC / "dash").glob("*.*"):
        for name, v in re.findall(r"([\w-]+\.js)\?v=([\d.]+)", f.read_text(encoding="utf8")):
            seen.setdefault(name, set()).add(v)
    assert {k: v for k, v in seen.items() if len(v) > 1} == {} and {"converse.js", "mic.js", "mic-worklet.js"} <= set(seen)
