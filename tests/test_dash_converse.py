"""Hands-free conversation on the dashboard (2026-12-22): converse.js alone under node with a made-up microphone and
clock, then the real page in Chromium. Each test names a world where it would fail. All text is fictional."""
import json
import re
import struct
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_interface_dash_sessions import Agent, STATIC, browser, page as _page  # noqa: E402,F401

HARNESS = """
import { createConversation, isEcho, to16k, TALK } from %s;
const log = [], asked = []; let ignore = false, speaking = false, working = false, deaf = false, answers = [], pending = null, onFrame, onLost, closed = 0, tag = 0; const infos = [];
const c = createConversation({
  openMic: async (f, l) => { onFrame = f; onLost = l; return { name: 'Desk Mic', close() { closed++; } }; },
  hear: (wav) => { asked.push((wav.byteLength - 44) / 32); return pending ? new Promise((y, n) => { pending = { y, n }; }) : Promise.resolve(answers.length ? answers.shift() : { text: 'hello there.', ended: true }); },
  speaking: () => speaking, working: () => working, deaf: () => deaf,
  speech: () => { log.push('speech'); return ++tag; }, nothing: () => log.push('nothing'), words: (t, i) => { log.push('words:' + t); infos.push(i); },
  standby: () => !!globalThis.OPT.wake, ignore: () => ignore, woke: (b) => log.push(b ? 'woke!' : 'woke'),
  dead: (n) => log.push('dead:' + n),
  error: (e, s, sofar) => log.push('error:' + e.message + (s ? ':start' : '') + (sofar ? ':' + sofar : '')), closed: (w) => log.push('closed:' + w) }, globalThis.OPT || {});
const tick = () => new Promise((r) => setTimeout(r));
const sound = async (ms, level) => { for (let t = 0; t < ms; t += 32) { onFrame(new Float32Array(512).fill(level), 16000); await tick(); } };
// speech dips between its sounds; a machine does not
const talk = async (ms, l = .1) => { for (let t = 0; t < ms; t += 320) { await sound(Math.min(288, ms - t), l); if (ms - t > 288) await sound(32, .002); } }, quiet = (ms) => sound(ms, .001);
await c.open(!!globalThis.OPT.wake); if (!globalThis.OPT.early) await quiet(320);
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


# ───────────────────────── "Hey Ghost" ─────────────────────────

def test_what_counts_as_the_phrase():
    code = "import { afterWake } from %s; console.log(JSON.stringify(process.argv.slice(1).map(afterWake)))" % json.dumps((STATIC / "dash" / "converse.js").as_uri())
    yes = {"Hey Ghost.": "", "Hey, Ghost, what's the time?": "What's the time?", "Okay Ghost stop.": "Stop.", "Hey goes, remind me.": "Remind me.", "Hello ghost!": "", "Hey Ghost. Hey Ghost.": "", "Hey Ghost's the weather": "The weather",
           "Ghost, lights off.": "Lights off.", "Ghost.": "", "Hi Ghost": ""}
    no = ["Hey guys, what's up?", "Hey Joe.", "Ghost stories are fun.", "The ghost of the old house.", "Okay, goes to show.", "OK, ghosts are scary.", "He goes home.", "Hey ghostly thing", "I said hey Ghost.", ""]
    out = subprocess.run(["node", "--input-type=module", "-e", code, "--", *yes, *no], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [*yes.values(), *[None] * len(no)]


WAKE = {"wake": 1}


def test_asleep_only_the_phrase_does_anything_and_only_the_start_of_what_is_said_is_sent():
    out = node("answers = [{text: 'So the meeting on Friday is at', ended: false}]; await talk(5000); await quiet(1000);"
               "answers = [{text: 'Lunch?', ended: true}]; await talk(500); await quiet(3000);", WAKE)
    assert out["log"] == [] and len(out["asked"]) == 2 and out["asked"][0] < 2600


def test_phrase_and_request_in_one_breath():
    out = node("answers = [{text: 'Hey Ghost, what is the time?', ended: true}]; await talk(1500); await quiet(1000);", WAKE)
    assert out["log"] == ["speech", "woke", "words:What is the time?", "closed:sent"] and len(out["asked"]) == 1


def test_a_request_longer_than_the_first_look_arrives_whole():
    out = node("answers = [{text: 'Hey Ghost, remind me to', ended: false}, {text: 'Hey Ghost, remind me to call Markos on Friday.', ended: true}]; await talk(4500); await quiet(1000);", WAKE)
    assert out["log"] == ["speech", "woke", "words:Remind me to call Markos on Friday.", "closed:sent"] and out["asked"][1] > 4500


def test_the_phrase_alone_wakes_at_once_for_the_one_request_that_follows():
    out = node("answers = [{text: 'Hey Ghost.', ended: true}]; await talk(600); await quiet(400); log.push('|'); await quiet(1500); await talk(900); await quiet(900);", WAKE)
    assert out["log"] == ["speech", "woke!", "nothing", "|", "speech", "words:hello there.", "closed:sent"]


def test_a_request_that_follows_while_the_phrase_is_being_checked_is_not_lost():
    out = node("pending = true; await talk(600); await quiet(330); const p = pending; await talk(700); pending = null; answers = [{text: 'Hey Ghost, lights off.', ended: true}];"
               "p.y({text: 'Hey Ghost.', ended: true}); await quiet(1000);", WAKE)
    assert out["log"] == ["speech", "woke", "words:Lights off.", "closed:sent"]


def test_one_phrase_is_one_request_and_what_is_said_after_it_is_not_heard():
    """Operator 12-22: "after its reply it listens everything, not just for the next ok ghost command"."""
    out = node("answers = [{text: 'Okay Ghost, lights off.', ended: true}, {text: 'So as I was saying.', ended: true}, {text: 'Okay Ghost, lights on.', ended: true}];"
               "for (let i = 0; i < 3; i++) { await talk(1200); await quiet(1500); }", WAKE)
    assert out["log"] == ["speech", "woke", "words:Lights off.", "closed:sent", "speech", "woke", "words:Lights on.", "closed:sent"]


def test_after_the_bare_phrase_it_waits_a_short_while_also_when_ghost_works():
    out = node("answers = [{text: 'Hey Ghost.', ended: true}]; working = true; await talk(600); await quiet(400); log.length = 0; await quiet(1300); await talk(900); await quiet(2000);", {**WAKE, "onceMs": 1000})
    assert out["log"] == ["closed:idle"] and out["closed"] == 0


def test_noise_after_the_bare_phrase_does_not_keep_it_awake():
    out = node("answers = [{text: 'Hey Ghost.', ended: true}, {text: ''}, {text: ''}, {text: ''}]; await talk(600); await quiet(400); for (let i = 0; i < 3; i++) { await talk(500); await quiet(1000); }"
               "log.length = 0; await quiet(1500); await talk(900); await quiet(2000);", {**WAKE, "onceMs": 4000})
    assert out["log"] == []


def test_opened_by_a_click_it_stays_a_conversation_and_then_goes_back_to_waiting():
    out = node("await c.open(); for (let i = 0; i < 2; i++) { await talk(900); await quiet(900); } log.push('|'); working = true; await quiet(1500); working = false; log.push('|'); await quiet(1300); await talk(900); await quiet(2000);", {**WAKE, "napMs": 1000})
    assert out["log"] == ["speech", "words:hello there."] * 2 + ["|", "|", "closed:idle"] and out["closed"] == 0
    out = node("await c.open(); await talk(900); await c.close(true); log.push(c.on(), c.asleep()); await talk(900); await quiet(2000);", WAKE)
    assert out["log"] == ["speech", "closed:owner", "words:hello there.", False, True] and out["closed"] == 0


def test_asleep_a_click_wakes_it_and_a_recording_is_not_listened_to():
    assert node("ignore = true; await talk(900); await quiet(900); ignore = false; await c.open(); log.push(c.on()); await talk(900); await quiet(900);", WAKE)["log"] == [True, "speech", "words:hello there."]
    out = node("ignore = true; await talk(900); await quiet(900);", WAKE)
    assert out["log"] == [] and out["asked"] == []


def test_a_transcriber_that_is_down_does_not_complain_while_asleep_and_works_again_later():
    out = node("pending = true; await talk(700); await quiet(400); const p = pending; pending = null; p.n(new Error('down')); await quiet(400);"
               "answers = [{text: 'Hey Ghost, hello.', ended: true}]; await talk(900); await quiet(900);", WAKE)
    assert out["log"] == ["speech", "woke", "words:Hello.", "closed:sent"]


def test_the_phrase_right_after_a_cough_is_heard():
    out = node("pending = true; await talk(300); await quiet(330); const p = pending; await talk(900); pending = null; answers = [{text: 'Hey Ghost, lights off.', ended: true}];"
               "p.y({text: 'Hmm.', ended: true}); await quiet(1000);", WAKE)
    assert out["log"] == ["speech", "woke", "words:Lights off.", "closed:sent"]


def test_the_phrase_is_heard_over_music_that_never_pauses():
    music = "const music = async (ms) => { for (let t = 0; t < ms; t += 640) { await sound(450, .012); await sound(190, .002); } };"
    out = node(music + "answers = [{text: 'La la la.', ended: true}]; await music(9000); answers = [{text: 'Hey Ghost, lights off.', ended: true}]; await talk(1200, .1); await music(3500);", WAKE)
    assert out["log"][:4] == ["speech", "woke", "words:Lights off.", "closed:sent"]


def test_awake_the_phrase_is_not_part_of_a_message():
    first = "answers = [{text: 'Hey Ghost.', ended: true}]; await talk(600); await quiet(400); log.length = 0; "
    assert node(first + "answers = [{text: 'Hey Ghost, lights off.', ended: true}]; await talk(900); await quiet(900);", WAKE)["log"] == ["speech", "words:Lights off.", "closed:sent"]
    assert node(first + "answers = [{text: 'Hey Ghost.', ended: true}]; await talk(900); await quiet(900);", WAKE)["log"] == ["speech", "woke!", "nothing"]
    assert node("answers = [{text: 'Hey Ghost.', ended: true}]; await talk(900); await quiet(900);")["log"] == ["speech", "words:Hey Ghost."], "switched off, nothing changes"


def test_a_click_while_the_phrase_is_checked_does_not_lose_the_request():
    go = "pending = true; await talk(900); await quiet(330); const p = pending; pending = null; await c.open(); p.y({text: %s, ended: true}); await quiet(1000);"
    assert node(go % "'Hey Ghost, lights off.'", WAKE)["log"] == ["speech", "woke", "words:Lights off."]      # the click opened a conversation: it stays open
    assert node(go % "'See you tomorrow.'", WAKE)["log"] == []


def test_the_phrase_is_heard_soon_after_somebody_talked_without_a_pause():
    long = "const drone = async (ms) => { for (let t = 0; t < ms; t += 160) { await sound(128, .04); await sound(32, .015); } }; answers = [{text: 'And so on', ended: false}]; await drone(6500); "
    out = node(long + "await quiet(900); answers = [{text: 'Hey Ghost, lights off.', ended: true}]; await talk(900, .04); await quiet(1000);", WAKE)
    assert out["log"] == ["speech", "woke", "words:Lights off.", "closed:sent"]
    out = node(long + "await c.open(); await quiet(400); await talk(900, .04); await quiet(1000);", WAKE)
    assert out["log"][-2:] == ["speech", "words:hello there."], "a click makes it listen at once"


def test_the_phrase_is_heard_after_minutes_of_uneven_music():
    """The answer names the phrase only when the loud part is in the clip."""
    script = """let seed = SEED; const rnd = () => (seed = (seed * 16807) %% 2147483647) / 2147483647, loud = [];
    const music = async (ms) => { for (let t = 0; t < ms; t += 32) await sound(32, .004 + .016 * rnd() * (Math.sin(t / 700) + 1.2) / 2); };
    answers = Array(200).fill({text: 'La la.', ended: false}); await music(60000 + 30000 * rnd()); const before = asked.length;
    answers = [{text: 'Hey Ghost, lights off.', ended: true}]; await talk(1200, .1); await music(2500); log.push(asked.length > before);""".replace("%%", "%")
    with ThreadPoolExecutor(4) as ex:
        heard = list(ex.map(lambda s: "woke" in node(script.replace("SEED", str(s)), WAKE)["log"], (11, 222, 3333, 44444, 5, 66, 777, 8888)))
    assert sum(heard) >= 7, heard


def test_a_click_while_the_phrase_is_checked_keeps_the_start_of_the_request():
    out = node("pending = true; await talk(900); await quiet(330); const p = pending; pending = null; await c.open(); await talk(300); p.y({text: 'Hey Ghost, remind me to', ended: false});"
               "await talk(900); await c.close(true);", WAKE)
    assert out["asked"][-1] > 2300 and out["log"][-1] == "words:hello there."


def test_two_minutes_of_loud_talk_send_little():
    out = node("answers = Array(99).fill({text: 'And so on', ended: false}); for (let t = 0; t < 120000; t += 160) { await sound(128, .1); await sound(32, .05); }", WAKE)
    assert out["log"] == [] and sum(out["asked"]) < 25000


def test_of_talk_around_a_click_only_what_came_after_it_is_a_message():
    go = "pending = true; await talk(900); await quiet(330); const p = pending; pending = null; await c.open(); "
    out = node(go + "await c.close(true); p.y({text: 'So the meeting is private.', ended: true}); await quiet(1000);", WAKE)
    assert not [x for x in out["log"] if str(x).startswith("words")]
    out = node(go + "await talk(1000); p.y({text: 'So the meeting is private.', ended: true}); await quiet(1000);", WAKE)
    assert out["log"] == ["speech", "words:hello there."] and out["asked"][1] < 1500


# ───────────────────────── the page ─────────────────────────

MIC = """export async function openMic(onFrame, onLost) { if (window.__deny) throw Object.assign(new Error('no'), {name: window.__deny === true ? 'NotAllowedError' : window.__deny});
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
    p.evaluate("localStorage.setItem('ghost_dash_sound', '1')")                      # the speaker button is on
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
    _until(page, lambda: page.agent.spoken == ["It is sunny."])
    assert page.evaluate("__mic.open")
    _say(page, "And tomorrow?")
    _until(page, lambda: len(page.agent.chats) == 2)
    assert page.evaluate("__audio").count("pause") >= 1


@pytest.mark.parametrize("how", ["click", "phrase", "hold"])
def test_with_the_speaker_off_nothing_is_read_aloud_however_it_was_asked(page, how):
    """Operator 12-22: "it replies in voice, even if the speech shows that is off"."""
    page.click("#snd")
    if how == "hold":
        page.evaluate(RECORDER)
        page.agent.stt.append({"text": "What is the weather?"})
        page.hover("#mic")
        page.mouse.down()
        page.wait_for_function("document.querySelector('#note').textContent.includes('Let go to send')")
        page.mouse.up()
    elif how == "click":
        _start(page)
        _say(page, "What is the weather?")
    else:
        _wake_on(page)
        _say(page, "Hey Ghost, what is the weather?")
    _until(page, lambda: page.agent.chats)
    page.agent.answer("It is sunny in Kos today.")
    page.wait_for_function("document.querySelector('#log').textContent.includes('sunny in Kos')")
    page.wait_for_timeout(300)
    assert page.agent.spoken == [] and page.get_attribute("#go", "title") == "Send"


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


def _wake_on(p):
    p.click("#plus")
    p.click("#files [data-do=wake]")
    p.wait_for_function("window.__mic?.open && document.querySelector('#mic').classList.contains('wait')")
    p.evaluate("__sound(320, .001)")


def test_hey_ghost_starts_a_conversation_and_other_talk_does_not(page):
    _wake_on(page)
    assert "Hey Ghost" in page.get_attribute("#ask", "placeholder") and page.get_attribute("#mic", "aria-pressed") == "false"
    _say(page, "Did you see the game last night?")
    assert not page.agent.chats and page.text_content("#queue") == "" and "istening" not in page.text_content("#note")
    _say(page, "Hey Ghost, what is the weather in Kos?")
    _until(page, lambda: page.agent.chats)
    assert page.agent.chats[0]["messages"][-1]["content"] == "What is the weather in Kos?"
    page.agent.answer("It is sunny.")
    _until(page, lambda: page.agent.spoken == ["It is sunny."])
    _say(page, "Anyway, what did you do yesterday?")                      # not for Ghost
    page.wait_for_timeout(200)
    assert len(page.agent.chats) == 1 and page.text_content("#queue") == "" and page.get_attribute("#mic", "aria-pressed") == "false"
    _say(page, "Okay Ghost, and tomorrow?")
    _until(page, lambda: len(page.agent.chats) == 2)
    page.wait_for_function("document.querySelector('#mic').classList.contains('wait')")
    assert page.evaluate("__mic.open")


def test_the_phrase_over_a_spoken_reply_silences_it(page):
    _wake_on(page)
    _say(page, "Hey Ghost, tell me a story.")
    _until(page, lambda: page.agent.chats)
    page.keyboard.press("Escape")
    page.agent.answer("Once there was a lighthouse.")
    page.wait_for_timeout(200)
    page.fill("#ask", "Again.")
    page.keyboard.press("Enter")
    _until(page, lambda: len(page.agent.chats) == 2)
    page.agent.answer("Once there was another lighthouse.")
    page.wait_for_function("document.querySelector('#go').title === 'Stop speaking'")
    _say(page, "Hey Ghost.")
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    assert len(page.agent.chats) == 2 and page.get_attribute("#mic", "aria-pressed") == "true"


def test_the_choice_is_kept_over_a_reload_and_can_be_taken_back(page):
    _wake_on(page)
    page.reload()
    page.wait_for_function("window.__mic?.open && document.querySelector('#mic').classList.contains('wait')")
    page.click("#plus")
    assert page.get_attribute("#files [data-do=wake]", "aria-checked") == "true"
    page.click("#files [data-do=wake]")
    assert not page.evaluate("__mic.open") and "Hey Ghost" not in page.get_attribute("#ask", "placeholder")
    page.reload()
    page.wait_for_function("window.__ready")
    page.wait_for_timeout(200)
    assert not page.evaluate("!!window.__mic")


def test_switched_off_while_it_is_awake_the_microphone_closes_after_the_request(page):
    _wake_on(page)
    _say(page, "Hey Ghost.")
    page.wait_for_function("document.querySelector('#mic').getAttribute('aria-pressed') === 'true'")
    page.click("#plus")
    page.click("#files [data-do=wake]")
    _say(page, "Lights off.")
    _until(page, lambda: page.agent.chats)
    page.wait_for_function("!__mic.open", timeout=1000)                  # not only because this made-up microphone falls silent (stallMs)
    assert page.get_attribute("#mic", "aria-pressed") == "false"


def test_only_one_tab_listens_for_it_and_the_other_takes_over(page):
    _wake_on(page)
    b = page.context.new_page()
    b.route("**/*", page.agent.route)
    b.route("**/static/dash/mic.js*", lambda r: r.fulfill(body=MIC, content_type="text/javascript"))
    b.goto("http://localhost/dash")
    b.wait_for_function("window.__ready")
    b.wait_for_timeout(300)
    assert not b.evaluate("!!window.__mic")
    page.close()
    b.wait_for_function("window.__mic?.open")
    b.close()


def test_a_refused_microphone_turns_it_off_and_another_failure_is_tried_again(page):
    page.evaluate("window.__deny = true")
    page.click("#plus")
    page.click("#files [data-do=wake]")
    page.wait_for_function("document.querySelector('#note').textContent.includes('No microphone access')")
    assert page.get_attribute("#files [data-do=wake]", "aria-checked") == "false"
    page.evaluate("window.__deny = false")
    _wake_on(page)
    page.evaluate("() => { const m = window.__mic; m.open = false; m.onLost(); }")
    page.wait_for_function("!document.querySelector('#mic').classList.contains('wait')")
    page.click("#log", force=True)                                       # any touch of the page tries at once
    page.wait_for_function("window.__mic.open && document.querySelector('#mic').classList.contains('wait')")


def test_a_request_said_before_a_new_chat_stays_out_of_it(page):
    held = []
    _wake_on(page)
    page.unroute("**/api/stt")
    page.route("**/api/stt", lambda r: held.append(r))
    page.evaluate("__sound(900, .1); __sound(400, .001)")
    _until(page, lambda: held)
    page.click("#new")
    held[0].fulfill(body=json.dumps({"text": "Hey Ghost, delete that.", "ended": True}), content_type="application/json")
    page.wait_for_timeout(150)
    page.evaluate("__sound(1000, .001)")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('another conversation')")
    assert not page.agent.chats


def test_a_new_microphone_during_a_conversation_is_used_after_it(page):
    page.evaluate("() => { window.__ids = ['a']; navigator.mediaDevices.enumerateDevices = async () => __ids.map(x => ({kind: 'audioinput', deviceId: x, label: x})); }")
    _wake_on(page)
    page.click("#mic")
    page.evaluate("() => { window.__first = window.__mic; __ids.push('b'); navigator.mediaDevices.dispatchEvent(new Event('devicechange')); }")
    page.wait_for_timeout(1700)
    assert page.evaluate("__mic === __first"), "not in the middle of a conversation"
    page.keyboard.press("Escape")
    page.wait_for_function("__mic !== __first && __mic.open && !__first.open")


def test_a_silent_microphone_is_replaced_at_every_click(page):
    _wake_on(page)
    for _ in range(2):
        page.evaluate("() => { window.__was = __mic; }")
        page.keyboard.press("Escape")
        page.evaluate("() => { __mic.onLost(); }")
        page.click("#log", force=True)
        page.wait_for_function("__mic !== __was && __mic.open && document.querySelector('#mic').classList.contains('wait')")
        page.evaluate("() => { window.__was = __mic; }")
        page.evaluate("__sound(4500, 0)")
        page.click("#mic")
        page.wait_for_function("__mic !== __was && __mic.open && !__was.open")


def test_a_new_microphone_counts_when_the_waiting_began_inside_a_conversation(page):
    page.evaluate("() => { window.__ids = ['a']; navigator.mediaDevices.enumerateDevices = async () => __ids.map(x => ({kind: 'audioinput', deviceId: x, label: x})); }")
    _start(page)
    page.click("#plus")
    page.click("#files [data-do=wake]")
    page.wait_for_timeout(100)
    page.keyboard.press("Escape")
    page.wait_for_function("document.querySelector('#mic').classList.contains('wait')")
    page.evaluate("() => { window.__first = window.__mic; __ids.push('b'); navigator.mediaDevices.dispatchEvent(new Event('devicechange')); }")
    page.wait_for_function("__mic !== __first && __mic.open && !__first.open")


def test_a_lost_microphone_is_tried_again_by_itself(page):
    page.clock.install()
    _wake_on(page)
    page.evaluate("() => { __mic.open = false; __mic.onLost(); }")
    page.wait_for_function("!document.querySelector('#mic').classList.contains('wait')")
    page.clock.run_for(16000)
    page.wait_for_function("window.__mic.open && document.querySelector('#mic').classList.contains('wait')")


def test_a_click_after_a_failure_says_what_is_wrong(page):
    page.evaluate("window.__deny = 'NotFoundError'")
    page.click("#plus")
    page.click("#files [data-do=wake]")
    page.wait_for_function("document.querySelector('#note').textContent.includes('No microphone was found')")
    page.evaluate("document.querySelector('#note').textContent = ''")
    page.wait_for_timeout(8300)
    page.click("#mic")
    page.wait_for_function("document.querySelector('#note').textContent.includes('No microphone was found')")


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
