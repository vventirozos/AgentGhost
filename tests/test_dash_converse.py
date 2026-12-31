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
let clock = 1e12; Date.now = () => clock;      // the wall's clock goes as the sound does
const log = [], asked = []; let failing = 0, lag = 0, ignore = false, speaking = false, working = false, deaf = false, win = 0, echo = false, sounding = false, aparts = [], answers = [], pending = null, onFrame, onLost, closed = 0, tag = 0; const infos = [];
const c = createConversation({
  openMic: async (f, l) => { onFrame = f; onLost = l; return { name: 'Desk Mic', close() { closed++; } }; },
  hear: (wav) => { asked.push((wav.byteLength - 44) / 32); if (failing > 0) { failing--; const at = clock + lag; return lag ? new Promise((y, n) => { const w = () => clock < at ? setTimeout(w) : n(new Error('down')); w(); }) : Promise.reject(new Error('down')); } return pending ? new Promise((y, n) => { pending = { y, n }; }) : Promise.resolve(answers.length ? answers.shift() : { text: 'hello there.', ended: true }); },
  speaking: () => speaking, working: () => working, deaf: () => deaf,
  speech: () => { log.push('speech'); return ++tag; }, nothing: () => log.push('nothing'), words: (t, i) => { log.push('words:' + t); infos.push(i); return !echo; },
  window: () => win, opened: (early) => { win = 0; log.push(early ? 'opened!' : 'opened'); },
  standby: () => !!globalThis.OPT.wake, ignore: () => ignore, woke: (b) => log.push(b ? 'woke!' : 'woke'),
  sounding: () => sounding, quiet: (t, stayed, apart) => { log.push('quiet:' + t); infos.push(stayed); aparts.push(apart); return t.startsWith('No wait'); }, tag: () => ({ aloud: globalThis.OPT.aloud || '' }), duck: (v) => log.push(v ? 'low' : 'back'), mine: (t) => t.startsWith('The old'),
  dead: (n) => log.push('dead:' + n), kept: (e, first) => log.push('kept:' + e.message + (first ? '!' : '')), unheard: () => log.push('unheard'), tray: (t) => log.push('tray:' + t),
  error: (e, s, sofar) => log.push('error:' + e.message + (s ? ':start' : '') + (sofar ? ':' + sofar : '')), closed: (w, a, timed) => log.push('closed:' + w + (timed && w === 'idle' ? ':window' : '')) }, globalThis.OPT || {});
const tick = () => new Promise((r) => setTimeout(r));
const sound = async (ms, level) => { for (let t = 0; t < ms; t += 32) { clock += 32; onFrame(new Float32Array(512).fill(level), 16000); c.tick(.032); await tick(); } };
// speech dips between its sounds; a machine does not
const talk = async (ms, l = .1) => { for (let t = 0; t < ms; t += 320) { await sound(Math.min(288, ms - t), l); if (ms - t > 288) await sound(32, .002); } }, quiet = (ms) => sound(ms, .001);
await c.open(!!globalThis.OPT.wake); if (!globalThis.OPT.early) await quiet(320);
"""


def node(script, opt=None):
    code = "globalThis.OPT = %s;" % json.dumps(opt or {}) + HARNESS % json.dumps((STATIC / "dash" / "converse.js").as_uri()) + script + "\nconsole.log(JSON.stringify({log, asked, closed, infos, aparts}));process.exit(0);"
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


def test_a_transcriber_that_fails_says_so_once_and_what_was_said_arrives_with_the_next_sentence():
    """§5BG: it used to say "error" and drop the sentence. The two go out apart, the first one first."""
    out = node("failing = 3; answers = [{text: 'Two.', ended: true}, {text: 'One.', ended: true}]; await talk(800); await quiet(2000); await talk(800); await quiet(3000);")
    assert out["log"] == ["speech", "kept:down!", "speech", "words:One.", "words:Two."]
    assert max(out["asked"]) < 800 + 2000 + 800, "one sentence at a time"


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
    out = node("answers = [{text: 'part one', ended: false}, {text: 'part two.', ended: true}]; await talk(1300); await quiet(500); await talk(300); failing = 1; await quiet(1500);",
               {"partMs": 1000})
    assert out["log"] == ["speech", "words:part one part two."]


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
    assert out["log"] == ["closed:idle:window"] and out["closed"] == 0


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
    out = node("failing = 3; await talk(700); await quiet(3000);"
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


def test_what_ends_the_reading_and_what_is_a_request():
    code = "import { endWord } from %s; console.log(JSON.stringify(process.argv.slice(1).map(endWord)))" % json.dumps((STATIC / "dash" / "converse.js").as_uri())
    stop = ["Stop.", "Stop it.", "Please stop.", "Stop talking, please.", "Be quiet.", "That's enough.", "Okay, enough.", "Shut up!", "Stop, Ghost.", "Stop! Stop!", "No, stop.", "Stop now."]
    thanks = ["Ok, thanks.", "Thanks.", "Thank you very much.", "Great, thank you!", "Okay, got it.", "Got it, thanks.", "No, thanks.", "That's all, thank you.", "Thanks, Ghost."]
    ask = ["Ok.", "Yes.", "No.", "Stop the server.", "Stop the music and thank Elena.", "Thanks, and what about tomorrow?", "Thank Markos for me.", "Enough people came?", "Is that all?", "Good.", "Yes, thanks.", "Never mind.", ""]
    out = subprocess.run(["node", "--input-type=module", "-e", code, "--", *stop, *thanks, *ask], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == ["stop"] * len(stop) + ["thanks"] * len(thanks) + [""] * len(ask)


def test_asleep_what_is_said_over_a_reply_is_told():
    out = node("answers = [{text: 'Stop.', ended: true}]; speaking = true; await talk(600); await quiet(500);", WAKE)
    assert out["log"] == ["low", "quiet:Stop.", "back"]
    out = node("answers = [{text: 'Stop.', ended: true}]; await talk(600); await quiet(500);", WAKE)
    assert out["log"] == [], "nothing is read: talk in the room"
    out = node("answers = [{text: 'Stop.', ended: true}]; speaking = true; await talk(4000); await quiet(500);", WAKE)
    assert out["log"][:2] == ["low", "quiet:Stop."], "longer talk is told from its start"


def test_a_short_word_over_a_reply_is_enough_and_the_voice_is_lowered_for_it():
    out = node("answers = [{text: 'Stop.', ended: true}]; speaking = true; await quiet(1000); await sound(224, .05); await quiet(400);", WAKE)
    assert out["log"] == ["low", "quiet:Stop.", "back"]


def test_the_phrase_behind_a_piece_of_the_reply_counts_and_only_over_a_reply():
    go = "answers = [{text: 'climbed the stairs. Okay, Ghost, stop.', ended: true}]; speaking = %s; await talk(900); await quiet(1000);"
    assert [x for x in node(go % "true", WAKE)["log"] if x.startswith("w")] == ["woke", "words:Stop."]
    assert not [x for x in node(go % "false", WAKE)["log"] if x.startswith("w")]


def test_it_learns_how_loud_the_reply_is_in_the_microphone_but_never_from_other_words():
    leak = "answers = Array(50).fill({text: '%s', ended: false}); speaking = true; for (let i = 0; i < 12; i++) { await talk(1500, .02); await quiet(320); } const n = asked.length; "
    own = node(leak % "The old lighthouse" + "answers = [{text: 'Okay Ghost, stop.', ended: true}]; await talk(900, .06); await quiet(900);", WAKE)
    assert len(own["asked"]) <= 4 and own["log"].count("low") <= 4 and "words:Stop." in own["log"], "its own voice is known after the first time"
    other = node(leak % "Hey coast" + "log.length = 0; answers = [{text: 'Okay Ghost, stop.', ended: true}]; await talk(900, .02); await quiet(900);", WAKE)
    assert "words:Stop." in other["log"], "a phrase that was misheard does not make it deaf"


def test_with_headphones_a_sound_over_the_reading_can_only_be_a_person():
    """Known only after the reply was really heard playing, and not when the microphone hears it."""
    go = "answers = Array(9).fill({text: 'So.', ended: true}); speaking = true; sounding = %s; await quiet(%d); await talk(400, %s); await quiet(400);"
    assert node(go % ("true", 2500, .05), WAKE)["aparts"] == [True]
    assert node(go % ("false", 9000, .05), WAKE)["aparts"] == [False], "silence of the reply proves nothing"
    assert node(go % ("true", 1000, .05), WAKE)["aparts"] == [False]
    hears = "answers = Array(9).fill({text: 'So.', ended: true}); speaking = sounding = true; for (let i = 0; i < 6; i++) { await quiet(400); await talk(600, .02); } await quiet(400);"
    assert not any(node(hears, WAKE)["aparts"])


def test_short_bursts_of_the_reply_in_the_microphone_are_not_headphones():
    out = node("answers = Array(9).fill({text: 'the', ended: true}); speaking = sounding = true; for (let i = 0; i < 12; i++) { await sound(96, .02); await quiet(250); } await sound(300, .02); await quiet(400);", WAKE)
    assert out["aparts"] and not any(out["aparts"])


def test_words_that_only_look_like_stop():
    code = "import { likeStop } from %s; console.log(JSON.stringify(process.argv.slice(1).filter(likeStop)))" % json.dumps((STATIC / "dash" / "converse.js").as_uri())
    out = subprocess.run(["node", "--input-type=module", "-e", code, "--", "Sorry.", "Start.", "Also.", "Just.", "Slow.", "Wait.", "Yes.", "Why?", "So.", "Top."], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == ["So.", "Top."]


def test_a_very_short_sound_over_the_reading_is_still_looked_at():
    out = node("answers = [{text: 'Stop.', ended: true}]; speaking = sounding = true; await quiet(2500); await sound(160, .02); await quiet(400);", WAKE)
    assert out["log"] == ["quiet:Stop."]


def test_with_headphones_small_sounds_do_not_make_the_reading_sound_broken():
    """Operator 12-22: "the voice replay sometimes sounds broken". Every breath lowered the voice for half a second."""
    out = node("answers = Array(40).fill(0).map((_, i) => ({text: i % 2 ? 'Mm.' : ''})); speaking = sounding = true; await quiet(2500); for (let i = 0; i < 8; i++) { await sound(220, .03); await quiet(3000); }", WAKE)
    assert len(out["asked"]) == 8 and not [x for x in out["log"] if x in ("low", "back")]


def test_a_misheard_stop_counts_only_where_it_cannot_be_the_reply():
    code = "import { likeStop, talkedOver } from %s; const r = 'Then so many boats stopped at the top. Elena asked.'; console.log(JSON.stringify(process.argv.slice(1).map((t) => [likeStop(t), talkedOver(t, r, false, true), talkedOver(t, r, false)])))" % json.dumps((STATIC / "dash" / "converse.js").as_uri())
    out = subprocess.run(["node", "--input-type=module", "-e", code, "--", "So.", "Top.", "Stuff.", "Wait.", "Mm.", "Elena asked."], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [[True, True, False], [True, True, False], [True, True, True], [False, True, True], [False, False, False], [False, False, False]]


def test_a_cough_that_is_written_down_as_a_word_does_not_stop_the_reading():
    """Operator 12-23: "slightly clearing my throat while it speaks stops it". All of these came back for real coughs, sneezes and laughs."""
    code = "import { talkedOver } from %s; const [r, ...t] = process.argv.slice(1); console.log(JSON.stringify(t.map((x) => [talkedOver(x, r, true, true), talkedOver(x, r, true)])))" % json.dumps((STATIC / "dash" / "converse.js").as_uri())
    def over(reply, *heard):
        return json.loads(subprocess.run(["node", "--input-type=module", "-e", code, "--", reply, *heard], capture_output=True, text=True, check=True).stdout)
    noise = ["Yeah.", "Cough.", "Uh-huh.", "Mm-hmm.", "Huh.", "はい。", "ハハハ!", "ああ。", "是。", "네."]
    assert over("The keeper lit the lamp.", *noise) == [[False, False]] * len(noise)
    talk = ["Wait.", "Yeah, but not today.", "Cough medicine, please.", "No.", "Σταμάτα.", "Hold on."]
    assert over("The keeper lit the lamp.", *talk) == [[True, True]] * len(talk)
    assert over("灯台は島にあります。", "待って。")[0][0], "over a reply in those letters they are words"
    assert over("In Tokyo (東京) the harbour opens at nine.", "はい。", "ー。") == [[False, False]] * 2, "a name in the reply does not make it one"
    assert not over("Yeah, I know the harbour opens at nine.", "Yeah, nose.")[0][1], "its own echo, misheard"
    assert not over("For a cough, honey in warm water helps.", "Cough, homey.")[0][1], "its own echo again"
    assert over("The harbour opens at nine and seven boats wait outside.", "Yeah, which boats?") == [[True, True]]


def test_wordless_noise_is_learned_but_never_louder_than_a_person():
    out = node("answers = Array(60).fill({text: ''}); speaking = true; for (let i = 0; i < 20; i++) { await talk(900, .02); await quiet(320); } log.push(log.filter((x) => x === 'low').length);", WAKE)
    assert out["log"][-1] <= 6, "music does not make the voice pulse"
    out = node("answers = [{text: ''}, {text: ''}, {text: ''}, {text: 'Okay Ghost, stop.', ended: true}]; speaking = true; for (let i = 0; i < 3; i++) { await talk(400, .3); await quiet(400); } await talk(900, .05); await quiet(900);", WAKE)
    assert "words:Stop." in out["log"], "coughs do not make it deaf"
    out = node("answers = Array(60).fill({text: ''}); speaking = true; for (let i = 0; i < 20; i++) { await talk(900, .1); await quiet(320); } log.push(log.filter((x) => x === 'low').length);", WAKE)
    assert out["log"][-1] == 2, "loud music neither"


def test_a_reply_that_says_the_phrase_does_not_wake_it():
    go = "answers = [{text: 'say Hey Ghost and then your question', ended: true}]; speaking = true; await talk(900); await quiet(1000);"
    assert "woke" not in node(go, {**WAKE, "aloud": "Just say Hey Ghost and then your question."})["log"]


def test_the_voice_comes_back_when_the_transcriber_hangs():
    out = node("pending = true; speaking = true; await talk(600); await quiet(900); log.push('|'); await quiet(400);", WAKE)
    assert out["log"] == ["low", "|", "back"]


def test_the_rest_of_an_interrupting_sentence_is_not_a_message():
    out = node("speaking = true; pending = true; await talk(500); await quiet(330); const p = pending; pending = null; await talk(300); win = 10000; speaking = false; p.y({text: 'No wait', ended: false}); await talk(900); await quiet(2000);", WAKE)
    assert not [x for x in out["log"] if str(x).startswith("words")] and "opened" in out["log"]


def test_what_is_somebody_talking_over_the_reply():
    reply = "The old lighthouse stands on a small island. Every evening the keeper climbed the narrow stairs and lit the lamp. Nothing needs your attention."
    yes = ["No, wait, that is not what I meant.", "Still.", "Hey coast.", "Dinner is ready.", "climbed the stairs. No, I meant the one in Athens please."]
    no = ["The old lighthouse", "Every evening the camera climbed the narrow.", "Nothing means you're attacking.", "Mm.", "Uh, hmm.", "", "A."]
    code = "import { talkedOver } from %s; const [r, ...t] = process.argv.slice(1); console.log(JSON.stringify(t.map((x) => talkedOver(x, r))))" % json.dumps((STATIC / "dash" / "converse.js").as_uri())
    out = subprocess.run(["node", "--input-type=module", "-e", code, "--", reply, *yes, *no], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [True] * len(yes) + [False] * len(no)


def test_a_person_goes_on_when_the_voice_is_lowered_and_the_reply_does_not():
    go = "answers = [{text: 'Anything.', ended: true}]; speaking = true; await quiet(1000); await sound(160, .05); await sound(%d, %s); await quiet(400);"
    assert node(go % (600, .05), WAKE)["infos"] == [True]
    assert node(go % (600, .004), WAKE)["infos"] == [False]


def test_which_words_end_the_reading_of_this_reply():
    reply = "Got it, I will wait. Thank you. The keeper climbed the narrow stairs and lit the lamp. Then stop the server."
    yes = ["Stop.", "Ok, thanks.", "Climbed the narrow stairs. Stop.", "Stop talking."]
    no = ["Got it.", "Thank you.", "I told him yesterday. Stop.", "Stop the server.", "The narrow stairs."]
    code = "import { endsReading } from %s; const [r, ...t] = process.argv.slice(1); console.log(JSON.stringify(t.map((x) => endsReading(x, r))))" % json.dumps((STATIC / "dash" / "converse.js").as_uri())
    out = subprocess.run(["node", "--input-type=module", "-e", code, "--", reply, *yes, *no], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [True] * len(yes) + [False] * len(no)


# ───────────────────────── the window after a reply ─────────────────────────

def test_after_a_reply_one_message_needs_no_phrase_and_each_reply_opens_it_again():
    out = node("for (let i = 0; i < 2; i++) { win = 10000; await quiet(3000); await talk(900); await quiet(900); log.push('|'); answers = [{text: 'Anyway.', ended: true}]; await talk(900); await quiet(900); }", WAKE)
    assert out["log"] == ["opened", "speech", "words:hello there.", "closed:sent", "|"] * 2
    assert all(i["once"] for i in out["infos"])


def test_the_window_closes_by_itself_and_noise_does_not_keep_it_open():
    out = node("await quiet(8000); win = 3000; await quiet(2900); log.push(c.on(), c.left() < .1); await quiet(200); log.push(c.on(), c.asleep(), c.left()); await talk(900); await quiet(900);", WAKE)
    assert out["log"] == ["opened", True, True, "closed:idle:window", False, True, None] and out["closed"] == 0
    out = node("win = 4000; answers = Array(9).fill({text: ''}); for (let i = 0; i < 4; i++) { await quiet(700); await talk(500); } await quiet(400);", WAKE)
    assert "closed:idle:window" in out["log"] and not [x for x in out["log"] if str(x).startswith("words")]


def test_the_window_gives_way_to_a_reading_and_counts_from_its_end():
    """Operator 12-22: it ran out in the middle of a long reading. "X duration after interrupted or after finishing instead"."""
    out = node("win = 3000; await quiet(2000); speaking = true; win = 0; await quiet(20000); log.push(c.asleep()); speaking = false; win = 3000; await quiet(2800); log.push(c.on()); await quiet(400); log.push(c.on());", WAKE)
    assert out["log"] == ["opened", "closed:reading", True, "opened", True, "closed:idle:window", False]


def test_a_transcriber_that_fails_does_not_keep_the_window_open():
    out = node("win = 4000; failing = 99; for (let i = 0; i < 4; i++) { await quiet(500); await talk(600); await quiet(330); } await quiet(3000);", WAKE)
    assert "closed:sent" in out["log"], "the one message of the window was said, and it is kept (§5BG)"


def test_who_starts_in_time_is_not_cut_off():
    out = node("win = 3000; await quiet(2600); await talk(5000); await quiet(900);", WAKE)
    assert out["log"] == ["opened", "speech", "words:hello there.", "closed:sent"] and out["asked"][-1] > 5000


def test_who_answers_as_the_reply_ends_is_heard_from_the_first_word():
    out = node("speaking = true; await quiet(600); await talk(500); speaking = false; win = 10000; await talk(900); await quiet(900);", WAKE)
    assert [x for x in out["log"] if x not in ("low", "back")] == ["speech", "opened!", "words:hello there.", "closed:sent"] and out["log"].count("back") == 1
    assert out["asked"][0] > 1400 and out["infos"][0]["over"]


def test_longer_talk_that_ran_before_the_reply_ended_is_not_sent():
    out = node("answers = [{text: 'So the meeting is on', ended: false}, {text: 'Anything.', ended: true}]; await talk(1800); win = 10000; await talk(600); await quiet(1000); log.push(asked.length);", WAKE)
    assert out["log"] == ["opened", 1], "it opens when that talk is over"


def test_the_echo_of_the_reply_does_not_use_up_the_window():
    out = node("speaking = true; await talk(1000); speaking = false; win = 10000; echo = true; await quiet(900); echo = false; log.push('|', c.on()); await talk(900); await quiet(900);", WAKE)
    assert out["log"][-5:] == ["|", True, "speech", "words:hello there.", "closed:sent"] and out["infos"][0]["after"] < 500


def test_a_click_in_the_window_ends_it_and_a_clicked_conversation_has_none():
    assert node("win = 10000; await quiet(500); await c.close(true); log.push(c.asleep());", WAKE)["log"] == ["opened", "closed:owner", True]
    out = node("await c.open(); win = 10000; await quiet(500); log.push(c.left()); await talk(900); await quiet(900);", WAKE)
    assert out["log"] == [None, "speech", "words:hello there."] and not out["infos"][0]["once"]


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


def _elsewhere(p, how):
    """Away from this conversation: into a new one, where nothing of this is wanted (operator's rule, §5BG), or into
    another one that is open already, where the words wait for the owner."""
    if how == "new":
        p.click("#new")
    else:
        p.click("#tab")
        p.click("#slist .open:has-text('Kos')")
        p.wait_for_function("document.querySelector('#log').textContent.includes('the old town')")


def _words_after(p, how, text):
    if how == "new":
        p.wait_for_timeout(400)
        assert p.text_content("#queue") == ""
    else:
        p.wait_for_function("t => document.querySelector('#queue').textContent.includes(t)", arg=text)
    assert not p.agent.chats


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


@pytest.mark.parametrize("how", ["new", "switch"])
def test_words_belong_to_the_conversation_they_were_said_in(page, how):
    """The button ends the conversation in the middle of a sentence, and another one is opened before the words are back."""
    held = []
    page.unroute("**/api/stt")
    page.route("**/api/stt", lambda r: held.append(r))
    _start(page)
    page.evaluate("__sound(900, .1)")
    page.click("#mic")
    _until(page, lambda: held)
    _elsewhere(page, how)
    held[0].fulfill(body=json.dumps({"text": "Only for the old one."}), content_type="application/json")
    _words_after(page, how, "another conversation")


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


@pytest.mark.parametrize("how", ["new", "switch"])
def test_old_words_do_not_follow_into_a_conversation_that_already_speaks(page, how):
    held = []
    page.unroute("**/api/stt")
    page.route("**/api/stt", lambda r: held.append(r))
    _start(page)
    page.evaluate("__sound(900, .1)")
    page.click("#mic")
    _until(page, lambda: held)
    _elsewhere(page, how)
    _start(page)
    page.evaluate("__sound(600, .1)")                                   # the new conversation has its own speech now
    held[0].fulfill(body=json.dumps({"text": "Only for the old one."}), content_type="application/json")
    _words_after(page, how, "another conversation")


@pytest.mark.parametrize("how", ["new", "switch"])
def test_words_waiting_for_their_silence_are_kept_when_a_new_chat_opens(page, how):
    _start(page)
    page.agent.stt.append({"text": "Remind me to", "ended": False})
    page.evaluate("__sound(900, .1); __sound(400, .001)")
    _until(page, lambda: page.agent.heard)
    page.wait_for_timeout(150)
    _elsewhere(page, how)
    _words_after(page, how, "Remind me to")
    assert not page.evaluate("__mic.open")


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
    _say(page, "Anyway, what did you do yesterday?")                      # it ends the reading, and is not sent
    page.wait_for_timeout(200)
    assert len(page.agent.chats) == 1 and page.text_content("#queue") == "" and page.get_attribute("#go", "title") == "Send"
    _say(page, "Okay Ghost, and tomorrow?")
    _until(page, lambda: len(page.agent.chats) == 2)
    page.wait_for_function("document.querySelector('#mic').classList.contains('wait')")
    assert page.evaluate("__mic.open")


SHORT = b"RIFF" + struct.pack("<I", 36 + 3200) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16) + b"data" + struct.pack("<I", 3200) + b"\x00\x10" * 1600
TONES = "() => { window.__tones = []; const P = OscillatorNode.prototype, s = P.start; P.start = function (t) { __tones.push(this.frequency.value); return s.call(this, t); }; }"
OPEN = "document.querySelector('#mic').classList.contains('count')"
WAITS = "document.querySelector('#mic').classList.contains('wait')"


def _asked(p, sound=True):
    p.evaluate(TONES)
    p.unroute("**/api/tts")
    p.route("**/api/tts", lambda r: (p.agent.spoken.append(1), r.fulfill(body=SHORT, content_type="audio/wav")))
    if not sound:
        p.click("#snd")
    _wake_on(p)
    _say(p, "Hey Ghost, what is the weather?")
    _until(p, lambda: p.agent.chats)
    p.wait_for_function(WAITS)


@pytest.mark.parametrize("sound, secs", [(True, 10), (False, 20)])
def test_a_reply_opens_a_window_that_everyone_can_see(page, sound, secs):
    """Operator 12-22: the phrase before every request is annoying; "there must be a visible indication"."""
    title = page.title()
    _asked(page, sound)
    page.evaluate("__sound(3000, .001)")
    assert not page.evaluate(OPEN) and page.title() == title, "not while Ghost works"
    page.agent.answer("It is sunny in Kos.")
    page.wait_for_function("document.querySelector('#log').textContent.includes('sunny in Kos')")
    _until(page, lambda: page.evaluate("() => { __sound(32, .001); return %s; }" % OPEN))
    assert page.get_attribute("#ask", "placeholder") == "Listening, just talk" and page.title().startswith("● Listening")
    assert page.get_attribute("#mic", "aria-pressed") == "true" and page.evaluate("__tones") == ([660, 990] if sound else [])
    assert len(page.agent.spoken) == (1 if sound else 0)
    page.evaluate(f"__sound({secs * 500}, .001)")
    page.wait_for_function("Math.abs(document.querySelector('#mic').style.getPropertyValue('--left') - .5) < .05")
    page.evaluate(f"__sound({secs * 500 - 600}, .001)")
    assert page.evaluate(OPEN)
    page.evaluate("__sound(700, .001)")
    page.wait_for_function(WAITS)
    assert page.title() == title and "Hey Ghost" in page.get_attribute("#ask", "placeholder")
    assert page.evaluate("__tones") == ([660, 990, 660, 440] if sound else []) and page.evaluate("__mic.open")
    _say(page, "Anyway, what did you do yesterday?")
    page.wait_for_timeout(150)
    assert len(page.agent.chats) == 1 and not page.evaluate(OPEN), "closed is closed"


def test_a_back_and_forth_needs_the_phrase_once(page):
    _asked(page)
    for n in (2, 3):
        page.agent.answer("It is sunny.")
        _until(page, lambda: page.evaluate("() => { __sound(32, .001); return %s; }" % OPEN))
        page.evaluate("__sound(500, .1)")
        page.wait_for_function("document.querySelector('#ask').placeholder === 'Hearing you…'")
        assert not page.evaluate(OPEN)
        _say(page, "And tomorrow?")
        _until(page, lambda: len(page.agent.chats) == n)
        page.wait_for_function(WAITS)


def test_the_phrase_alone_while_ghost_works_leaves_the_whole_window_for_after_the_reading(page):
    _asked(page)
    _say(page, "Okay Ghost.")
    _until(page, lambda: page.evaluate(OPEN))
    page.evaluate("__tones.length = 0")
    page.unroute("**/api/tts")
    held = []
    page.route("**/api/tts", lambda r: held.append(r))
    page.agent.answer("It is sunny in Kos.")
    _until(page, lambda: held)
    page.evaluate("__sound(12000, .001)")
    page.wait_for_function(WAITS)
    assert page.evaluate("__tones") == [], "no sound for a window that only waits"
    held[0].fulfill(body=SHORT, content_type="audio/wav")
    _until(page, lambda: page.evaluate("() => { __sound(32, .001); return %s; }" % OPEN))
    page.evaluate("__sound(9400, .001)")
    assert page.evaluate(OPEN)
    page.evaluate("__sound(700, .001)")
    page.wait_for_function(WAITS)


@pytest.mark.parametrize("how", ["typed", "typed early", "mic twice", "stop", "button", "escape", "new"])
def test_no_window_where_nobody_wants_one(page, how):
    _asked(page)
    if how == "typed":
        page.agent.answer("It is sunny.")
        _until(page, lambda: page.evaluate("() => { __sound(32, .001); return %s; }" % OPEN))
        page.fill("#ask", "And in Athens?")
        page.keyboard.press("Enter")
        _until(page, lambda: len(page.agent.chats) == 2)
        page.evaluate("__sound(10500, .001)")
        page.agent.answer("Rain.")
        page.wait_for_function("document.querySelector('#log').textContent.includes('Rain')")
    elif how == "typed early":                                             # while the reply is still read aloud
        page.unroute("**/api/tts")
        page.route("**/api/tts", lambda r: page.agent.spoken.append(r))
        page.agent.answer("It is sunny.")
        _until(page, lambda: page.agent.spoken)
        page.fill("#ask", "And in Athens?")
        page.keyboard.press("Enter")
        _until(page, lambda: len(page.agent.chats) == 2)
        page.click("#snd")
        page.agent.answer("Rain.")
        page.wait_for_function("document.querySelector('#log').textContent.includes('Rain')")
    elif how == "mic twice":                                               # a conversation begun and ended by hand while Ghost works
        page.click("#mic")
        page.wait_for_timeout(100)
        page.click("#mic")
        page.wait_for_function(WAITS)
        page.click("#snd")
        page.agent.answer("Rain.")
        page.wait_for_function("document.querySelector('#log').textContent.includes('Rain')")
    elif how == "stop":
        _say(page, "Okay Ghost, stop.")
    elif how == "button":
        page.click("#go")
    elif how == "escape":
        page.agent.answer("It is sunny.")
        _until(page, lambda: page.evaluate("() => { __sound(32, .001); return %s; }" % OPEN))
        page.keyboard.press("Escape")
    else:
        page.agent.answer("It is sunny.")
        page.wait_for_function("!document.querySelector('#new').disabled")
        page.click("#new")
    if how in ("stop", "button"):                                          # the request ends, with what was written up to then
        page.agent.answer("It is")
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    for _ in range(10):
        page.evaluate("__sound(100, .001)")
        page.wait_for_timeout(30)
    assert not page.evaluate(OPEN) and page.evaluate(WAITS)


def _window(p):
    _until(p, lambda: p.evaluate("() => { __sound(32, .001); return %s; }" % OPEN))


def test_a_request_typed_in_the_window_closes_it(page):
    _asked(page)
    page.agent.answer("It is sunny.")
    _window(page)
    page.fill("#ask", "And in Athens?")
    page.keyboard.press("Enter")
    _until(page, lambda: len(page.agent.chats) == 2)
    assert page.evaluate(WAITS) and not page.evaluate(OPEN) and "istening" not in page.title()
    _say(page, "Dinner is ready, come down.")
    page.wait_for_timeout(150)
    assert not page.agent.inbox and page.text_content("#queue") == ""


@pytest.mark.parametrize("by, opens", [("voice", True), ("keys", False)])
def test_a_message_that_waited_opens_a_window_only_when_it_was_spoken(page, by, opens):
    _asked(page, False)
    page.agent.says = {"path": "queue"}
    if by == "voice":
        _say(page, "Okay Ghost, and in Athens?")
    else:
        page.fill("#ask", "And in Athens?")
        page.keyboard.press("Enter")
    _until(page, lambda: page.agent.inbox)
    page.agent.unread = ["And in Athens?"]
    page.agent.answer("It is sunny.")
    _until(page, lambda: len(page.agent.chats) == 2)
    page.agent.inbox = []
    page.agent.answer("Rain.")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Rain')")
    if opens:
        return _window(page)
    for _ in range(10):
        page.evaluate("__sound(100, .001)")
        page.wait_for_timeout(30)
    assert not page.evaluate(OPEN)


@pytest.mark.parametrize("how", ["cancelled by the agent", "failed"])
def test_a_request_that_did_not_finish_opens_no_window(page, how):
    _asked(page, False)
    if how == "failed":
        page.agent.held.fulfill(status=500, body="{}")
        page.wait_for_function("document.querySelector('#go').title === 'Send'")
    else:
        page.agent.says = {"path": "cancel"}
        _say(page, "Hey Ghost, never mind, cancel that request.")
        page.wait_for_function("document.querySelector('#log').textContent.includes('Stopped')")
    for _ in range(10):
        page.evaluate("__sound(100, .001)")
        page.wait_for_timeout(30)
    assert not page.evaluate(OPEN) and page.evaluate(WAITS)


def _reading(p, text="Once there was a lighthouse."):
    _wake_on(p)
    _say(p, "Hey Ghost, tell me a story.")
    _until(p, lambda: p.agent.chats)
    p.agent.answer(text)
    p.wait_for_function("document.querySelector('#go').title === 'Stop speaking'")
    p.wait_for_timeout(200)


@pytest.mark.parametrize("words", ["Stop.", "Ok, thanks.", "That's enough.", "There was a lighthouse, thanks.", "Thanks. Ghost.", "There was a lighthouse, stop."])
def test_the_reading_is_ended_without_the_phrase_and_nothing_is_sent(page, words):
    """Operator 12-22: words like "stop" and "ok, thanks" stop the reading but are not sent. 12-23: "stop still opens a window"; thanks does not."""
    _reading(page)
    _say(page, words)
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    for _ in range(8):
        page.evaluate("__sound(100, .001)")
        page.wait_for_timeout(30)
    assert len(page.agent.chats) == 1 and not page.agent.inbox and page.text_content("#queue") == ""
    if "thanks" in words.lower():
        assert page.evaluate(WAITS) and not page.evaluate(OPEN)
        return
    assert page.evaluate(OPEN)
    _say(page, "The one about the island.")
    _until(page, lambda: len(page.agent.chats) == 2)
    assert page.agent.chats[1]["messages"][-1]["content"] == "The one about the island."


def test_noise_and_the_replys_own_words_do_not_end_the_reading(page):
    _reading(page, "Thank you. Then she left the old house by the sea.")
    for heard in ("Hmm.", "Thank you.", ""):
        _say(page, heard)
    page.wait_for_timeout(100)
    assert page.get_attribute("#go", "title") == "Stop speaking" and len(page.agent.chats) == 1


def test_talking_over_the_reading_stops_it_and_ghost_listens_then(page):
    """Operator 12-22: "would clearly interrupting it, instead of a specific word, make this easier?" What was said over it is not sent."""
    _reading(page)
    _say(page, "No, wait, that is not what I meant.")
    _window(page)
    page.evaluate("__sound(10100, .001)")
    page.wait_for_function(WAITS)                                          # ten seconds: not the longer time after a text
    page.agent.stt.clear()
    _say(page, "Hey Ghost.")
    assert page.get_attribute("#go", "title") == "Send" and len(page.agent.chats) == 1 and page.text_content("#queue") == ""
    _say(page, "The one about the island.")
    _until(page, lambda: len(page.agent.chats) == 2)
    assert page.agent.chats[1]["messages"][-1]["content"] == "The one about the island."
    page.click("#snd")
    page.agent.answer("Here it is.")
    _window(page)


def test_a_misheard_stop_ends_the_reading_with_headphones_and_else_the_page_says_what_it_heard(page):
    _reading(page, "So the old boats came home, and then the keeper lit the lamp.")
    _say(page, "So.")                                                     # nothing is known about the sound yet
    page.wait_for_function("document.querySelector('#note').textContent.includes('Heard “So.” and read on')")
    page.evaluate("async () => { for (let i = 0; i < 80; i++) { __sound(32, .001); await new Promise((r) => setTimeout(r, 4)); } }")
    _say(page, "So.")
    page.wait_for_function("document.querySelector('#go').title === 'Send'", timeout=1500)
    page.evaluate("__sound(600, .001)")
    assert page.evaluate(OPEN) and len(page.agent.chats) == 1


def test_saying_a_word_of_the_reply_does_not_make_it_deaf(page):
    _reading(page, "Okay, once there was a lighthouse by the sea.")
    _say(page, "Okay.")
    _say(page, "Hey Ghost.")
    page.wait_for_function("document.querySelector('#go').title === 'Send'", timeout=1500)      # not because the clip came to its end


def test_a_window_that_could_not_open_does_not_open_later(page):
    _reading(page)
    page.evaluate("document.querySelector('#log .edit, #log [title*=Edit], #log [aria-label*=Edit]').click()")
    page.wait_for_timeout(100)
    _say(page, "Dinner is ready, come down.")
    page.wait_for_timeout(100)
    assert not page.evaluate(OPEN)
    page.keyboard.press("Escape")
    for _ in range(8):
        page.evaluate("__sound(100, .001)")
        page.wait_for_timeout(30)
    assert not page.evaluate(OPEN) and len(page.agent.chats) == 1


def test_the_voice_is_lowered_while_somebody_talks_over_it_and_comes_back(page):
    page.evaluate("() => { window.__gain = []; const P = AudioParam.prototype, s = P.setTargetAtTime; P.setTargetAtTime = function (v, ...a) { __gain.push(v); return s.call(this, v, ...a); }; }")
    _reading(page)
    page.evaluate("__sound(300, .1)")
    assert page.evaluate("__gain") == [.1]
    _say(page, "Hmm.")
    assert page.evaluate("__gain") == [.1, 1] and page.get_attribute("#go", "title") == "Stop speaking"


@pytest.mark.parametrize("question, answer", [("Shall I stop it?", "Stop it."), ("I can send it now if you like.", "Yes, thanks.")])
def test_an_answer_is_not_swallowed(page, question, answer):
    page.click("#snd")
    _start(page)
    _say(page, "What about the letter?")
    _until(page, lambda: page.agent.chats)
    page.agent.answer(question)
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    _say(page, answer)
    _until(page, lambda: len(page.agent.chats) == 2)


def test_thanks_in_the_window_closes_it_unless_ghost_asked_something(page):
    _asked(page)
    page.agent.answer("It is sunny.")
    _window(page)
    page.evaluate("__tones.length = 0")
    _say(page, "Okay, thanks.")
    page.wait_for_function(WAITS)
    assert len(page.agent.chats) == 1 and page.evaluate("__tones") == [660, 440]
    _say(page, "Hey Ghost, write to Elena.")
    _until(page, lambda: len(page.agent.chats) == 2)
    page.agent.answer("It is written. Shall I send it?")
    _window(page)
    _say(page, "Okay, thanks.")
    _until(page, lambda: len(page.agent.chats) == 3)


def test_thanks_while_ghost_works_is_not_sent_and_stops_nothing(page):
    _asked(page)
    _say(page, "Okay Ghost, thank you.")
    page.wait_for_timeout(200)
    assert not page.agent.inbox and page.get_attribute("#go", "title") == "Stop"
    page.agent.answer("It is sunny.")
    _window(page)
    page.wait_for_function("document.querySelector('#log').textContent.includes('It is sunny')")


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


@pytest.mark.parametrize("how", ["new", "switch"])
def test_a_request_said_before_a_new_chat_stays_out_of_it(page, how):
    held = []
    _wake_on(page)
    page.unroute("**/api/stt")
    page.route("**/api/stt", lambda r: held.append(r))
    page.evaluate("__sound(900, .1); __sound(400, .001)")
    _until(page, lambda: held)
    _elsewhere(page, how)
    held[0].fulfill(body=json.dumps({"text": "Hey Ghost, delete that.", "ended": True}), content_type="application/json")
    page.wait_for_timeout(150)
    page.evaluate("__sound(1000, .001)")
    _words_after(page, how, "another conversation")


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
        if f.suffix == ".bin":                  # the face's numbers (§5AC), not text
            continue
        for name, v in re.findall(r"([\w-]+\.js)\?v=([\d.]+)", f.read_text(encoding="utf8")):
            seen.setdefault(name, set()).add(v)
    assert {k: v for k, v in seen.items() if len(v) > 1} == {} and {"converse.js", "mic.js", "mic-worklet.js"} <= set(seen)
