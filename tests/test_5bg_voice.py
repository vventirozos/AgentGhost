"""Voice (2026-12-29, §5BG): what is said is never lost or sent in halves because the transcriber failed, the voice does
not leave a hole in a reply, a failure is heard, and a recording that was cut says so. The listening rules under node, the
real page in Chromium, the server's Python with fakes. Nothing here uses a microphone, a loudspeaker or another host."""
import asyncio
import io
import json
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from interface import voice

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dash_converse import (  # noqa: E402,F401
    OPEN, RECORDER, SHORT, STREAM, TONES, WAITS, WAKE, _asked, _elsewhere, _page, _reading, _say, _start, _until, _wake_on, _words_after, browser, node, page)
from test_interface_dash_sessions import STATIC  # noqa: E402
from test_ghost_ai_voice import run as app  # noqa: E402
from test_ghost_ai_voice import WAKE as APP_WAKE  # noqa: E402

FELL = [440, 349, 262]


# ── the listening rules ────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("seed", [1, 2])
def test_no_word_is_lost_doubled_or_cut_off_however_the_transcriber_behaves(seed):
    """Fails where one failed call drops what was said so far: the rest went out alone ("but only the ones from March.").
    Talks of 5 to 225 words with pauses, slow answers, single failures, outages, the button and the phrase."""
    done = subprocess.run(["node", str(Path(__file__).with_name("voice_fuzz.mjs")), str(STATIC / "dash" / "converse.js"), "90", str(seed)],
                          capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stderr[-1500:]
    got = json.loads(done.stdout)
    assert got["N"] == 90 and got["bad"] == 0, json.dumps(got["some"], indent=1)


def test_a_pause_that_failed_is_asked_about_at_the_next_one():
    """Fails where the first half is thrown away while somebody talks on."""
    out = node("failing = 1; await talk(900); await quiet(330); await talk(900); await quiet(900);")
    assert out["log"] == ["speech", "words:hello there."] and out["asked"][1] > 1800


CLOCK = "const later = async (ms) => { for (let t = 0; t < ms; t += 100) { clock += 100; c.tick(.1); await tick(); await tick(); } }; "


def test_what_was_put_aside_is_sent_when_the_transcriber_is_back_also_after_the_microphone_closed():
    """Fails where the last words before the button was pressed die with one failed call."""
    out = node(CLOCK + "failing = 3; await talk(900); c.close(true); await tick(); await later(12000);")
    assert [x for x in out["log"] if x != "kept:down"] == ["speech", "closed:owner", "kept:down!", "words:hello there."]


def test_an_outage_is_told_once_and_the_next_one_again():
    """Fails where every failed try brings a note, or where only the first outage of a day does."""
    out = node(CLOCK + "failing = 9; await talk(900); await quiet(2500); c.close(true); await later(60000); await c.open(); await quiet(400); failing = 3; await talk(900); await quiet(2500);")
    assert [x for x in out["log"] if x.startswith(("kept:down!", "words"))] == ["kept:down!", "words:hello there.", "kept:down!"]


def test_escape_gives_up_what_waits():
    """Fails where words the owner took back are sent minutes later."""
    out = node(CLOCK + "failing = 3; await talk(900); await quiet(2500); c.close(); c.forget(); await later(20000);")
    assert not [x for x in out["log"] if x.startswith("words")]


def test_after_ten_minutes_it_is_given_up_and_said():
    """Fails where a sentence goes to the agent hours later, or vanishes without a word."""
    out = node(CLOCK + "failing = 1e9; await talk(900); await quiet(2500); c.close(true); await later(620000); failing = 0; await later(60000);")
    assert [x for x in out["log"] if x.startswith(("error", "words", "tray"))] == ["error:down"]


OUT = ("words", "tray", "error")


def _out(log):
    return [x for x in log if x.startswith(OUT)]


@pytest.mark.parametrize("sleep, want", [(60, "words:"), (150, "tray:"), (3 * 3600, "error:")])
@pytest.mark.parametrize("step", ["asleep", "hidden"])
def test_age_is_time_and_not_the_steps_of_a_clock(step, sleep, want):
    """Fails where a sleeping laptop (no steps) or a hidden page (one a minute) makes ten minutes of nine hours."""
    nap = f"clock += {sleep * 1000};" if step == "asleep" else f"for (let s = 0; s < {sleep}; s += 60) {{ clock += 60000; c.tick(1); await tick(); await tick(); }}"
    out = node(CLOCK + "failing = 3; await talk(900); await quiet(2500); c.close(true); failing = %s; %s failing = 0; await later(20000);" % (99 if step == "hidden" and sleep > 60 else 0, nap))
    assert len(_out(out["log"])) == 1 and _out(out["log"])[0].startswith(want), out["log"]


def test_the_computer_sleeps_in_the_middle_of_a_sentence():
    """Fails where the half said before the lid was closed is sent, hours later, with the first words after it."""
    out = node(CLOCK + "answers = [{text: 'And today.', ended: true}]; await talk(900); clock += 3600e3; await quiet(200); await talk(900); await quiet(1500); await later(3000);")
    assert "words:And today." in out["log"] and len([x for x in out["log"] if x.startswith("words")]) == 1
    assert max(out["asked"]) < 1900


def test_a_sound_after_a_short_sleep_does_not_make_the_sentence_younger():
    """Fails where the lid is closed for 119 seconds in a sentence, and a quiet sound afterwards starts its two minutes again."""
    out = node(CLOCK + "failing = 3; await talk(900); clock += 119000; await sound(64, .1); await quiet(6000); await later(20000);")
    assert _out(out["log"]) == ["tray:hello there."], out["log"]
    out = node(CLOCK + "answers = [{ text: 'One.', ended: true }, { text: 'Two.', ended: true }]; await talk(900); clock += 30000; await talk(900); await quiet(2500);")
    assert _out(out["log"]) == ["words:One.", "words:Two."], "a short sleep: both are sent, apart"


def test_a_short_sound_before_the_sleep_leaves_nothing_paused():
    """Fails where the reply was paused for a sound that the sleep cut off, and nobody says that it was nothing."""
    out = node(CLOCK + "await sound(224, .1); clock += 3600e3; await quiet(1500);", {"minVoicedMs": 280})
    assert out["log"] == ["speech", "nothing"]


@pytest.mark.parametrize("failing, first, want", [
    (3, "Delete the old backups.", ["words:Stop."]),                                   # it failed: the two stay two, and "stop" stops the first
    (0, "Delete the old backups.", ["words:Delete the old backups.", "words:Stop."]),  # no failure: the first was sent long before
])
def test_what_is_said_two_seconds_after_a_failure_is_the_next_message(failing, first, want):
    """Fails where a failure keeps the first sentence open, so that "Stop." becomes its last word."""
    out = node(CLOCK + "failing = %d; lag = 250; answers = { length: 1, shift: () => ({ text: asked.at(-1) > 3800 ? 'Delete the old backups. Stop.' : asked.at(-1) > 1700 ? %s : 'Stop.', ended: true }) };"
               "await talk(1500); await quiet(2000); await talk(400); await quiet(2500); await later(20000);" % (failing, json.dumps(first)))
    assert _out(out["log"]) == want, (out["log"], out["asked"])


def test_the_failed_sentence_keeps_its_own_age_and_a_slow_answer_is_no_failure():
    """Fails where the next words make the failed sentence younger, or where a slow answer alone cuts one message in two."""
    talk = "await talk(1500); await quiet(2000); await talk(400); await quiet(2500); await later(20000);"
    out = node(CLOCK + "failing = 3; lag = 250; " + talk)
    ages = [i["at"] - 1e12 for i in out["infos"]]
    assert len(ages) == 2 and ages[0] < 2000 < 3500 < ages[1], ages
    out = node(CLOCK + "pending = {}; await talk(1500); await quiet(2000); const slow = pending; pending = null; await talk(400); slow.y({ text: 'x' }); await quiet(2500); await later(3000);")
    assert len(_out(out["log"])) == 1 and len(out["infos"]) == 1


def test_an_answer_that_comes_after_two_minutes_is_not_sent():
    """Fails where the age is looked at only before the question: the computer slept while it was asked."""
    out = node(CLOCK + "pending = {}; await talk(900); c.close(true); await tick(); clock += 150000; pending.y({ text: 'Delete it.' }); await tick(); await tick(); await later(500);")
    assert _out(out["log"]) == ["tray:Delete it."]


def test_stop_said_after_a_kept_sentence_stops_it():
    """Fails where the two are joined, or the first goes out before the second is written down."""
    out = node(CLOCK + "failing = 9; await talk(900); await quiet(2500); await talk(400); await quiet(2500); c.close(true); answers = { length: 1, shift: () => ({ text: asked.at(-1) > 2700 ? 'Delete the old backups.' : 'Stop.' }) }; failing = 0; await later(20000);")
    assert _out(out["log"]) == ["words:Stop."], out["log"]


@pytest.mark.parametrize("when", ["waiting", "asked"])
def test_what_is_given_up_stays_given_up(when):
    """Fails where the answer to a question that was already on its way is sent after Esc."""
    ask = "pending = {}; await later(1200); c.forget(); pending.y({ text: 'Delete it.' });" if when == "asked" else "c.forget();"
    out = node(CLOCK + "failing = 3; await talk(900); await quiet(2500); c.close(true); " + ask + " pending = null; await later(60000);")
    assert _out(out["log"]) == [] and out["log"].count("kept:down!") == 1


def test_nothing_is_asked_or_sent_while_somebody_talks():
    """Fails where an old sentence goes to the agent in the middle of the next one, which may be "stop"."""
    out = node(CLOCK + "failing = 3; await talk(900); await quiet(2500); const n = asked.length, m = log.length; await talk(20000); log.push(asked.length - n, log.slice(m).filter((x) => String(x).startsWith('words')).length); await quiet(3000);")
    assert out["log"][-4:][0] != "words" and [x for x in out["log"] if isinstance(x, int)] == [0, 0]
    assert len(_out([x for x in out["log"] if isinstance(x, str)])) == 2


def test_the_words_for_the_question_box_are_no_part_of_a_request():
    """Fails where a dictation that failed is put before the next thing said to Ghost."""
    down = "const real = host.hear; let failing = 0; host.hear = (w) => failing-- > 0 ? Promise.reject(new Error('Voice is busy.')) : real(w); "
    out = app(down + "H.dictating = true; V.talk(); await quiet(400); failing = 4; await say('Buy milk.'); await quiet(1500); V.drop(); H.dictating = false; V.talk(); await quiet(400); await say('What time is it?'); await quiet(1500);")
    # (which of the two texts the fake gives to which sound does not matter)
    assert len([x for x in out["log"] if x.startswith(("send:", "add:"))]) == 1 == len([x for x in out["log"] if x.startswith("note:For the question box")]), out["log"]
    assert not [x for x in out["log"] if "milk" in x and "time" in x]


def test_the_mac_app_goes_on_reading_and_takes_its_note_back():
    """Fails where the app stays paused after a sleep in a sentence, or says "Ghost keeps it" about words that were dropped."""
    down = "const real = host.hear; let failing = 0; host.hear = (w) => failing-- > 0 ? Promise.reject(new Error('Voice is busy.')) : real(w); host.pause = (v) => log.push(v ? 'pause' : 'go'); "
    out = app(down + "V.talk(); await quiet(400); await sound(900, .1); clock += 3600e3; await quiet(64);")
    assert [x for x in out["log"] if x in ("pause", "go")] == ["pause", "go"], out["log"]
    for how in ("V.talk();", "V.forget();", "V.drop(true);"):
        out = app(down + "V.talk(); await quiet(400); failing = 99; await sound(900, .1); await quiet(3000); " + how)
        assert [x for x in out["log"] if x.startswith("note")][-1] == "note:What you said was dropped.", how


def test_the_mac_app_drops_and_ages_too():
    """Fails where a new conversation, Esc or the bar's button leaves the old words in the app, or a late "stop" cancels a newer request."""
    down = "const real = host.hear; let failing = 0; host.hear = (w) => failing-- > 0 ? Promise.reject(new Error('Voice is busy.')) : real(w); const later = async (ms) => { for (let t = 0; t < ms; t += 100) { clock += 100; V.tick(.1); await tick(); } }; "
    lost = down + "V.talk(); await quiet(400); failing = 3; answers.push({ text: 'TEXT' }); await sound(900, .1); await quiet(2600); V.drop(); "
    sent = lambda out: [x for x in out["log"] if x.startswith(("send", "add"))]  # noqa: E731
    assert sent(app(lost + "await later(5000);")) == ["send:TEXT"]
    for how in ("V.forget();", "V.drop(true);", "V.talk(); await tick(); V.talk();"):
        assert sent(app(lost + how + " await later(60000);")) == [], how
    out = app(lost + "clock += 180000; await later(1000);")
    assert sent(out) == [] and [x for x in out["log"] if "TEXT" in x or "could not be written down: " in x], "there is no tray: it is said"
    out = app(lost.replace("TEXT", "Stop.") + "H.working = true; H.began = clock; await later(5000);")
    assert "cancel" not in out["log"] and "hush" not in out["log"]
    out = app(lost.replace("TEXT", "Stop.") + "H.working = true; H.began = 1; await later(5000);")
    assert "cancel" in out["log"], "it is for the request that ran when it was said"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_nothing_late_dropped_doubled_or_lost_however_the_clock_jumps(seed):
    """Fails where a sentence is sent more than two minutes after it was said, after Esc or Stop, twice, out of order, or disappears unsaid.
    Random talks with outages, sleep, a hidden page, and Esc, Stop, "Stop." and the closing button at any moment."""
    done = subprocess.run(["node", str(Path(__file__).with_name("voice_fuzz.mjs")), str(STATIC / "dash" / "converse.js"), "80", str(seed), "jumps"],
                          capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stderr[-1500:]
    got = json.loads(done.stdout)
    assert got["bad"] == 0, json.dumps(got["some"], indent=1)
    assert got["count"]["sent"] > 300 and got["count"]["tray"] and got["count"]["dropped"] and got["count"]["lost"], got["count"]


def test_two_sentences_are_two_messages():
    """Fails where a sentence kept from before is joined to the next one: "Delete the old backups. Stop." is no stop."""
    script = CLOCK + "failing = 3; await talk(900); await quiet(2500); c.close(true); await c.open(); await quiet(400); await talk(600); await quiet(900); await later(3000);"
    out = node(script)
    assert [x for x in out["log"] if x.startswith("words")] == ["words:hello there."] * 2
    import test_dash_converse as T
    assert "return ++tag;" in T.HARNESS
    was, T.HARNESS = T.HARNESS, T.HARNESS.replace("return ++tag;", "return { room: ++tag };")
    try:
        out = node(script)
    finally:
        T.HARNESS = was
    assert [x for x in out["log"] if x.startswith("words")] == ["words:hello there."] * 2


def test_the_phrase_survives_two_failures():
    """Fails where "Hey Ghost, …" is ignored because the service was busy at that moment."""
    out = node("failing = 2; answers = [{text: 'Hey Ghost, what time is it?', ended: true}]; await talk(900); await quiet(4000);", WAKE)
    assert "words:What time is it?" in out["log"]


def test_three_unheard_tries_in_a_row_are_told_once_per_outage():
    """Fails where "Hey Ghost" gets silence for an hour, or a note at every sound in the room."""
    out = node("failing = 1e9; for (let i = 0; i < 8; i++) { await talk(700); await quiet(3500); } failing = 0; await talk(700); await quiet(1500);"
               "failing = 1e9; for (let i = 0; i < 2; i++) { await talk(700); await quiet(3500); } log.push('|'); await talk(700); await quiet(3500);", WAKE)
    assert [x for x in out["log"] if x in ("unheard", "|")] == ["unheard", "|", "unheard"]


def test_talk_without_a_pause_is_cut_between_words():
    """Fails where the stretch at the limit ends in the middle of a word: it is written down twice, half each time."""
    out = node("await sound(1500, .1); await sound(64, .002); await sound(600, .1); await sound(1000, .1);", {"maxMs": 2600, "minVoicedMs": 50})
    assert out["asked"] and 1500 < out["asked"][0] < 2150, out["asked"]


# "Mm." is a sound, "yes" is an answer
@pytest.mark.parametrize("text, sent", [("Mm.", False), ("Uh, hm.", False), ("Mhm.", False), ("Mm-hmm.", False), ("Yes.", True), ("Yeah.", True), ("No.", True),
                                        ("Ok.", True), ("Stop.", True), ("Um, wait.", True), ("I.", True)])
def test_a_sound_alone_is_not_sent_and_a_word_always_is(text, sent):
    """Fails where a cough goes to the agent as "Mm.", or where a short answer is taken for one."""
    out = node("answers = [{text: %s, ended: true}]; await talk(700); await quiet(1200);" % json.dumps(text))
    assert ("words:" + text in out["log"]) is sent and ("nothing" in out["log"]) is not sent


def test_the_mac_app_keeps_and_tells_too():
    """Fails where the app's side of the rules drops the sentence, or sends words for the question box to the agent."""
    down = "const real = host.hear; let failing = 0; host.hear = (w) => failing-- > 0 ? Promise.reject(new Error('Voice is busy.')) : real(w); host.fell = () => log.push('fell'); "
    out = app(down + "V.talk(); await quiet(400); failing = 3; await say('First half,'); await quiet(2500); await say('The whole of it.');")
    assert [x for x in out["log"] if x.startswith(("send", "note"))] == [
        "note:That could not be written down yet: Voice is busy. Ghost keeps it and sends it when it can.", "send:First half,"] and out["log"][-1] == "add:The whole of it.", out["log"]
    out = app(down + APP_WAKE + "failing = 99; for (let i = 0; i < 4; i++) { await say('Hey Ghost.'); await quiet(2500); }")
    assert [x for x in out["log"] if x == "fell"] == ["fell"] and len([x for x in out["log"] if "does not work now" in x]) == 1
    box = down + "H.dictating = true; V.talk(); await quiet(400); failing = 4; await say('Buy milk.'); await quiet(1500); V.drop(END); H.dictating = false; for (let i = 0; i < 80; i++) { clock += 100; V.tick(.1); await tick(); }"
    out = app(box.replace("END", ""))
    assert "send:Buy milk." not in out["log"] and "note:For the question box, heard late: “Buy milk.”" in out["log"], out["log"]
    out = app(box.replace("END", "true"))
    assert not [x for x in out["log"] if "Buy milk" in x], "Esc gives it up"


# ── the page ───────────────────────────────────────────────────────────────────────────────────────────────
def _down(p, times, answer):
    """The transcriber fails `times` times, then writes `answer`."""
    left = [times]

    def stt(r):
        p.agent.heard.append(r.request.post_data_buffer)
        if left[0] > 0:
            left[0] -= 1
            return r.fulfill(status=502, body='{"error":"Speech server returned HTTP 500"}', content_type="application/json")
        r.fulfill(body=json.dumps({"text": answer, "ended": True}), content_type="application/json")
    p.route("**/api/stt", stt)


def _sent(p):
    return [c["messages"][-1]["content"] for c in p.agent.chats]


def test_the_page_keeps_a_sentence_the_service_lost_and_sends_it_later(page):
    """Fails where the owner reads "could not be written down" and has to say it again."""
    _down(page, 3, "Show me the orders.")
    _start(page)
    page.evaluate("__sound(900, .1)")
    for _ in range(12):
        page.evaluate("__sound(320, .001)")
        page.wait_for_timeout(40)
    page.wait_for_function("document.querySelector('#note').textContent.includes('Ghost keeps it')")
    assert page.agent.chats == []
    _until(page, lambda: page.agent.chats, 300)
    assert _sent(page) == ["Show me the orders."]


def _clip(p, fails):
    asked = []

    def tts(r):
        text = json.loads(r.request.post_data)["text"]
        asked.append(text)
        if fails(text, asked.count(text)):
            return r.fulfill(status=500, body='{"error":"no"}', content_type="application/json")
        p.agent.spoken.append(text)
        r.fulfill(body=SHORT, content_type="audio/wav")
    p.unroute("**/api/tts")
    p.route("**/api/tts", tts)
    return asked


@pytest.mark.parametrize("fails, read", [(1, [1, 2, 3, 4, 5]), (9, [1])])
def test_a_clip_that_fails_leaves_no_hole_in_the_reading(page, fails, read):
    """Fails where step 2 of 5 is missing and 3 to 5 are read as if nothing were."""
    _clip(page, lambda text, nth: "Step 2" in text and nth <= fails)
    page.evaluate(STREAM)
    page.fill("#ask", "Tell me.")
    page.press("#ask", "Enter")
    page.wait_for_function("window.__chats === 1")
    for i in range(1, 6):
        page.evaluate("t => __write(t)", f"Step {i} is this one here.\n\n")
        page.wait_for_timeout(200)
    page.wait_for_timeout(900)
    page.evaluate("__end()")
    page.wait_for_timeout(400)
    assert page.agent.spoken == [f"Step {i} is this one here." for i in read]
    assert ("the rest is not read" in page.text_content("#note")) is (fails > 1)


def test_the_answer_to_how_is_it_going_is_read_aloud(page):
    """Fails where a question asked by voice is answered in writing only."""
    _start(page)
    _say(page, "Check the disks.")
    _until(page, lambda: page.agent.chats)
    page.agent.says = {"path": "status", "reply": "Still checking the second disk."}
    _say(page, "How is it going?")
    _until(page, lambda: page.agent.spoken == ["Still checking the second disk."])


@pytest.mark.parametrize("how, sound", [("voice", True), ("voice", False), ("typed", True)])
def test_a_spoken_request_that_fails_is_heard(page, how, sound):
    """Fails where Ghost goes silent and nobody in the room knows why; a typed one, or a silent page, makes no sound."""
    page.evaluate(TONES)
    if not sound:
        page.click("#snd")
    if how == "voice":
        _start(page)
        _say(page, "Check the disks.")
    else:
        page.fill("#ask", "Check the disks.")
        page.press("#ask", "Enter")
    _until(page, lambda: page.agent.chats)
    page.agent.held.fulfill(status=502, body='{"error":"agent down"}', content_type="application/json")
    page.wait_for_function("document.querySelector('#log').textContent.includes('agent down')")
    page.wait_for_timeout(100)
    assert page.evaluate("__tones") == (FELL if how == "voice" and sound else [])


def test_an_answer_that_came_makes_no_sound_of_failure(page):
    """Fails where every reply ends with the tone."""
    page.evaluate(TONES)
    _start(page)
    _say(page, "Check the disks.")
    _until(page, lambda: page.agent.chats)
    page.agent.answer("All good.")
    _until(page, lambda: page.agent.spoken == ["All good."])
    assert not set(FELL[1:]) & set(page.evaluate("__tones"))


CUT = STREAM.replace("window.__end =", "window.__cut = () => c.close(); window.__end =")


def _again(p, pieces, done=True):
    """What the web server kept, for the page that lost its connection."""
    body = "".join("data: " + json.dumps(x if isinstance(x, dict) else {"choices": [{"delta": {"content": x}}]}) + "\n\n" for x in pieces) + ("data: [DONE]\n\n" if done else "")

    def r(route):
        if "/state" in route.request.url:
            return route.fulfill(body='{"exists":true,"done":false}', content_type="application/json")
        route.fulfill(body=body, content_type="text/event-stream")
    p.route("**/api/chat/task/**", r)
    p.route("**/api/chat/resume/**", r)


STEP = {"choices": [], "ghost": {"progress": {"seq": 1, "tools": {"execute": 1}, "label": "Running", "running": True}}}


def _dropped(p):
    _clip(p, lambda *_: False)
    p.evaluate(CUT)
    _start(p)
    _say(p, "Tell me.")
    p.wait_for_function("window.__chats === 1")
    p.evaluate("t => __write(t)", "First sentence here. Second sentence is begun ")
    _until(p, lambda: p.agent.spoken)


def test_after_a_lost_connection_the_reading_goes_on_where_it_was(page):
    """Fails where the voice stops at sentence one for good, or starts again from the top."""
    _dropped(page)
    _again(page, [STEP, "First sent", "ence here. Second sentence is be", "gun and ended. Third one is the result: 42."])
    page.evaluate("__cut()")
    _until(page, lambda: "42" in " ".join(page.agent.spoken), 300)
    assert " ".join(page.agent.spoken) == "First sentence here. Second sentence is begun and ended. Third one is the result: 42."


def test_a_second_loss_while_it_catches_up_keeps_the_first_place(page):
    """Fails where the place is taken anew in the middle of the repeated text: sentence one is read twice, or the rest never."""
    _dropped(page)
    n = []

    def r(route):
        if "/state" in route.request.url:
            return route.fulfill(body='{"exists":true,"done":false}', content_type="application/json")
        n.append(1)
        text = "First sen" if len(n) == 1 else "First sentence here. Second sentence is begun and ended. Third one is the result: 42."
        route.fulfill(body="data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n" + ("" if len(n) == 1 else "data: [DONE]\n\n"), content_type="text/event-stream")
    page.route("**/api/chat/task/**", r)
    page.route("**/api/chat/resume/**", r)
    page.evaluate("__cut()")
    _until(page, lambda: "42" in " ".join(page.agent.spoken), 500)
    assert len(n) == 2 and " ".join(page.agent.spoken) == "First sentence here. Second sentence is begun and ended. Third one is the result: 42."


def test_after_a_lost_connection_a_reading_that_was_ended_stays_ended(page):
    """Fails where Esc, and then a short loss of the line, brings the voice back."""
    _dropped(page)
    page.keyboard.press("Escape")
    n = len(page.agent.spoken)
    _again(page, ["First sentence here. Second sentence is begun and ended. Third one is the result: 42."])
    page.evaluate("__cut()")
    page.wait_for_function("document.querySelector('#log').textContent.includes('42')")
    page.wait_for_timeout(400)
    assert len(page.agent.spoken) == n


@pytest.mark.parametrize("how", ["escape", "words"])
def test_an_interruption_while_the_stream_catches_up_ends_the_reading_for_good(page, how):
    """Fails where the voice comes back a second after Esc or a word, because the old place was put back as it was."""
    _dropped(page)
    _again(page, [])
    page.evaluate("""() => { const real = window.fetch, enc = new TextEncoder();
      window.fetch = (u, o) => !/resume/.test(String(u)) ? real(u, o) : Promise.resolve(new Response(new ReadableStream({start(c) {
        window.__write = (t) => c.enqueue(enc.encode('data: ' + JSON.stringify({choices: [{delta: {content: t}}]}) + '\\n\\n')); window.__again = true; }}),
        {headers: {'content-type': 'text/event-stream'}})); }""")
    page.evaluate("__cut()")
    page.wait_for_function("window.__again")
    page.evaluate("__write('First sentence here. ')")
    page.wait_for_timeout(150)
    if how == "escape":
        page.keyboard.press("Escape")
    else:
        _say(page, "Make it shorter.")
        _until(page, lambda: page.agent.inbox)
    n = len(page.agent.spoken)
    page.evaluate("__write('Second sentence is begun and ended. Third one is the result: 42. And more of it. ')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('42')")
    page.wait_for_timeout(500)
    assert len(page.agent.spoken) == n


def test_after_a_lost_connection_another_text_is_not_read_into_the_old_one(page):
    """Fails where the voice joins the first half of one answer to the second half of another."""
    _dropped(page)
    n = len(page.agent.spoken)
    _again(page, ["Something else came back. It has other words, and the number 42."])
    page.evaluate("__cut()")
    page.wait_for_function("document.querySelector('#log').textContent.includes('42')")
    page.wait_for_timeout(400)
    assert len(page.agent.spoken) == n


def test_hey_ghost_with_the_service_down_is_told_once(page):
    """Fails where the owner calls into the room and nothing answers, not even a sign."""
    page.evaluate(TONES)
    _down(page, 10 ** 6, "")
    _wake_on(page)
    page.evaluate("window.__tones.length = 0")
    for _ in range(5):
        page.evaluate("__sound(900, .1)")
        for _ in range(14):
            page.evaluate("__sound(320, .001)")
            page.wait_for_timeout(15)
    assert "“Hey Ghost” does not work now" in page.text_content("#note")
    assert page.evaluate("__tones") == FELL


def _hold(p):
    p.hover("#mic")
    p.mouse.down()
    p.wait_for_function("document.querySelector('#note').textContent.includes('Let go to send')")
    p.mouse.up()


def test_a_held_recording_survives_one_failure(page):
    """Fails where a five-minute message is gone after one bad moment."""
    page.evaluate(RECORDER)
    _down(page, 1, "Buy milk.")
    _hold(page)
    _until(page, lambda: page.agent.chats, 200)
    assert _sent(page) == ["Buy milk."]


JUMP = "() => { const real = Date.now.bind(Date); window.__jump = 0; Date.now = () => real() + window.__jump; }"


def _note(p, text):
    p.wait_for_function("t => document.querySelector('#note').textContent.includes(t)", arg=text)


def _hang(p):
    """The transcriber takes its time: the answers are given by the test."""
    held = []
    p.unroute("**/api/stt")
    p.route("**/api/stt", lambda r: held.append(r))
    return held


def _give(r, text):
    r.fulfill(body=json.dumps({"text": text, "ended": True}), content_type="application/json")


def _lost(p, text="Delete the old backups.", times=3):
    """The last words before the button closed the conversation, while the transcriber fails `times` times."""
    _down(p, times, text)
    _start(p)
    p.evaluate("__sound(900, .1)")
    p.click("#mic")
    p.wait_for_function("!window.__mic.open")
    _note(p, "Ghost keeps it")


def _kept(p):
    """A sentence that failed, in a conversation that is still open."""
    _down(p, 99, "")
    _start(p)
    p.evaluate("__sound(900, .1)")
    for _ in range(12):
        p.evaluate("__sound(320, .001)")
        p.wait_for_timeout(40)
    _note(p, "Ghost keeps it")


@pytest.mark.parametrize("how", ["#mic", "#new", "Escape"])
def test_the_note_that_it_is_kept_goes_with_the_words(page, how):
    """Fails where "Ghost keeps it and sends it when it can" stands there after the owner dropped the words."""
    _kept(page)
    page.keyboard.press(how) if how == "Escape" else page.click(how)
    page.wait_for_function("!document.querySelector('#note').textContent.includes('Ghost keeps it')", timeout=2000)


@pytest.mark.parametrize("minutes", [3, 180])
def test_the_voice_goes_on_after_a_sleep_in_the_middle_of_a_sentence(page, minutes):
    """Fails where the reply was paused for a sentence that is too old now, and stays silent."""
    page.evaluate(JUMP)
    _start(page)
    page.evaluate("__audio.length = 0; __sound(900, .1)")
    assert page.evaluate("__audio") == ["pause"]
    page.evaluate("ms => { window.__jump = ms; }", minutes * 60000)
    page.agent.stt.append({"text": "Delete it.", "ended": True})
    page.evaluate("__sound(64, .001)")
    page.wait_for_function("__audio.at(-1) === 'go'", timeout=3000)
    assert page.agent.chats == []


def test_an_old_sentence_that_is_given_up_does_not_start_the_voice_under_a_speaker(page):
    """Fails where the reply goes on while somebody talks over it, because of something said ten minutes ago."""
    page.evaluate(JUMP)
    _kept(page)
    page.evaluate("__audio.length = 0; __sound(600, .1)")
    page.evaluate("for (let i = 0; i < 80; i++) { window.__jump += 9000; __sound(32, .1); }")
    page.wait_for_timeout(600)
    assert "go" not in page.evaluate("__audio")


def test_a_held_recording_that_failed_goes_out_by_itself(page):
    """Fails where it is lost, or waits for a press nobody makes; and where it keeps a conversation from being opened."""
    page.evaluate(RECORDER)
    _down(page, 3, "Buy milk.")
    _hold(page)
    _note(page, "Ghost keeps it")
    page.click("#mic")
    page.wait_for_function("window.__mic?.open")
    _until(page, lambda: page.agent.chats, 500)
    assert _sent(page) == ["Buy milk."]


@pytest.mark.parametrize("how", ["new", "switch"])
def test_a_held_recording_of_another_conversation_is_not_sent_into_this_one(page, how):
    """Fails where it lands in the chat that is open now."""
    page.evaluate(RECORDER)
    _down(page, 3, "Buy milk.")
    _hold(page)
    _note(page, "Ghost keeps it")
    _elsewhere(page, how)
    if how == "new":
        page.wait_for_timeout(5000)
    _words_after(page, how, "Buy milk.")


@pytest.mark.parametrize("minutes", [3, 180])
@pytest.mark.parametrize("by", ["talk", "button"])
def test_what_was_said_before_the_computer_slept_is_not_sent(page, by, minutes):
    """Fails where "delete the old backups" runs hours after it was said: the page counted its own steps, and there were none."""
    page.evaluate(JUMP)
    if by == "talk":
        _lost(page)
    else:
        page.evaluate(RECORDER)
        _down(page, 3, "Delete the old backups.")
        _hold(page)
        _note(page, "Ghost keeps it")
    page.evaluate("ms => { window.__jump = ms; }", minutes * 60000)
    if minutes == 3:
        page.wait_for_function("document.querySelector('#queue').textContent.includes('some minutes ago')")
    else:
        _note(page, "could not be written down")
        page.wait_for_timeout(1000)
        assert page.text_content("#queue") == ""
    assert page.agent.chats == []


@pytest.mark.parametrize("by", ["talk", "button"])
@pytest.mark.parametrize("how", ["escape", "new"])
def test_what_is_taken_back_is_not_sent_also_with_its_answer_on_the_way(page, by, how):
    """Fails where Esc drops only what an open conversation holds: after the button closed it, nothing looked at the list."""
    if by == "talk":
        _lost(page, times=99)
    else:
        page.evaluate(RECORDER)
        _down(page, 99, "")
        _hold(page)
        _note(page, "Ghost keeps it")
    held = _hang(page)
    _until(page, lambda: held, 400)
    if how == "escape":
        page.keyboard.press("Escape")
        _note(page, "What you said was dropped.")
    else:
        page.click("#new")
    _give(held[0], "Delete the old backups.")
    page.wait_for_timeout(1500)
    assert page.agent.chats == [] and page.text_content("#queue") == "" and len(held) == 1


def test_the_stop_button_drops_what_waits(page):
    """Fails where the request ends and the sentence kept before it goes out as the next one."""
    _lost(page, times=99)
    page.fill("#ask", "Plan a trip.")
    page.press("#ask", "Enter")
    _until(page, lambda: page.agent.chats)
    held = _hang(page)
    _until(page, lambda: held, 1000)
    page.click("#go")
    _give(held[0], "Delete the old backups.")
    page.wait_for_timeout(2500)
    assert _sent(page) == ["Plan a trip."] and page.agent.inbox == [] and page.text_content("#queue") == ""


def test_the_button_that_closes_the_conversation_drops_what_waited(page):
    """Fails where a sentence that waits since before goes out after the owner closed the microphone."""
    _down(page, 99, "")
    _start(page)
    page.evaluate("__sound(900, .1)")
    for _ in range(12):
        page.evaluate("__sound(320, .001)")
        page.wait_for_timeout(40)
    _note(page, "Ghost keeps it")
    held = _hang(page)
    _until(page, lambda: held, 1000)
    page.click("#mic")
    _give(held[0], "Delete the old backups.")
    page.wait_for_timeout(1000)
    assert page.agent.chats == [] and page.text_content("#queue") == ""


@pytest.mark.parametrize("text, after", [("Stop.", True), ("Stop.", False), ("Thanks.", True)])
def test_a_late_stop_does_not_end_what_was_asked_after_it(page, text, after):
    """Fails where "Stop." waits for the transcriber and then cancels a request that did not exist when it was said."""
    cancels = []
    page.on("request", lambda r: cancels.append(r.url) if "cancel" in r.url else None)
    page.evaluate(STREAM)

    def ask():
        page.fill("#ask", "Plan a trip.")
        page.press("#ask", "Enter")
        page.wait_for_function("window.__chats === 1")
    if not after:
        ask()
        page.wait_for_timeout(300)
    _lost(page, times=99)
    if after:
        ask()
    held = _hang(page)
    _until(page, lambda: held, 1000)
    _give(held[0], text)
    page.wait_for_timeout(1000)
    assert bool(cancels) is not after and page.agent.inbox == []


@pytest.mark.parametrize("escape", [True, False])
def test_the_tone_of_a_failure_waits_for_the_end_of_the_voice(page, escape):
    """Fails where it plays over the sentence that is still read."""
    page.evaluate(TONES)
    page.evaluate(STREAM.replace("window.__end =", "window.__break = () => { c.enqueue(enc.encode('data: {\"error\": {\"message\": \"agent down\"}}\\n\\n')); window.__end(); }; window.__end ="))
    _start(page)
    _say(page, "Tell me.")
    page.wait_for_function("window.__chats === 1")
    page.evaluate("t => __write(t)", "The first sentence is here. ")
    page.wait_for_function("document.querySelector('#go').title.startsWith('Stop')")
    _until(page, lambda: page.agent.spoken)
    page.wait_for_timeout(300)
    page.evaluate("__break()")
    page.wait_for_function("document.querySelector('#log').textContent.includes('agent down')")
    page.wait_for_timeout(500)
    assert not set(FELL[1:]) & set(page.evaluate("__tones")), "the clip is six seconds long"
    if escape:
        page.keyboard.press("Escape")
        page.wait_for_timeout(500)
        assert not set(FELL[1:]) & set(page.evaluate("__tones")), "Esc is the end of it"
    else:
        _until(page, lambda: page.evaluate("__tones")[-3:] == FELL, 500)


def test_a_request_the_owner_stopped_did_not_fail(page):
    """Fails where Stop answers with the tone of a failure."""
    page.evaluate(TONES)
    page.evaluate(STREAM)
    _start(page)
    _say(page, "Check the disks.")
    page.wait_for_function("window.__chats === 1")
    page.wait_for_timeout(300)
    page.click("#go")
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    page.wait_for_timeout(1000)
    assert not set(FELL[1:]) & set(page.evaluate("__tones"))


# ── the interface server ───────────────────────────────────────────────────────────────────────────────────
def _run(coro):
    """In a thread of its own: the browser of the tests above keeps a loop running in this one."""
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coro).result(30)


def _wav(seconds, rate=16000):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x10" * int(rate * seconds))
    return out.getvalue()


@pytest.mark.parametrize("seconds, turn, least, most", [(3, True, 5, 19), (55, True, 5, 19), (3, False, 15, 30), (600, False, 170, 180)])
def test_the_transcriber_gets_time_for_the_clip_and_no_more(monkeypatch, seconds, turn, least, most):
    """Fails where a dead host keeps both slots for three minutes, or where a ten-minute message made by holding the
    button gets the limit of a short sentence."""
    seen = {}

    class Client:
        async def post(self, url, timeout=None, **kw):
            seen["t"] = timeout
            return httpx.Response(200, json={"text": "hello"})

    async def same(raw):
        return raw
    monkeypatch.setattr(voice, "STT_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(voice, "STT_TIMEOUT_S", 180.0)
    monkeypatch.setattr(voice, "transcode_to_wav16k", same)
    assert _run(voice.transcribe(_wav(seconds), client=Client(), turn={} if turn else None)) == "hello"
    assert seen["t"].connect <= 3 and least <= seen["t"].read <= most


@pytest.mark.parametrize("node_", ["STT_URL", "AUDIO_NODE_URL"])
@pytest.mark.parametrize("exc, status, words", [(httpx.ConnectTimeout("x"), 503, "cannot be reached"), (httpx.ConnectError("x"), 503, "cannot be reached"),
                                                (httpx.ReadTimeout("x"), 504, "did not answer in time")])
def test_a_transcriber_that_is_off_is_named(monkeypatch, node_, exc, status, words):
    """Fails where the page can only show an empty error text."""
    class Client:
        async def post(self, *a, **k):
            raise exc

    async def same(raw):
        return raw
    monkeypatch.setattr(voice, "STT_URL", "")
    monkeypatch.setattr(voice, node_, "http://127.0.0.1:1")
    monkeypatch.setattr(voice, "transcode_to_wav16k", same)
    with pytest.raises(voice.VoiceError, match=words) as got:
        _run(voice.transcribe(_wav(2), client=Client()))
    assert got.value.status == status


# ── recordings ─────────────────────────────────────────────────────────────────────────────────────────────
from ghost_agent.memory import audio_ingest as ai  # noqa: E402
from ghost_agent.tools import memory as mem  # noqa: E402


def _ingest(monkeypatch, sound, stated, window=120, overlap=5):
    """A file that states `stated` seconds and has sound where `sound(second)` says so."""
    sent = []
    monkeypatch.setattr(ai, "STT_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(ai, "probe_duration_seconds", lambda p: float(stated))
    monkeypatch.setattr(ai, "extract_window_wav", lambda p, start, dur: _wav(sum(sound(start + i / 4) for i in range(int(dur * 4))) / 4, 100))

    def post(url, payload, timeout):
        sent.append(round(ai._wav_seconds(payload["wav"])))
        return {"text": "Some words were said here."}
    st = ai.AudioIngestStats()
    chunks = list(ai.iter_audio_chunks(Path("talk.mp3"), "talk.mp3", stats=st, post_fn=post, sleep=lambda s: 0, window_seconds=window, window_overlap=overlap))
    return st, sent, chunks


def test_a_half_downloaded_recording_says_where_it_ends(monkeypatch):
    """Fails where 3 minutes of a 10-minute file are reported as "10:00 of 10:00" and SUCCESS."""
    st, sent, chunks = _ingest(monkeypatch, lambda t: t < 180, 600)
    assert round(st.seconds) == 180 and sent == [120, 65] and "[1:55–3:00]" in chunks[-1]
    assert len(st.gaps) == 1 and st.gaps[0].startswith("3:00–10:00 (the file ends at 3:00")
    text = mem._audio_success_message("talk.mp3", st, st.transcript, st.gaps)
    assert text.startswith("SUCCESS (partial)") and "3:00 of 10:00" in text


@pytest.mark.parametrize("real, stated", [(600, 600), (598, 600), (599, 600), (602, 600), (113, 115), (118, 120), (10, 11.5), (574, 576)])
def test_a_complete_recording_with_a_rounded_length_is_not_called_cut(monkeypatch, real, stated):
    """Fails where a container that states a second or two too much makes every import "partial"."""
    st, sent, _ = _ingest(monkeypatch, lambda t: t < real, stated)
    assert st.gaps == [] and st.errors == [] and all(s > 0 for s in sent)


def test_a_cut_exactly_at_a_window_and_an_empty_file(monkeypatch):
    """Fails where no window is short, only empty ones follow; or where nothing at all is taken for silence."""
    st, sent, _ = _ingest(monkeypatch, lambda t: t < 120, 600)
    assert sent == [120, 5] and st.gaps[0].startswith("2:00–10:00")
    st, sent, _ = _ingest(monkeypatch, lambda t: False, 600)
    assert sent == [] and st.gaps[0].startswith("0:00–10:00") and st.seconds == 0


def test_a_hole_in_the_middle_does_not_end_the_recording(monkeypatch):
    """Fails where a recorder that was paused loses everything said after the pause."""
    st, sent, chunks = _ingest(monkeypatch, lambda t: t < 100 or t >= 400, 600)
    assert "9:35" in chunks[-1] and st.gaps[0].startswith("1:40") and all("no sound there" in g for g in st.gaps)


@pytest.mark.skipif(not (ai.resolve_binary("ffmpeg") and ai.resolve_binary("ffprobe")), reason="needs ffmpeg")
def test_real_files_cut_at_a_third(monkeypatch, tmp_path):
    """Fails where a format behaves differently from the made-up one above."""
    monkeypatch.setattr(ai, "STT_URL", "http://127.0.0.1:1")
    for name, extra in (("a.mp3", ["-b:a", "32k"]), ("a.flac", ["-ar", "16000"]), ("a.m4a", ["-b:a", "32k", "-movflags", "+faststart"])):
        whole = tmp_path / name
        subprocess.run([ai.resolve_binary("ffmpeg"), "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=300", "-ac", "1", *extra, str(whole)], check=True)
        half = tmp_path / ("cut_" + name)
        half.write_bytes(whole.read_bytes()[:whole.stat().st_size * 3 // 10])
        for path, cut in ((whole, False), (half, True)):
            st = ai.AudioIngestStats()
            list(ai.iter_audio_chunks(path, name, stats=st, post_fn=lambda *a: {"text": "words"}, sleep=lambda s: 0, window_seconds=120, window_overlap=5))
            assert bool(st.gaps) is cut and (st.seconds < 110 if cut else st.seconds > 295), (path.name, st.gaps, st.seconds)


@pytest.mark.skipif(not (ai.resolve_binary("ffmpeg") and ai.resolve_binary("ffprobe")), reason="needs ffmpeg")
def test_a_complete_file_whose_sound_ends_early_is_not_called_cut(monkeypatch, tmp_path):
    """Fails where a film with a silent end, or an MP3 whose length was only estimated, "may be incomplete"; and where a cut film is not."""
    monkeypatch.setattr(ai, "STT_URL", "http://127.0.0.1:1")

    def make(name, *args):
        subprocess.run([ai.resolve_binary("ffmpeg"), "-loglevel", "error", "-y", *args, str(tmp_path / name)], check=True)
        return tmp_path / name
    film = make("film.mkv", "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=5:d=206", "-f", "lavfi", "-i", "sine=frequency=300:duration=200", "-c:v", "mpeg4", "-c:a", "aac")
    tune = make("tune.mp3", "-f", "lavfi", "-i", "aevalsrc='if(gt(t,340),0.4*random(0),0)':s=44100:d=400", "-q:a", "4", "-write_xing", "0")
    cut = tmp_path / "cut.mkv"
    cut.write_bytes(film.read_bytes()[:film.stat().st_size // 2])
    for path, end, whole in ((film, "3:20", True), (tune, "6:40", True), (cut, "", False)):
        st = ai.AudioIngestStats()
        list(ai.iter_audio_chunks(path, path.name, stats=st, post_fn=lambda *a: {"text": "words"}, sleep=lambda s: 0, window_seconds=120, window_overlap=5))
        text = mem._audio_success_message(path.name, st, st.transcript, st.gaps)
        assert (st.gaps == [] and st.errors == []) is whole, (path.name, st.gaps)
        assert ("incomplete" in text or "partial" in text) is not whole
        if whole:
            assert f"The sound ends at {end}." in text or f"The sound ends at {end[:-1]}" in text, text


def test_a_ts_file_is_a_recording_only_when_it_holds_one(tmp_path):
    """Fails where a TypeScript file goes to the transcriber, or a TV recording is refused as binary."""
    def is_rec(name, head):
        (tmp_path / name).write_bytes(head)
        return mem._is_recording(name, tmp_path / name, tmp_path)
    packet = b"\x47" + b"\x00" * 187
    assert is_rec("show.ts", packet * 20) and is_rec("Show.TS", packet * 20)
    assert not is_rec("app.ts", b"export const G = 1;\n" * 60)
    assert not is_rec("short.ts", b"\x47") and not mem._is_recording("gone.ts", tmp_path / "gone.ts", tmp_path)
    for ext in (".caf", ".m4v", ".m4r", ".mpg", ".mpeg", ".MP3"):
        assert mem._is_recording("a" + ext, tmp_path / "none", tmp_path)
    assert not mem._is_recording("notes.txt", tmp_path / "none", tmp_path)
