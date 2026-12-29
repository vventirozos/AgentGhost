"""The classic page when a part of the voice fails (2026-12-29, §5BG): the real page in Chromium with a fake microphone, a
local server that streams, and /api/stt and /api/tts answered here."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_interface_bargein_page as classic  # noqa: E402
from test_interface_bargein_page import _CLIP, SILENT, STATIC, TALK_AFTER_2S, Backend, _heard, _hold_mic, _wait, run  # noqa: E402,F401


def _stt(page, answers):
    """Each request to the transcriber gets the next of `answers`: a text, or a status that failed."""
    asked = []

    def route(r):
        what = answers[len(asked)] if len(asked) < len(answers) else ""
        asked.append(what)
        if isinstance(what, int):
            return r.fulfill(status=what, body='{"error":"The speech service cannot be reached."}', content_type="application/json")
        r.fulfill(body=json.dumps({"text": what}), content_type="application/json")
    page.route("**/api/stt", route)
    return asked


def _tts(page, backend, fails):
    asked = []

    def route(r):
        text = json.loads(r.request.post_data)["text"]
        asked.append(text)
        if fails(text, asked.count(text)):
            return r.fulfill(status=500, body='{"error":"no"}', content_type="application/json")
        backend.spoken.append(text)
        r.fulfill(body=backend.speech, content_type="audio/wav")
    page.route("**/api/tts", route)
    return asked


def test_one_failure_is_not_the_end_of_a_recording(run):
    """Fails where five minutes of talk are gone after one bad moment."""
    page = run(Backend([]), mic=SILENT)
    asked, backend = _stt(page, [502, "buy milk"]), page
    _hold_mic(page)
    _wait(page, lambda: len(asked) == 2, what="the second try")
    _wait(page, lambda: "buy milk" in page.text_content("#chat-log"), what="the message")
    assert "kept" not in page.text_content("#chat-log") and backend.errors == []


KEPT = "The recording is kept and tried again."
JUMP = "() => { const real = Date.now.bind(Date); window.__jump = 0; Date.now = () => real() + window.__jump; }"


def _log(page):
    return page.text_content("#chat-log")


def _tray(page):
    return page.evaluate("() => Object.keys(localStorage).filter(n => n.includes('restore')).map(n => localStorage.getItem(n)).join(' ')")


def test_recordings_go_out_by_themselves_in_order_and_apart(run):
    """Fails where the first is lost, waits for the owner's next press, or comes after or together with what was said later."""
    backend = Backend([])
    page = run(backend, mic=SILENT)
    asked = _stt(page, [503, 503, 503, 503, "buy milk", "and bread"])
    _hold_mic(page)
    _wait(page, lambda: KEPT in _log(page), what="the note")
    assert backend.chat == []
    _hold_mic(page)
    _wait(page, lambda: len(backend.chat + backend.inbox) == 2, what="both")
    assert sorted(backend.chat + backend.inbox) == ["and bread", "buy milk"] and len(asked) == 6      # (their order: the table below)
    assert _log(page).count(KEPT) == 1, "told once per outage"


def test_a_recording_that_can_never_be_written_down_does_not_hold_up_the_next(run):
    """Fails where one unreadable or too long clip is asked about for ever and nothing said after it arrives."""
    backend = Backend([])
    page = run(backend, mic=SILENT)
    asked = _stt(page, [413, "and bread"])
    _hold_mic(page)
    _wait(page, lambda: "That recording was not sent." in _log(page), what="the note")
    _hold_mic(page)
    _wait(page, lambda: backend.chat, what="the second")
    assert backend.chat == ["and bread"] and len(asked) == 2 and KEPT not in _log(page)


def test_a_recording_of_another_chat_is_not_sent_into_this_one(run):
    """Fails where it lands in the chat that is open now."""
    backend = Backend([])
    page = run(backend, mic=SILENT)
    _stt(page, [503, 503, "buy milk"])
    _hold_mic(page)
    _wait(page, lambda: KEPT in _log(page), what="the note")
    page.evaluate("window.__ghostSessionId = 'another-session'")
    _wait(page, lambda: "buy milk" in _tray(page), what="the tray")
    assert backend.chat == []


@pytest.mark.parametrize("text", ["", "Mm."])
def test_a_recording_without_words_starts_no_turn(run, text):
    """Fails where silence, or a sound that is no word, is sent as a message."""
    backend = Backend([])
    page = run(backend, mic=SILENT)
    _stt(page, [text])
    _hold_mic(page)
    _wait(page, lambda: "STT transcribed nothing" in _log(page), what="the note")
    page.wait_for_timeout(300)
    assert backend.chat == []


@pytest.mark.parametrize("minutes, tray", [(3, True), (180, False)])
def test_a_recording_from_before_the_computer_slept_is_not_sent(run, minutes, tray):
    """Fails where "delete the old backups" runs hours later: the page counted its own steps, and there were none."""
    backend = Backend([])
    page = run(backend, mic=SILENT)
    page.evaluate(JUMP)
    _stt(page, [503, 503, "buy milk"])
    _hold_mic(page)
    _wait(page, lambda: KEPT in _log(page), what="the note")
    page.evaluate("ms => { window.__jump = ms; }", minutes * 60000)
    if tray:
        _wait(page, lambda: "buy milk" in _tray(page), what="the tray")
    else:
        _wait(page, lambda: "That recording was not sent." in _log(page), what="the note that it is gone")
        assert "buy milk" not in _tray(page)
    page.wait_for_timeout(500)
    assert backend.chat == []


@pytest.mark.parametrize("how", ["Escape", "new chat"])
def test_what_the_owner_took_back_is_not_sent(run, how):
    """Fails where Esc, or a new chat, leaves the recording in the list, also with its answer on the way."""
    backend = Backend([])
    page = run(backend, mic=SILENT)
    held = []
    page.route("**/api/stt", lambda r: held.append(r))
    _hold_mic(page)
    _wait(page, lambda: held, what="the question")
    if how == "Escape":
        page.keyboard.press("Escape")
    else:
        page.evaluate("document.getElementById('new-chat-btn').click()")
    held[0].fulfill(body='{"text": "buy milk"}', content_type="application/json")
    page.wait_for_timeout(1500)
    assert backend.chat == [] and "buy milk" not in _tray(page) and len(held) == 1


@pytest.mark.parametrize("fails, whole", [(1, True), (9, False)])
def test_a_clip_that_fails_leaves_no_hole_in_the_reading(run, monkeypatch, fails, whole):
    """Fails where the second part is missing and the third is read as if nothing were."""
    # long enough for parts after the one that fails
    monkeypatch.setattr(classic, "SENTENCES", [f"{n} sentence of the reply. " for n in ("First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth")])
    backend = Backend(["first question"], chunk_gap=0.5)
    page = run(backend, mic=SILENT)
    asked = _tts(page, backend, lambda text, nth: "Second" in text and nth <= fails)
    _hold_mic(page)
    _wait(page, lambda: sum("Second" in t for t in asked) >= 2, what="the second try")
    page.wait_for_timeout(4000)
    said = " ".join(backend.spoken)
    assert ("Ninth" in said) is whole and ("Second" in said) is whole and "First" in said
    assert ("The rest is not read." in page.text_content("#chat-log")) is not whole


def test_a_sound_that_is_no_word_does_not_stop_the_reading(run):
    """Fails where "Mm." goes to the agent and the reply is cut."""
    backend = Backend(["first question", "Mm."])
    page = run(backend, mic=TALK_AFTER_2S)
    _hold_mic(page)
    _wait(page, lambda: _heard(page), what="speech to be heard")
    _wait(page, lambda: len(backend.stt_clips) == 2, what="the transcription")
    _wait(page, lambda: page.evaluate(_CLIP)["paused"] is False, what="the reply to go on")
    page.wait_for_timeout(500)
    assert backend.chat == ["first question"] and page.errors == []


@pytest.mark.parametrize("answers, want", [
    # one recording per list, all said at once (more than three: 20 seconds apart); a number is a status, asked about again after it
    ([["a"]], ["send a"]),
    ([[503, "a"]], ["send a"]),
    ([[503, 503, "a"]], ["kept", "send a"]),
    ([[413]], ["gone"]),
    ([[503, 503, "a"], ["b"]], ["kept", "send a", "send b"]),         # in order: "b" waits for what was said before it
    ([["a"], [503, "stop"]], ["send stop"]),                          # and "a" for what was said after it: it may be "stop"
    ([["a"], [413]], ["gone", "send a"]),
    ([[503] * 99, ["b"], ["c"], ["d"]], ["kept", "gone", "send b", "send c", "send d"]),      # broken itself: the others work
    ([[503] * 99], ["kept", "gone"]),
])
def test_what_happens_to_each_recording(answers, want):
    """Fails where a refused clip is asked for again, or an order is lost."""
    script = """import { createKept } from '%s';
let clock = 1e12; Date.now = () => clock;
const answers = %s, asked = answers.map(() => 0), log = [], once = (w) => { if (!log.includes(w)) log.push(w); };
const K = createKept({ send: (t) => log.push('send ' + t), tray: (t) => log.push('tray ' + t), kept: () => once('kept'), gone: () => log.push('gone'), stops: (t) => t === 'stop' });
const wait = async (n) => { for (let t = 0; t < n; t++) { clock += 100; K.tick(); await null; await null; await null; await null; await null; await null; } };
for (const [i, list] of answers.entries()) { if (i && answers.length > 3) await wait(200); K.add({ at: clock, quiet: 2, hear: async () => { const a = list[asked[i]++]; if (typeof a !== 'string') throw Object.assign(new Error('x'), { status: a }); return a; } }); }
await wait(7000);
console.log(JSON.stringify([log, asked, K.size()]));""" % (STATIC / "bargein.js", json.dumps(answers))
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr[-800:]
    log, asked, left = json.loads(done.stdout)
    assert log == want and left == 0 and max(asked) < 60
    assert all(n <= len(a) for n, a in zip(asked, answers))
