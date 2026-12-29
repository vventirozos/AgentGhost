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


def test_a_recording_that_failed_twice_goes_out_before_the_next_one(run):
    """Fails where it is lost, or comes after what was said later."""
    backend = Backend([])
    page = run(backend, mic=SILENT)
    asked = _stt(page, [503, 503, "buy milk", "and bread"])
    _hold_mic(page)
    _wait(page, lambda: "goes out with your next one" in page.text_content("#chat-log"), what="the note")
    assert backend.chat == [] and len(asked) == 2
    _hold_mic(page)
    _wait(page, lambda: backend.chat, what="both")
    assert backend.chat == ["buy milk and bread"]


@pytest.mark.parametrize("first, tries", [(413, 1), (502, 4)])
def test_a_recording_that_can_never_be_written_down_does_not_hold_up_the_next(run, first, tries):
    """Fails where one unreadable or too long clip is asked about for ever and nothing said after it arrives."""
    backend = Backend([])
    page = run(backend, mic=SILENT)
    _stt(page, [first] * tries + ["and bread", "and butter"])
    _hold_mic(page)
    _wait(page, lambda: "cannot be reached" in page.text_content("#chat-log"), what="the note")
    assert ("goes out with your next one" in page.text_content("#chat-log")) is (first != 413)
    _hold_mic(page)
    _wait(page, lambda: backend.chat, what="the second")
    assert backend.chat == ["and bread"]


def test_a_recording_of_another_chat_is_not_sent_into_the_new_one(run):
    """Fails where it lands in the chat that is open now."""
    backend = Backend([])
    page = run(backend, mic=SILENT)
    _stt(page, [503, 503, "buy milk", "and bread"])
    _hold_mic(page)
    _wait(page, lambda: "goes out with your next one" in page.text_content("#chat-log"), what="the note")
    page.evaluate("window.__ghostSessionId = 'another-session'")
    _hold_mic(page)
    _wait(page, lambda: backend.chat, what="the second")
    assert backend.chat == ["and bread"]
    _wait(page, lambda: "buy milk" in page.evaluate("() => Object.keys(localStorage).map(n => localStorage.getItem(n)).join(' ') + document.body.innerText"), what="the first to be kept")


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
    # one clip per letter; a number is a status, asked for again in the same press
    ([["a"]], [["a"], [], []]),
    ([[503, "a"]], [["a"], [], []]),
    ([[503, 503]], [[], ["?"], []]),
    ([[413]], [[], [], ["?"]]),
    ([["a"], [503, 503]], [[], ["a", "?"], []]),              # in order: "a" waits for what was said after it
    ([[503, 503], ["b"]], [["b"], [], ["?"]]),
    ([["a"], [413]], [["a"], [], ["?"]]),
    ([[400], [503, 503], [503, 503]], [[], ["?", "?"], ["?"]]),
])
def test_what_happens_to_each_recording(answers, want):
    """Fails where a refused clip is asked for again, or an order is lost."""
    script = """import { writeDownClips } from '%s';
const answers = %s, clips = answers.map((_, i) => ({ i })), asked = answers.map(() => 0);
const r = await writeDownClips(clips, async (c) => { const a = answers[c.i][asked[c.i]++]; if (typeof a !== 'string') throw Object.assign(new Error('x'), { status: a }); return a; }, 1);
const names = (l) => l.map((c) => c.text ?? '?');
console.log(JSON.stringify([[names(r.ready), names(r.wait), names(r.gone)], asked, !!r.error]));""" % (STATIC / "bargein.js", json.dumps(answers))
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr[-800:]
    got, asked, error = json.loads(done.stdout)
    assert got == want and asked == [len(a) for a in answers] and error is any(not isinstance(a[-1], str) for a in answers)
