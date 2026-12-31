"""stt-service (2026-12-22): Nano behind whisper.cpp's /inference. The real HTTP layer runs with a fake model, and
both real callers are pointed at it. Each test names a world where it would fail. All text is fictional."""
import array
import asyncio
import io
import logging
import sys
import threading
import types
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "interface" / "stt-service"))

import stt_service  # noqa: E402
from ghost_agent.memory import audio_ingest  # noqa: E402
from interface import voice  # noqa: E402

RATE = 16000


def wav(samples, rate=RATE, channels=1):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(array.array("h", samples).tobytes())
    return buf.getvalue()


class Fake:
    def __init__(self):
        self.heard, self.reply, self.fail = [], ("turn the lights off", False), None

    def transcribe(self, pcm, language):
        self.heard.append((pcm, language))
        if self.fail:
            raise self.fail
        return self.reply


@pytest.fixture
def service():
    fake = Fake()
    server = ThreadingHTTPServer(("127.0.0.1", 0), stt_service.make_handler(fake))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", fake
    server.shutdown()
    server.server_close()


def post(url, data=None, path="/inference", **fields):
    return httpx.post(url + path, files={"file": ("a.wav", wav([1] * RATE) if data is None else data)}, data=fields)


def test_the_microphone_gets_its_words(service, monkeypatch):
    url, fake = service
    monkeypatch.setattr(voice, "STT_URL", url)
    monkeypatch.setattr(voice, "transcode_to_wav16k", AsyncMock(return_value=wav([8192] * RATE)))

    async def go():
        async with httpx.AsyncClient() as client:
            return await voice.transcribe(b"upload", client=client)
    assert asyncio.run(go()) == "turn the lights off"
    pcm, language = fake.heard[0]
    assert len(pcm) == RATE and pcm[0] == 0.25 and language == "auto"


def test_a_cut_message_is_logged_without_its_words(service, monkeypatch, caplog):
    url, fake = service
    fake.reply = ("again again again", True)
    monkeypatch.setattr(voice, "STT_URL", url)

    async def go():
        async with httpx.AsyncClient() as client:
            return await voice._transcribe_whisper(wav([1] * RATE), 1.0, client=client)
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(go()) == "again again again"
    assert "output cap" in caplog.text and "again" not in caplog.text


@pytest.mark.parametrize("cut", [False, True])
def test_ingest_learns_that_a_window_was_cut(service, monkeypatch, cut):
    url, fake = service
    fake.reply = ("the ferry leaves at nine", cut)
    monkeypatch.setattr(audio_ingest, "STT_URL", url)
    assert audio_ingest.transcribe_window_full(wav([1] * RATE)) == ("the ferry leaves at nine", cut)


def test_a_cut_window_is_reported_with_its_own_cause(service, monkeypatch):
    url, fake = service
    fake.reply = ("the ferry leaves at nine", True)
    monkeypatch.setattr(audio_ingest, "STT_URL", url)
    monkeypatch.setattr(audio_ingest, "probe_duration_seconds", lambda p: 60)
    monkeypatch.setattr(audio_ingest, "extract_window_wav", lambda *a, **k: wav([1] * RATE * 60))      # as long as asked for: a shorter one is the end of the file (§5BG)
    stats = audio_ingest.AudioIngestStats()
    kept = list(audio_ingest.iter_audio_chunks(Path("t.mp3"), "t.mp3", stats=stats, window_seconds=60, window_overlap=5))
    assert "ferry" in kept[0] and stats.gaps == ["0:00–1:00 (part of it cut at the output cap)"]
    assert "token" not in stats.errors[0]


def test_audio_that_looks_like_multipart_arrives_whole(service):
    """Samples that spell line breaks and dashes must not be trimmed or split."""
    url, fake = service
    raw = b"\r\n--\r\n\r\n--x\r\n\n\r" * 200 + b"\r\n\r\n"
    samples = array.array("h", raw)
    assert post(url, wav(samples), language="el").status_code == 200
    pcm, language = fake.heard[0]
    assert [round(x * 32768) for x in pcm] == list(samples) and language == "el"


@pytest.mark.parametrize("data", [b"not a wav", b"", wav([1] * 100, rate=8000), wav([1] * 100, channels=2)])
def test_unreadable_audio_is_the_callers_error(service, data):
    url, fake = service
    r = post(url, data)
    assert r.status_code == 400 and r.json()["error"] and not fake.heard


def test_requests_that_are_refused(service):
    url, fake = service
    assert post(url, path="/other").status_code == 404
    assert httpx.post(url + "/inference", content=b"x").status_code == 400
    assert httpx.post(url + "/inference", data={"language": "en"}, files={"x": b"1"}).status_code == 400
    assert httpx.get(url + "/health").json() == {"ok": True}
    assert httpx.get(url + "/").status_code == 404
    assert not fake.heard


def test_a_body_over_the_limit_is_refused_unread(service, monkeypatch):
    monkeypatch.setattr(stt_service, "MAX_BODY_BYTES", 100)
    assert post(service[0]).status_code == 413 and not service[1].heard


def test_a_multipart_body_without_its_end_is_refused():
    with pytest.raises(ValueError, match="ends early"):
        stt_service.parse_multipart(b'--b\r\nContent-Disposition: form-data; name="file"\r\n\r\nRIFF',
                                    "multipart/form-data; boundary=b")


def test_the_log_and_the_error_never_hold_the_words(service, caplog):
    url, fake = service
    with caplog.at_level(logging.DEBUG, logger="stt-service"):
        assert post(url).json() == {"text": "turn the lights off"}
        fake.fail = RuntimeError("could not decode: turn the lights off")
        r = post(url)
    assert r.status_code == 500 and "lights" not in r.text
    assert "RuntimeError" in caplog.text and "lights" not in caplog.text


# ── the model wrapper, on a fake runtime ─────────────────────────────────

class Cut(RuntimeError):
    partial_result = None


@pytest.fixture
def model(monkeypatch):
    """A runtime whose session answers from ``script(pcm, language)``."""
    calls = []
    box = types.SimpleNamespace(calls=calls, script=lambda pcm, language: "ok")

    class Session:
        def run(self, pcm, language=None):
            calls.append((len(pcm), language))
            return types.SimpleNamespace(text=box.script(pcm, language))

    class Model:
        backend = "fake"
        capabilities = types.SimpleNamespace(languages=("en", "el"))

        def __init__(self, path): pass
        def session(self): return Session()

    monkeypatch.setitem(sys.modules, "transcribe_cpp", types.SimpleNamespace(
        set_log_callback=lambda h: None, OutputTruncated=Cut, Model=Model))
    box.t = stt_service.Transcriber("m.gguf")
    calls.clear()
    return box


def cut(text):
    exc = Cut()
    exc.partial_result = types.SimpleNamespace(text=text)
    raise exc


def test_auto_lets_the_model_tell_the_language(model):
    pcm = array.array("f", [0.1] * RATE)
    for language in ("auto", "", None, "el"):
        model.t.transcribe(pcm, language)
    assert [c[1] for c in model.calls] == [None, None, None, "el"]
    with pytest.raises(stt_service.UnknownLanguage):
        model.t.transcribe(pcm, "ru")


def test_a_clip_too_short_for_the_runtime_is_silence(model):
    assert model.t.transcribe(array.array("f", [0.1] * 200), "auto") == ("", False) and not model.calls


def test_a_clip_that_is_cut_keeps_what_was_heard(model):
    model.script = lambda pcm, language: cut(" half a sentence ")
    assert model.t.transcribe(array.array("f", [0.1] * RATE), "auto") == ("half a sentence", True)
    assert len(model.calls) == 1


# ───────────────────────── end of turn (stage 2) ─────────────────────────

def test_the_end_of_turn_is_told_only_to_those_who_ask(service, caplog):
    """An ingest window never pays for it, and a model that fails costs the hint, not the words."""
    url, fake = service
    asked = []
    fake.ended = lambda pcm, text: asked.append(text) or True
    assert post(url).json() == {"text": "turn the lights off"} and not asked
    assert post(url, turn="1").json() == {"text": "turn the lights off", "ended": True}
    fake.ended = lambda pcm, text: None
    assert post(url, turn="1").json() == {"text": "turn the lights off"}

    def broken(pcm, text):
        raise RuntimeError("turn the lights off")
    fake.ended = broken
    with caplog.at_level(logging.INFO):
        assert post(url, turn="1").json() == {"text": "turn the lights off"}
    assert "end of turn failed: RuntimeError" in caplog.text and "lights" not in caplog.text
    fake.reply, fake.ended = ("", False), lambda pcm, text: asked.append("silence")
    assert post(url, turn="1").json() == {"text": ""} and not [a for a in asked if a == "silence"]


@pytest.mark.parametrize("text, model, ended", [
    ("Turn on the lights in the kitchen.", True, True), ("Turn on the lights in the kitchen.", False, False),
    ("Send an email to", True, False), ("So the first thing I want is...", True, False), ("Yes.", False, True), ("Yes", True, False)])
def test_what_counts_as_finished(text, model, ended):
    t, heard = object.__new__(stt_service.Transcriber), []
    t._lock, t._turns = threading.Lock(), types.SimpleNamespace(run=lambda pcm: heard.append(len(pcm)) or types.SimpleNamespace(ended=model))
    assert t.ended([0.0] * RATE * 20, text) is ended
    assert set(heard) <= {8 * RATE}, "the last 8 s, where the end is"
    t._turns = None
    assert t.ended([0.0] * RATE, text) is None


@pytest.mark.parametrize("answer, want", [({"ended": True}, {"ended": True}), ({"ended": False}, {"ended": False}), ({}, {}), ({"ended": "yes"}, {})])
def test_the_web_server_passes_the_hint_on(monkeypatch, answer, want):
    """/api/stt, voice.py and the service's own field names, in one go; an older speech server just gives no hint."""
    monkeypatch.setenv("GHOST_API_KEY", "x")
    from interface import server as web
    sent = []

    def speech(request):
        sent.append(b'name="turn"' in request.content)
        return httpx.Response(200, json={"text": "hello", **answer})
    monkeypatch.setattr(voice, "STT_URL", "http://speech")
    monkeypatch.setattr(voice, "transcode_to_wav16k", AsyncMock(return_value=wav([1] * RATE)))
    monkeypatch.setattr(web, "_get_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(speech)))
    from starlette.testclient import TestClient
    client = TestClient(web.app)
    kw = {"files": {"file": ("a.wav", b"x")}, "headers": {"X-Ghost-Key": web.GHOST_API_KEY}}
    assert client.post("/api/stt", data={"turn": "1"}, **kw).json() == {"text": "hello", **want}
    assert client.post("/api/stt", **kw).json() == {"text": "hello"}
    assert sent == [True, False]


def test_the_start_script_serves_the_2b_only_where_its_file_is(tmp_path):
    """Operator 12-31: the 2B "only on nova". A host without the file keeps Nano. The script runs whole; the network
    address and the start of the service are stand-ins."""
    import subprocess
    script = Path(__file__).resolve().parents[1] / "interface/stt-service/deploy/start-stt-service.sh"
    stand_ins = ('function /sbin/ifconfig { printf "utun4: flags\\n\\tinet 100.100.0.1 --> 100.100.0.1\\n"; }; '
                 'function exec { printf "%s\\n" "$@"; }; source "$0"')
    home = tmp_path / "Data/AI/stt-service"
    (home / "app").mkdir(parents=True)
    (home / "model").mkdir()

    def chosen():
        out = subprocess.run(["bash", "-c", stand_ins, str(script)], env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
                             capture_output=True, text=True, check=True, timeout=20).stdout.splitlines()
        return Path(out[out.index("--model") + 1]).name
    assert chosen() == "cohere-transcribe-2.0-nano-Q8_0.gguf"
    (home / "model" / "cohere-transcribe-2.0-Q8_0.gguf").touch()
    assert chosen() == "cohere-transcribe-2.0-Q8_0.gguf"
