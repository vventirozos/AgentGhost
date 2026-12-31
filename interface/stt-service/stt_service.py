#!/usr/bin/env python3
"""stt-service: speech to text for the microphone and for audio documents, served over the tailnet.

Cohere Transcribe 2 (the 2B model on nova, Nano elsewhere) on transcribe.cpp (Metal). It answers whisper.cpp's ``POST /inference``, which it replaced
(2026-12-22), so GHOST_STT_URL and both callers stay as they are. The audio and the text go no further than this
process: the model is a local file, and the log holds routes, lengths, times and exception types, never the words.
"""
from __future__ import annotations

import argparse
import array
import io
import json
import logging
import re
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log = logging.getLogger("stt-service")

RATE = 16000
#: above the interface's 15-minute cap (GHOST_STT_MAX_SECONDS), 29 MB of 16 kHz 16-bit audio
MAX_BODY_BYTES = 40 * 1024 * 1024
#: a client that stops sending frees its thread after this long
SOCKET_TIMEOUT_S = 20
#: the runtime refuses less than 20 ms; nothing this short is a word
MIN_SAMPLES = RATE // 20
#: the end-of-turn model hears the last 8 s
TURN_SAMPLES = 8 * RATE


class BadAudio(ValueError):
    """The upload is not a WAV this service reads: the caller's fault, not the service's."""


class UnknownLanguage(ValueError):
    pass


def parse_multipart(body: bytes, content_type: str) -> dict[str, bytes]:
    """Field name -> bytes. The audio is cut out exactly as sent, without decoding it as text."""
    m = re.search(r'boundary="?([^";]+)"?', content_type or "", re.IGNORECASE)
    if "multipart/form-data" not in (content_type or "").lower() or not m:
        raise ValueError("the body must be multipart/form-data")
    mark = b"\r\n--" + m.group(1).strip().encode("latin-1")
    fields: dict[str, bytes] = {}
    for part in (b"\r\n" + body).split(mark)[1:]:
        if part.startswith(b"--"):
            return fields
        head, gap, data = part.partition(b"\r\n\r\n")
        name = re.search(rb'[;\s]name="([^"]*)"', head)
        if gap and name:
            fields[name.group(1).decode("utf-8", "replace")] = data
    raise ValueError("the multipart body ends early")


def read_wav(data: bytes) -> array.array:
    try:
        with wave.open(io.BytesIO(data)) as w:
            if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, RATE):
                raise BadAudio("the audio must be 16 kHz mono 16-bit WAV")
            samples = array.array("h", w.readframes(w.getnframes()))
    except (wave.Error, EOFError, ValueError) as exc:
        if isinstance(exc, BadAudio):
            raise
        raise BadAudio("failed to read WAV file") from exc
    if sys.byteorder == "big":
        samples.byteswap()
    return array.array("f", (s / 32768 for s in samples))


class Transcriber:
    """One loaded model. One clip at a time: they take a fraction of a second, and the GPU is shared with
    llama-server on the same box."""

    def __init__(self, model_path: str, turn_path: str | None = None) -> None:
        import transcribe_cpp as t  # here so the HTTP layer can be tested without the runtime
        t.set_log_callback(None)    # its log prints every GPU buffer
        self._cut_off = t.OutputTruncated
        model = t.Model(model_path)
        self.languages = set(model.capabilities.languages)
        self._session = model.session()
        self._lock = threading.Lock()
        self._turns = t.Model(turn_path, backend="cpu").turn_session() if turn_path else None
        log.info("model loaded on %s%s", model.backend, ", end-of-turn on" if turn_path else "")
        self.transcribe(array.array("f", bytes(4 * RATE)), None)   # the first clip doesn't pay for the GPU programs

    def transcribe(self, pcm, language: str | None) -> tuple[str, bool]:
        """(text, whether the output cap cut some of it). The runtime reads long audio in pieces of up to 35 s and
        caps each one, so a piece that loops is cut and the ones after it are still there."""
        if language in (None, "", "auto"):
            language = None
        elif language not in self.languages:
            raise UnknownLanguage(f"the speech model does not know the language {language!r}")
        if len(pcm) < MIN_SAMPLES:
            return "", False
        with self._lock:
            try:
                return self._session.run(pcm, language=language).text.strip(), False
            except self._cut_off as exc:
                partial = getattr(exc, "partial_result", None)
                return (partial.text.strip() if partial else ""), True

    def ended(self, pcm, text: str) -> bool | None:
        """Does the speaker seem to have finished? None: this service cannot tell. A hint for how long to wait, not
        a reason to answer at once: on read sentences cut in the middle it says yes for 67 % (English) and
        52 % (Greek), against 95 % of whole ones. The words alone say yes far more often."""
        if self._turns is None:
            return None
        if not text.endswith((".", "!", "?", ";")) or text.endswith("..."):
            return False
        if len(text.split()) <= 2:      # "Yes." is too short for the model to judge
            return True
        with self._lock:
            return bool(self._turns.run(pcm[-TURN_SAMPLES:]).ended)


def make_handler(transcriber):
    class Handler(BaseHTTPRequestHandler):
        server_version = "stt-service"
        timeout = SOCKET_TIMEOUT_S

        def _send(self, code: int, body: dict) -> None:
            payload = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        def _fail(self, code: int, text: str) -> None:
            self.close_connection = True      # the body may be unread
            self._send(code, {"error": text})

        def do_GET(self):  # noqa: N802
            if self.path != "/health":
                return self._fail(404, "not found")
            return self._send(200, {"ok": True})

        def do_POST(self):  # noqa: N802
            if self.path != "/inference":
                return self._fail(404, "not found")
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._fail(411, "a Content-Length is required")
            if length < 0 or length > MAX_BODY_BYTES:
                return self._fail(413, "body too large")
            body = self.rfile.read(length)
            if len(body) != length:
                return self._fail(400, "the upload ended early")
            try:
                fields = parse_multipart(body, self.headers.get("Content-Type", ""))
                if "file" not in fields:
                    return self._fail(400, "the 'file' part is missing")
                pcm = read_wav(fields["file"])
                language = fields.get("language", b"auto").decode("utf-8", "replace").strip().lower()
                began = time.monotonic()
                text, cut = transcriber.transcribe(pcm, language)
            except ValueError as exc:         # BadAudio, UnknownLanguage, a malformed body: fixed texts
                return self._fail(400, str(exc))
            except Exception as exc:  # noqa: BLE001 - the type only: a message could quote the speech
                log.error("transcription failed: %s", type(exc).__name__)
                return self._fail(500, "transcription failed")
            log.info("%.1f s of audio in %.2f s%s", len(pcm) / RATE, time.monotonic() - began,
                     ", cut at the output cap" if cut else "")
            reply = {"text": text, "truncated": True} if cut else {"text": text}
            if fields.get("turn") == b"1" and text:
                try:
                    ended = transcriber.ended(pcm, text)
                except Exception as exc:  # noqa: BLE001 - the words are what matters
                    log.error("end of turn failed: %s", type(exc).__name__)
                    ended = None
                if ended is not None:
                    reply["ended"] = ended
            return self._send(200, reply)

        def log_message(self, fmt, *args):
            # a client that connects and sends nothing has no command or path yet
            log.debug("%s %s", getattr(self, "command", "-"), getattr(self, "path", "-"))
    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        """The exception type, where the default prints a traceback: a client leaving mid-reply is routine."""
        log.info("connection ended: %s", sys.exc_info()[0].__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="the tailnet address to bind; never a public one")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--model", required=True)
    parser.add_argument("--turn-model", help="an end-of-turn model, for callers that send turn=1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    transcriber = Transcriber(args.model, args.turn_model)
    server = Server((args.host, args.port), make_handler(transcriber))
    log.info("listening on %s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
