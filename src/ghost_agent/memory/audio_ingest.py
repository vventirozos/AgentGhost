"""Long-form audio → knowledge base.

The sibling of :mod:`pdf_ingest` for spoken material: conference talks,
podcast interviews, panels, recorded meetings. It follows that module's shape
exactly — ``iter_*_chunks`` yields breadcrumb-prefixed pieces, and
``ingest_*_streaming`` batches them into ``memory_system.ingest_document`` in
bounded memory — so audio lands in the SAME store, with the same retrieval
behaviour, as every other document.

**Why this exists.** A large slice of AI research discourse is audio-first and
was previously invisible to the agent: nothing in the stack could read a
``.wav``/``.mp3`` at all. Transcription runs on nova's Gemma 4 E4B with an
audio projector — the agent's own node over the tailnet, keyless, no
internet egress — so ingesting a talk costs nothing but idle time on a node
the agent already runs. **§4SL (2026-10-31):** with ``GHOST_STT_URL`` set,
windows go to whisper.cpp's ``whisper-server`` on nova instead (Gemma wrote
Greek at 60.8 % WER, a third of it in Latin letters; Whisper 12.2 %); the
Gemma notes below describe the path used when it is unset.

**The breadcrumb is a TIMESTAMP RANGE.** PDF ingest uses TOC sections as the
retrieval unit because that is a document's natural structure; audio has no
table of contents, so each window stamps ``[12:00–24:00]`` onto every chunk it
produces. That makes a retrieved passage *citable*: the operator can jump
straight to the moment in the recording. Per-sentence timestamps are
deliberately NOT claimed — the model returns text, not an alignment, and
inventing finer offsets would be fabricated precision.

**Sizing (measured live 2026-08-02).** Audio costs a constant 25.0 tokens per
second. nova serves ``--ctx-size 131072`` across ``-np 4`` slots = 32,768
tokens per slot, so a 12-minute window is ~18k audio tokens plus its
transcript — comfortably inside one slot. Windows overlap slightly so a
sentence spanning a boundary survives in at least one of them; the cost is a
little duplicated text at the seams, which retrieval tolerates far better
than a truncated sentence.

**§4KE (2026-09-24) — what the review changed.**

* Thinking is OFF for transcription (``chat_template_kwargs``). Measured on
  nova: a ~5-minute window cost 2425 completion tokens with thinking (1346 of
  them reasoning) against 1079 without, 90 s against 54 s, identical text. A
  12-minute Greek window with thinking on was within reach of the 8192-token
  cap — and a window cut at the cap WITH text was stored as complete.
* Every non-``stop`` finish is recorded as a TRUNCATED window with its
  timestamp; the old code raised only for the empty+length shape.
* Coverage is the union of transcribed windows, and failed windows are
  reported as GAPS (timestamp range + cause) — not folded into a max
  endpoint that read "1:00:00 transcribed" after a middle window died.
* One retry per window on transient node faults, an abort after three
  consecutive failures (a starved node used to cost windows × 900 s), split
  connect/read timeouts, progress per WINDOW, and ingests serialised because
  the node is shared with the critic.
* The ``(no speech)`` sentinel is matched by SHAPE (a short bracketed reply,
  quotes/markdown/labels stripped, a small multilingual set), and a sentinel
  followed by real speech keeps the speech.
* ffmpeg takes the FIRST audio stream explicitly; the probe requires an
  audio stream and falls back to stream durations when the container header
  says ``N/A``; the ordered transcript is kept on the stats for the caller.
"""

from __future__ import annotations

from ..core.model_profile import no_think_kwargs as _no_think_kwargs   # §4VM
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

from ..utils.helpers import env_positive, semantic_split_text
from .readonly import ingest_batch  # (ok, msg) even from a read-only store
from .pdf_ingest import IngestCancelled, cancelled as _cancelled   # §5AS (K1): one stop rule for every route

logger = logging.getLogger("GhostAgent")   # §4NV: __name__ reached neither the stream nor the durable log

# Transcription backend. Tailnet IP on purpose: macOS Tahoe silently drops a
# system daemon's packets to 192.168.x, and mDNS/dotless hostnames are exactly
# what stranded the previous (now-deleted) voice server.
# The address is a SETTING, never a default here: the tree is published (12-08). Unset = no audio node.
AUDIO_NODE_URL = os.environ.get("GHOST_AUDIO_NODE_URL", "").strip().rstrip("/")
AUDIO_NODE_MODEL = os.environ.get("GHOST_AUDIO_NODE_MODEL", "gemma")
# The speech server on nova (§4SL whisper-server; since 2026-12-22 stt-service with
# Cohere Transcribe 2 Nano, which answers the same call). When set, every
# window goes to `{STT_URL}/inference` and the Gemma chat path above is not
# used (measured on nova: Greek WER 60.8 % on Gemma vs 12.2 % on Whisper
# large-v3 q5_0 + tuned VAD, 9.1 s vs 3.4 s per clip). Whisper decodes long audio itself in 30 s
# chunks, so no llama slot limits the window. Same variable as interface/voice.py.
STT_URL = os.environ.get("GHOST_STT_URL", "").strip().rstrip("/")
STT_LANGUAGE = os.environ.get("GHOST_STT_LANGUAGE", "").strip() or "auto"

# The window must fit ONE llama-server slot: audio at ~25 tokens per second
# (measured: a 720 s window = 18,068 prompt tokens), plus the transcript it
# writes, plus the prompt. §4RR: the old 720 s was sized for a 32,768-token
# slot; nova was re-sized to 4 × 16,384 on 2026-10-25 and every 12-minute
# window then failed with HTTP 400 and was stored as a gap. The window is now
# fitted to the node's real slot (`fit_window_seconds`, read from /props per
# recording); this default is the cap, and on its own fits a 16k slot when
# /props cannot be read. All four knobs go through `env_positive`: "0", "abc"
# and negatives fall back to the default instead of raising at import or
# producing zero windows (§4KE).
WINDOW_SECONDS = env_positive("GHOST_AUDIO_WINDOW_S", 480.0)
AUDIO_TOKENS_PER_S = 25.0
# A dense window writes ~5 transcript tokens per second of speech (a 600 s
# window in a 16k slot was cut off mid-transcript; 480 s finished).
TRANSCRIPT_TOKENS_PER_S = 5.0
PROMPT_RESERVE_TOKENS = 512
MIN_WINDOW_SECONDS = 60.0
# Enough to carry a sentence across a seam without meaningful duplication.
WINDOW_OVERLAP_SECONDS = env_positive("GHOST_AUDIO_WINDOW_OVERLAP_S", 15.0)
# §4SL: whisper-server serves ONE request at a time, and push-to-talk shares
# it — a 480 s window held it for ~1 min, longer than the uConsole's 60 s STT
# wait. A 120 s window holds it ~30 s (large-v3 q5 on nova: a 30 s clip took
# 7.3 s) and gets its own language detection, so a talk that switches between
# Greek and English is not decoded in one language for 8 minutes; the 5 s seam
# repeats ~4 % of the audio (60 s windows repeated ~9 % and doubled the log).
if STT_URL:
    WINDOW_SECONDS = env_positive("GHOST_STT_WINDOW_S", 120.0)
    WINDOW_OVERLAP_SECONDS = env_positive("GHOST_STT_WINDOW_OVERLAP_S", 5.0)
if WINDOW_OVERLAP_SECONDS >= WINDOW_SECONDS:
    # An overlap ≥ the window makes the step 1 s → 720 node calls per window.
    WINDOW_OVERLAP_SECONDS = WINDOW_SECONDS / 4.0
# A safety rail, not a judgement: 6 h is longer than any talk, and an
# accidental multi-day recording should fail fast instead of occupying a slot
# for hours.
MAX_AUDIO_SECONDS = env_positive("GHOST_AUDIO_MAX_S", float(6 * 3600))
# Output budget per window. With thinking off (below) a dense 12-minute
# window is ~3–4k tokens; the cap is a rail, and hitting it is REPORTED.
WINDOW_MAX_TOKENS = int(env_positive("GHOST_AUDIO_MAX_TOKENS", 8192))
# Read timeout per window (the node's generation time), and the connect
# timeout — a starved node that accepts TCP and never answers must not cost
# the whole read budget just to be diagnosed as down.
WINDOW_TIMEOUT_S = env_positive("GHOST_AUDIO_TIMEOUT_S", 900.0)
# §4SL: a 120 s whisper window takes ~30 s; 900 s per window let a server that
# accepts and never answers hold an ingest ~90 min before the 3-failure abort.
if STT_URL:
    WINDOW_TIMEOUT_S = env_positive("GHOST_STT_WINDOW_TIMEOUT_S", 180.0)
CONNECT_TIMEOUT_S = env_positive("GHOST_AUDIO_CONNECT_TIMEOUT_S", 10.0)
# ffmpeg cuts a window in seconds; it used to borrow the 900 s network budget.
CUT_TIMEOUT_S = env_positive("GHOST_AUDIO_CUT_TIMEOUT_S", 180.0)
# Window-level fault policy.
WINDOW_RETRIES = int(env_positive("GHOST_AUDIO_WINDOW_RETRIES", 1))
MAX_CONSECUTIVE_FAILURES = int(env_positive("GHOST_AUDIO_MAX_CONSECUTIVE_FAILURES", 3))
RETRY_SLEEP_S = env_positive("GHOST_AUDIO_RETRY_SLEEP_S", 5.0)
# Wall budget for ONE recording (resolve + every window). Past it the rest of
# the timeline is reported as a gap and what was transcribed is KEPT — a
# budget is a deadline, not a duration.
TOTAL_BUDGET_S = env_positive("GHOST_AUDIO_TOTAL_BUDGET_S", 2 * 3600.0)
# How long a second ingest may wait for the running one before it is told
# to come back later, instead of blocking a worker thread for hours.
LOCK_WAIT_S = env_positive("GHOST_AUDIO_LOCK_WAIT_S", 600.0)
# Gemma 4's thinking is stripped from the reply but still billed against
# max_tokens and wall time. `GHOST_AUDIO_THINKING=1` re-enables it.
THINKING_ENABLED = os.environ.get("GHOST_AUDIO_THINKING", "").strip() in ("1", "true", "yes")

# Match pdf_ingest so both document kinds chunk identically downstream.
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
BATCH_CHUNKS = 256

_TRANSCRIBE_PROMPT = (
    "Write out every word spoken in this audio, from the first word to the "
    "last. Transcribe verbatim in whatever language is spoken — do not "
    "translate, summarise, or add commentary. Output only the spoken words. "
    "If there is no intelligible speech, reply with exactly: (no speech)"
)
#: Honest "nothing here" replies seen or expected from the model, after
#: normalisation (lower-case, quotes/markdown/labels stripped). The SHAPE
#: rule in `_split_no_speech` covers forms not listed.
_NO_SPEECH_PHRASES = (
    "(no speech)", "no speech", "no speech.", "no intelligible speech",
    "no intelligible speech.", "there is no intelligible speech in this audio.",
    "(silence)", "silence", "(music)", "music", "(no audio)", "[no speech]",
    "(χωρίς ομιλία)", "χωρίς ομιλία", "καμία ομιλία", "δεν υπάρχει ομιλία",
    "(kein sprechen)", "(sin voz)", "(pas de parole)",
)
_SENTINEL_MAX_CHARS = 40
#: Text after a leading sentinel that is long enough to be real speech.
_SPEECH_AFTER_SENTINEL_MIN = 80

# One transcription at a time: the node is shared with the critic, and a
# second ingest doubles the slot pressure without doubling the throughput.
_INGEST_LOCK = threading.Lock()


@dataclass
class AudioIngestStats:
    """Mirrors :class:`pdf_ingest.IngestStats` so callers can report either."""

    windows: int = 0
    seconds: float = 0.0            # audio actually TRANSCRIBED (union of windows)
    total_seconds: float = 0.0      # what the recording holds (after the cap)
    chunks: int = 0
    chars: int = 0
    skipped_windows: int = 0
    truncated: bool = False         # the recording exceeded MAX_AUDIO_SECONDS
    truncated_windows: int = 0      # windows the token cap cut short
    retries: int = 0
    errors: List[str] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)          # "12:00–24:00 (cause)"
    transcript: List[Tuple[float, float, str]] = field(default_factory=list)
    aborted: str = ""               # why the loop stopped early ("" = it did not)
    note: str = ""                  # something to say about a complete recording


def format_timestamp(seconds: float) -> str:
    """``754.2`` → ``12:34``; past an hour → ``1:02:34``."""
    total = int(max(0.0, seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# Absolute fallbacks for binary lookup — LOAD-BEARING under launchd, which
# gives a daemon a minimal PATH (/usr/bin:/bin:/usr/sbin:/sbin) that excludes
# Homebrew. ffmpeg/ffprobe live in /opt/homebrew/bin, so a bare lookup fails in
# the deployed process while working from a shell. (Cost the interface every
# STT request as a 503 on 2026-08-02; this path had the same latent bug.)
# Deliberately duplicated from interface/voice.py: the interface is a separate
# deployable that cannot import the agent package.
_BIN_PREFIXES = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin")


def resolve_binary(name: str) -> Optional[str]:
    """Find an executable without trusting the inherited PATH.

    Order: explicit ``GHOST_<NAME>_BIN`` override → PATH → known prefixes.
    """
    import shutil

    override = os.environ.get(f"GHOST_{name.upper()}_BIN")
    if override and os.path.isfile(override) and os.access(override, os.X_OK):
        return override
    found = shutil.which(name)
    if found:
        return found
    for prefix in _BIN_PREFIXES:
        candidate = os.path.join(prefix, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _run(cmd: List[str], *, timeout: float, src=None) -> subprocess.CompletedProcess:
    """Run a binary with no shell. Raises with the tool's own last line."""
    resolved = resolve_binary(cmd[0])
    if not resolved:
        raise RuntimeError(
            f"'{cmd[0]}' not found on PATH or in {', '.join(_BIN_PREFIXES)}. "
            f"Under launchd the PATH is minimal and excludes Homebrew — set "
            f"GHOST_{cmd[0].upper()}_BIN to an absolute path.")
    cmd = [resolved, *cmd[1:]]
    # §4XC r1b: a `host_paths.PinnedFile` source is read by the child through its
    # fd (/dev/fd/<n>), rewound first — never re-opened by path
    pass_fds = tuple(getattr(src, "pass_fds", ()) or ())
    if pass_fds and hasattr(src, "rewind"):
        src.rewind()
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, pass_fds=pass_fds)
    except FileNotFoundError as exc:
        raise RuntimeError(f"'{cmd[0]}' is not installed or not on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"'{cmd[0]}' timed out after {timeout:.0f}s.") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(f"'{cmd[0]}' failed: {tail[-1][:200] if tail else proc.returncode}")
    return proc


def probe_duration_seconds(file_path: Path) -> float:
    """Total duration via ffprobe, for any container ffmpeg can read.

    Reads the FORMAT duration and the STREAM durations, and requires an
    audio stream: a video-only file used to pass here and then fail once
    per window in ffmpeg, and a container whose header says ``N/A`` (a
    stream cut mid-write, a raw ADTS file) crashed on ``float("N/A")``.
    """
    proc = _run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,duration",
        "-of", "json", str(file_path),
    ], timeout=60, **({"src": file_path} if getattr(file_path, "pass_fds", None) else {}))
    try:
        data = json.loads(proc.stdout or b"{}")
    except ValueError as exc:
        raise RuntimeError(f"Could not read {file_path.name}: ffprobe output was not JSON ({exc})") from exc
    streams = data.get("streams") or []
    audio = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"]
    if streams and not audio:
        raise RuntimeError(
            f"{file_path.name} has no audio stream (found: "
            f"{', '.join(str(s.get('codec_type')) for s in streams)}) — nothing to transcribe.")
    candidates: List[float] = []
    # §4PI (R2-m8): the AUDIO stream's own duration first — a container whose
    # format duration outlives its audio (a screen recording whose mic track
    # ended early) made windows past the audio's end "transcribed" as silence
    fmt_d: List[float] = []
    for src, sink in ([(s, candidates) for s in audio] + [(data.get("format") or {}, fmt_d)]):
        try:
            v = float(src.get("duration"))
            if v > 0:
                sink.append(v)
        except (TypeError, ValueError):
            continue
    if not candidates and not fmt_d:
        raise RuntimeError(
            f"Could not read a duration from {file_path.name}: the container reports none "
            f"(a recording cut mid-write or a raw stream). Remux it first, e.g. "
            f"ffmpeg -i in -c copy out.m4a.")
    return max(candidates) if candidates else max(fmt_d)


def _sound_only_ends(file_path: Path, at: float) -> bool:
    """The sound ends at ``at``, before the stated length. True when that is no sign of a cut file: the
    picture goes on after it (some containers state only the longer of the two), or the stated length was
    only estimated from the first part (an MP3 without a length in its header)."""
    def probe(*args):
        return _run(["ffprobe", *args, str(file_path)], timeout=60,
                    **({"src": file_path} if getattr(file_path, "pass_fds", None) else {}))
    try:
        if b"Estimating duration from bitrate" in (probe("-v", "warning", "-show_entries", "format=duration").stderr or b""):
            return True
        # a cover picture is a video stream too, with one packet at 0
        later = probe("-v", "error", "-select_streams", "v:0", "-read_intervals", f"{at + 1:.1f}%+30",
                      "-show_entries", "packet=pts_time", "-of", "csv=p=0").stdout or b""
        times = [t.strip().strip(",") for t in later.decode("utf-8", "replace").splitlines()]
        return any(float(t) > at + 1 for t in times if t.replace(".", "", 1).isdigit())
    except Exception:  # noqa: BLE001 — not known: then it is said as it looks
        return False


def extract_window_wav(file_path: Path, start: float, duration: float) -> bytes:
    """Cut one window and normalise it to 16 kHz mono PCM WAV.

    ``-ss`` precedes ``-i`` so ffmpeg seeks before decoding — on a 3-hour file
    that is the difference between a fast seek and decoding everything up to
    the window each time. ``-map 0:a:0`` takes the FIRST audio stream
    explicitly: ffmpeg's default prefers the stream with the most channels,
    which on a screen recording is the stereo system audio, not the mic.
    """
    with tempfile.TemporaryDirectory(prefix="ghost-audio-") as td:
        out = Path(td) / "window.wav"
        _run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(file_path),
            "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(out),
        ], timeout=CUT_TIMEOUT_S, **({"src": file_path} if getattr(file_path, "pass_fds", None) else {}))
        if not out.exists() or out.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced no audio for window at {start:.0f}s")
        return out.read_bytes()


#: A window shorter than asked for by more than this ends before the length the file states. Containers round,
#: and an encoder's own estimate is off by a second or two: such a recording is complete.
SHORT_WINDOW_S = 3.0
#: Less sound than this is nothing to transcribe.
_MIN_CLIP_S = 0.5


def _wav_seconds(wav_bytes: bytes) -> Optional[float]:
    """Seconds of sound in a cut window; None when the bytes are not a WAV."""
    import io
    import wave
    try:
        with wave.open(io.BytesIO(wav_bytes)) as w:
            return w.getnframes() / float(w.getframerate() or 1)
    except Exception:  # noqa: BLE001
        return None


class TransientNodeError(RuntimeError):
    """A fault a second attempt may not hit: transport, timeout, 5xx, 429."""


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    """POST JSON and return the decoded body.

    httpx is imported lazily so this module stays import-safe in environments
    that never ingest audio — the same reason pdf_ingest defers ``import pymupdf``.
    The timeout is split: ``timeout`` is the READ budget (the node generating),
    the connect budget is short — a node that does not accept the connection
    is down, not slow.
    """
    import httpx
    from ..utils.egress_guard import client as egress_client

    limits = httpx.Timeout(connect=CONNECT_TIMEOUT_S, read=timeout, write=60.0, pool=CONNECT_TIMEOUT_S)
    try:
        with egress_client(timeout=limits) as client:   # §4XC r1: no env/system proxy, egress hooks
            resp = client.post(url, json=payload)
    except httpx.TransportError as exc:  # timeouts, resets, refused, DNS
        raise TransientNodeError(f"audio node unreachable: {type(exc).__name__}: {exc}") from exc
    if resp.status_code in (429, 500, 502, 503, 504):
        raise TransientNodeError(
            f"audio node returned HTTP {resp.status_code}: {(resp.text or '')[:200]}")
    if resp.status_code != 200:
        raise RuntimeError(
            f"audio node returned HTTP {resp.status_code}: {(resp.text or '')[:200]}")
    try:
        return resp.json()
    except ValueError as exc:
        raise TransientNodeError("audio node returned a non-JSON body") from exc


def _backend_name() -> str:
    """What failure messages call the transcription backend."""
    return "speech server" if STT_URL else "audio node"


def _post_inference(url: str, payload: dict, timeout: float) -> dict:
    """§4SL: POST one WAV window to whisper-server as multipart.

    ``payload`` is ``{"wav": bytes, "fields": {...}}`` — the same
    ``(url, payload, timeout)`` shape as :func:`_post_json`, so ``post_fn``
    injection works for both backends. Transport faults and 429/5xx are
    TRANSIENT (one retry per window), like the chat path."""
    import httpx
    from ..utils.egress_guard import client as egress_client

    limits = httpx.Timeout(connect=CONNECT_TIMEOUT_S, read=timeout, write=60.0, pool=CONNECT_TIMEOUT_S)
    try:
        with egress_client(timeout=limits) as client:   # §4XC r1: no env/system proxy, egress hooks
            resp = client.post(url, files={"file": ("window.wav", payload["wav"], "audio/wav")},
                               data=payload.get("fields") or {})
    except httpx.TransportError as exc:
        raise TransientNodeError(f"speech server unreachable: {type(exc).__name__}: {exc}") from exc
    if resp.status_code in (429, 500, 502, 503, 504):
        raise TransientNodeError(
            f"speech server returned HTTP {resp.status_code}: {(resp.text or '')[:200]}")
    if resp.status_code != 200:
        raise RuntimeError(
            f"speech server returned HTTP {resp.status_code}: {(resp.text or '')[:200]}")
    try:
        return resp.json()
    except ValueError as exc:
        raise TransientNodeError("speech server returned a non-JSON body") from exc


_audio_model = {"path": ""}


def _note_audio_model(model_path) -> None:
    """§4VM: the model file the audio node's ``/props`` named."""
    if isinstance(model_path, str) and model_path:
        _audio_model["path"] = model_path


def _for_audio_node(payload: dict) -> dict:
    """§4VM: ``payload`` in the words of the model the audio node runs (its
    thinking-off switch); as written while that model is unknown."""
    from ..core import model_profile as _mp
    try:
        return _mp.shape(payload, _mp.resolve(_mp.profiles(), _audio_model["path"]))
    except Exception:  # noqa: BLE001 — never lose a transcript to this
        return payload


def node_slot_ctx() -> Optional[int]:
    """The audio node's per-slot context in tokens (llama-server ``/props``
    ``default_generation_settings.n_ctx``), or None when it cannot be read."""
    from ..utils.egress_guard import client as egress_client

    if not AUDIO_NODE_URL:
        return None
    try:
        with egress_client(timeout=CONNECT_TIMEOUT_S) as client:   # §4XC r1
            body = client.get(f"{AUDIO_NODE_URL}/props").json()
        _note_audio_model((body or {}).get("model_path"))
        n = int(((body or {}).get("default_generation_settings") or {}).get("n_ctx") or 0)
    except Exception as exc:  # noqa: BLE001
        logger.info("audio node slot size unknown (%s) — keeping the configured window", exc)
        return None
    return n if n > 0 else None


def fit_window_seconds(window_seconds: float, slot_ctx: Optional[int]) -> float:
    """The longest window (≤ ``window_seconds``) whose audio + transcript +
    prompt fit a ``slot_ctx``-token slot; ``window_seconds`` when unknown."""
    if not slot_ctx:
        return window_seconds
    fit = (slot_ctx - PROMPT_RESERVE_TOKENS) / (AUDIO_TOKENS_PER_S + TRANSCRIPT_TOKENS_PER_S)
    return max(MIN_WINDOW_SECONDS, min(window_seconds, fit))


def build_payload(wav_bytes: bytes) -> dict:
    import base64

    payload = {
        "model": AUDIO_NODE_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": _TRANSCRIBE_PROMPT},
            # `input_audio`, NOT the `audio_url` data-URI shape used for
            # images — the node rejects that with 400 unsupported content type.
            {"type": "input_audio", "input_audio": {
                "data": base64.b64encode(wav_bytes).decode("ascii"), "format": "wav"}},
        ]}],
        "temperature": 0.0,
        "max_tokens": WINDOW_MAX_TOKENS,
    }
    if not THINKING_ENABLED:
        # llama.cpp forwards this to the chat template; verified on nova's
        # Gemma 4 build 2026-09-24 (reasoning_content empty, same text).
        payload["chat_template_kwargs"] = _no_think_kwargs()
    return payload


def _normalise_reply(text: str) -> str:
    t = text.strip()
    # Labels the model sometimes prepends.
    for label in ("transcript:", "transcription:", "output:", "μεταγραφή:"):
        if t.lower().startswith(label):
            t = t[len(label):].strip()
    # Quote / markdown wrapping.
    t = t.strip("`*_\"'“”‘’ \n\t")
    return t


def _split_no_speech(text: str) -> Tuple[bool, str]:
    """``(is_sentinel, remaining_speech)``.

    A reply is a "no speech" sentinel when, normalised, it is one of the
    known phrases, OR it is short and bracketed (``(…)``/``[…]``) — no
    12-minute window of real speech transcribes to 40 characters in
    brackets, in any language. When a sentinel LEADS a reply that then
    carries real text, the text is kept: the old prefix match threw away
    nine minutes of speech behind a stray ``(no speech)``.
    """
    norm = _normalise_reply(text)
    low = norm.lower()
    if not low:
        return True, ""
    if low in _NO_SPEECH_PHRASES or low.rstrip(" .!…") in _NO_SPEECH_PHRASES:   # r2: "Silence." is silence
        return True, ""
    if len(low) <= _SENTINEL_MAX_CHARS and low[0] in "([" and low[-1] in ")]":
        return True, ""
    for phrase in _NO_SPEECH_PHRASES:
        # §4PI (R2-M3): only a BRACKETED sentinel may lead real text; a bare
        # word is a sentinel only as the whole reply ("Musicians from across
        # Europe…" was stored as "ians from across Europe…", "Music is what we
        # do here." was booked as silence)
        if phrase[0] in "([" and low.startswith(phrase):
            rest = norm[len(phrase):].strip(" .:-\n")
            if len(rest) >= _SPEECH_AFTER_SENTINEL_MIN:
                return False, rest
            return True, ""
    return False, norm


def transcribe_window_full(wav_bytes: bytes, *, post_fn: Optional[Callable] = None) -> Tuple[str, bool]:
    """Transcribe one prepared 16 kHz mono WAV window.

    Returns ``(text, truncated)`` — ``truncated`` when the node stopped for
    any reason other than the end of the transcript (``finish_reason`` not
    ``stop``). ``post_fn`` is injectable so tests never touch the network.
    """
    if STT_URL:
        return _transcribe_window_whisper(wav_bytes, post_fn=post_fn)
    if post_fn is None and not AUDIO_NODE_URL:
        raise RuntimeError("no speech-to-text service is configured: set GHOST_STT_URL (stt-service) "
                           "or GHOST_AUDIO_NODE_URL (an audio-capable llama-server)")
    post = post_fn or _post_json
    data = post(f"{AUDIO_NODE_URL}/v1/chat/completions", _for_audio_node(build_payload(wav_bytes)), WINDOW_TIMEOUT_S)
    try:
        choice = data["choices"][0]
        # `or ""` rather than .get(default): the API sends explicit nulls.
        text = (choice["message"].get("content") or "").strip()
        finish = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"malformed response from audio node: {exc}") from exc

    if not text and finish == "length":
        # The measured silent-failure shape: Gemma 4's thinking blocks are
        # stripped by its chat template, so an exhausted budget yields EMPTY
        # content rather than an error. Never let that pass as "silence" —
        # a whole window would vanish from the transcript unnoticed.
        raise RuntimeError(
            f"transcription returned no text: thinking tokens (or a repetition loop) "
            f"consumed the entire {WINDOW_MAX_TOKENS}-token budget (finish_reason=length). "
            f"Raise GHOST_AUDIO_MAX_TOKENS.")
    truncated = bool(text) and finish is not None and finish != "stop"
    is_sentinel, speech = _split_no_speech(text)
    if is_sentinel:
        return "", False
    return speech, truncated


#: a bracketed tag whisper emits for non-speech ([BLANK_AUDIO], (music), [Μουσική])
_WHISPER_TAG = re.compile(r"[\[(][^\])]{0,40}[\])]")


def whisper_reply_is_silence(text: str) -> bool:
    """§4SL: True when a whisper reply carries no word outside its tags."""
    return not re.search(r"\w", _WHISPER_TAG.sub(" ", str(text or "")))


def _transcribe_window_whisper(wav_bytes: bytes, *, post_fn: Optional[Callable] = None) -> Tuple[str, bool]:
    """One window through the speech server (whisper.cpp's ``/inference``, answered
    by stt-service since 2026-12-22). ``truncated`` in the reply says the model ran
    into its output cap; ``{"error": …}`` in a 200 body is a failure (a gap),
    never silence."""
    post = post_fn or _post_inference
    data = post(f"{STT_URL}/inference",
                {"wav": wav_bytes,
                 "fields": {"response_format": "json", "temperature": "0.0", "language": STT_LANGUAGE}},
                WINDOW_TIMEOUT_S)
    if not isinstance(data, dict):
        raise RuntimeError("malformed response from the speech server: not a JSON object")
    if data.get("error"):
        raise RuntimeError(f"speech server error: {str(data['error'])[:200]}")
    # segment line breaks → spaces; the chunker re-splits by sentence anyway
    text = " ".join(str(data.get("text") or "").split())
    # Whisper's tags are not the Gemma sentinels: "(Music) Thanks everyone
    # for coming." is speech after a tag and is kept whole; only a reply with
    # no word outside its tags ("[BLANK_AUDIO]", "♪", " .") is silence. Same
    # rule as interface/voice.py, so the mic and ingest agree.
    if whisper_reply_is_silence(text):
        return "", False
    return text, data.get("truncated") is True


def transcribe_window(wav_bytes: bytes, *, post_fn: Optional[Callable] = None) -> str:
    """Text-only form of :func:`transcribe_window_full` (kept for callers
    that do not track truncation)."""
    return transcribe_window_full(wav_bytes, post_fn=post_fn)[0]


def _transcribe_with_retry(wav: bytes, *, post_fn, st: AudioIngestStats, sleep=time.sleep) -> Tuple[str, bool]:
    attempt = 0
    while True:
        try:
            return transcribe_window_full(wav, post_fn=post_fn)
        except TransientNodeError:
            if attempt >= WINDOW_RETRIES:
                raise
            attempt += 1
            st.retries += 1
            sleep(RETRY_SLEEP_S)


def iter_audio_chunks(
    file_path: Path,
    filename: str,
    *,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    window_seconds: float = WINDOW_SECONDS,
    window_overlap: float = WINDOW_OVERLAP_SECONDS,
    max_seconds: float = MAX_AUDIO_SECONDS,
    stats: Optional[AudioIngestStats] = None,
    post_fn: Optional[Callable] = None,
    window_done: Optional[Callable[[AudioIngestStats], None]] = None,
    max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES,
    sleep: Callable[[float], None] = time.sleep,
    total_budget_s: float = TOTAL_BUDGET_S,
    slot_ctx_fn: Optional[Callable[[], Optional[int]]] = None,
    cancel=None,
) -> Iterator[str]:
    """Yield timestamp-stamped transcript chunks from a recording.

    One bad window is retried once, then skipped and recorded as a GAP in
    ``stats.gaps``; it never sinks the whole recording. Three consecutive
    NODE failures (ffmpeg failures are the file's, and do not count) or an
    exhausted wall budget STOP the loop: ``stats.aborted`` says why, the
    rest of the timeline is one more gap, and everything yielded so far is
    kept by the caller — a 2-hour talk that lost its node at window 9 keeps
    windows 1–8 instead of throwing them away.

    §5AS (K1): ``cancel`` (a ``threading.Event``) is the tool call's stop. It is read before
    every window (the caller reads it once more after the last one) and FIRST in both
    failure branches: a window that fails once the stop is set is the stop's doing, not
    the file's or the node's — it raises `IngestCancelled` (the caller rolls back) and is
    neither logged nor booked as a failed window of the recording.
    """
    st = stats if stats is not None else AudioIngestStats()
    total = probe_duration_seconds(file_path)
    if total > max_seconds:
        st.truncated = True
        logger.warning("audio %s is %.1f min; ingesting only the first %.1f min",
                       filename, total / 60, max_seconds / 60)
        total = max_seconds
    st.total_seconds = total

    # §4RR: fit the window to the slot of the node the windows go to. An
    # injected ``post_fn`` is not that node, so it is only sized on request.
    # §4SL: whisper is not a llama slot — nothing to fit (and its server has no /props)
    if slot_ctx_fn is None and post_fn is None and not STT_URL:
        slot_ctx_fn = node_slot_ctx
    if slot_ctx_fn is not None:
        fitted = fit_window_seconds(window_seconds, slot_ctx_fn())
        if fitted < window_seconds:
            logger.info("audio ingest %s: %.0f s windows (the node's slot does not fit %.0f s)",
                        filename, fitted, window_seconds)
            window_seconds = fitted
            if window_overlap >= window_seconds:
                window_overlap = window_seconds / 4.0

    # Advance by (window - overlap) so consecutive windows share a seam.
    step = max(1.0, window_seconds - window_overlap)
    start = 0.0
    consecutive = 0
    covered_to = 0.0
    deadline = time.monotonic() + total_budget_s

    last_transient = False
    # §5BG: a file cut in the middle (a stopped download) still states its full length, and a window
    # past its real end is an empty clip that "transcribed" as silence: "10:00 of 10:00", SUCCESS.
    # Where the sound seemed to end; the windows after it say whether it did.
    ends_at: Optional[float] = None

    def _file_ends(at: float) -> None:
        if _sound_only_ends(file_path, at):
            st.note = f"The sound ends at {format_timestamp(at)}."
            return
        st.errors.append(f"{format_timestamp(at)}: the sound of the file ends here")
        st.gaps.append(f"{format_timestamp(at)}–{format_timestamp(total)} (the file ends at {format_timestamp(at)}, "
                       f"though it states {format_timestamp(total)}: it may be incomplete)")
        logger.warning("audio ingest %s: the sound ends at %s of the stated %s", filename,
                       format_timestamp(at), format_timestamp(total))

    def _stop(reason: str) -> None:
        # Report the REST of the timeline as one gap and stop. Nothing
        # already yielded is lost: the caller flushes what it holds and the
        # record says exactly what is missing and why. §4PI (R2-m3): the gap
        # starts where coverage ends, not 15 s inside the previous window.
        st.aborted = reason
        st.gaps.append(f"{format_timestamp(max(start, covered_to))}–{format_timestamp(total)} (not attempted: {reason[:80]})")
        logger.warning("audio ingest %s stopped at %s: %s", filename, format_timestamp(start), reason)

    while start < total:
        if _cancelled(cancel):
            raise IngestCancelled()
        duration = min(window_seconds, total - start)
        if duration < 0.5:  # a sliver at the tail carries nothing
            break
        end = start + duration
        if end <= covered_to:
            # The tail already lies inside the previous window's overlap:
            # transcribing it again is a full node round-trip for text the
            # store already holds (15 s of audio, ~60 s of nova).
            break
        # §4PI (R2-m3): a window that cannot FINISH inside the budget is not
        # started — one could cost ~33 min past the deadline before
        _floor = min(WINDOW_TIMEOUT_S, max(0.0, total_budget_s) / 4.0)
        if time.monotonic() + _floor > deadline:
            _stop(f"time budget of {format_timestamp(total_budget_s)} exhausted")
            break
        crumb = f"[{filename}] [{format_timestamp(start)}–{format_timestamp(end)}]"
        try:
            wav = extract_window_wav(file_path, start, duration)
        except Exception as exc:  # noqa: BLE001 — the FILE, not the node: never counts toward the abort
            if _cancelled(cancel):
                raise IngestCancelled() from exc
            if ends_at is not None:        # behind the end some containers cannot be cut at all
                start += step
                continue
            st.skipped_windows += 1
            cause = f"ffmpeg: {exc}"
            st.errors.append(f"{format_timestamp(start)}: {cause}")
            st.gaps.append(f"{format_timestamp(start)}–{format_timestamp(end)} ({cause[:80]})")
            logger.warning("audio window at %s failed: %s", format_timestamp(start), cause)
            if window_done:
                _safe(window_done, st)
            start += step
            continue
        real = _wav_seconds(wav)
        if real is not None and real < min(_MIN_CLIP_S, duration):
            # Nothing to send. The end of the file, unless a later window has sound again (a recorder
            # that was paused leaves such a hole): cutting one more is cheap, a lost half is not.
            if ends_at is None:
                ends_at = max(start, covered_to)
            start += step
            continue
        if ends_at is not None and start > ends_at + SHORT_WINDOW_S:
            st.gaps.append(f"{format_timestamp(ends_at)}–{format_timestamp(start)} (the file has no sound there)")
        ends_at = start + real if real is not None and real < duration - SHORT_WINDOW_S else None
        if ends_at is not None:
            end = ends_at
            crumb = f"[{filename}] [{format_timestamp(start)}–{format_timestamp(end)}]"
        try:
            text, cut = _transcribe_with_retry(wav, post_fn=post_fn, st=st, sleep=sleep)
        except Exception as exc:  # noqa: BLE001 — skip the window, not the file
            if _cancelled(cancel):
                raise IngestCancelled() from exc
            st.skipped_windows += 1
            consecutive += 1
            last_transient = isinstance(exc, TransientNodeError)
            cause = str(exc)
            st.errors.append(f"{format_timestamp(start)}: {cause}")
            st.gaps.append(f"{format_timestamp(start)}–{format_timestamp(end)} ({cause[:80]})")
            logger.warning("audio window at %s failed: %s", format_timestamp(start), cause)
            if window_done:
                _safe(window_done, st)
            start += step
            if consecutive >= max_consecutive_failures:
                # §4PI (R2-m2): say what happened — a node that is not
                # answering (transient faults) or one whose output was unusable
                # (an exhausted token budget / repetition loop, not retried)
                _stop(f"{consecutive} consecutive windows failed (last: {cause[:120]}) — "
                      + (f"the {_backend_name()} is not answering" if last_transient
                         else f"the {_backend_name()} returned unusable output"))
                break
            continue

        consecutive = 0
        st.windows += 1
        # Coverage = union of transcribed windows, NOT the sum of window
        # lengths (overlap over-reports) and NOT the max endpoint (a failed
        # middle window would vanish from the number). §4PI (R2-m1): a CUT
        # window is a gap, not coverage — "12:00 of 12:00 transcribed … NOT
        # transcribed: 0:00–12:00" was the contradiction.
        if not cut:
            st.seconds += end - max(start, covered_to)
        covered_to = max(covered_to, end)       # the window RAN; its tail is a gap, not a redo
        if cut:
            st.truncated_windows += 1
            # The speech server's cap is per ~35 s piece and is no setting of ours; its later pieces are kept.
            cap, lost = (("speech model's output cap", "part of it") if STT_URL
                         else (f"{WINDOW_MAX_TOKENS}-token budget", "tail"))
            st.errors.append(f"{format_timestamp(start)}: transcript cut short at the {cap}")
            st.gaps.append(f"{format_timestamp(start)}–{format_timestamp(end)} ({lost} cut at the "
                           f"{'output cap' if STT_URL else 'token budget'})")
        if text:
            st.chars += len(text)
            st.transcript.append((start, end, text))
            # Stamp the breadcrumb on EVERY piece so the embedded text itself
            # carries the timestamp, not just the metadata around it.
            for piece in semantic_split_text(text, chunk_size, chunk_overlap):
                piece = piece.strip()
                if piece:
                    st.chunks += 1
                    yield f"{crumb}\n{piece}"
        if window_done:
            _safe(window_done, st)
        start += step
    if ends_at is not None and not st.aborted and total - ends_at > SHORT_WINDOW_S:
        _file_ends(ends_at)


def _safe(cb, st) -> None:
    try:
        cb(st)
    except Exception:  # noqa: BLE001 — progress must never break ingest
        pass


def ingest_audio_streaming(
    file_path: Path,
    filename: str,
    memory_system,
    *,
    progress: Optional[Callable[[AudioIngestStats], None]] = None,
    **kwargs,
) -> AudioIngestStats:
    """Stream a recording into the vector store in bounded memory.

    Batches of ``BATCH_CHUNKS`` are flushed to ``ingest_document`` so peak RAM
    is one batch, not one recording. ``progress`` fires after EVERY window
    (the batch boundary is hours away for a talk). Returns the stats; raises
    on a fatal condition (unreadable file, embedding failure, the node down),
    never on one bad window. Ingests are serialised process-wide.

    §5AS (K1): ``cancel=<threading.Event>`` stops it between windows with
    `IngestCancelled`; the rollback below then runs as for any failure, so a stopped
    transcription leaves no document (it used to finish as a complete-looking one built
    from the windows done so far).
    """
    stats = AudioIngestStats()
    batch: List[str] = []
    flushed = 0

    def _flush() -> None:
        nonlocal batch, flushed
        if not batch:
            return
        ok, msg = ingest_batch(memory_system, filename, batch)
        if not ok:
            raise RuntimeError(f"embedding failed at chunk {flushed}: {msg}")
        flushed += len(batch)
        batch = []

    if not _INGEST_LOCK.acquire(timeout=0):
        logger.info("audio ingest %s: waiting for the running transcription to finish", filename)
        if not _INGEST_LOCK.acquire(timeout=LOCK_WAIT_S):
            raise RuntimeError(
                f"another transcription has held the {_backend_name()} for over "
                f"{format_timestamp(LOCK_WAIT_S)}; nothing was stored for '{filename}' — "
                f"try again when it finishes.")
    cancel = kwargs.get("cancel")
    try:
        if _cancelled(cancel):             # stopped while waiting for the lock
            raise IngestCancelled()
        for chunk in iter_audio_chunks(file_path, filename, stats=stats,
                                       window_done=progress, **kwargs):
            batch.append(chunk)
            if len(batch) >= BATCH_CHUNKS:
                _flush()
        if _cancelled(cancel):             # before the last write and the "complete" mark
            raise IngestCancelled()
        _flush()
        _done = getattr(memory_system, "clear_ingest_marker", None)
        if callable(_done):  # KB review 10-30 (I5): the document is complete
            _done(filename)
    except BaseException:
        # a failure part-way leaves no half-recording behind (§4MD M13)
        _rb = getattr(memory_system, "rollback_partial_document", None)
        if callable(_rb):
            _rb(filename)
        raise
    finally:
        _INGEST_LOCK.release()

    logger.info("audio ingest %s: %d windows, %.1f of %.1f min, %d chunks, %d skipped, %d cut",
                filename, stats.windows, stats.seconds / 60, stats.total_seconds / 60,
                stats.chunks, stats.skipped_windows, stats.truncated_windows)
    return stats
