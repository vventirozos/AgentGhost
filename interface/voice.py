"""Local voice loop for the web interface — STT on nova (whisper.cpp's
``whisper-server`` when ``GHOST_STT_URL`` is set, else the Gemma 4 audio
node), TTS via nova's tts-service for English when ``GHOST_TTS_URL`` is set
(Phonon, interface/tts-service) and the local macOS speech synthesiser otherwise.

**Since 2026-12-22 the speech server is interface/stt-service** (Cohere Transcribe 2,
same ``/inference`` call; ~9 s clips in 0.15-0.19 s against 2.7-3.5 s on Whisper).

**§4SL (2026-10-31): Whisper replaces Gemma for speech.** Measured on nova
with this module's exact Gemma request (FLEURS read speech, 16-bit WAV):
Greek WER 60.8 % / CER 40.9 % on Gemma — 30 of 100 clips came back in Latin
transliteration — against 12.2 % / 4.6 % on Whisper large-v3 q5_0 with tuned
Silero VAD (nova's com.local.whisper-server), English 6.6 % vs 5.2 %, median
9.1 s vs 3.4 s per clip. With
``GHOST_STT_URL`` set the Gemma path is not consulted at all (no fallback:
at 60 % Greek WER a fallback would hand the agent wrong words).

**Why this module exists.** The interface has shipped a complete push-to-talk
UI since 2026-07 (mic button, MediaRecorder, full touch lifecycle) whose two
endpoints proxied to a Raspberry-Pi "voice server" at ``PI_VOICE_URL``. That
host no longer exists — the default ``raspberrypi.local`` does not resolve and
the launcher's override ``http://disorder:8000`` resolves on the tailnet but
listens on nothing. So the mic button was a no-op against a dead node: the
classic silent-inoperative-subsystem shape. Both halves now run on
infrastructure that is actually live:

* **STT** — nova's llama-server (the same worker node the agent already uses),
  serving Gemma 4 E4B with an audio projector (``-mm``). Verified live
  2026-08-02: 25.0 audio tokens/sec, ~11x faster than real-time, no encoder
  window limit up to at least 6.3 minutes.
* **TTS** — the macOS ``say`` binary already on the box (184 voices).

Neither half needs extra hardware, an API key, or any egress: audio never
leaves the tailnet. That matters beyond convenience — keyless local
processing is the only speech path compatible with the operator's
no-identity-egress rule, so this capability cannot be bought, only built.

**Two traps encoded here, both measured rather than guessed:**

1. *The empty-response trap.* Gemma 4 emits thinking blocks that its chat
   template strips. With ``max_tokens`` too low the whole budget goes to
   thinking and the API returns EMPTY content with ``finish_reason="length"``
   — no error, just nothing. Measured: 256 tokens → ``''``; 1024 → correct.
   :func:`transcribe` detects that exact shape and raises instead of
   returning a silent empty transcript.
2. *Dialect.* Audio requires the OpenAI ``input_audio`` content part. The
   ``audio_url`` data-URI form that ``tools/vision.py`` uses for images is
   rejected by the node with ``400 unsupported content[].type``, so this is
   deliberately NOT a copy of the vision payload builder.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import shutil
import re
import tempfile
import time
import wave
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

# ── Configuration ────────────────────────────────────────────────────────
# Nova, addressed by TAILNET ip: macOS Tahoe's Local Network privacy silently
# drops a system daemon's packets to 192.168.x addresses before they hit the
# wire, and a dotless/mDNS hostname (`disorder`, `raspberrypi.local`) is what
# stranded the previous voice backend. utun/tailnet is exempt.
# The address is a SETTING, never a default here: the tree is published (12-08). Unset = no audio node.
AUDIO_NODE_URL = os.environ.get("GHOST_AUDIO_NODE_URL", "").strip().rstrip("/")
AUDIO_NODE_MODEL = os.environ.get("GHOST_AUDIO_NODE_MODEL", "gemma")
# The speech server's base URL (nova, tailnet ip, port 8090): interface/stt-service, which
# answers the same `/inference` as the whisper-server it replaced on 2026-12-22 (§4SL).
# Empty = the Gemma path above. STT_LANGUAGE goes to whisper as `language`:
# "auto" detects per clip (~0.8 s on nova); "el"/"en" skips detection.
STT_URL = os.environ.get("GHOST_STT_URL", "").strip().rstrip("/")
STT_LANGUAGE = os.environ.get("GHOST_STT_LANGUAGE", "").strip() or "auto"

def _env_num(name: str, default, cast=float):
    """Env override that cannot crash the process at IMPORT. See the twin in
    interface/server.py: a typo'd or EMPTY value made `float()` raise during
    module import, and under a KeepAlive LaunchDaemon that is a permanent,
    silent crash-loop (R3 lens A)."""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return cast(default)
    try:
        val = cast(raw)
    except (TypeError, ValueError):
        logging.getLogger("GhostInterface").warning(
            "%s=%r is not a number — using %s", name, raw, default)
        return cast(default)
    # Same positivity clamp as the twin in interface/server.py — it landed
    # there first and this copy was left behind (R5 lens A). Every consumer
    # here is a timeout or a ceiling: `GHOST_TTS_TIMEOUT_S=0` makes every
    # /api/tts fail with "'say' timed out after 0s".
    if val <= 0:
        logging.getLogger("GhostInterface").warning(
            "%s=%r is not positive — using %s", name, raw, default)
        return cast(default)
    return val


# Gemma path: per-slot context on nova is `--ctx-size 65536 / -np 4` = 16,384
# tokens since §4RR, and audio costs a measured 25.0 tok/s, so ~10 min is the
# hard ceiling there (Whisper has none). Push-to-talk clips are
# seconds long; this bound exists so a stray large upload fails fast and
# legibly instead of wedging a slot.
STT_MAX_SECONDS = _env_num("GHOST_STT_MAX_SECONDS", 900.0)
# Must clear the thinking-token budget — see trap 1 in the module docstring.
STT_MAX_TOKENS = _env_num("GHOST_STT_MAX_TOKENS", 2048, int)
STT_TIMEOUT_S = _env_num("GHOST_STT_TIMEOUT_S", 180.0)
# §5BG: a host that is off is known after this long; the limit above covered connecting too, and two
# such calls kept both slots for three minutes ("Voice is busy" for every later try).
STT_CONNECT_TIMEOUT_S = 2.0
# A clip of a conversation (turn=1): the page itself gives up after 20 s and asks again.
STT_TURN_TIMEOUT_S = 18.0


def stt_timeout(duration: float, *, turn: bool, slow: bool = False) -> httpx.Timeout:
    """How long the transcriber gets for a clip of ``duration`` seconds. A recording made by holding the
    button can be 15 minutes long: it gets its own length and more, up to GHOST_STT_TIMEOUT_S (a minute of
    speech takes the speech server about a second; a transcription of a document may be before it in the
    queue). ``slow``: the audio model behind GHOST_AUDIO_NODE_URL, which thinks before it writes."""
    read = min(STT_TIMEOUT_S, (60.0 if slow else 15.0) + max(0.0, duration))
    if turn:
        read = min(read, STT_TURN_TIMEOUT_S)
    return httpx.Timeout(read, connect=STT_CONNECT_TIMEOUT_S)


async def _post_clip(client, url: str, *, timeout: httpx.Timeout, **kw):
    """POST to the transcriber; one that is off or silent is a VoiceError that says so."""
    try:
        return await client.post(url, timeout=timeout, **kw)
    except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
        raise VoiceError("The speech service cannot be reached.", 503) from exc
    except httpx.TimeoutException as exc:
        raise VoiceError("The speech service did not answer in time.", 504) from exc


# §4ML: a clip this short is no speech the model can hear — at 0.2 s the
# audio model answered "The quick brown fox jumps over the lazy dog." 12
# times, and twice that reached the agent as the owner's words. Was 0.05 s.
STT_MIN_SECONDS = _env_num("GHOST_STT_MIN_SECONDS", 0.35)
# §4ML: voice work in flight at once, per kind (each STT = ffmpeg + temp dir
# + a nova call up to STT_TIMEOUT_S). Unbounded, one held key on the uConsole
# ran the server out of file descriptors (135 × "Too many open files"; chat
# failed with it). STT and TTS have SEPARATE pools — a reply being spoken
# must not be refused because someone is dictating — and each has a SHORT,
# BOUNDED wait list: a TTS sentence queues behind the previous one (the
# uConsole drops the rest of a reply's speech on a 429), while a burst past
# the wait list is refused at once with 429.
VOICE_MAX_CONCURRENT = max(1, _env_num("GHOST_VOICE_MAX_CONCURRENT", 2, int))
VOICE_MAX_WAITING = max(0, _env_num("GHOST_VOICE_MAX_WAITING", 4, int))
_VOICE_WAIT_S = {"stt": _env_num("GHOST_STT_SLOT_WAIT_S", 10.0),
                 "tts": _env_num("GHOST_TTS_SLOT_WAIT_S", 30.0)}


class _VoicePool:
    def __init__(self, kind: str):
        self.kind = kind
        self.sem = asyncio.Semaphore(VOICE_MAX_CONCURRENT)
        self.waiting = 0


_VOICE_POOLS = {"stt": _VoicePool("stt"), "tts": _VoicePool("tts")}


class _voice_slot:
    """Take a slot of ``kind`` ('stt' | 'tts'): at once when free; else wait
    up to that kind's wait time when the wait list has room; else 429."""
    def __init__(self, kind: str):
        self.pool = _VOICE_POOLS[kind]

    def _busy(self) -> "VoiceError":
        return VoiceError(f"Voice is busy ({VOICE_MAX_CONCURRENT} {self.pool.kind.upper()} "
                          f"request(s) running, {self.pool.waiting} waiting); try again "
                          f"in a moment.", 429)

    async def __aenter__(self):
        pool = self.pool
        if pool.sem.locked() and pool.waiting >= VOICE_MAX_WAITING:
            raise self._busy()
        pool.waiting += 1
        try:
            await asyncio.wait_for(pool.sem.acquire(), timeout=_VOICE_WAIT_S[pool.kind])
        except asyncio.TimeoutError:
            raise self._busy() from None
        finally:
            pool.waiting -= 1
        return self

    async def __aexit__(self, *exc):
        self.pool.sem.release()
        return False

# Female voice (operator preference, 2026-08-03; was "Samantha", itself a
# 2026-08-02 replacement for "Daniel", en_GB male). Ava (Premium) is a
# neural voice, a clear step up in naturalness from the compact synthesiser
# every other name here uses.
#
# ⚠ Unlike Samantha, Ava is NOT present on a stock macOS — it is a ~1 GB
# download (System Settings → Accessibility → Spoken Content → System Voice
# → Manage Voices…). The parenthesised suffix is part of the name and MUST
# be exact: bare "Ava" is a DIFFERENT, compact voice that also exists once
# the download completes, so a dropped suffix silently downgrades quality
# rather than erroring. On a box without the download, synthesize() falls
# back to the system default (see the VoiceError handler below) — speech
# survives, quality degrades, and the warning names the cause.
#
# Measured on this box 2026-08-03: 0.58s to synthesize a two-sentence chunk
# vs 0.48s for Samantha, so the premium model costs no meaningful latency
# against TTS_TIMEOUT_S.
#
# Alternatives, all verified working through synthesize(): "Samantha"
# (en_US, stock everywhere), "Sandy (English (UK))", "Karen" (en_AU),
# "Moira" (en_IE). List them with `say -v '?'`.
TTS_VOICE = os.environ.get("GHOST_TTS_VOICE", "Ava (Premium)")
# Greek text (2026-11-02, operator): Ava cannot read Greek script, so a Greek
# reply was spoken by an English voice. "Melina" (el_GR) ships with macOS.
# Empty = off. The choice is per /api/tts chunk (usually one sentence).
#
# The rule counts WORDS, not letters, after dropping URLs (review: the page
# leaves a link's URL in the text, so "Πηγή: Καθημερινή https://www.kathimerini.gr/…"
# was 14 Greek of 74 letters → Ava, the very failure this fixes). It leans
# Greek on purpose: Melina reading an English word is accented, Ava reading
# Greek is unintelligible. Greek voice when the chunk has ≥ 2 Greek words, or
# its Greek words are ≥ 30 % of its words. A Greek word has ≥ 2 Greek letters,
# so μ, σ², Ω and ΔG in an English formula are not Greek words.
# Stateless on purpose (review r2: a "keep the previous voice" memory was
# shared by every client and reply).
TTS_VOICE_EL = os.environ.get("GHOST_TTS_VOICE_EL", "Melina").strip()
GREEK_WORD_SHARE = 0.3
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_TOKEN = re.compile(r"\w+")


def _greek_letters(w: str) -> int:
    return sum(1 for ch in w if ch.isalpha() and ("\u0370" <= ch <= "\u03ff" or "\u1f00" <= ch <= "\u1fff"))


def tts_voice_for(text: str) -> str:
    """The `say` voice for one chunk (see the rule above)."""
    if not TTS_VOICE_EL:
        return TTS_VOICE
    # a word = a token with ≥ 2 real letters ("σ²" is one letter + a superscript)
    words = [w for w in _TOKEN.findall(_URL.sub(" ", text or ""))
             if sum(ch.isalpha() for ch in w) >= 2]
    greek = sum(1 for w in words if _greek_letters(w) >= 2)
    if greek >= 2 or (greek and greek >= GREEK_WORD_SHARE * len(words)):
        return TTS_VOICE_EL
    return TTS_VOICE


TTS_RATE = os.environ.get("GHOST_TTS_RATE", "")  # words/min; "" = voice default; `say` only
# 2026-11-07 (operator chose Phonon's Maeve by ear; Everly since 2026-12-08, Juniper since 2026-12-14 after a Lottie trial): English goes to nova's
# tts-service when this is set. Greek stays on `say`: Phonon is English only.
# GHOST_TTS_VOICE is then what speaks when the service fails, so a reply is
# never silent because nova is down. Empty = `say` for everything.
TTS_URL = os.environ.get("GHOST_TTS_URL", "").strip().rstrip("/")
TTS_KEY_FILE = os.environ.get("GHOST_TTS_KEY_FILE", "~/Data/AI/.tts_service_key")
# A sentence takes about 0.2 s, so this is only reached by a sick service. The
# connect limit is short because a powered-off nova would otherwise hold the
# first sentence of a reply for the whole timeout. Both limits are per phase.
TTS_REMOTE_TIMEOUT_S = _env_num("GHOST_TTS_REMOTE_TIMEOUT_S", 15.0)
TTS_CONNECT_TIMEOUT_S = _env_num("GHOST_TTS_CONNECT_TIMEOUT_S", 2.0)
# After a failure, skip the service for this long: a reply is many sentences,
# and each would otherwise wait out the failure before falling back.
TTS_RETRY_S = _env_num("GHOST_TTS_RETRY_S", 30.0)
_tts_remote_skip_until = 0.0
# The clients split replies into chunks and queue them (2026-12-14: the first
# sentence alone, then up to 3 sentences / ~300 characters within a paragraph,
# so the voice keeps one melody across them). The cap stops a pathological chunk from
# turning into a multi-minute synthesis job.
TTS_MAX_CHARS = _env_num("GHOST_TTS_MAX_CHARS", 2000, int)
TTS_TIMEOUT_S = _env_num("GHOST_TTS_TIMEOUT_S", 60.0)

# Verbatim transcription, NOT intent extraction. The transcript goes straight
# to the 35B agent, which is the thing that should be interpreting intent —
# summarising or "extracting the request" on the small model would discard
# information before the smart model ever sees it. Verbatim also keeps the
# spoken language intact (no forced translation), which matters for a
# bilingual operator: the agent handles either language fine.
# The phrasing is measured, not arbitrary — "Transcribe this audio exactly"
# truncated mid-sentence in testing, while this form returned complete text.
_STT_PROMPT = (
    "Write out every word spoken in this audio, from the first word to the "
    "last. Transcribe verbatim in whatever language is spoken — do not "
    "translate, summarise, or add commentary. Output only the spoken words. "
    "If there is no intelligible speech, reply with exactly: (no speech)"
)
_NO_SPEECH_SENTINEL = "(no speech)"


class VoiceError(RuntimeError):
    """A voice-pipeline failure with an HTTP status to surface to the client.

    ``status`` distinguishes "the caller sent something unusable" (4xx) from
    "our backend broke" (5xx) so the endpoint doesn't collapse both into a
    misleading 502 — the same client-vs-server confusion the 2026-07 audit
    fixed for the text-field-named-"file" case.
    """

    def __init__(self, message: str, status: int = 502) -> None:
        super().__init__(message)
        self.status = status


# Absolute fallbacks for binary lookup. THIS IS LOAD-BEARING: the interface
# runs under launchd, which hands a service a MINIMAL PATH
# (/usr/bin:/bin:/usr/sbin:/sbin) that does NOT include Homebrew. `say` lives
# in /usr/bin so it resolved fine, but ffmpeg/ffprobe live in
# /opt/homebrew/bin — so a bare shutil.which("ffmpeg") returned None and every
# STT request 503'd under the daemon while working perfectly from a shell.
# Same defect class as the node binary that was invisible under launchd PATH.
_BIN_PREFIXES = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin")


def resolve_binary(name: str) -> str | None:
    """Find an executable without trusting the inherited PATH.

    Order: explicit ``GHOST_<NAME>_BIN`` override → PATH → known install
    prefixes. Returns an absolute path, or None if genuinely absent.
    """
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


async def _run_binary(cmd: list[str], *, timeout: float, stdin: bytes | None = None
                      ) -> tuple[bytes, bytes]:
    """Run a binary with no shell involved, enforcing a wall-clock timeout.

    Every argument is passed as a list element, so operator/model text can
    never be interpreted as shell syntax.
    """
    resolved = resolve_binary(cmd[0])
    if not resolved:
        raise VoiceError(
            f"'{cmd[0]}' not found on PATH or in {', '.join(_BIN_PREFIXES)}. "
            f"Under launchd the PATH is minimal and excludes Homebrew — set "
            f"GHOST_{cmd[0].upper()}_BIN to an absolute path.", 503)
    cmd = [resolved, *cmd[1:]]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin), timeout=timeout)
    except asyncio.CancelledError:
        # §4ML: the request task was cancelled (server shutdown, a cancelled
        # caller) — the child must not outlive it (pipes, a temp dir).
        # uvicorn does NOT cancel a handler when the client merely hangs up;
        # that case is bounded by the timeout below and by the slot pools.
        proc.kill()
        try:
            await proc.wait()
        except BaseException:  # noqa: BLE001 — best effort reap
            pass
        raise
    except asyncio.TimeoutError:
        proc.kill()
        # Reap so the killed child doesn't linger as a zombie — the same
        # mechanism that made dead sandbox services look alive to `kill -0`.
        try:
            await proc.wait()
        except Exception:  # noqa: BLE001 — best effort reap
            pass
        raise VoiceError(f"'{cmd[0]}' timed out after {timeout:.0f}s.", 504) from None
    if proc.returncode != 0:
        detail = (err or b"").decode("utf-8", "replace").strip().splitlines()
        tail = detail[-1][:200] if detail else f"exit {proc.returncode}"
        raise VoiceError(f"'{cmd[0]}' failed: {tail}", 502)
    return out, err


async def transcode_to_wav16k(raw: bytes) -> bytes:
    """Convert ANY browser-produced audio container to 16 kHz mono PCM WAV.

    MediaRecorder emits WebM/Opus on most browsers and MP4/AAC on Safari;
    the audio encoder wants 16 kHz mono PCM. ffmpeg reads/writes via temp
    FILES rather than pipes on purpose: a WAV written to a non-seekable pipe
    carries a placeholder length in its header, which some decoders reject.
    """
    if not raw:
        raise VoiceError("Empty audio upload.", 400)
    with tempfile.TemporaryDirectory(prefix="ghost-stt-") as td:
        src = Path(td) / "in.bin"
        dst = Path(td) / "out.wav"
        src.write_bytes(raw)
        await _run_binary(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-i", str(src), "-ac", "1", "-ar", "16000", "-f", "wav", str(dst)],
            timeout=STT_TIMEOUT_S,
        )
        if not dst.exists() or dst.stat().st_size == 0:
            raise VoiceError("Audio transcode produced no output.", 502)
        return dst.read_bytes()


def wav_duration_seconds(wav_bytes: bytes) -> float:
    """Duration of a PCM WAV, parsed from its header rather than estimated."""
    try:
        with wave.open(io.BytesIO(wav_bytes)) as w:
            frames, rate = w.getnframes(), w.getframerate()
        return (frames / rate) if rate else 0.0
    except Exception as exc:  # noqa: BLE001 — malformed audio is a client error
        raise VoiceError(f"Unreadable WAV data: {exc}", 400) from exc


def _audio_message_payload(wav_bytes: bytes) -> dict:
    """Build the chat payload. Audio rides an ``input_audio`` part — see
    trap 2 in the module docstring for why this is not the vision shape."""
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    return {
        "model": AUDIO_NODE_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": _STT_PROMPT},
            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
        ]}],
        "temperature": 0.0,
        "max_tokens": STT_MAX_TOKENS,
    }


async def transcribe(raw: bytes, *, client, turn: dict | None = None) -> str:
    """Transcode an uploaded clip and transcribe it on the audio node.

    ``client`` is an httpx.AsyncClient supplied by the caller so the endpoint
    reuses the server's shared connection pool.

    Returns "" for genuinely speechless audio (the caller reports "transcribed
    nothing"); raises :class:`VoiceError` for every real failure, so a broken
    backend can never masquerade as silence.

    ``turn``: a dict to fill with ``ended`` (did the speaker seem to have finished?)
    when the speech server can tell; it stays empty otherwise.
    """
    async with _voice_slot("stt"):
        return await _transcribe(raw, client=client, turn=turn)


async def _transcribe(raw: bytes, *, client, turn: dict | None = None) -> str:
    wav = await transcode_to_wav16k(raw)
    duration = wav_duration_seconds(wav)
    if duration < STT_MIN_SECONDS:
        logger.info("STT: %.2fs clip is below the %.2fs floor — treated as silence",
                    duration, STT_MIN_SECONDS)
        return ""
    if duration > STT_MAX_SECONDS:
        raise VoiceError(
            f"Audio is {duration / 60:.1f} min; the limit is "
            f"{STT_MAX_SECONDS / 60:.0f} min per request "
            + ("(raise GHOST_STT_MAX_SECONDS)." if STT_URL else
               "(raise GHOST_STT_MAX_SECONDS, but nova's per-slot context caps "
               "a single request near 10 min of audio)."), 413)

    if STT_URL:
        return await _transcribe_whisper(wav, duration, client=client, turn=turn)
    if not AUDIO_NODE_URL:
        raise VoiceError("No speech-to-text service is configured: set GHOST_STT_URL (stt-service) "
                         "or GHOST_AUDIO_NODE_URL (an audio-capable llama-server).", 503)

    resp = await _post_clip(client, f"{AUDIO_NODE_URL}/v1/chat/completions", json=_audio_message_payload(wav),
                            timeout=stt_timeout(duration, turn=turn is not None, slow=True))
    if resp.status_code != 200:
        body = (resp.text or "")[:200]
        raise VoiceError(f"Audio node returned HTTP {resp.status_code}: {body}", 502)
    try:
        data = resp.json()
        choice = data["choices"][0]
        # `or ""` rather than .get(default): the API sends an explicit
        # content: null, for which .get's default never fires.
        text = (choice["message"].get("content") or "").strip()
        finish = choice.get("finish_reason")
    except (KeyError, IndexError, ValueError) as exc:
        raise VoiceError(f"Malformed response from audio node: {exc}", 502) from exc

    if not text:
        # THE trap: thinking tokens ate the whole budget. Fail loudly — a
        # silent "" here would be indistinguishable from silence and would
        # send an empty prompt to the agent.
        if finish == "length":
            raise VoiceError(
                "Transcription returned no text: the model's thinking tokens "
                f"consumed the entire {STT_MAX_TOKENS}-token budget "
                "(finish_reason=length). Raise GHOST_STT_MAX_TOKENS.", 502)
        return ""
    if text.lower().startswith(_NO_SPEECH_SENTINEL):
        return ""
    logger.info("STT: %.1fs audio -> %d chars", duration, len(text))
    return text


#: whisper's own non-speech tags ([BLANK_AUDIO], (music), [Μουσική]…); a reply
#: with no word outside them ("[BLANK_AUDIO]", "♪", " .") is silence. Twin of
#: `audio_ingest.whisper_reply_is_silence` (this process cannot import ghost_agent).
_WHISPER_TAG = re.compile(r"[\[(][^\])]{0,40}[\])]")


async def _transcribe_whisper(wav: bytes, duration: float, *, client, turn: dict | None = None) -> str:
    """§4SL: one clip through whisper.cpp's ``/inference`` (multipart).

    The server answers ``{"text": …}``; a failure arrives either as a non-200
    or as a 200 carrying ``{"error": …}`` — both are a VoiceError, never "".
    Segment line breaks are joined with spaces: the agent receives what was
    said, as one message, exactly as the Gemma path delivered it."""
    resp = await _post_clip(
        client, f"{STT_URL}/inference",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"response_format": "json", "temperature": "0.0", "language": STT_LANGUAGE,
              **({"turn": "1"} if turn is not None else {})},
        timeout=stt_timeout(duration, turn=turn is not None))
    if resp.status_code != 200:
        raise VoiceError(f"Speech server returned HTTP {resp.status_code}: {(resp.text or '')[:200]}", 502)
    try:
        data = resp.json()
    except ValueError as exc:
        raise VoiceError(f"Malformed response from the speech server: {exc}", 502) from exc
    if not isinstance(data, dict):
        raise VoiceError("Malformed response from the speech server: not a JSON object", 502)
    if data.get("error"):
        raise VoiceError(f"Speech server error: {str(data['error'])[:200]}", 502)
    text = " ".join(str(data.get("text") or "").split())
    if not re.search(r"\w", _WHISPER_TAG.sub(" ", text)):
        return ""
    if turn is not None and isinstance(data.get("ended"), bool):
        turn["ended"] = data["ended"]
    if data.get("truncated") is True:
        logger.warning("STT: the model ran into its output cap on a %.1fs clip; the text may be cut or repeat itself",
                       duration)
    logger.info("STT: %.1fs audio -> %d chars", duration, len(text))
    return text


async def synthesize(text: str, *, client=None) -> bytes:
    """Render text to WAV bytes: English on nova's tts-service when ``client``
    is given and ``GHOST_TTS_URL`` is set, everything else with the local
    macOS speech synthesiser.

    ``say`` gets its text via a FILE (``say -f``), never argv or a shell string:
    agent replies routinely contain quotes, backticks and newlines, and this
    keeps all of it inert.
    """
    text = (text or "").strip()
    if not text:
        raise VoiceError("No text to speak.", 400)
    async with _voice_slot("tts"):
        return await _synthesize(text, client=client)


# ── Text for Phonon (2026-12-14) ─────────────────────────────────────────
# Phonon's own normaliser (ptts.normalize) drops an em dash entirely and turns "..." into ".", so an aside
# or a trailing thought ran straight on or became a full stop; the web client also deleted parentheses.
# A comma is the pause the model does say, so dashes, ellipses and parentheses become commas here. The web
# client does the same before it sends (dash/shared.js `_speechProse`, kept identical: a test runs both on the same
# strings), and this pass catches every other client (the handheld). Running it twice changes nothing.
# Order matters: a link keeps its label before brackets go; parentheses go before the dashes (so a comma they
# leave is seen by the hyphen rule, and a second pass changes nothing); an ellipsis that ends the text or comes before a
# capital (not "I") is a full stop, any other a comma; a hyphen is a dash only between spaces and not between digits
# ("5 - 3" stays arithmetic); en dash between spaces is a dash ("1990–2000" stays a range).
_SPEECH_SWAPS = (
    (re.compile("[`\u200b]+"), ""),                              # code ticks; the web client's mid-line mark
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), " "),                  # an image says nothing
    (re.compile(r"\[([^\]]*)\]\([^)\s]*\)"), r"\1"),               # a link says its label
    (re.compile(r"(?<=[^\W_])[\[\]]+(?=[^\W_])"), " "),              # "disk[0]" is two words
    (re.compile(r"[\[\]]"), ""),
    (re.compile(r"\s*[()]\s*"), ", "),
    (re.compile(r"(?:\.{3,}|…)(?=\s*$)"), "."),
    (re.compile(r"(?:\.{3,}|…)(?=\s+(?!I\b)[A-Z])"), "."),
    (re.compile(r"\s*(?:\.{3,}|…)\s*"), ", "),
    (re.compile(r"\s*[—―]\s*"), ", "),
    (re.compile(r"\s+–\s+"), ", "),
    (re.compile(r"(?<![\d\s])\s+-\s+(?![\d\s])"), ", "),
    (re.compile(r"\s+"), " "),
    # tidy what the swaps leave
    (re.compile(r"\s+,"), ","),
    (re.compile(r",(?:\s*,)+"), ","),
    (re.compile(r",\s*([.?!;:])"), r"\1"),
    (re.compile(r"([.?!;:])\s*,"), r"\1 "),
    (re.compile(r"([?!])\s*\.(?!\.)"), r"\1"),
    (re.compile(r"^[\s,]+|[\s,]+$"), ""),
    (re.compile(r"\s+"), " "),
)


def speech_text(text: str) -> str:
    """``text`` as Phonon should read it: dashes, ellipses and parentheses as commas (see above)."""
    s = str(text or "")
    for _ in range(4):               # until nothing changes: a tidy can space out a dash the swaps then see
        before = s
        for pattern, repl in _SPEECH_SWAPS:
            s = pattern.sub(repl, s)
        if s == before:
            break
    s = s.strip()
    return s if any(ch.isalnum() for ch in s) else ""


async def _speak_on_service(text: str, client) -> bytes | None:
    """The WAV from nova's tts-service, or None to fall back to `say`. The log
    names the failure and never the text."""
    global _tts_remote_skip_until
    if time.monotonic() < _tts_remote_skip_until:
        return None
    try:
        key = Path(TTS_KEY_FILE).expanduser().read_text().strip()
        resp = await client.post(f"{TTS_URL}/speak", json={"text": text},
                                 headers={"X-Tts-Service-Key": key},
                                 timeout=httpx.Timeout(TTS_REMOTE_TIMEOUT_S,
                                                       connect=TTS_CONNECT_TIMEOUT_S))
        if resp.status_code in (400, 413, 422):
            # this sentence's problem ("✅" has nothing to speak): the service
            # is fine, so the next sentence still goes to it
            return None
        if resp.status_code != 200:
            reason = f"HTTP {resp.status_code}"
        elif not resp.content.startswith(b"RIFF"):
            reason = "the answer is not a WAV"
        else:
            return resp.content
    except Exception as exc:  # noqa: BLE001 - degraded speech beats silence
        reason = type(exc).__name__
    _tts_remote_skip_until = time.monotonic() + TTS_RETRY_S
    logger.warning("tts-service failed (%s): `say` speaks for the next %.0f s",
                   reason, TTS_RETRY_S)
    return None


async def _synthesize(text: str, *, client=None) -> bytes:
    if len(text) > TTS_MAX_CHARS:
        text = text[:TTS_MAX_CHARS].rsplit(" ", 1)[0] + "…"
    if TTS_URL and client is not None and tts_voice_for(text) == TTS_VOICE:
        spoken = speech_text(text)       # `say` reads dashes and brackets well: only Phonon gets the commas
        audio = await _speak_on_service(spoken, client) if spoken else None
        if audio is not None:
            return audio
    with tempfile.TemporaryDirectory(prefix="ghost-tts-") as td:
        txt = Path(td) / "say.txt"
        out = Path(td) / "say.wav"
        txt.write_text(text, encoding="utf-8")
        base = ["say", "-f", str(txt), "-o", str(out), "--data-format=LEI16@22050"]
        if TTS_RATE:
            base[1:1] = ["-r", TTS_RATE]
        chosen = tts_voice_for(text)
        try:
            await _run_binary([*base[:1], "-v", chosen, *base[1:]],
                              timeout=TTS_TIMEOUT_S)
        except VoiceError as e:
            # An unknown/uninstalled voice name made `say` exit non-zero, which
            # killed ALL speech — a one-character typo in GHOST_TTS_VOICE, or a
            # voice absent from a given macOS build, took the whole feature
            # down. Fall back to the system default voice: degraded output
            # beats silence, and the warning names the real cause.
            #
            # ⚠ ONLY for the non-zero-exit case. A bare `except VoiceError`
            # also caught the 504 TIMEOUT and the 503 missing-binary, blamed
            # both on the voice name, and RETRIED — taking the request to
            # 2 x TTS_TIMEOUT_S (120s) for a `say` that was already hanging
            # (R3 lens A).
            if getattr(e, "status", None) != 502:
                raise
            logger.warning("TTS voice %r unavailable — falling back to the "
                           "system default. Check `say -v '?'`.", chosen)
            await _run_binary(base, timeout=TTS_TIMEOUT_S)
        if not out.exists() or out.stat().st_size == 0:
            raise VoiceError("Speech synthesis produced no audio.", 502)
        return out.read_bytes()
