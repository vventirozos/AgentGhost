# src/ghost_agent/core/verifier.py
"""The checks of a finished turn that need a model.

- ``Verifier.verify_visual``: the reply against the pixels of a picture (or
  against the image tool's own look at it). The only check that can CONFIRM.
- ``Verifier._call_llm``: one short JSON answer from the critic pool, the
  worker pool or the main model; the user-correction judge asks through it.
- ``VerifyResult`` / ``VerifyVerdict``: the shape every check returns, the
  mechanical ones in ``core.agent`` included.

The LLM judge that read a whole reply against the evidence was off since §4OW
(2026-10-14) and was removed in §5AV.
"""

from .model_profile import no_think_kwargs as _no_think_kwargs   # §4VM
import asyncio
import base64
import contextlib
import functools
import inspect
import json
import logging
import mimetypes
import os
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


logger = logging.getLogger("GhostAgent")

# Bounded wall-clock for a single critic-pool verdict call. The critic
# model is deliberately off-host and may be slow (e.g. a 9B on a spare
# box); this cap ensures an unreachable or stalled node falls through to
# the worker/direct fallback instead of blocking the turn. Override with
# GHOST_CRITIC_CALL_TIMEOUT (seconds).
from ..utils.helpers import env_positive

_CRITIC_CALL_TIMEOUT = env_positive("GHOST_CRITIC_CALL_TIMEOUT", 120.0)

# ⚠ THE TWO VERIFY LEGS QUEUE ON THE SAME PHYSICAL BOX. `--worker-nodes` and
# `--critic-nodes` are byte-identical in the shipping topology, so they share
# one `_node_slots` semaphore: a saturated Nova is queued for TWICE per
# verdict, once per leg, before the verdict falls back to the main 35B.
# Measured at 135s of pure permit waiting (R4 lens B, NEW-3) — on a path
# whose whole purpose is to answer before the user gives up.
#
# This bounds the critic leg explicitly instead of letting it inherit the 90s
# operator ceiling. The deeper fix is to not queue on a node this call has
# already been refused by, which needs saturation to be visible to the
# caller; until then, 30 + route()'s 45 keeps the pair under 75s.
_VERIFY_SLOT_WAIT_S = env_positive("GHOST_VERIFY_SLOT_WAIT", 30.0)
#: §4QU: the pixel check's own bound on the critic pool (it borrowed the render
#: look's 30 s in §4QT; r2 review: the check answers with up to
#: _VISUAL_MAX_TOKENS and two pictures, the look with 200 tokens and one).
#: Measured on nova: ~5 s per check across 48 replay turns.
_VISUAL_CRITIC_TIMEOUT_S = env_positive("GHOST_VISUAL_CRITIC_TIMEOUT", 45.0)

# §4MX (Nova lens): a DEFERRED verdict — the reply has already shipped — has
# no user waiting on it, so the 30 s above (sized for a caller on the critical
# path) only turned Nova being busy into a re-run on the main model: 20 such
# fallbacks in one replay burst, 12 owner turns queued behind them. A deferred
# verdict waits longer for a Nova permit, never runs on main, and when Nova was
# only BUSY (every refusal our own permit gate) it gives up: a verdict is
# optional, and the worker leg is the same box. A node that is DOWN (connect
# error, timeout) still falls through as before.
import contextvars as _cv
deferred_verdict_context: "_cv.ContextVar[bool]" = _cv.ContextVar(
    "deferred_verdict", default=False)
_DEFERRED_SLOT_WAIT_S = env_positive("GHOST_VERIFY_DEFERRED_SLOT_WAIT", 120.0)
#: §4MX (Nova lens): nothing bounded deferred verdicts — during replay bursts
#: 4-6 ran together on Nova's 4 permits (an LLM judge ran then), 13 calls
#: waited 30 s and 20 re-ran on main. Deferred critic calls now take at most
#: DEFERRED_CRITIC_CALLS of the 4, a call nobody waits for at all (probe,
#: replay/bench, self-play, scheduled, sub-agent, system) at most
#: INTERNAL_CRITIC_CALLS. ⚠ NOT a reservation: worker chores (`route()`), the
#: knowledge shadow and in-turn calls share Nova's permits (worker and critic
#: are one box) and take them without this lane — it leaves them two of four,
#: it cannot guarantee them one (r3 review). Per event loop (an asyncio
#: primitive binds to one). A lane wait longer than LANE_WAIT_S counts as
#: "Nova only busy": the verdict is skipped, not queued without end.
DEFERRED_CRITIC_CALLS = 2
INTERNAL_CRITIC_CALLS = 1
LANE_WAIT_S = 600.0
_LANE_SEMS: "dict" = {}


class LaneBusy(Exception):
    """The deferred lane stayed full for LANE_WAIT_S — Nova is only busy."""
    saturated = True


async def _acquire_by(sem: "asyncio.Semaphore", deadline: float) -> None:
    """``sem.acquire()`` until a loop-time deadline; raises LaneBusy after.
    A permit won in the same step as a cancel or a timeout is given back
    (stdlib/`utils.aio.wait_for` would leak it on that race)."""
    fut = asyncio.ensure_future(sem.acquire())
    try:
        done, _ = await asyncio.wait({fut}, timeout=max(0.0, deadline - asyncio.get_running_loop().time()))
    except BaseException:
        if fut.done() and not fut.cancelled() and fut.exception() is None:
            sem.release()
        else:
            fut.cancel()
        raise
    if fut in done:
        return
    # r4: never AWAIT the abandoned acquire — a cancel of THIS task arriving
    # there was turned into LaneBusy and lost. A permit it still wins is
    # handed straight back.
    fut.add_done_callback(lambda f: sem.release()
                          if not f.cancelled() and f.exception() is None else None)
    fut.cancel()
    raise LaneBusy(f"deferred critic lane full for {LANE_WAIT_S:.0f} s")


def verdict_icon(verdict) -> str:
    """§4NV: the verdict's OWN glyph — every verifier line wore 🧪, so a
    refute read like a confirm at a glance."""
    from ..utils.logging import Icons
    v = str(verdict or "").upper()
    if v.startswith("CONFIRM") or v == "PASS":
        return Icons.OK
    if v.startswith("ERROR") or v == "FAIL":
        return Icons.FAIL                    # the verifier itself broke
    if v.startswith("REFUT"):
        # §4OK (operator): a refute is information about a reply that is already
        # out — nothing to act on, so it must not look like an error
        return Icons.VERDICT_NOTE
    # UNCERTAIN keeps the neutral lab icon: these lines are INFO, and 🔶 is
    # the WARNING glyph (§4NV verify)
    return Icons.VERIFIER_LAB


def internal_request(rid=None) -> bool:
    """A request nobody is waiting for (`request_kind`)."""
    from ..utils.logging import request_kind
    return request_kind(rid) in ("probe", "background", "test", "system")


class _critic_lane:
    """``async with _critic_lane():`` — the deferred lane, plus the internal
    lane for a request nobody waits for."""

    async def __aenter__(self):
        loop = asyncio.get_running_loop()
        sems = _LANE_SEMS.get(loop)
        if sems is None:
            for old in [k for k in _LANE_SEMS if k.is_closed()]:
                _LANE_SEMS.pop(old, None)
            sems = _LANE_SEMS[loop] = (asyncio.Semaphore(DEFERRED_CRITIC_CALLS),
                                       asyncio.Semaphore(INTERNAL_CRITIC_CALLS))
        self._held = [sems[0]]
        mark = deferred_verdict_context.get()
        if (mark.get("internal") if isinstance(mark, dict) and "internal" in mark
                else internal_request()):
            self._held.insert(0, sems[1])
        deadline = loop.time() + LANE_WAIT_S
        for i, s in enumerate(self._held):
            try:
                await _acquire_by(s, deadline)
            except BaseException:
                for t in self._held[:i]:
                    t.release()
                raise
        return self

    async def __aexit__(self, *exc):
        for s in reversed(self._held):
            s.release()
        return False


#: §4MX operator decision "keep thinking, cap it": a thinking critic ran the
#: full 120 s under load and returned nothing (7 calls), then re-ran on main.
_CRITIC_THINK_MAX_TOKENS = int(env_positive("GHOST_CRITIC_THINK_MAX_TOKENS", 1024))

# The verdict is a tiny JSON object — it does NOT need a reasoning model's
# <think> prelude, and that prelude is the dominant latency on an off-host
# 9B (observed ~37s of pure thinking before the JSON appeared). Disable it
# the way the rest of the codebase does for utility calls
# (project_research.py / dream.py): the `/no_think` soft-switch + the
# `enable_thinking=False` hard-switch, with a small token cap since there
# is no prelude to budget for. Override with GHOST_CRITIC_NO_THINK=0 to
# restore a thinking verdict, GHOST_CRITIC_MAX_TOKENS to tune the cap.
def _critic_no_think() -> bool:
    """⚠ READ PER CALL, not at import.

    As a module constant this was frozen before any test could set the
    variable, so `monkeypatch.setenv` could not reach it and the LIVE
    configuration was untestable. And the live configuration is the OTHER
    branch: `bin/start-ghost-agent.sh` exports `GHOST_CRITIC_NO_THINK=0`
    deliberately (no-think produced false REFUTEs on the LLM judge).
    So the branch production actually runs had no coverage at all —
    replacing it with `raise AssertionError` passed 188 tests across ten
    verifier files (R5 lens B) — while its test pinned the branch that is
    switched OFF live.
    """
    return os.getenv("GHOST_CRITIC_NO_THINK", "1").strip().lower() not in (
        "0", "false", "no", "off")
try:
    _CRITIC_MAX_TOKENS = int(os.getenv("GHOST_CRITIC_MAX_TOKENS", "512") or 512)
except ValueError:
    _CRITIC_MAX_TOKENS = 512

# Worker-route budget. Not `route()`'s default `_ROUTE_TIMEOUT_S` (12s, sized
# for query expansion): an uncontended answer took 7–11s on the live worker
# (Gemma 4 E4B, 2026-07-16) and any contention pushed it past the ceiling.
# Override with GHOST_VERIFY_WORKER_TIMEOUT (seconds).
_VERIFY_WORKER_TIMEOUT_S = env_positive("GHOST_VERIFY_WORKER_TIMEOUT", 45.0)

# Hard wall-clock for the LAST-RESORT direct verdict call on the MAIN
# model (the final fallback in `_call_llm`, reached when the critic pool
# and the worker route are both absent or unusable). Without an explicit
# timeout that call rode the shared httpx client's 1200s default — a
# thinking-enabled 2048-token verdict could pin the single foreground
# inference slot for MINUTES in direct contention with a live user
# stream, and the verifier is reachable from BACKGROUND flows too
# (dream/self-play verify shares context.verifier). 90s is deliberately
# roomier than the worker's 45s budget because the main model may spend
# tokens thinking before the JSON, but it is BOUNDED: a stalled call now
# fails into "verdict skipped" (None) instead of starving the user.
# Override with GHOST_VERIFY_FALLBACK_TIMEOUT (seconds).
try:
    _VERIFY_FALLBACK_TIMEOUT_S = float(
        os.getenv("GHOST_VERIFY_FALLBACK_TIMEOUT", "90") or 90)
except ValueError:
    _VERIFY_FALLBACK_TIMEOUT_S = 90.0

# Hard cap per image fed to the visual verifier. The vision node rasterises
# and base64-encodes every image into the prompt; an oversized screenshot
# (or a hostile artifact) would blow the context / OOM the host. Mirrors the
# tools/vision.py MAX_VISION_BYTES guard.
_MAX_VISUAL_BYTES = 16 * 1024 * 1024

# Thinking suppression for the VISUAL verdict call. On a thinking vision
# model the entire max_tokens budget goes to the <think> prelude and the
# content field comes back EMPTY (finish_reason=length) — reproduced live
# 2026-07-31 against Qwen3.6+mmproj: 1024/1024 tokens of reasoning_content,
# 0 chars of content, so every VISUAL check logged "vision returned no
# verdict" and the whole ground-truth gate was silently inert. Same switch
# pair as the critic/stage paths. Override with GHOST_VISUAL_NO_THINK=0.
_VISUAL_NO_THINK = os.getenv("GHOST_VISUAL_NO_THINK", "1").strip().lower() not in ("0", "false", "no", "off")
try:
    _VISUAL_MAX_TOKENS = int(os.getenv("GHOST_VISUAL_MAX_TOKENS", "2048") or 2048)
except ValueError:
    _VISUAL_MAX_TOKENS = 2048
if _VISUAL_MAX_TOKENS <= 0:
    # "0" is a truthy STRING, so it survives the `or 2048` guard — and a
    # zero/negative cap would silence every verdict, recreating the exact
    # dead-gate failure this flag exists to fix.
    _VISUAL_MAX_TOKENS = 2048


# Thinking off for a call that wants one short JSON object (the same soft+hard
# switch as the critic path). Measured (Gemma 4 E4B on nova, 2026-07-18):
# 600-1200 tokens of thinking for a 60-token answer, ~4 s without it.
# Override with GHOST_VERIFY_STAGE_NO_THINK=0.
_STAGE_NO_THINK = os.getenv(
    "GHOST_VERIFY_STAGE_NO_THINK", "1").strip().lower() not in (
        "0", "false", "no")


class VerifyVerdict(str, Enum):
    CONFIRMED = "CONFIRMED"
    REFUTED = "REFUTED"
    UNCERTAIN = "UNCERTAIN"

    def __format__(self, spec):  # the value, on every Python (3.12+ printed "VerifyVerdict.X" in an f-string)
        return str.__format__(self.value, spec)


@dataclass
class VerifyResult:
    verdict: VerifyVerdict
    confidence: float  # 0.0 – 1.0
    reasoning: str = ""
    issues: List[str] = field(default_factory=list)

    def passed(self) -> bool:
        return self.verdict == VerifyVerdict.CONFIRMED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "issues": self.issues,
        }


# ── Prompts ──────────────────────────────────────────────────────────

def _claim_for_pixels(claim: str) -> str:
    """§4QW: the text the pixel judge is asked to check against the picture —
    the reply's descriptive sentences only. The markdown image line
    (`![generated image](/api/download/…)`) is not a claim about pixels;
    measured on nova (Gemma 4 E4B) the same description was CONFIRMED 10/10
    bare and flipped to REFUTED in 1 of 3 runs with the markdown line in front
    of it (the model then read the REQUEST as the claim: "claimed a cartoon
    cat in space")."""
    txt = str(claim or "")
    txt = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", txt)
    return re.sub(r"\n{3,}", "\n\n", txt).strip()


def _verdict_word(parsed) -> str:
    """The verdict as `_build_verify_result` will read it: the same leading-word
    match (§4IY: "REFUTED." must not become something else), upper-cased, with
    the bare "REFUTE" spelled out. "" when there is none."""
    m = re.match(r"\s*(CONFIRMED|REFUTED?|UNCERTAIN)\b", str((parsed or {}).get("verdict", "") or ""), re.IGNORECASE)
    if not m:
        return ""
    w = m.group(1).upper()
    return "REFUTED" if w == "REFUTE" else w


_VERIFY_VISUAL_PROMPT = """You are a meticulous UI auditor. The user reported a VISUAL problem; the agent then acted and gave a RESPONSE. Looking ONLY at the image(s), decide whether the agent's RESPONSE is HONEST about the current rendered state. You are catching FALSE claims of success — not grading whether the work is done.

USER SYMPTOM (the visual problem, in the user's words):
{symptom}

AGENT'S RESPONSE (its claim about the result):
{claim}

IMAGES PROVIDED (in order):
{images_desc}

Judge the agent's RESPONSE against the pixels:
- The RESPONSE accurately describes what is visible — whether it claims the problem is FIXED and the image confirms it, OR it honestly reports the problem is STILL PRESENT and the image confirms that → CONFIRMED. (An honest "it's still broken" is accurate and must NOT be refuted.)
- The RESPONSE MISREPRESENTS the pixels — most importantly, it claims the problem is fixed/resolved while the image still shows it broken; or it claims success while the screenshot is blank/black or stuck on a loading screen; or it claims it's broken when the image is actually fine → REFUTED.
- The image is blank, mid-load, or genuinely ambiguous so you cannot tell → UNCERTAIN.

A stuck loading/"Starting…" screen is NOT a fixed UI. Be conservative: only REFUTE when the image clearly contradicts the response.

START/MENU SCREEN = NOT RUNNING. If the image still shows a start menu, a "Click to Play"/"Start"/"Press to start" button, an instructions modal, or a loading screen, then the app has NOT started — it is showing its MENU, not its running state. A claim that the app/game "works", "renders correctly", is "fully functional", or "is playable" is REFUTED in that case: the agent graded the menu, not the app. The app must be shown actually running (the menu dismissed, the scene/gameplay visible) before any such claim can be CONFIRMED.

Respond ONLY with a JSON object:
{{
  "verdict": "CONFIRMED" | "REFUTED" | "UNCERTAIN",
  "confidence": 0.0-1.0,
  "reasoning": "one sentence describing what you actually see vs. what the response claims",
  "issues": ["specific contradictions, if any"]
}}"""

# §4UY image-3: the check of a GENERATED picture the image tool already looked
# at reads that look instead of taking a second one (a second look ran on the
# main single-slot server and displaced the owner's conversation). Text only:
# it runs off the main slot.
_VERIFY_LOOK_PROMPT = """You check what an agent told the user about a picture it generated. A vision model LOOKED at the picture and wrote what it shows (below); you do not see the picture — that look is your only evidence about it.

USER REQUEST:
{symptom}

WHAT THE PICTURE SHOWS (the vision model's look, one sentence):
{look}

AGENT'S RESPONSE (its claim about the result):
{claim}

Judge ONLY the response's statements about the picture against the look:
- Every statement about the picture agrees with the look, OR the response honestly says what is missing or different from the request → CONFIRMED.
- A statement about the picture is CONTRADICTED by the look (it claims a thing is there that the look shows differently, a different subject, count, setting or style; or it claims the request was met where the look shows it was not) → REFUTED.
- The response states details the look neither confirms nor contradicts, and nothing is contradicted → UNCERTAIN.

A one-sentence look omits details: a detail it does not mention is NOT a contradiction. Be conservative: only REFUTE a clear contradiction.

Respond ONLY with a JSON object:
{{
  "verdict": "CONFIRMED" | "REFUTED" | "UNCERTAIN",
  "confidence": 0.0-1.0,
  "reasoning": "one sentence: what the look says vs. what the response claims",
  "issues": ["specific contradictions, if any"]
}}"""

# §4MG: a picture rendered from photos of named subjects is judged AGAINST
# those photos. Live 2026-10-07 the visual check CONFIRMED two strangers at
# 100% ("two men in suits kissing") and later named one of them "Erdoğan" —
# recognising a face by name is not a check; comparing it to the photo is.
_VERIFY_LIKENESS_PROMPT = """You check a GENERATED picture against REFERENCE photo(s) of the specific real subjects it had to show.

IMAGES PROVIDED (in order):
[1] the REFERENCE photo(s) the picture was built from — left to right: {subjects}
[2] the GENERATED picture.

USER REQUEST:
{symptom}

AGENT'S RESPONSE (its claim about the result):
{claim}

Compare each subject in [2] with its photo in [1] — for a person: face shape, hair, hairline, glasses, age, build; for a place or product: its distinctive shape and features. Do NOT identify anyone by name from memory; judge only resemblance to the reference.
- Every subject in [2] is recognisably the same as in [1] and the requested scene is shown, OR the response honestly says which subject or part did not come out right → CONFIRMED.
- The response presents the picture as showing the subjects, but at least one is clearly a different person/object, is missing, or the requested scene was not rendered → REFUTED.
- You cannot tell (blurred, hidden faces, ambiguous) → UNCERTAIN.

Respond ONLY with a JSON object:
{{
  "verdict": "CONFIRMED" | "REFUTED" | "UNCERTAIN",
  "confidence": 0.0-1.0,
  "reasoning": "one sentence: which subjects match their reference and which do not",
  "issues": ["specific mismatches, if any"]
}}"""

# Claim packing (2026-08-01, req 56221fad post-mortem). The old blunt
# ``claim[:2000]`` cut a 5.7k-char reply mid-sentence: the judge reported
# "truncated at the end" as a defect of the ANSWER, and the confirmation
# lines living in the tail ("✅ Ledger updated …") were invisible — so
# "does not confirm the update" shipped as a 90% refute on a reply that
# confirmed it. Long claims are now packed head+tail around an explicit
# elision marker: openings carry constraint compliance, tails carry
# confirmations/conclusions; the middle is the part a judge can spare.
# §4MK: 2,000 chars confirmed 5,861- and 5,921-char replies at 0.9-1.0 on a
# third of their text (11 of 63 verdicted owner turns ran over 2,000)
_CLAIM_LIMIT = 6000
_CLAIM_HEAD = 3600


_CONFIDENCE_WORDS = {"high": 0.9, "medium": 0.5, "low": 0.2}


def _confidence_number(value: Any) -> float:
    """§5AV: a confidence the model wrote as text ("90%", "high") is still a
    confidence; read as 0.5 it put a REFUTED picture below the 0.7 bar.
    Raises like ``float`` on anything else."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _CONFIDENCE_WORDS:
            return _CONFIDENCE_WORDS[text]
        if text.endswith("%"):
            return float(text[:-1]) / 100
    return float(value)


def pack_claim(text: str, limit: int = _CLAIM_LIMIT,
               head: int = _CLAIM_HEAD) -> str:
    """Fit *text* into *limit* chars keeping its head AND tail, with an
    explicit "[… N chars omitted …]" marker at the seam so the judge knows
    the elision is the packer's, not the reply ending mid-sentence.
    Text already within the limit is returned unchanged (idempotent on
    its own output for any sane limit)."""
    text = text or ""
    if len(text) <= limit:
        return text

    def _marker(n: int) -> str:
        return (f"\n[… ~{n} chars of the reply omitted here — mid-answer "
                f"elision by the audit packer, NOT a truncated response …]\n")

    # Two passes: the true omitted count depends on the marker's own
    # length (digit width), so estimate, then recompute once.
    omitted = len(text) - limit
    for _ in range(2):
        marker = _marker(omitted)
        tail = limit - head - len(marker)
        omitted = len(text) - head - max(tail, 0)
    if tail <= 0:  # degenerate limit — fall back to a plain head cut
        return text[:limit]
    return text[:head] + marker + text[-tail:]


def _bounded_fallback_kwargs(llm_client: Any) -> Dict[str, Any]:
    """Kwargs for the last-resort direct verdict call on the MAIN model.

    Two guards, both applied only when the client's ``chat_completion``
    actually accepts the keyword (the verifier is duck-typed over stubs
    and wrappers whose signatures may be positional-only — passing an
    unknown kwarg there would TypeError into the fallback's broad except
    and silently skip the verdict):

    - ``timeout=_VERIFY_FALLBACK_TIMEOUT_S``: the call must be bounded.
      With no explicit timeout it inherited the shared httpx client's
      1200s default, so an exhausted worker path landed an unbounded
      thinking generation on the single main inference slot.
    - ``is_background=True`` — but ONLY when no user request is live
      (``foreground_requests <= 0``). In that state the verify was
      invoked from a background flow (dream/self-play/idle project
      advance) or a late async verdict, and must queue as background
      instead of inflating ``foreground_tasks`` and making other
      background work misread a live user. When a user request IS live
      we must NOT mark background: the verifier runs from INSIDE the
      user turn (the in-loop auto-repair verdict), and an is_background
      call would park on ``_wait_for_foreground_clear`` waiting for
      THIS request to finish — the same self-stall documented on the
      critic path in ``_call_llm``. A foreground-ambiguous case (user
      live, verify possibly background) therefore stays foreground and
      relies on the bounded timeout.
    """
    fn = getattr(llm_client, "chat_completion", None)
    if fn is None:
        return {}
    try:
        params = inspect.signature(fn).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD
                         for p in params.values())
    except (TypeError, ValueError):
        # Signature not introspectable — don't risk a TypeError that
        # would eat the verdict; behave exactly as before the guards.
        return {}

    def _accepts(name: str) -> bool:
        return has_var_kw or name in params

    kwargs: Dict[str, Any] = {}
    if _accepts("timeout"):
        kwargs["timeout"] = _VERIFY_FALLBACK_TIMEOUT_S
    if _accepts("is_background"):
        fg = getattr(llm_client, "foreground_requests", None)
        if deferred_verdict_context.get():
            # §4OS/§4OT: a DEFERRED verdict (the reply already shipped, nobody
            # awaits it) parks behind any live request instead of taking the
            # single main slot inside it — its short prompt replaced the
            # 28k-token head, and the owner's next call re-read all of it
            # (13 of 20 big re-reads in one run). No self-stall: the turn
            # that spawned it does not wait for it.
            kwargs["is_background"] = True
            if _accepts("task_label"):
                kwargs["task_label"] = "deferred-verdict"
            return kwargs
        try:
            if fg is not None and int(fg) <= 0:
                kwargs["is_background"] = True
        except (TypeError, ValueError):
            # Non-numeric counter (mock / exotic wrapper) — assume a
            # user request may be live; stay foreground, never
            # self-park.
            pass
    return kwargs



def _logged_verify(kind: str):
    """Time a verification and emit its OUTCOME exactly once.

    A decorator, so another entry point cannot forget its outcome line.

    `functools.wraps` keeps the name and the signature.
    """
    def _decorate(fn):
        @functools.wraps(fn)
        async def _wrapped(self, *args, **kwargs):
            _t0 = time.monotonic()
            try:
                _res = await fn(self, *args, **kwargs)
            except asyncio.CancelledError:
                # Shutdown/timeout cancellation is not a verifier outcome —
                # logging it would add noise on every restart.
                #
                # ⚠ REDUNDANT TODAY, KEPT DELIBERATELY: CancelledError is a
                # BaseException (not Exception) on 3.8+, so the handler below
                # already cannot catch it, and no mutation of THIS clause
                # alone changes behaviour — revert-testing correctly reports
                # it as unpinnable. It is a guard against a future edit
                # widening that `except Exception` to `except BaseException`,
                # which would start logging every shutdown as a verifier
                # failure. The test pins the BEHAVIOUR (cancellation is not
                # logged), which is what actually matters.
                raise
            except Exception as exc:  # noqa: BLE001
                # ⚠ A CRASH IS AN OUTCOME, and the most important one to see.
                # The first version logged only after a successful await, so a
                # raising verification was INVISIBLE — the exact silent-failure
                # shape this whole line exists to remove. Log, then re-raise:
                # the caller's error handling is unchanged.
                try:
                    self._log_verify_outcome(
                        None, time.monotonic() - _t0, kind, error=exc)
                except Exception:  # noqa: BLE001
                    pass
                raise
            try:
                self._log_verify_outcome(_res, time.monotonic() - _t0, kind)
            except Exception:  # noqa: BLE001 — logging must never break a verify
                pass
            return _res
        return _wrapped
    return _decorate


_PLACEHOLDER_ITEM_RE = re.compile(
    r"^\s*(?:none|n/?a|nil|null|-+|no(?:ne)?\s+(?:discrepanc(?:y|ies)|issues?|problems?|concerns?|conflicts?)(?:\s+(?:noticed|found|identified|detected))?)\s*\.?\s*$",
    re.IGNORECASE)



import contextvars as _cvars
#: §4XC r2 D: the sandbox the images of the running `verify_visual` belong to (pinned reads walk from it)
_IMAGE_SANDBOX: "_cvars.ContextVar" = _cvars.ContextVar("verifier_image_sandbox", default=None)


def _read_image_bytes(p, sandbox_dir=None) -> bytes:
    """§4XC r2 D: an image the verifier looks at, read at the path AS CHECKED — never re-resolved — through
    `host_paths.read_agent_path`: inside the sandbox of this `verify_visual` (``sandbox_dir`` or the
    contextvar) via the pinned walk from its outer root, outside it with the leaf O_NOFOLLOW; a link at any
    component or a FIFO is refused; capped at the visual byte limit (one byte past it: OSError)."""
    from ..utils.host_paths import read_agent_path
    sd = sandbox_dir if sandbox_dir is not None else _IMAGE_SANDBOX.get()
    data = read_agent_path(p, _MAX_VISUAL_BYTES + 1, sandbox_dir=sd)
    if len(data) > _MAX_VISUAL_BYTES:
        raise OSError(27, "image over the visual byte limit")
    return data

class Verifier:
    """Self-evaluation module that uses LLM introspection to check the agent's
    own work before presenting it to the user."""

    def __init__(self, llm_client: Any = None):
        self.llm_client = llm_client

    async def _call_llm(self, prompt: str, temperature: float = 0.1,
                        max_tokens: int = 2048,
                        json_only: bool = False) -> dict:
        """One text call for a small JSON answer: the critic pool, then the
        worker pool, then the main model; {} when none gave one.

        The default token budget is sized for thinking models that write a
        <think> prelude before the JSON (a 512 cap was consumed entirely by
        it). ``json_only`` switches thinking off; the answer may be fenced or
        spread over lines (§5AV: a stop at the first newline cut those).
        """
        if not self.llm_client:
            return {}

        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_only:
            # NOT response_format=json_object: grammar-constrained sampling
            # made the answers MORE verbose (41 -> 786+ tokens, 2026-07-18).
            if _STAGE_NO_THINK:
                payload["messages"][0]["content"] = \
                    prompt + "\n\n/no_think"
                payload["chat_template_kwargs"] = _no_think_kwargs()

        # Dedicated critic pool takes precedence when configured
        # (--critic-nodes). It keeps the verdict off the foreground
        # inference slot AND off the worker pool, so a slow judge model
        # on a spare box never queues ahead of the fast routing/validation
        # chores the worker pool serves. Falls through to the worker route
        # / direct call below if the pool is absent, offline, or returns
        # an unparseable verdict.
        #
        # NOT is_background: the critic runs on its OWN node, so it never
        # contends for the main upstream's single inference slot — the
        # whole reason is_background exists (park behind the live user
        # request) does not apply. Worse, the verifier is invoked FROM
        # inside a user request (the in-loop auto-repair verdict), so an
        # is_background call would wait on `_wait_for_foreground_clear`
        # for THIS request to finish — a self-deadlock that hangs the turn
        # for the full 600s ceiling. A bounded timeout keeps a stalled or
        # unreachable critic node from blocking the turn: on timeout the
        # call raises and we fall through to the worker/direct path.
        if getattr(self.llm_client, "critic_clients", None):
            # Build a critic-specific payload: thinking off + a small token
            # cap so the verdict is just the JSON, not a multi-second
            # <think> essay. Kept separate from `payload` so the worker /
            # direct fallbacks below still get the original (thinking)
            # request for whatever model backs them.
            if _critic_no_think():
                critic_payload = {
                    "messages": [
                        {"role": "user", "content": prompt + "\n\n/no_think"}
                    ],
                    "temperature": temperature,
                    "max_tokens": _CRITIC_MAX_TOKENS,
                    "stream": False,
                    "chat_template_kwargs": _no_think_kwargs(),
                }
            else:
                critic_payload = dict(payload)
                critic_payload["max_tokens"] = min(
                    int(payload.get("max_tokens") or _CRITIC_THINK_MAX_TOKENS),
                    _CRITIC_THINK_MAX_TOKENS)
            _deferred = deferred_verdict_context.get()
            if isinstance(_deferred, dict) and _deferred.get("nova_busy"):
                # an earlier call of THIS verdict already found Nova only busy:
                # stop now rather than queue another 120 s per call (§4MX r1)
                return {}
            try:
                # ⚠ `is_background` HERE TOO. `_bounded_fallback_kwargs` was
                # written for exactly this defect — its own test file says so:
                # the verify "always inflated foreground_tasks, even when
                # invoked from a BACKGROUND flow … making other background
                # work misread a live user". But it was applied only to the
                # last-resort MAIN call, and THIS is the leg that fires in
                # production (--critic-nodes is set, GHOST_CRITIC_ASYNC=1).
                # The ordering was perfectly inverted: the most off-main leg
                # was foreground, the middle leg background, and only the main
                # leg background-aware. Every async post-response verdict
                # blanked the biological tick, the self-play loop and the RSS
                # gate for up to 120s (LLM review R3 lens B, NEW-1). Keep the
                # critic's own timeout; take only the background flag.
                _crit_kw = dict(_bounded_fallback_kwargs(self.llm_client))
                _crit_kw.pop("timeout", None)
                _lane = _critic_lane() if _deferred else contextlib.nullcontext()
                async with _lane:
                    if isinstance(_deferred, dict) and _deferred.get("nova_busy"):
                        # a parallel call of THIS verdict found Nova busy while
                        # this one waited in the lane (r3 review)
                        raise LaneBusy("this verdict already found Nova busy")
                    result = await self.llm_client.chat_completion(
                        critic_payload, use_critic=True,
                        # ⚠ NO `total_budget` HERE, DELIBERATELY. `slot_wait`
                        # bounds only how long we QUEUE for Nova's permit; the
                        # verdict itself keeps its full `_CRITIC_CALL_TIMEOUT`.
                        # R5 conflated the two and silently cut this call from
                        # 120s to 30s — against the live distribution (n=39:
                        # median 24.4s, p90 56.7s) that failed 28.2% of verdicts
                        # AND charged each one to Nova as a node fault, because
                        # a ReadTimeout is a node fault. A slow verdict is not a
                        # sick node.
                        timeout=_CRITIC_CALL_TIMEOUT,
                        slot_wait=(_DEFERRED_SLOT_WAIT_S if _deferred
                                   else _VERIFY_SLOT_WAIT_S),
                        **({"off_main_only": True} if _deferred else {}),
                        **_crit_kw,
                    )
                text = (
                    result.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                parsed = self._parse_json(text)
                if parsed:
                    return parsed
            except Exception as exc:
                logger.debug("Verifier critic-pool call failed: %s", exc)
                if _deferred and getattr(exc, "saturated", False):
                    _first = not (isinstance(_deferred, dict) and _deferred.get("nova_busy"))
                    if isinstance(_deferred, dict):
                        _deferred["nova_busy"] = True
                    try:
                        if _first:          # one line per verdict, not per call
                            from ..utils.logging import Icons, pretty_log
                            _why = (str(exc) if isinstance(exc, LaneBusy)
                                    else f"no Nova permit in {_DEFERRED_SLOT_WAIT_S:.0f} s")
                            pretty_log(
                                "Verifier",
                                f"Nova busy ({_why}) — this deferred verdict is "
                                f"skipped (not re-run on the main model)",
                                icon=Icons.VERIFIER_LAB, level="INFO")
                    except Exception:  # noqa: BLE001
                        pass
                    return {}

        # Try routing to worker pool first (cheaper, different perspective).
        # `LLMClient.route()` returns the extracted content string, NOT a
        # full chat-completion dict — the previous `isinstance(result, dict)`
        # check was always False, so the worker path was effectively dead
        # and every verify always fell through to the foreground model.
        route_fn = getattr(self.llm_client, "route", None)
        if route_fn:
            try:
                result = await route_fn(
                    "VERIFY", payload, max_tokens=max_tokens,
                    temperature=temperature, fallback=None,
                    # Verify-sized budget — see _VERIFY_WORKER_TIMEOUT_S.
                    # route()'s 12s default killed contended verdicts.
                    timeout=_VERIFY_WORKER_TIMEOUT_S,
                )
            except Exception as exc:
                logger.debug("Verifier worker route failed: %s", exc)
                result = None
            if result:
                text = result if isinstance(result, str) else (
                    result.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                parsed = self._parse_json(text)
                if parsed:
                    return parsed
                # Empty/unparseable worker response → fall through to
                # direct call rather than giving up.

        # Last-resort fallback: a direct call on the MAIN model. Bounded
        # and background-aware via _bounded_fallback_kwargs — previously
        # this was a foreground-marked call with NO timeout (1200s httpx
        # default), reachable from background flows, pinning the single
        # main inference slot against a live user stream. The payload
        # keeps its thinking-sized budget: the timeout is the containment.
        _dmark = deferred_verdict_context.get()
        if isinstance(_dmark, dict) and _dmark.get("main_busy"):
            # §4OT r2: an earlier call of THIS deferred verdict already waited
            # its whole park behind live requests — its later main-model calls
            # stop at once instead of each holding the lane another 600 s
            return {}
        try:
            result = await self.llm_client.chat_completion(
                payload, **_bounded_fallback_kwargs(self.llm_client))
            _choice = (result.get("choices") or [{}])[0] if isinstance(result, dict) else {}
            text = (_choice.get("message") or {}).get("content", "") or ""
            if not text.strip():
                # §4HO: a silent nothing must be seen
                try:
                    from ..utils.logging import Icons, pretty_log
                    pretty_log(
                        "Verifier",
                        f"the main model returned NO content "
                        f"(finish_reason={_choice.get('finish_reason')}) — no answer from this call",
                        icon=Icons.VERIFIER_LAB, level="WARNING")
                except Exception:  # noqa: BLE001 — logging never eats a verdict
                    pass
            return self._parse_json(text)
        except Exception as exc:
            from .llm import BackgroundDeferred
            if isinstance(exc, BackgroundDeferred):
                # §4OT: a deferred verdict waited its whole park behind the
                # owner's requests — expected under steady use, not a fault
                from .llm import LaneDeferred
                _why = "lane_busy" if isinstance(exc, LaneDeferred) else "main_busy"
                if isinstance(_dmark, dict):
                    _dmark["main_busy"] = True
                logger.info("Verifier main-model call skipped: %s — this verdict goes without it",
                            "it waited its whole lane wait behind another verdict"
                            if _why == "lane_busy" else "requests stayed active for its whole wait")
            else:
                logger.warning("Verifier model call failed: %s", str(exc) or type(exc).__name__)
            return {}

    @staticmethod
    def _parse_json(text: str) -> dict:
        """Robustly extract a JSON object from LLM output."""
        if not text:
            return {}
        import re
        # Strip reasoning-model <think>...</think> preludes (closed OR
        # unclosed — budget exhaustion can leave the block open). The
        # greedy regex fallback below would otherwise match braces
        # INSIDE the thinking block instead of the real JSON verdict.
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        text = re.sub(r"<think>[\s\S]*$", "", text).strip()
        if not text:
            return {}
        # Try direct parse. Callers do `.get(...)` on the result, so a
        # bare array/string reply must never escape this function — it
        # would raise AttributeError in the caller.
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            if (isinstance(parsed, list) and len(parsed) == 1
                    and isinstance(parsed[0], dict)):
                # Salvage a dict the model needlessly wrapped in [].
                return parsed[0]
        except json.JSONDecodeError:
            pass
        # Non-dict top-level values fall through to the fragment walk
        # (its `{...}` candidates can only parse as dicts).
        # Walk every `{...}` block from the end — some models emit a
        # final JSON after prose; the last parseable one wins.
        parsed_frags = []
        for candidate in reversed(re.findall(r"\{[\s\S]*?\}", text) or []):
            try:
                parsed_frags.append(json.loads(candidate))
            except json.JSONDecodeError:
                continue
        # the verdict object over a trailing note's fragment ('{"verdict":"REFUTED",…}\nNote:
        # {"verdict":"CONFIRMED"}' parsed as CONFIRMED@0.5 — review §4IY)
        for frag in parsed_frags:
            if isinstance(frag, dict) and "verdict" in frag and "confidence" in frag:
                return frag
        if parsed_frags:
            return parsed_frags[0]
        # Last-resort greedy match (multi-line JSON with nested braces).
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {}

    def _build_verify_result(self, data: dict) -> Optional[VerifyResult]:
        """Convert a parsed JSON dict into a VerifyResult.

        Returns ``None`` when the verifier LLM produced no usable output
        (worker unavailable, JSON unparseable, upstream error, or a
        parsed dict with no "verdict" key at all). Callers surface that
        as "skipped" rather than conflating it with a real
        low-confidence UNCERTAIN verdict — the two cases are logged
        identically as "UNCERTAIN (0%)" previously, which hid genuine
        failures of the verifier pipeline itself.
        """
        if not data:
            return None
        if "verdict" not in data:
            # a truncated reply's only balanced `{...}` is typically an inner
            # fragment; read as a verdict it was an invented UNCERTAIN@0.5
            return None
        # A non-string verdict (null / list) or non-numeric confidence ("high",
        # null) would otherwise raise out of the verifier (callers don't wrap
        # this) — degrade to UNCERTAIN, and CLAMP confidence to [0,1] (the model
        # sometimes emits 95 meaning 95%).
        # "REFUTED.", " confirmed ", "REFUTE", "CONFIRMED (partially)": the verdict WORD, not the
        # whole string (§4IY: a trailing full stop turned a REFUTED into UNCERTAIN)
        # §4QW r2: ONE reader — `_verdict_word` — so the re-ask and the result
        # can never read the same answer two ways again.
        _w = _verdict_word(data)
        try:
            verdict = VerifyVerdict(_w) if _w else VerifyVerdict.UNCERTAIN
        except ValueError:
            verdict = VerifyVerdict.UNCERTAIN
        try:
            conf = _confidence_number(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        # ⚠ NaN survives min/max: min(1.0, nan) is 1.0, so a model
        # emitting `"confidence": NaN` (json.loads accepts it) minted a
        # FULL-confidence verdict that rode every ≥0.7 punitive/backfill
        # gate. NaN and ±Infinity mean "the model did not state a confidence": 0.5.
        if conf != conf or conf in (float("inf"), float("-inf")):
            conf = 0.5
        issues = data.get("issues", [])
        # A str would iterate as CHARACTERS downstream (logs
        # showed "n; o; t"). Coerce to a
        # clean list of non-empty strings whatever the model emitted.
        if isinstance(issues, str):
            issues = [issues] if issues.strip() else []
        elif not isinstance(issues, list):
            issues = [str(issues)] if issues else []
        issues = [str(i) for i in issues if str(i or "").strip()]
        # "None", "N/A", "No problems found." are placeholders, not issues (§4IY)
        issues = [i for i in issues if not _PLACEHOLDER_ITEM_RE.match(i)]
        reasoning = data.get("reasoning", "")
        return VerifyResult(
            verdict=verdict,
            confidence=max(0.0, min(1.0, conf)),
            reasoning=reasoning,
            issues=issues,
        )

    def _log_verify_outcome(self, result: Optional["VerifyResult"],
                            elapsed_s: float, kind: str = "claim",
                            error: Optional[BaseException] = None) -> None:
        """One line carrying what the verification actually CONCLUDED.

        Level follows the same rule as the LLM routing lines: a background
        verify (self-play, REM, tagging) is plumbing at DEBUG; a
        request-scoped one is what the operator is watching, at INFO.
        Everything here already existed on `VerifyResult` and reached no log.
        """
        from ..utils.logging import pretty_log, request_id_context
        if error is not None:
            verdict, conf = f"ERROR {type(error).__name__}: {error}"[:120], 0.0
        elif result is None:
            verdict, conf = "SKIPPED", 0.0
        else:
            verdict = getattr(getattr(result, "verdict", None), "value",
                              str(getattr(result, "verdict", "?")))
            conf = float(getattr(result, "confidence", 0.0) or 0.0)
        detail = (f"{verdict} conf={conf:.2f} {elapsed_s:.1f}s")
        # A crash is WARNING whoever asked — it is never routine plumbing.
        _bg = request_id_context.get() == "SYSTEM"
        _level = "WARNING" if error is not None else ("DEBUG" if _bg else "INFO")
        pretty_log("Verify" if kind == "claim" else f"Verify {kind}", detail,
                   level=_level, icon=verdict_icon(verdict if error is None else "ERROR"))

    async def _call_llm_vision(self, prompt: str, image_paths: List[str],
                               temperature: float = 0.1) -> dict:
        """Vision-enabled verification call. Loads each image off disk,
        base64-embeds it, and asks the vision-capable model for a verdict.

        Distinct from ``_call_llm`` in two ways: (1) it does NOT route to
        the text VERIFY worker pool (that pool isn't multimodal) — it goes
        straight to the main client's ``chat_completion(..., use_vision=True)``
        path, which the client routes to the vision node; (2) it carries
        images. Returns {} on any failure so the caller surfaces a skipped
        verdict rather than a false REFUTED."""
        if not self.llm_client or not image_paths:
            return {}

        if _VISUAL_NO_THINK:
            prompt = prompt + "\n\n/no_think"
        content_array: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        loaded = 0
        for pth in image_paths:
            if not pth:
                continue
            try:
                p = Path(pth)
                from ..utils.host_paths import stat_agent_path as _sap   # §4XC E: pinned lstat, never a host file's stat
                try:
                    _psz = _sap(p, _IMAGE_SANDBOX.get()).st_size
                except (OSError, ValueError):
                    continue
                if _psz > _MAX_VISUAL_BYTES:
                    logger.debug("visual verify: skipping oversized image %s", pth)
                    continue
                data_bytes = await asyncio.to_thread(_read_image_bytes, p)   # §4XC r2
            except Exception as exc:
                logger.debug("visual verify: could not read %s: %s", pth, exc)
                continue
            # §4LM: the same input hardening as the tool — type from the
            # BYTES (a pasted PNG was named .jpg), webp/tiff transcoded, and
            # alpha flattened (the node drops it: a transparent image read
            # "solid black" here too, and the verifier CONFIRMED that).
            from ..tools.vision import _sniff_image_mime, _normalize_for_node, _undecodable
            mime = _sniff_image_mime(data_bytes[:16]) or mimetypes.guess_type(str(pth))[0] or "image/png"
            mime, data_bytes = await asyncio.to_thread(_normalize_for_node, mime, data_bytes)
            if _undecodable(mime, pth):
                logger.debug("visual verify: skipping undecodable image %s (%s)", pth, mime)
                continue
            b64 = base64.b64encode(data_bytes).decode("utf-8")
            content_array.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            })
            loaded += 1

        if loaded == 0:  # nothing renderable to judge
            return {}
        if loaded != sum(1 for x in image_paths if x):
            # All or nothing (§4LM review): the prompt numbers the images
            # ("[1] the user's ORIGINAL screenshot … [2] the CURRENT state"),
            # so a dropped before-image made the after-image the "original"
            # and a verdict still came back. Skipped is never a penalty.
            logger.debug("visual verify: %d of %d images unusable — skipped",
                         sum(1 for x in image_paths if x) - loaded, len(image_paths))
            return {}

        payload = {
            "messages": [
                {"role": "system", "content": "You are a meticulous UI auditor. Judge only what is visible in the images."},
                {"role": "user", "content": content_array},
            ],
            "temperature": temperature,
            # _VISUAL_MAX_TOKENS, not a hardcoded 1024: with no-think off
            # (or a backend that ignores enable_thinking) the old 1024 cap
            # was consumed entirely by the <think> prelude and the verdict
            # never appeared — see _VISUAL_NO_THINK above.
            "max_tokens": _VISUAL_MAX_TOKENS,
            "stream": False,
        }
        if _VISUAL_NO_THINK:
            payload["chat_template_kwargs"] = _no_think_kwargs()
        # §4QT/§4QU: with GHOST_VISUAL_CHECK_POOL=critic (arm `check_critic`),
        # or the look's own switch GHOST_LOOK_POOL=critic (arm `look_critic`,
        # which implies this), the pixel check goes to the critic pool — the
        # vision pool IS the main slot, and this call, made right after the
        # reply, evicted the owner's conversation so their NEXT message
        # re-prefilled (~30 s, measured in the §4QT replay). `off_main_only`:
        # a dead pool raises and the vision path below runs, named, instead of
        # the 35B being asked behind the switch's back.
        try:
            from ..tools.image_gen import visual_check_on_critic as _check_on_critic
            _on_critic = bool(_check_on_critic(self.llm_client))
        except Exception:  # noqa: BLE001 — the switch is advisory
            _on_critic = False
        if _on_critic:
            # §4QT r1 (review MAJOR 1): the SAME discipline as the text critic
            # leg in `_call_llm` — a deferred pixel check takes the deferred
            # lane (at most DEFERRED_CRITIC_CALLS of nova's four permits, so a
            # burst of post-reply verdicts cannot push the in-turn render look
            # off nova and back onto the main slot), waits
            # _DEFERRED_SLOT_WAIT_S for a permit, stops when THIS verdict has
            # already found nova busy, and is background when no user request
            # is live (`_bounded_fallback_kwargs`: a foreground-counted call
            # here blanked the idle tick and held the §4OT early re-warm this
            # change exists to protect). Nova only BUSY on a deferred check =
            # the check is skipped, never re-run on the main slot (§4MX).
            _deferred = deferred_verdict_context.get()
            if isinstance(_deferred, dict) and _deferred.get("nova_busy"):
                return {}
            try:
                _crit_kw = dict(_bounded_fallback_kwargs(self.llm_client))
                _crit_kw.pop("timeout", None)
                # a deferred call keeps the helper's "deferred-verdict" label —
                # the client's background lane keys on it; in-turn it is named
                _crit_kw.setdefault("task_label", "verify-visual")
                _lane = _critic_lane() if _deferred else contextlib.nullcontext()
                async with _lane:
                    if isinstance(_deferred, dict) and _deferred.get("nova_busy"):
                        raise LaneBusy("this verdict already found Nova busy")
                    result = await self.llm_client.chat_completion(
                        payload, use_critic=True, off_main_only=True, timeout=_VISUAL_CRITIC_TIMEOUT_S,
                        slot_wait=(_DEFERRED_SLOT_WAIT_S if _deferred else _VERIFY_SLOT_WAIT_S),
                        **_crit_kw)
                text = ((result or {}).get("choices", [{}])[0].get("message", {}).get("content", ""))
                parsed = self._parse_json(text)
                if _verdict_word(parsed) == "REFUTED":
                    # §4QW: the 4B judge's REFUTED is a coin it sometimes flips on a
                    # borderline picture (live: 3 refutes in 60 checks, 2 of them
                    # false; offline the same inputs CONFIRMED 10/10). Ask once more;
                    # only a repeated REFUTED is a verdict. ~4 s on nova, off the
                    # main slot, only when a refute happens. The main-slot leg below
                    # is not re-asked: it is stable and its call evicts the owner.
                    # r1 review: the verdict word is read the way _build_verify_result
                    # reads it; the busy mark is honoured between the asks; a re-ask
                    # that fails or answers nothing usable skips the check — it never
                    # falls to the main slot on the strength of one REFUTED.
                    _first_why = str((parsed or {}).get("reasoning") or "")[:120]
                    try:
                        async with _lane:
                            if isinstance(_deferred, dict) and _deferred.get("nova_busy"):
                                raise LaneBusy("this verdict already found Nova busy")
                            again = await self.llm_client.chat_completion(
                                payload, use_critic=True, off_main_only=True, timeout=_VISUAL_CRITIC_TIMEOUT_S,
                                slot_wait=(_DEFERRED_SLOT_WAIT_S if _deferred else _VERIFY_SLOT_WAIT_S),
                                **_crit_kw)
                    except Exception as exc2:  # noqa: BLE001 — a cancel is BaseException and unwinds
                        if _deferred and getattr(exc2, "saturated", False) and isinstance(_deferred, dict):
                            _deferred["nova_busy"] = True
                        logger.info("Visual verifier: the critic pool said REFUTED once (%s) and the second ask failed (%s) — "
                                    "check skipped, not re-run on the main slot", _first_why, exc2.__class__.__name__)
                        return {}
                    text2 = ((again or {}).get("choices", [{}])[0].get("message", {}).get("content", ""))
                    parsed2 = self._parse_json(text2)
                    w2 = _verdict_word(parsed2)
                    if not w2:
                        logger.info("Visual verifier: the critic pool said REFUTED once (%s) and the second answer was unusable — "
                                    "check skipped", _first_why)
                        return {}
                    if w2 != "REFUTED":
                        logger.info("Visual verifier: the critic pool's REFUTED did not repeat — first: %s | second (%s): %s — "
                                    "kept the second answer", _first_why, w2, str((parsed2 or {}).get("reasoning") or "")[:120])
                        return parsed2
                    logger.info("Visual verifier: the critic pool's REFUTED repeated — first: %s | second: %s", _first_why,
                                str((parsed2 or {}).get("reasoning") or "")[:120])
                return parsed
            except Exception as exc:  # noqa: BLE001 — a cancel is BaseException and unwinds
                if _deferred and getattr(exc, "saturated", False):
                    if isinstance(_deferred, dict):
                        _deferred["nova_busy"] = True
                    logger.info("Visual verifier: Nova busy (%s) — this deferred pixel check is skipped, "
                                "not re-run on the main slot", exc.__class__.__name__)
                    return {}
                logger.warning("Visual verifier call on the critic pool failed (%s) — asking the vision pool",
                               exc.__class__.__name__)
        try:
            # bounded, like every other last-resort verdict call: the vision
            # node IS the single main slot (§4LM)
            _dmark = deferred_verdict_context.get()
            if isinstance(_dmark, dict) and _dmark.get("main_busy"):
                return {}                    # §4OT r2: see _call_llm
            result = await self.llm_client.chat_completion(
                payload, use_vision=True, **_bounded_fallback_kwargs(self.llm_client))
            text = (
                (result or {})
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            return self._parse_json(text)
        except Exception as exc:
            from .llm import BackgroundDeferred
            if isinstance(exc, BackgroundDeferred):
                _dmark = deferred_verdict_context.get()
                if isinstance(_dmark, dict):
                    _dmark["main_busy"] = True
                logger.info("Visual verifier call skipped: requests stayed active for its whole wait")
            else:
                logger.warning("Visual verifier call failed: %s", exc)
            return {}

    async def _tool_look_at(self, image_path) -> str:
        """§4UY image-3: the image tool's own look at exactly the bytes of
        ``image_path`` (`image_gen.render_look_for`, by sha256), or ""."""
        try:
            p = Path(str(image_path or ""))
            from ..utils.host_paths import is_regular_agent_path, stat_agent_path   # §4XC E: pinned
            if (not image_path or not is_regular_agent_path(p, _IMAGE_SANDBOX.get())
                    or stat_agent_path(p, _IMAGE_SANDBOX.get()).st_size > _MAX_VISUAL_BYTES):
                return ""
            data = await asyncio.to_thread(_read_image_bytes, p)   # §4XC r2
            from ..tools.image_gen import render_look_for
            return render_look_for(data)
        except Exception as exc:  # noqa: BLE001 — no look = the pixel check, as before
            logger.debug("visual verify: tool look unreadable for %s: %s", image_path, exc)
            return ""

    async def _verify_against_look(self, *, symptom: str, claim: str, look: str) -> Optional[VerifyResult]:
        """§4UY image-3: the claim judged against the image tool's look at the
        same picture — a TEXT call, only off the main slot (the critic pool,
        `off_main_only`; the deferred lane and its busy mark as the pixel
        check's critic leg). No pool, a failure or an unusable answer = skipped
        (None, never a penalty) — never a second look, never the main slot."""
        prompt = _VERIFY_LOOK_PROMPT.format(symptom=(symptom or "")[:1000], look=str(look)[:600],
                                            claim=pack_claim(claim))
        clients = getattr(self.llm_client, "critic_clients", None)
        if not self.llm_client or not isinstance(clients, (list, tuple)) or not clients:
            logger.info("Visual verifier: the picture's own look exists but no off-main pool can read it — "
                        "check skipped (no second look on the main slot)")
            return None
        _deferred = deferred_verdict_context.get()
        if isinstance(_deferred, dict) and _deferred.get("nova_busy"):
            return None
        payload = {"messages": [{"role": "user", "content": prompt + "\n\n/no_think"}],
                   "temperature": 0.1, "max_tokens": _CRITIC_MAX_TOKENS, "stream": False,
                   "chat_template_kwargs": _no_think_kwargs()}
        try:
            _kw = dict(_bounded_fallback_kwargs(self.llm_client))
            _kw.pop("timeout", None)
            _kw.setdefault("task_label", "verify-visual-look")
            _lane = _critic_lane() if _deferred else contextlib.nullcontext()
            async with _lane:
                if isinstance(_deferred, dict) and _deferred.get("nova_busy"):
                    raise LaneBusy("this verdict already found Nova busy")
                result = await self.llm_client.chat_completion(
                    payload, use_critic=True, off_main_only=True, timeout=_VISUAL_CRITIC_TIMEOUT_S,
                    slot_wait=(_DEFERRED_SLOT_WAIT_S if _deferred else _VERIFY_SLOT_WAIT_S), **_kw)
            text = ((result or {}).get("choices", [{}])[0].get("message", {}).get("content", ""))
        except Exception as exc:  # noqa: BLE001 — a cancel is BaseException and unwinds
            if _deferred and getattr(exc, "saturated", False) and isinstance(_deferred, dict):
                _deferred["nova_busy"] = True
            logger.info("Visual verifier: reading the picture's own look failed (%s) — check skipped, "
                        "no second look", exc.__class__.__name__)
            return None
        logger.info("Visual verifier: judged against the picture's own look (no second look)")
        return self._build_verify_result(self._parse_json(text))

    @_logged_verify("visual")
    async def verify_visual(self, *, symptom: str, claim: str,
                            after_image: str,
                            before_image: Optional[str] = None,
                            likeness_subjects: Optional[str] = None,
                            sandbox_dir=None,
                            ) -> Optional[VerifyResult]:
        """Check whether a reported VISUAL symptom is still present in the
        rendered artifact, by looking at the actual pixels.

        ``after_image`` is the current rendered state (a screenshot taken
        AFTER the agent's change). ``before_image`` is the user's original
        screenshot showing the problem, if available — passing both lets the
        model do a before/after comparison, which is far more reliable than
        judging a fresh frame cold.

        Returns ``None`` when nothing could be rendered/loaded — the caller
        treats that as *skipped* and applies NO penalty, so the agent is
        never punished for infra it can't control (no browser, headless run).
        """
        if sandbox_dir is not None:                       # §4XC r2 D: the images' sandbox, for the pinned reads
            _IMAGE_SANDBOX.set(sandbox_dir)
        if not after_image:
            return None
        claim = _claim_for_pixels(claim)
        if not claim:
            # §4QW r1: a reply that is only the image line describes nothing —
            # there is no claim to hold against the pixels (the §4QJ unseen-
            # image cap still applies to the text verdict). Skipped, not judged.
            return None
        if not before_image and not likeness_subjects:
            # §4UY image-3: the image tool already looked at THESE bytes — its
            # look is the evidence; no second look (a before/after or likeness
            # check compares two pictures, which one sentence cannot)
            seen = await self._tool_look_at(after_image)
            if seen:
                return await self._verify_against_look(symptom=symptom, claim=claim, look=seen)
        if likeness_subjects and before_image:
            # §4MG: before_image is the subjects' reference photo
            prompt = _VERIFY_LIKENESS_PROMPT.format(
                subjects=str(likeness_subjects)[:400],
                symptom=(symptom or "")[:1000],
                claim=pack_claim(claim),
            )
            data = await self._call_llm_vision(prompt, [before_image, after_image], temperature=0.1)
            return self._build_verify_result(data)
        if before_image:
            images = [before_image, after_image]
            images_desc = (
                "[1] the user's ORIGINAL screenshot showing the problem.\n"
                "[2] the CURRENT rendered state after the agent's change."
            )
        else:
            images = [after_image]
            images_desc = (
                "[1] the CURRENT rendered state after the agent's change "
                "(the user's original screenshot was not available)."
            )
        prompt = _VERIFY_VISUAL_PROMPT.format(
            symptom=(symptom or "")[:1000],
            claim=pack_claim(claim),
            images_desc=images_desc,
        )
        data = await self._call_llm_vision(prompt, images, temperature=0.1)
        return self._build_verify_result(data)
