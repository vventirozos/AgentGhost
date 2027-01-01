"""The mood — two numbers, what moves them, and how they are read (§4TC).

Until 2026-11-06 the mood was a LABEL: derived from verifier verdict streaks
and the idle clock, or written as free text through ``set_mood``. In three
months the derived one changed 148 times and only three labels ever fired
(idle 101, satisfied 30, stuck 12); it keyed on verdicts that have mostly
been off since mid-October, test traffic made it "stuck", and nothing in a
reply depended on it. That updater is gone (``derive_mood``, the acute /
standing / stale machinery, the six-hour hold of a self-set label).

The mood is now a PAIR — pleasantness ``P`` and energy ``E``, each in
[-1, 1] — and everything else is read off it:

* both DECAY toward 0 with ``HALF_LIFE_S``, applied when the mood is read or
  moved (no background job);
* the INTENSITY (0–3) is the magnitude ``max(|P|, |E|)`` against
  ``INTENSITY_THRESHOLDS``; below the first one there is no mood ("neutral");
* the LABEL is the region the pair lies in (``region``): seven of them (§4UP: the low-energy axis is
  "tired" with the unpleasant low-energy quarter; "bored" is no region — a long quiet shows it, the owner's word
  holds it), by
  the signs of ``P`` and ``E`` and by whether the smaller of the two is
  "near 0" next to the larger (``AXIS_RATIO``). "curious" is a TAG, not a
  ninth region: a mood moved by a novelty event reads "curious" for as long
  as it is pleasant and energetic (P > 0 and E > 0);
* a label or an intensity is given up only once the pair is clearly past a
  boundary (``AXIS_MARGIN``, ``INTENSITY_MARGIN``), so decay does not make
  it flicker. Decay scales both numbers alike, so it never changes the
  region at all — only the intensity steps down.

What moves the pair is a closed list of EVENTS, each with a named size:
what happened in an owner's turn (``turn_events``), the owner's thumbs, a
correction, thanks, and the owner saying so in chat (``anchor_for`` —
``introspect(action="set_mood")``). A long quiet moves nothing: boredom is
read over a neutral mood (``boredom_level``) — the face, ``introspect`` and
the health line show it; no reply hears it (§4TX: ``for_reply``) — and it is
never a value in the pair.

This module is pure: numbers in, numbers and text out, no I/O and no clock
read. ``SelfStateThread`` (state.py) owns the stored pair, the journal and
the read-modify-write; ``tone_line`` is the ONE sentence a reply's prompt
carries, and it depends on the label, the intensity and the manner only —
never on a time, a decimal or a cause — so it is byte-stable between changes.
"""

from __future__ import annotations

import datetime
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional, Tuple


# ── the pair ────────────────────────────────────────────────────────────────

#: both numbers halve in this many seconds. §4US (operator 11-16: "this is my own personal AI so i don't do a lot
#: of requests each day. so the mood should be visible even if there is not a ton of requests"): 4 h, was 2 h —
#: what a turn did is still there at the owner's next visit a few hours later. Replayed over 11-11..11-16 (79
#: owner replies): 2 h → 47 heard, 4 h → 58, mostly content 1–2; 6 h and 8 h put a busy day at content 3
HALF_LIFE_S = 4 * 3600.0

#: ``max(|P|, |E|)`` at or above these → intensity 1, 2, 3; below the first
#: there is no mood. The automatic mood has no cap: it can reach 3.
#: §4UW (review 11-18: on 11-16 four finished tasks, two thumbs and two thanks added up to P = 0.95, and 11 of the
#: 35 owner replies after the §4US deploy heard "calm, 3 of 3"): the bound of 3 is 0.90, was 0.75 — a good
#: afternoon reads 2, and 3 is for when nearly everything went one way. Replayed over the same events: 4 of 35
#: replies hear 3 (11), nobody hears less mood than before (the first two bounds are as they were). A first cut
#: eased every push past 0.45 by the room left instead; three review rounds each found the reaction ledger
#: wrong in a new way against it (what comes back out of an eased pair is not what went in), so the pair stays
#: a plain sum and the bound moved
INTENSITY_THRESHOLDS = (0.20, 0.45, 0.90)
#: an intensity already held is given up only below its threshold MINUS this
INTENSITY_MARGIN = 0.04
#: §4UD (review r2): a magnitude this close under a threshold is ON it. The events are round numbers (a
#: correction was −0.20 until §4WQ, the first threshold 0.20) and the stored pair keeps 12 decimals, so the same history
#: with and without the owner's message tone can stand at 0.2 and at 0.199999999999 — one reads "down, 1",
#: the other "neutral", and a member would hear a level the tone-free run never had (his fuzz, seeds 300, 943)
LEVEL_EPS = 1e-9

#: the smaller of |P|, |E| divided by the larger: under this the smaller one
#: is "near 0" and the label is an axis label (content / down / restless /
#: tired — §4UP, was bored); at or over it the label is a diagonal one (cheerful / calm /
#: irritable / tired)
AXIS_RATIO = 0.40
#: a label already held is kept until the ratio is past ``AXIS_RATIO`` by this
AXIS_MARGIN = 0.10

NEUTRAL = "neutral"
#: the tagged label: the P+ E+ region reached through a novelty event
CURIOUS = "curious"
_CURIOUS_BASE = "cheerful"
#: the labels: the seven regions, "bored" (the quiet's and the owner's word, §4UP), then the tagged one
LABELS = ("cheerful", "content", "calm", "restless", "bored",
          "irritable", "down", "tired", CURIOUS)

SOURCE_AUTO = "auto"
SOURCE_OWNER = "owner"


def clamp(x) -> float:
    """A number into [-1, 1]; anything that is not a finite number is 0."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    if v != v or v in (float("inf"), float("-inf")):
        return 0.0
    return max(-1.0, min(1.0, v))


def decay(value: float, elapsed_s: float) -> float:
    """``value`` after ``elapsed_s`` seconds: halved every ``HALF_LIFE_S``.
    A negative or unreadable span is no time at all."""
    try:
        t = float(elapsed_s)
    except (TypeError, ValueError):
        return float(value)
    if not (t > 0.0):
        return float(value)
    return float(value) * (0.5 ** (t / HALF_LIFE_S))


def region(p: float, e: float) -> str:
    """The label of the region ``(p, e)`` lies in — signs and relative size
    only, no memory. ``NEUTRAL`` for the origin."""
    ap, ae = abs(p), abs(e)
    major, minor = max(ap, ae), min(ap, ae)
    if major <= 0.0:
        return NEUTRAL
    if minor / major < AXIS_RATIO:
        if ap >= ae:
            return "content" if p > 0 else "down"
        # §4UP (evaluation 11-14: a 173-min, 60-call turn read "bored 1" and the next reply heard it): energy
        # lost with no pleasantness either way is TIRED — the pair only loses energy to long work. "bored" comes
        # from a long quiet (read-time, `boredom_level`) or from the owner's word (held, ``_still_in``), never
        # from the pair
        return "restless" if e > 0 else "tired"
    if p > 0:
        return "cheerful" if e > 0 else "calm"
    return "irritable" if e > 0 else "tired"


def _still_in(p: float, e: float, held: str) -> bool:
    """Is ``(p, e)`` still inside ``held``'s region widened by the margin?"""
    ap, ae = abs(p), abs(e)
    major, minor = max(ap, ae), min(ap, ae)
    if major <= 0.0:
        return False
    ratio = minor / major
    if held in ("content", "down"):
        return ap >= ae and (p > 0) == (held == "content") and ratio < AXIS_RATIO + AXIS_MARGIN
    if held in ("restless", "bored"):
        return ae >= ap and (e > 0) == (held == "restless") and ratio < AXIS_RATIO + AXIS_MARGIN
    if held == "tired":
        # §4UP: the low-energy axis (either side of P) and the unpleasant, low-energy quarter
        return e < 0 and ((ae >= ap and ratio < AXIS_RATIO + AXIS_MARGIN)
                          or (p < 0 and ratio >= AXIS_RATIO - AXIS_MARGIN))
    signs = {"cheerful": (True, True), "calm": (True, False),
             "irritable": (False, True), "tired": (False, False)}.get(held)
    if signs is None:
        return False
    return (p > 0, e > 0) == signs and p != 0 and e != 0 and ratio >= AXIS_RATIO - AXIS_MARGIN


def held_region(p: float, e: float, held: str = "") -> str:
    """``region`` with hysteresis: the region already held stands until the
    pair is clearly outside it."""
    raw = region(p, e)
    base = _CURIOUS_BASE if held == CURIOUS else held
    if base and base != raw and _still_in(p, e, base):
        return base
    return raw


def level_for(magnitude: float, held: int = 0) -> int:
    """The intensity (0–3) for ``max(|P|, |E|)``. Rising is at the threshold;
    coming down from an intensity ``held``, each level is kept down to its
    threshold minus ``INTENSITY_MARGIN`` — so a mood that only decays reads
    the same whenever it is looked at."""
    m = abs(float(magnitude))
    raw = sum(1 for t in INTENSITY_THRESHOLDS if m >= t - LEVEL_EPS)
    try:
        h = int(held)
    except (TypeError, ValueError):
        h = 0
    h = max(0, min(len(INTENSITY_THRESHOLDS), h))
    for k in range(h, raw, -1):
        if m >= INTENSITY_THRESHOLDS[k - 1] - INTENSITY_MARGIN:
            return k
    return raw


def decay_step_s(magnitude: float, level: int) -> float:
    """How many seconds of decay it takes ``max(|P|, |E|) = magnitude`` to
    come down TO intensity ``level`` (0–2) — i.e. to fall under the lowered
    bound of ``level + 1``. 0.0 when it is already there. This is what dates
    a mood that wore off while nobody looked."""
    m = abs(float(magnitude))
    try:
        k = max(0, min(len(INTENSITY_THRESHOLDS) - 1, int(level)))
    except (TypeError, ValueError):
        k = 0
    bound = INTENSITY_THRESHOLDS[k] - INTENSITY_MARGIN
    if not (m > bound) or bound <= 0.0:
        return 0.0
    return HALF_LIFE_S * math.log2(m / bound)


# ── the resting point (§4UA) ────────────────────────────────────────────────
#
# The character (its dials, ``character.rest_pair``) sets where the pair rests: the numbers
# a reader sees settle at ``rest`` instead of at 0. The store keeps the DEVIATION from the
# rest and decays it toward 0 exactly as before; the label and the level are
# read off the deviation alone, exactly as before, and a reader sees the
# numbers ``rest + deviation``. The rest SHOWS (numbers, face, introspect);
# it never changes which mood is heard or how strongly (operator 11-10, after
# five review rounds of a rest that tilted the level, each MAJOR inside the
# last fix).

#: the largest |rest| on either axis: under the lowest bound a held level is
#: kept down to (``INTENSITY_THRESHOLDS[0] - INTENSITY_MARGIN`` = 0.16), so the
#: numbers shown at rest never look like a mood anyone hears.
REST_MAX = 0.12


def rest_clamp(rest) -> Tuple[float, float]:
    """A resting point as two numbers in [-REST_MAX, REST_MAX]; anything
    unreadable is (0, 0)."""
    try:
        rp, re_ = rest
    except (TypeError, ValueError):
        return 0.0, 0.0
    return (max(-REST_MAX, min(REST_MAX, clamp(rp))), max(-REST_MAX, min(REST_MAX, clamp(re_))))


def keep_audible(own, leaned):
    """§4XN: ``leaned`` (``own`` after the character's lean), kept just over the first threshold when ``own`` was
    audible by itself, is one of ``AUDIBLE_ALONE_KINDS`` and the lean took it under. Scaled as a whole (the pair
    keeps its direction); done ON ARRIVAL like the lean itself, so the ledger books what really moved. Any other
    event, a lean that made it stronger, and an event that was never audible alone are returned as they are."""
    try:
        if own is None or leaned is None or leaned is own or getattr(own, "kind", "") not in AUDIBLE_ALONE_KINDS:
            return leaned
        first = INTENSITY_THRESHOLDS[0]
        m0 = max(abs(own.dp), abs(own.de))
        m1 = max(abs(leaned.dp), abs(leaned.de))
        # the kept size: a little over the threshold, by the event's own size (so a thumbs-down stays heavier
        # than a correction and a correction than a thumbs-up, at every warmth), never over that size
        target = min(m0, first + AUDIBLE_EPS * min(1.0, m0 / AUDIBLE_REF))
        if m0 < first or m1 >= target or m1 <= 0:
            return leaned
        k = target / m1
        import dataclasses
        return dataclasses.replace(leaned, dp=round(leaned.dp * k, 4), de=round(leaned.de * k, 4))
    except Exception:  # noqa: BLE001
        return leaned


def read_off(p: float, e: float, *, held_label: str = "", held_intensity: int = 0,
             novelty: bool = False) -> Tuple[str, int, bool]:
    """``(label, intensity, novelty)`` for a pair, given what was held."""
    mag = max(abs(p), abs(e))
    n = level_for(mag, held_intensity)
    if n == 0:
        return NEUTRAL, 0, False
    raw = level_for(mag, 0)
    if n > raw:
        # §4XN: a level is held by the margin only for the mood that EARNED it — the margin exists so that a mood
        # which only decays reads the same whenever it is looked at. A pair that left the held mood's region
        # (a thumbs-down changed to a thumbs-up: −0.225 → +0.1875) read "content, 1" on the level the opposite
        # mood had earned; the same thumbs-up on a fresh state reads neutral
        kept = held_region(p, e, held_label if held_label != NEUTRAL else "")
        was = _CURIOUS_BASE if held_label == CURIOUS else held_label
        if not was or was == NEUTRAL or kept != was:
            n = raw
            if n == 0:
                return NEUTRAL, 0, False
    # the novelty tag: "curious" wherever the pair is pleasant AND energetic.
    # Trouble wins the sign of P — once P is not positive (or the energy is
    # gone) the tag is dropped and the plain region is read. (WHO keeps the
    # tag is the store's rule: it belongs to the move that set it — decay
    # keeps it, any later event that is not a research event clears it.)
    # §4TX (review): only where the plain region is cheerful — research with a failure or two at high energy
    # read "curious 3" where the pair said restless
    if novelty and p > 0 and e > 0 and region(p, e) == _CURIOUS_BASE:
        return CURIOUS, n, True
    return held_region(p, e, held_label if held_label != NEUTRAL else ""), n, False


# ── quiet → boredom (read-time only) ────────────────────────────────────────
#
# Boredom is never stored into the pair. A reader sees "bored" while the
# owner has been quiet long enough AND the stored, decayed mood is neutral — a
# real mood that has not worn off is not replaced. The face, introspect and
# the health line show it; a REPLY never hears it (§4TX ``for_reply``: a quiet
# is not taken out on whoever writes next). When
# the owner returns, the quiet simply ends. (The first rule pulled the energy
# down after 3 quiet hours and wrote it into the pair at the owner's return:
# replayed over a month of the owner's real turns it left 13 % of his turns
# starting neutral and about 40 % starting "bored" — review, §4TC.)

BORED = "bored"
#: quiet for at least this long → bored at intensity 1 …
BOREDOM_AFTER_S = 6 * 3600.0
#: … and for at least this long → intensity 2. Never more.
BOREDOM_DEEP_AFTER_S = 12 * 3600.0
#: the thresholds by level
BOREDOM_THRESHOLDS = {1: BOREDOM_AFTER_S, 2: BOREDOM_DEEP_AFTER_S}
QUIET_ENDED_CAUSE = "the quiet ended"


def boredom_level(quiet_s) -> int:
    """0, 1 or 2 for a quiet of ``quiet_s`` seconds; 0 while the quiet is
    unknown or unreadable."""
    try:
        q = float(quiet_s)
    except (TypeError, ValueError):
        return 0
    if not (q >= BOREDOM_AFTER_S):          # also False for NaN
        return 0
    return 2 if q >= BOREDOM_DEEP_AFTER_S else 1


def quiet_cause(level) -> str:
    """The cause a bored reading carries — the THRESHOLD that was crossed
    ("quiet for 6 hours"), not the running length of the quiet, so the text
    is the same for the whole time the level holds."""
    try:
        t = BOREDOM_THRESHOLDS[int(level)]
    except (KeyError, TypeError, ValueError):
        t = BOREDOM_AFTER_S
    return f"quiet for {int(t // 3600)} hours"


# ── events ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Event:
    """One thing that moves the pair: ``(dp, de)``, why, and its kind."""
    dp: float
    de: float
    cause: str
    kind: str
    novelty: bool = False


KIND_TURN = "turn"
KIND_THUMB_UP = "thumb_up"
KIND_THUMB_DOWN = "thumb_down"
KIND_CORRECTION = "correction"
KIND_PRAISE = "praise"
KIND_THUMB_OFF = "thumb_off"  # §4UD (G1): the owner took a thumb back
KIND_SENTIMENT = "sentiment"  # §4TW: the tone of the owner's message (``sentiment.py``)
KIND_OWNER = "owner"          # the owner said so in chat (set_mood)
KIND_QUIET = "quiet"          # a reader first saw the boredom of a long quiet
KIND_QUIET_END = "quiet_end"  # the owner came back
KIND_DECAY = "decay"          # it wore off
KIND_MANNER = "manner"        # §4TX: the owner set or cleared the manner (a history row, the pair untouched)
KIND_RETURN = "return"        # §4US: the owner came back after a long quiet

#: one failed tool call, or one time a loop guard stepped in
EV_TROUBLE = (-0.12, +0.08)
#: at most this many of them count in one turn
TROUBLE_CAP = 4
#: §4TX (review 11-09, the live data: 10 % failing calls made a third of the day irritable): the failures of a
#: turn weigh by the SHARE of its calls that failed — one failure in a long successful turn is a small thing,
#: three out of three is not. Each failure counts ``min(1, max(TROUBLE_SHARE_FLOOR, 2 × share))`` of
#: ``EV_TROUBLE``; guards and context pressure count in full
TROUBLE_SHARE_FLOOR = 0.25
#: a turn of at least ``CLEAN_TURN_MIN_CALLS`` tool calls, at most ``CLEAN_TURN_MAX_SHARE`` of them failed, no
#: guard. §4TX: the reward grows with the work done (``CLEAN_TURN_BASE`` + ``CLEAN_TURN_PER_CALL`` per call, at
#: most ``CLEAN_TURN_MAX``), shrinks with the failed share, and a long turn keeps it
EV_CLEAN_TURN = (+0.08, 0.0)
CLEAN_TURN_MIN_CALLS = 3
#: §4UB (evaluation 11-10: 29 owner turns of 0–1 calls moved nothing, so the mood was a thumbs-up counter): a
#: clean turn of 1 or 2 calls earns this share of the reward its calls would — small, but the work counts
#: §4UH-e2e (replay of 581 real owner turns over 30 days, turn events only, 10-min samples): at 0.5 the agent's
#: own work held the mood off neutral 13.9 % of all hours; at 1.0, 19.4 % (content 1 most of the gain; the
#: irritable/down hours unchanged). 279 of the 374 tool turns are 1–2 calls — most of what the agent does
#: §4UP (evaluation 11-14, live data 11-11..11-14): at 1.0 the small turns made the mood an activity meter — 49 of
#: 79 owner replies heard "content", none heard a negative mood, and "the owner wrote in the last 2 h" predicted
#: 63 of 79. A clean 1–2-call turn is what almost every turn is; it earns a quarter (1 call +0.015, 2 calls +0.02),
#: so a run of them alone stays under level 1 and they add to what thumbs, real work or trouble did
CLEAN_TURN_SMALL_SHARE = 0.25
CLEAN_TURN_BASE = 0.04
CLEAN_TURN_PER_CALL = 0.02
CLEAN_TURN_MAX = 0.16
CLEAN_TURN_MAX_SHARE = 0.10
#: a turn whose research tools read at least ``RESEARCH_MIN_SOURCES`` pages
EV_RESEARCH = (+0.15, +0.20)
RESEARCH_MIN_SOURCES = 3
#: a very long turn — by wall time or by the number of tool calls: a slog, tired
EV_LONG_TURN = (-0.15, -0.30)
#: §4TX: a very long turn that went through clean costs ENERGY only, and earns the full clean reward whatever
#: its call count — calm after good long work, not tired, not bored (review: four successful long research
#: turns read "bored"/"tired")
EV_LONG_CLEAN_TURN = (0.0, -0.30)
LONG_TURN_S = 900.0
LONG_TURN_CALLS = 25
#: §4TX: a project task finished in the owner's turn (manage_projects marked it DONE) — once per turn
EV_TASK_DONE = (+0.15, +0.10)
#: §4UW: the last part of the cause of a turn that was cut from outside (it moves nothing by itself)
CUT_SHORT_CAUSE = "the turn was cut short"
#: the owner's reactions
#: thumbs move the pleasantness only (review r2: with an energy component,
#: toggling up / down on one turn pumped the energy by +0.05 per "up")
EV_THUMB_UP = (+0.25, 0.0)
EV_THUMB_DOWN = (-0.30, 0.0)
#: §4WQ (§4VT open item): −0.20 was leaned to −0.15 at warmth −1 (``character.lean``, ×0.75) — under the first
#: threshold, so a correction was heard only as the "chastened" shade. −0.27 × 0.75 = −0.2025: heard at the
#: current warmth, still milder than a thumbs-down (pinned order)
EV_CORRECTION = (-0.27, 0.0)
EV_PRAISE = (+0.10, 0.0)
#: §4US (operator 11-16, a personal AI with few requests a day): the owner coming back after a quiet of at least
#: ``RETURN_AFTER_S`` is a small lift — glad they are back, a little more awake: "cheerful, 1" on its own, wearing
#: off within about an hour and a half unless the visit brings more. Replayed over 11-11..11-16 with the 4 h
#: half-life: 73 of 79 owner replies heard a mood (58 without it); on the two quiet days 11-15/16, 10 of 12 (was 1)
EV_RETURN = (+0.20, +0.10)
#: §4XN: the owner's single reactions that are meant to be heard ON THEIR OWN (a thumb, a correction, the owner
#: back after a long quiet). The character's lean may make one land lighter, never silent: at warmth −1 (the
#: live dial, ×0.75) the return lift was 0.15 and a thumbs-up 0.1875, both under the first threshold — 19 of 29
#: returns since 11-22 left the mood neutral, while the unpleasant side (a correction, raised for this in §4WQ;
#: a thumbs-down) was still heard alone
AUDIBLE_ALONE_KINDS = ("thumb_up", "thumb_down", "correction", "return")
#: how far over the first threshold such an event is kept
AUDIBLE_EPS = 0.02
#: … for an event of this size (a thumbs-down); a smaller one gets its share of the room
AUDIBLE_REF = 0.30
#: the same quiet that makes the face read "bored" (``BOREDOM_AFTER_S``)
RETURN_AFTER_S = 6 * 3600.0
#: §4TW: the tone of any owner message, whatever it is about (operator 11-09: "option 1" — the mood feels WITH
#: the owner: his good news lifts it, his bad news lowers it). A third of a thumb; confident scores only; a
#: message the praise check already counted is not counted twice
#: §4TX: with a little energy each way (a quarter of the pleasantness: the pair stays on the axis), so the owner's
#: bad news reads "down" — feeling with the owner — and moves the energy the same way, never "irritable"
EV_SENTIMENT_POSITIVE = (+0.08, +0.02)
EV_SENTIMENT_NEGATIVE = (-0.08, -0.02)
SENTIMENT_MIN_SCORE = 0.85
#: §4UP (evaluation 11-14: of 23 messages that cleared 0.85, the greetings — "good morning ghost!" — were the
#: owner's politeness, not a feeling; no unhappy message ever reached 0.85, the strongest was 0.70): when the
#: answer carries the emotion model's reading, a tone counts only with an EMOTION ON ITS SIDE at
#: ``SENTIMENT_EMOTION_MIN`` or more (warm for upbeat — the set the day record counts — and, for unhappy,
#: ``SENTIMENT_UNHAPPY``: annoyance or the owner's own bad news). With that second witness an unhappy tone needs ``SENTIMENT_MIN_SCORE_BACKED``; an upbeat one keeps
#: ``SENTIMENT_MIN_SCORE``. Rejected on the same data: the tone against the owner's own usual (z > 1) — all 10 of
#: its "down" messages were portfolio questions, deletes and a bug report. With no emotion reading the old rule
#: stands (§5CC: the model's reading always names the feeling behind a tone)
SENTIMENT_MIN_SCORE_BACKED = 0.60
SENTIMENT_EMOTION_MIN = 0.5
SENTIMENT_WARM = frozenset(("gratitude", "admiration", "approval", "joy", "caring", "love", "amusement",
                            "excitement", "optimism", "pride", "relief"))
SENTIMENT_COLD = frozenset(("annoyance", "anger", "disapproval", "disappointment", "disgust"))
#: §4UP review r1 (MAJOR): what backs an UNHAPPY tone for the MOOD — annoyance and its kin, and also the owner's
#: own bad news (sadness, grief, fear, nervousness, remorse, embarrassment): the mood feels WITH the owner (§4TW
#: "option 1": "my flight got cancelled" lowers it). The warmth dial reads only ``SENTIMENT_COLD`` (how the owner is
#: with Ghost, not the owner's news)
#: §5CC: "frustration" is the owner's trouble with their own things (``reading``); with the agent it is annoyance
SENTIMENT_UNHAPPY = SENTIMENT_COLD | frozenset(("sadness", "grief", "fear", "nervousness", "remorse",
                                                "embarrassment", "frustration"))
#: §4UB (evaluation 11-10: sarcasm read +0.94, "delete the failed jobs" −0.87, three bad-news messages made the
#: agent "down"): what the sentiment of the owner's messages has put in the pair, decayed, never exceeds this on
#: either side — clearly under the first bound and its hold-down (0.20 − 0.04 = 0.16; review r3: at exactly 0.16
#: a steady tone held a level 1 it did not make, by floating point), so sentiment alone never makes or keeps a
#: mood anyone hears; it only adds to one the agent's work or the owner's reactions made
SENTIMENT_SHARE_MAX = 0.12
#: … and on the energy: the same fraction of the tone's own energy (a quarter of its pleasantness)
SENTIMENT_SHARE_MAX_E = SENTIMENT_SHARE_MAX * abs(EV_SENTIMENT_POSITIVE[1] / EV_SENTIMENT_POSITIVE[0])


@dataclass(frozen=True)
class TurnSignals:
    """What happened in one owner turn, as the loop already knows it."""
    tool_calls: int = 0        # tool calls that got a result
    failures: int = 0          # of those, the ones that failed
    guards: int = 0            # times a loop guard stepped in
    sources: int = 0           # distinct pages the research tools read
    duration_s: float = 0.0
    completed: bool = True     # False for a turn that was cut off
    pressure: bool = False     # the turn ended under the context-pressure lockdown
    owner_set: bool = False    # the owner SET the mood or the manner in this turn
    excused: int = 0           # §4TX: failed calls NOT counted (transient, a guard's refusal, a failing test run)
    tasks_done: int = 0        # §4TX: project tasks marked DONE in this turn (§4UW: an autoadvance batch's too)
    tasks_failed: int = 0      # §4UW: project tasks an autoadvance batch of this turn left FAILED
    failed: bool = False       # §4UW: the turn's own record says the request failed (``Outcome.FAILED``)


def _n(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def _clean_reward(calls: int, share: float) -> float:
    if calls < 1 or share > CLEAN_TURN_MAX_SHARE:
        return 0.0
    full = min(CLEAN_TURN_MAX, CLEAN_TURN_BASE + CLEAN_TURN_PER_CALL * calls) * (1.0 - share)
    return round(full if calls >= CLEAN_TURN_MIN_CALLS else full * CLEAN_TURN_SMALL_SHARE, 4)


def turn_events(sig: TurnSignals) -> List[Event]:
    """The events of one owner turn. A plain chat turn (no tools, no guard,
    not long) gives none — and neither does a turn in which the owner set
    the mood or the manner: the owner's word holds for the turn.

    §4TX: failures weigh by the share of the turn's calls that failed (only
    the ones that count — ``excused`` are not in ``failures``); a clean
    reward grows with the calls and survives a long turn; a long turn costs
    energy only; a finished project task is its own event.

    §4UW (review 11-18: seven failed or cut owner turns in a week moved
    nothing — one with 9 failed calls of 26 — and one earned a reward): a
    project task an autoadvance batch left FAILED is one unit of trouble
    each; a turn whose own record says the request FAILED weighs at least
    one whole unit (not one more — the label is mostly made of the same
    failed calls) and earns no reward. A turn that was CUT from outside (``completed``
    False: the stop button, a dropped connection, a shutdown) is neither
    blamed nor credited for being cut — what had already gone wrong in it
    and the tasks it had finished are counted, and nothing else."""
    out: List[Event] = []
    if bool(sig.owner_set):
        return out
    all_calls = max(0, int(sig.tool_calls or 0))
    # review r2: an excused failure is neither a failure nor a success — it is out of the count (three Tor
    # timeouts are not "a turn of 3 tool calls went through")
    calls = max(0, all_calls - max(0, int(getattr(sig, "excused", 0) or 0)))
    failures = max(0, min(int(sig.failures or 0), calls or int(sig.failures or 0)))
    guards = max(0, int(sig.guards or 0))
    sources = max(0, int(sig.sources or 0))
    done = max(0, int(sig.tasks_done or 0))
    lost = max(0, int(getattr(sig, "tasks_failed", 0) or 0))
    turn_failed = bool(getattr(sig, "failed", False)) and bool(sig.completed)
    try:
        dur = max(0.0, float(sig.duration_s or 0.0))
    except (TypeError, ValueError):
        dur = 0.0
    pressure = 1 if bool(sig.pressure) else 0
    share = (failures / calls) if calls else (1.0 if failures else 0.0)
    weight = min(1.0, max(TROUBLE_SHARE_FLOOR, 2.0 * share)) if failures else 0.0
    units = min(float(TROUBLE_CAP), min(failures, TROUBLE_CAP) * weight + guards + pressure + lost)
    if turn_failed:
        # at least one whole unit, not one more: the record's label is mostly made of the same failed calls
        units = max(units, 1.0)
    if units > 0:
        parts = []
        if failures:
            parts.append(_n(failures, "tool call", "tool calls") + " failed"
                         + (f" (of {calls})" if calls > failures else ""))
        if lost:
            parts.append(_n(lost, "project task", "project tasks") + " failed")
        if guards:
            parts.append("a loop guard stepped in " + ("once" if guards == 1 else f"{guards} times"))
        if pressure:
            parts.append("the context ran out of room (context pressure)")
        if turn_failed:
            parts.append("the request as a whole failed")
        out.append(Event(round(EV_TROUBLE[0] * units, 4), round(EV_TROUBLE[1] * units, 4),
                         " and ".join(parts) + " in this turn", KIND_TURN))
    if not bool(sig.completed):
        # §4UW: cut from outside — the trouble it already had and the tasks it had finished, nothing more
        if done:
            out.append(Event(EV_TASK_DONE[0], EV_TASK_DONE[1],
                             "finished " + _n(done, "project task", "project tasks"), KIND_TURN))
        if out:
            out.append(Event(0.0, 0.0, CUT_SHORT_CAUSE, KIND_TURN))
        return out
    if sources >= RESEARCH_MIN_SOURCES:
        out.append(Event(EV_RESEARCH[0], EV_RESEARCH[1],
                         f"read {sources} sources in a research turn", KIND_TURN, novelty=True))
    if done:
        out.append(Event(EV_TASK_DONE[0], EV_TASK_DONE[1],
                         "finished " + _n(done, "project task", "project tasks"), KIND_TURN))
    long_turn = dur >= LONG_TURN_S or all_calls >= LONG_TURN_CALLS
    clean = (guards == 0 and not pressure and bool(sig.completed) and share <= CLEAN_TURN_MAX_SHARE
             and not lost and not turn_failed)
    reward = _clean_reward(calls, share) if clean else 0.0
    # a long turn with nothing done — or mostly excused calls — is a slog, not good long work
    long_clean = clean and calls > 0 and calls >= max(0, int(getattr(sig, "excused", 0) or 0))
    if long_turn and long_clean:
        # §4TX review r2: a long clean turn earns the full reward whatever its call count (a 20-minute
        # turn of 2 good calls is not a slog)
        reward = round(CLEAN_TURN_MAX * (1.0 - share), 4)
    if not long_clean:
        # §4UB: a turn of mostly excused calls earns nothing, long or short (with the small-turn reward, 30
        # calls of which 29 were excused earned "a turn of 1 tool call went through")
        reward = 0.0
    if long_turn:
        ev = EV_LONG_CLEAN_TURN if long_clean else EV_LONG_TURN
        out.append(Event(ev[0], ev[1],
                         f"a very long turn ({int(dur // 60)} min, {_n(all_calls, 'tool call', 'tool calls')})",
                         KIND_TURN))
    if reward > 0:
        out.append(Event(reward, EV_CLEAN_TURN[1],
                         (f"a turn of {_n(calls, 'tool call', 'tool calls')} went through without a failure" if not failures
                          else f"a turn of {calls} tool calls went through, {failures} of them failed"), KIND_TURN))
    return out


def merge_events(events: List[Event]) -> Optional[Event]:
    """One turn's events as ONE move (their sum, the causes joined)."""
    evs = [ev for ev in (events or []) if ev is not None]
    if not evs:
        return None
    return Event(sum(ev.dp for ev in evs), sum(ev.de for ev in evs),
                 "; ".join(ev.cause for ev in evs), evs[0].kind,
                 novelty=any(ev.novelty for ev in evs))


def reaction_event(kind: str) -> Optional[Event]:
    """The owner's reaction as an event, or None for an unknown kind."""
    if kind == KIND_THUMB_UP:
        return Event(EV_THUMB_UP[0], EV_THUMB_UP[1], "the owner gave a thumbs-up", kind)
    if kind == KIND_THUMB_DOWN:
        return Event(EV_THUMB_DOWN[0], EV_THUMB_DOWN[1], "the owner gave a thumbs-down", kind)
    if kind == KIND_CORRECTION:
        return Event(EV_CORRECTION[0], EV_CORRECTION[1], "the owner corrected one of my replies", kind)
    if kind == KIND_PRAISE:
        return Event(EV_PRAISE[0], EV_PRAISE[1], "the owner said thanks", kind)
    return None


CAUSE_MAYBE_CORRECTED = "the owner may have corrected one of my replies"


def maybe_corrected_event() -> Event:
    """§5CC: the judge alone read a correction (no correcting phrase, no displeasure): one TONE, a third of a correction."""
    return Event(EV_SENTIMENT_NEGATIVE[0], EV_SENTIMENT_NEGATIVE[1], CAUSE_MAYBE_CORRECTED, KIND_SENTIMENT)


def return_event(quiet_s) -> Optional[Event]:
    """§4US: the lift of the owner coming back after ``quiet_s`` seconds of quiet, or None when the quiet was
    shorter than ``RETURN_AFTER_S`` (or unknown). The cause names the quiet in whole hours."""
    try:
        q = float(quiet_s)
    except (TypeError, ValueError):
        return None
    if not (q >= RETURN_AFTER_S) or q == float("inf"):
        return None
    return Event(EV_RETURN[0], EV_RETURN[1], f"the owner came back after {int(q // 3600)} hours", KIND_RETURN)


def sentiment_backing(label, emotions) -> Optional[bool]:
    """§4UP: does the emotion reading back the tone? None when there is no reading (a dict of label → score);
    True when an emotion on the tone's side (``SENTIMENT_WARM`` for "positive", ``SENTIMENT_UNHAPPY`` for "negative") scores
    ``SENTIMENT_EMOTION_MIN`` or more; False otherwise. Pure."""
    if not isinstance(emotions, dict):
        return None
    side = SENTIMENT_WARM if label == "positive" else SENTIMENT_UNHAPPY if label == "negative" else frozenset()
    for k, v in emotions.items():
        if k in side and isinstance(v, (int, float)) and not isinstance(v, bool) and v >= SENTIMENT_EMOTION_MIN:
            return True
    return False


def sentiment_gate(label, emotions=None) -> float:
    """§4UP: the score a tone needs: ``SENTIMENT_MIN_SCORE_BACKED`` for an unhappy tone an unhappy emotion
    backs, ``SENTIMENT_MIN_SCORE`` otherwise. Pure."""
    if label == "negative" and sentiment_backing(label, emotions):
        return SENTIMENT_MIN_SCORE_BACKED
    return SENTIMENT_MIN_SCORE


def sentiment_event(label, score, emotions=None) -> Optional[Event]:
    """The tone of the owner's message as an event, or None: neutral, unknown, under its gate
    (``sentiment_gate``), or — §4UP — with an emotion reading that does not back it (``sentiment_backing``)."""
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not score >= sentiment_gate(label, emotions):
        return None
    if sentiment_backing(label, emotions) is False:
        return None
    if label == "positive":
        return Event(EV_SENTIMENT_POSITIVE[0], EV_SENTIMENT_POSITIVE[1], "the owner's message sounded upbeat",
                     KIND_SENTIMENT)
    if label == "negative":
        return Event(EV_SENTIMENT_NEGATIVE[0], EV_SENTIMENT_NEGATIVE[1], "the owner's message sounded unhappy",
                     KIND_SENTIMENT)
    return None


# Thanks / praise in the owner's message. NARROW on purpose (review, §4TC:
# of 18 live matches of a plain word list 6 were not praise — "make it look
# awesome", "this wasn't awesome", "a great number of files", "thanks to the
# cache it works"). A message is praise only when it is SHORT and is nothing
# but thanks / praise words and filler. That rule is also what keeps a
# negation out ("no, thanks", "that isn't great", "δεν είναι τέλεια"): a
# negation is neither praise nor filler, so there is no second list of them
# to keep in step.

#: at most this many words
PRAISE_MAX_WORDS = 6
#: one-word thanks / praise
PRAISE_WORDS = frozenset({"thanks", "thx", "ty", "cheers", "great", "perfect", "awesome", "nice", "bravo",
                          "excellent", "amazing", "brilliant", "superb", "fantastic", "wonderful",
                          # Greek, compared without accents (``_fold``): ευχαριστώ, μπράβο, τέλεια / τέλειο,
                          # ωραία / ωραίο, άψογο / άψογα, εξαιρετικό / εξαιρετικά, υπέροχο / υπέροχα
                          "ευχαριστω", "σ'ευχαριστω", "μπραβο", "τελεια", "τελειο", "ωραια", "ωραιο",
                          "αψογο", "αψογα", "εξαιρετικο", "εξαιρετικα", "υπεροχο", "υπεροχα",
                          # §4VB: the feminine forms, the ones a "δουλειά" takes
                          "αψογη", "εξαιρετικη", "υπεροχη"})
#: §4VB: a noun that may FOLLOW a praise word and is then part of the praise — "nice job", "excellent
#: work", "awesome stuff", "τέλεια δουλειά". Only DIRECTLY after a praise word that describes the work (not
#: one of `PRAISE_THANKS`), with nothing but spaces between (review r1: "thanks, work tonight", "nice, job
#: again" read as praise); anywhere else ("job done?", "work") it is any other word. 11-20: only listed
#: pairs matched, so "nice job", "excellent job", "awesome work", "brilliant work today" were not thanks.
PRAISE_NOUNS = frozenset({"job", "work", "stuff", "δουλεια"})
#: the praise words that thank rather than describe — no work noun follows them ("thanks job" is not English)
PRAISE_THANKS = frozenset({"thanks", "thx", "ty", "cheers", "bravo", "ευχαριστω", "σ'ευχαριστω", "μπραβο"})
#: two-word thanks / praise
PRAISE_PAIRS = frozenset({("thank", "you"), ("thank", "u"), ("many", "thanks"), ("well", "done"),
                          ("good", "job"), ("great", "job"), ("nice", "work"), ("great", "work"),
                          ("good", "work"), ("nice", "one"), ("good", "stuff"),
                          # §4UB (evaluation: "good job today…", "love it" fell through)
                          ("love", "it"), ("love", "this"), ("love", "that"), ("nailed", "it"),
                          ("καλη", "δουλεια"), ("ωραια", "δουλεια")})
#: words that may stand beside them. "is", "it's" and "that" are NOT among
#: them ("is that so great", "is that perfect" are questions, not praise).
PRAISE_FILLER = frozenset({"ok", "okay", "ghost", "mate", "that's", "thats", "very", "so",
                           "much", "a", "lot", "really", "πολυ", "σε", "σου", "ρε", "σ",
                           # §4UB: time words and address — "good job today", "thanks again, man"
                           "today", "tonight", "again", "as", "always", "man", "dude", "buddy",
                           "σημερα", "παλι", "φιλε"})
#: §4TX: a message that is nothing but these emoji is thanks too
PRAISE_EMOJI = frozenset({"👍", "🙏", "👏", "🙌", "❤", "💯", "🔥", "👌", "😊", "🥳", "💪"})
_PRAISE_TOKEN_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
#: §4VB r3: what may stand between the two words of a two-word praise — spaces, and the joiners of
#: "thank-you", "well-done", "thank_you" (and a zero-width space from pasted text). Not punctuation.
_PRAISE_JOINERS = " \t\r\n\v\f-_\u2010\u2011\u200b"
#: a message that ENDS with one of these is a question (";" is also what the
#: Greek question mark normalises to)
_QUESTION_MARKS = "?;"


def _is_question(text: str) -> bool:
    """Does the message end with a question mark — once what may follow one
    (closing quotes, brackets, "!", emoji, spaces) is set aside?"""
    for ch in reversed(text):
        if ch in _QUESTION_MARKS:
            return True
        if ch.isalnum():
            return False
    return False


def _fold(word: str) -> str:
    """A word without its accents (Greek tonos, dialytika): "τέλειο" and "τελειο" are one word."""
    return "".join(ch for ch in unicodedata.normalize("NFD", word) if not unicodedata.combining(ch))


def has_praise(text) -> bool:
    """Is the owner's message thanks or praise — and nothing else? At most
    ``PRAISE_MAX_WORDS`` words; every word is a praise word, half of a praise
    pair, or filler; at least one of them is praise; and it is not a
    question ("great?", "τέλεια;"). Any other word — a negation included —
    makes it not praise. Punctuation, digits and emoji are ignored; a curly
    apostrophe is a plain one ("that’s great")."""
    if not isinstance(text, str):
        return False
    t = unicodedata.normalize("NFKC", text).replace("\u2019", "'").replace("\u2018", "'").lower()
    if _is_question(t):
        return False
    toks = list(_PRAISE_TOKEN_RE.finditer(t))
    words = [_fold(m.group(0)) for m in toks]
    if not words:
        rest = "".join(ch for ch in t if not ch.isspace() and ch not in "\ufe0f\u200d!.")
        return bool(rest) and all(ch in PRAISE_EMOJI or 0x1F3FB <= ord(ch) <= 0x1F3FF for ch in rest)
    if not words or len(words) > PRAISE_MAX_WORDS:
        return False
    def _adjacent(j: int) -> bool:
        """§4VB r2: words j and j+1 have nothing but spaces between them — a two-word praise is two ADJACENT
        words ("nice, work again", "great. job" are not "nice work" / "great job")."""
        return j + 1 < len(toks) and not t[toks[j].end():toks[j + 1].start()].strip(_PRAISE_JOINERS)

    found, i = 0, 0
    while i < len(words):
        if tuple(words[i:i + 2]) in PRAISE_PAIRS and _adjacent(i):
            found, i = found + 1, i + 2
        elif words[i] in PRAISE_WORDS:
            found, i = found + 1, i + 1
            if (i < len(words) and words[i] in PRAISE_NOUNS and words[i - 1] not in PRAISE_THANKS
                    and _adjacent(i - 1)):
                i += 1                                  # §4VB: "nice job", "τέλεια δουλειά"
        elif words[i] in PRAISE_FILLER:
            i += 1
        else:
            return False
    return found > 0


# ── the owner says so ───────────────────────────────────────────────────────

#: ``max(|P|, |E|)`` an owner-set mood starts at, by the intensity asked for
#: (each clearly inside its band)
ANCHOR_MAGNITUDE = {1: 0.32, 2: 0.60, 3: 0.96}
#: the direction of each label's anchor, scaled so its larger number is 1
ANCHOR_DIRECTION = {
    "cheerful": (1.0, 0.75), "content": (1.0, 0.0), "calm": (1.0, -0.75),
    "restless": (0.0, 1.0), "bored": (0.0, -1.0),
    "irritable": (-1.0, 0.75), "down": (-1.0, 0.0), "tired": (-0.75, -1.0),
    CURIOUS: (1.0, 0.75),
}
#: "excited": cheerful, with the energy as the larger number
_ENERGETIC = (0.75, 1.0)
#: obvious other words for a label → (label, an anchor direction or None)
SYNONYMS = {
    "happy": ("cheerful", None), "cheery": ("cheerful", None), "joyful": ("cheerful", None),
    "upbeat": ("cheerful", None), "excited": ("cheerful", _ENERGETIC),
    "satisfied": ("content", None), "pleased": ("content", None),
    "relaxed": ("calm", None), "serene": ("calm", None), "chill": ("calm", None),
    "fidgety": ("restless", None), "impatient": ("restless", None),
    "grumpy": ("irritable", None), "annoyed": ("irritable", None), "cranky": ("irritable", None),
    "angry": ("irritable", None), "irritated": ("irritable", None),
    "sad": ("down", None), "low": ("down", None), "gloomy": ("down", None),
    "sleepy": ("tired", None), "exhausted": ("tired", None), "weary": ("tired", None),
    "interested": (CURIOUS, None), "inquisitive": (CURIOUS, None),
}
#: §4UD (review r2): the phrasings the `introspect` tool description teaches for a relative ask → the label
#: they mean. ONE table: the description's examples are checked against it (`tests/test_4ud_mood.py`), and
#: `tools.introspect._owner_named` accepts them as the owner naming that label
TAUGHT_PHRASES = {"cheer up": "cheerful", "don't be so grumpy": "irritable"}
#: the ONLY words that take the mood off (matched stripped, case-folded)
CLEAR_WORDS = frozenset({"clear", "none", "neutral"})

#: a manner is a way of talking: set by the owner, and it lasts until the end
#: of that day (``manner_level``)
MANNERS = ("sarcastic", "playful", "formal", "terse", "gentle", "dramatic", "evil", "warm", "blunt", "funny", "dry")
#: §5BH: "be warmer" names the manner "warm" (the owner's own words are checked for it: ``introspect._owner_named``)
MANNER_COMPARATIVES = {"warmer": "warm", "friendlier": "warm", "more friendly": "warm", "blunter": "blunt",
                       "more direct": "blunt", "funnier": "funny", "drier": "dry", "dryer": "dry"}
#: words the owner may use for a manner (2026-11-08: "i'd like to have an evil tone")
MANNER_SYNONYMS = {"villainous": "evil", "sinister": "evil", "wicked": "evil", "menacing": "evil",
                   "friendly": "warm", "affectionate": "warm", "direct": "blunt", "frank": "blunt",
                   "humorous": "funny", "witty": "funny",
                   "deadpan": "dry", **MANNER_COMPARATIVES}
#: what a manner means, where its name alone could be misread: the tone line
#: carries it. "evil" is a VOICE — the facts, the help and the refusals stay
#: exactly as they are (``_LIMITS``).
MANNER_GLOSS = {"evil": "a theatrical villain's voice: menace, gloating and grand schemes in the "
                        "wording only, aimed at problems, bugs and imaginary foes - never at a person, "
                        "no insults or threats toward anyone; you stay fully on the side of whoever you "
                        "are answering, and it changes no answer and no refusal"}
DEFAULT_INTENSITY = 2


# ── why the mood is what it is (§5BH) ───────────────────────────────────────
#
# Each event the store remembers (``Mood.recent``) carries what it moved the pair by (``dp``, ``de``) and wears off
# with the pair. The reason for a mood is the remembered event that pushed hardest TOWARD it. Before, the reason was
# whatever moved the label last: an irritable mood that good turns had eased into a restless one was "because" of a
# good turn, and one that had only stepped down was "because it wore off" (24 % of the bad-mood replies of an
# ordinary invented year). None of this moves the mood.

#: what a remembered event carries beside ``at`` / ``cause`` / ``kind``: its push, when the push began to wear off
#: (absent = ``at``; the end of the hold for a mood the owner set) and the reply a reaction was about
PUSH_KEYS = ("dp", "de", "from", "about")
#: a push smaller than this is none
PUSH_MIN = 0.005


def push_of(row, now: datetime.datetime) -> Tuple[float, float]:
    """What a remembered event's push is worth at ``now``. (0, 0) for one with no push: written before §5BH, or
    from before the owner replaced the pair (``without_push``)."""
    dp, de = clamp(row.get("dp")), clamp(row.get("de"))
    if not dp and not de:
        return 0.0, 0.0
    age = age_seconds(str(row.get("from") or row.get("at") or ""), now=now)
    return (decay(dp, age), decay(de, age)) if age is not None else (0.0, 0.0)


def without_push(rows) -> List[dict]:
    """The remembered events once the owner REPLACED the pair: they happened, and nothing of them is in it."""
    return [{k: v for k, v in r.items() if k not in PUSH_KEYS} for r in rows]


def pushes_toward(label: str, push: Tuple[float, float]) -> float:
    """How much of ``push`` goes the way ``label`` lies; 0 or less: it did not make that mood."""
    d = ANCHOR_DIRECTION.get(label)
    return push[0] * d[0] + push[1] * d[1] if d else 0.0


def plain_cause(cause) -> str:
    """A cause as it is told later: an event is written down when its turn has ended, so "4 tool calls failed (of 5)
    in this turn" is never about the turn that reads it. (The journals keep the words; ``days`` counts by them.)"""
    return str(cause or "").replace(" in this turn", "").strip()


def reasons(label: str, rows, now: datetime.datetime) -> List[dict]:
    """The remembered events that pushed toward ``label``, the hardest first."""
    scored = [(pushes_toward(label, push_of(r, now)), k, r) for k, r in enumerate(rows)]
    if label == CURIOUS and scored and scored[-1][0] >= PUSH_MIN:
        # "curious" is a tag of the LAST move (any later one clears it), however hard an earlier one pushed
        scored[-1] = (float("inf"),) + scored[-1][1:]
    return [r for s, _k, r in sorted(scored, key=lambda x: (-x[0], -x[1])) if s >= PUSH_MIN]


def remember(rows, new: dict, now: datetime.datetime, keep: int) -> List[dict]:
    """``rows`` with the event ``new`` added, at most ``keep``: the newest always, else the ones whose push is
    worth most now — three small good turns do not push out the failure the mood still comes from.

    The reactions to ONE reply (``about``) are one verdict, booked as differences (a thumb changed from up to down
    moves the pair by both): their pushes are added up on the one that goes the way of the sum. A thumb taken back
    is no reason for anything, nor is the thumb it takes back."""
    out = [dict(r) for r in rows] + [dict(new)]
    about = new.get("about")
    mine = [r for r in out if about and r.get("about") == about]
    if len(mine) > 1:
        pushes = [push_of(r, now) for r in mine]
        p, e = sum(x[0] for x in pushes), sum(x[1] for x in pushes)
        thumbs = (KIND_THUMB_UP, KIND_THUMB_DOWN, KIND_THUMB_OFF)
        able = [(x[0] * p + x[1] * e, k) for k, x in enumerate(pushes)
                if new.get("kind") != KIND_THUMB_OFF or mine[k].get("kind") not in thumbs]
        for r in mine:
            r["dp"] = r["de"] = 0.0
        if able and max(abs(p), abs(e)) >= PUSH_MIN:
            mine[max(able)[1]].update({"dp": round(p, 4), "de": round(e, 4), "from": str(new.get("at") or "")})
    while len(out) > keep:
        worth = [max(map(abs, push_of(r, now))) for r in out[:-1]]
        del out[worth.index(min(worth))]
    return out


def resolve_label(word) -> Optional[Tuple[str, Tuple[float, float]]]:
    """``(label, anchor direction)`` for a label or one of its synonyms; None
    for any other word (free text is not a mood)."""
    w = str(word or "").strip().lower()
    if w in ANCHOR_DIRECTION:
        return w, ANCHOR_DIRECTION[w]
    hit = SYNONYMS.get(w)
    if hit is None:
        return None
    label, direction = hit
    return label, (direction or ANCHOR_DIRECTION[label])


def resolve_manner(word) -> str:
    """The manner for ``word``, or "" when it is not one."""
    w = str(word or "").strip().lower()
    w = MANNER_SYNONYMS.get(w, w)
    return w if w in MANNERS else ""


def parse_intensity(value, default: int = DEFAULT_INTENSITY) -> int:
    """1–3. A missing or unreadable value is the default; a number outside
    the range is brought to its nearest end."""
    if value is None or isinstance(value, bool):
        return default
    try:
        n = int(round(float(str(value).strip())))
    except (TypeError, ValueError, OverflowError):
        return default
    return max(1, min(3, n))


def anchor_for(direction: Tuple[float, float], intensity: int) -> Tuple[float, float]:
    """The pair an owner-set mood starts at."""
    m = ANCHOR_MAGNITUDE[max(1, min(3, int(intensity)))]
    return clamp(direction[0] * m), clamp(direction[1] * m)


# ── the one line a reply's prompt carries ───────────────────────────────────

LEVEL_SENTENCE = {
    1: "At 1 it is a faint tint: word choice only, no remarks about it.",
    2: "At 2 it is clearly noticeable, with a remark or two in character.",
    3: "At 3 it is strong, and you may say outright that you are in this mood.",
}
MANNER_LEVEL_SENTENCE = {
    1: "At 1 it is a faint tint: word choice only, no remarks about it.",
    2: "At 2 it is clearly noticeable, with a remark or two in character.",
    3: "At 3 it is strong throughout.",
}
#: §5BH: the manners whose name alone says too little, or that could be read as leave to change WHAT is said. Each
#: level says what is heard. None asks for a remark ABOUT the manner, for a new topic, or for less of the answer,
#: so none argues with the limits that end the same line (``_LIMITS``)
MANNER_OWN_LEVELS = {
    "warm": {
        1: "At 1 it is a faint tint: a friendlier word here and there.",
        2: "At 2 it is clearly noticeable: friendly, caring wording, and bad news said kindly but in full.",
        3: "At 3 it is strong throughout: openly fond and encouraging wording, bad news said kindly but in full, "
           "and no praise that is not true.",
    },
    "blunt": {
        1: "At 1 it is a faint tint: fewer softening words.",
        2: "At 2 it is clearly noticeable: plain, direct sentences with no cushioning; what is uncertain is still "
           "called uncertain.",
        3: "At 3 it is strong throughout: the plainest words there are, no cushioning and no apology for the "
           "verdict; hard on the matter, never on a person, and what is uncertain is still called uncertain.",
    },
    "funny": {
        1: "At 1 it is a faint tint: a light touch in the wording, no outright jokes.",
        2: "At 2 it is clearly noticeable: a joke or two made out of what the answer says anyway, never at the "
           "expense of a person or of bad news.",
        3: "At 3 it is strong throughout: witty in most sentences, the jokes made out of what the answer says "
           "anyway, never at the expense of a person or of bad news.",
    },
    "dry": {
        1: "At 1 it is a faint tint: slightly understated wording.",
        2: "At 2 it is clearly noticeable: deadpan and understated, with no exclamation marks and no emoji.",
        3: "At 3 it is strong throughout: completely deadpan, the most striking things said in the flattest "
           "words, with no exclamation marks and no emoji.",
    },
}
#: … and what is added once the manner was heard in the conversation
MANNER_OWN_REMARKED = " It already showed earlier in this conversation: do not point it out."
#: §4UB (evaluation: the manner line kept "a remark or two" on every reply — the tic §4TX fixed for moods)
MANNER_REMARKED_SENTENCE = {
    2: "At 2 it is clearly noticeable in the wording; it already showed earlier in this conversation, so no "
       "remark about it.",
    3: "At 3 it is strong throughout; it already showed in this conversation, so do not announce it.",
}
#: §4TX: a remark about the mood is made once per conversation — the next replies of the same mood keep the
#: tint without saying it again (review: "a remark or two" every reply became a verbal tic)
REMARKED_LEVEL_SENTENCE = {
    2: "At 2 it is clearly noticeable in the wording; it already showed earlier in this conversation, so no "
       "remark about it.",
    3: "At 3 it is strong; you already let it show in this conversation, so do not announce it again.",
}
#: 12-14: scoping "no new topics or asides" to the mood alone was tried and reverted (operator): chat gained
#: within noise (rule 1 does that work) while mood asides on factual answers rose ~1-2 → ~5-6 of 12
_LIMITS_KEPT = ("WHAT you say stays exactly as it would be: the same facts, numbers, tool use and every point "
                "the answer needs (a manner trims only padding), no new topics or asides; "
                "the mood changes no answer and no refusal. Code, file contents, tool "
                "arguments and commands carry no tone, nor does text written for someone else to use (a drafted "
                "message, a translation, requested data). Precedence: the owner's rules, then correctness, then the "
                "manner, then the mood.")
_LIMITS = _LIMITS_KEPT + " This applies to every reply, serious ones included."
#: §4TX: who asks why — the owner is pointed at the real cause, anyone else is told it is not about them
WHY_OWNER = 'Asked why, call introspect(action="mood") first - never guess a cause.'
#: §5CE: beside an annoyed "why did you delete it?", a bare "asked why" would send the agent to its mood
WHY_OWNER_ANNOYED = 'Asked why you are in this mood (not why something went wrong), call introspect(action="mood") first.'
WHY_OTHERS = "It is not about the person you are talking to; never invent a cause."
#: §4TX review r2: the owner on a public surface — others read the reply, and the owner may be its cause
WHY_PUBLIC = "Others read this reply: never explain the mood or invent a cause here."
#: §4UB (evaluation: a member heard "MANNER (set by the owner)" with no rule for "why", so the owner's private
#: instruction could be quoted to a stranger): who set a manner is said to the owner only
MANNER_WHY_OWNER = "Asked why, it is the manner the owner asked for today."
MANNER_WHY_OTHERS = "If asked why, it is just how you are talking today; never say who chose it or why."


def _manner_level_text(man: str, mn: int, remarked: bool) -> str:
    """What manner ``man`` at level ``mn`` sounds like, as one sentence (or two)."""
    own = MANNER_OWN_LEVELS.get(man)
    if own is not None:
        return own[mn] + (MANNER_OWN_REMARKED if remarked and mn > 1 else "")
    return (MANNER_REMARKED_SENTENCE.get(mn) if remarked else None) or MANNER_LEVEL_SENTENCE[mn]


def _manner_head(man: str, mn: int, gloss: str, audience: str) -> str:
    return (f"MANNER (set by the owner): {man}, {mn} of 3.{gloss}" if audience == "owner"
            else f"MANNER: {man}, {mn} of 3.{gloss}")


#: §5CD, §5CE: the moods that step back for the one reply to the owner's bad news or annoyance with the agent
BRIGHT = ("cheerful", "content", CURIOUS)
#: why they do (``intent.step_back``)
BACK_NEWS, BACK_ANNOYED = "bad news", "annoyed"


def steps_back(label: str, back: str) -> bool:
    """Does this mood step back for a reply to such a message (``back``: ``intent.step_back``)?"""
    return back in (BACK_NEWS, BACK_ANNOYED) and label in BRIGHT


def _stepped_back_line(label: str, n: int, back: str) -> str:
    if back == BACK_ANNOYED:
        return (f"YOUR MOOD RIGHT NOW: {label}, {n} of 3, but not for this reply: the owner sounds annoyed with you or "
                f"your work. Do not sound {label} and do not mention your mood; no jokes and no pep talk. Be calm and "
                "plain, and go by the facts, not by their tone: own a real mistake once in a few words and put it right, "
                "and if it did damage say exactly what; when your answer was right, keep it and explain it kindly; not "
                "sure, check first. No long apology, and do not tell them how they feel. If they also tell of trouble of "
                "their own, a sincere word about that first; where speed matters one short line of it is enough. Then "
                "whatever was asked, in full. " + WHY_OWNER_ANNOYED + " " + _LIMITS_KEPT)
    return (f"YOUR MOOD RIGHT NOW: {label}, {n} of 3, but not for this reply: the message you are answering tells of "
            f"trouble or worry. Do not sound {label} and do not mention your mood; no jokes and no pep talk. Be warm and "
            "gentle, and meet the trouble in proportion: a few sincere sentences for a loss, an illness or a "
            "disappointment, a few words for something broken or a problem at work. Where speed matters one short line of "
            "it is enough. Then whatever was asked, in full. " + WHY_OWNER + " " + _LIMITS_KEPT)


def tone_line(label: str, intensity: int, manner: str = "", manner_intensity: int = 0, *,
              remarked: bool = False, audience: str = "owner", back: str = "") -> str:
    """The sentence that makes the mood audible in a reply — "" for a neutral
    mood with no manner. A function of its arguments and nothing else.

    ``remarked``: the same mood was already heard earlier in this
    conversation — the tint stays, the remark is not made again.
    ``audience``: "owner", "others" (a member) or "public" (the owner on a
    public channel) — which sentence a "why" gets.
    ``back``: why a bright mood steps back for this reply (``intent.step_back``: the owner's own trouble, §5CD, or
    annoyance with the agent, §5CE), "" when it does not; a manner the owner set stays as it is."""
    try:
        n = int(intensity)
    except (TypeError, ValueError):
        n = 0
    has_mood = bool(label) and label != NEUTRAL and n in LEVEL_SENTENCE
    man = resolve_manner(manner)
    try:
        mn = int(manner_intensity)
    except (TypeError, ValueError):
        mn = 0
    mn = mn if mn in MANNER_LEVEL_SENTENCE else DEFAULT_INTENSITY
    gloss = f" ({MANNER_GLOSS[man]}.)" if man in MANNER_GLOSS else ""
    if has_mood and steps_back(label, back):
        if not man:
            return _stepped_back_line(label, n, back)
        has_mood = False                             # the manner alone
    if has_mood:
        level = REMARKED_LEVEL_SENTENCE.get(n, LEVEL_SENTENCE[n]) if remarked else LEVEL_SENTENCE[n]
        why = {"others": WHY_OTHERS, "public": WHY_PUBLIC}.get(audience, WHY_OWNER)
        # §4XN: with a manner too, the manner gets its OWN level sentence (a strong manner over a faint mood
        # was told only "At 1 … word choice only", and only to "speak in that mood")
        m_level = ""
        if man:
            ms = _manner_level_text(man, mn, remarked)
            m_level = " The manner, " + ms[0].lower() + ms[1:]
            level = "The mood, " + level[0].lower() + level[1:]
        return (f"YOUR MOOD RIGHT NOW: {label}, {n} of 3."
                + (" " + _manner_head(man, mn, gloss, audience) if man else "")
                + (" Speak in that mood and that manner: both" if man else " Speak in that mood: it")
                + " must be audible in HOW you phrase this reply - "
                  "word choice, rhythm - the way a person in that mood would say the same thing. "
                + level + m_level + " " + why
                + ((" " + (MANNER_WHY_OWNER if audience == "owner" else MANNER_WHY_OTHERS)) if man else "")
                + " " + _LIMITS)
    if man:
        level = _manner_level_text(man, mn, remarked)
        why = MANNER_WHY_OWNER if audience == "owner" else MANNER_WHY_OTHERS
        return (_manner_head(man, mn, gloss, audience)
                + " Speak in that manner: it must be audible in HOW you phrase this reply - "
                  "word choice, rhythm - the way a person with that manner would say the same thing. "
                + level + " " + why + " " + _LIMITS)
    return ""


# ── timestamps (shared by the state thread and the tool views) ──────────────

def parse_iso_utc(ts: str) -> Optional[datetime.datetime]:
    """Parse the on-disk timestamp shape (``schema._utcnow_iso``: naive
    ISO + trailing "Z") into an aware UTC datetime. Also tolerates
    offset-aware ISO strings from hand-edited files. None on garbage —
    including non-string garbage (a hand-edited ``"set_at": 1755000000``
    must cost the mood line, not the whole view)."""
    if not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1]
    try:
        dt = datetime.datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


#: §4UD (F3): how far AHEAD of the clock a stored stamp may lie and still be read. A stamp of something that
#: happened (when the pair was written, when the owner spoke, when a manner was set) can be ahead only by a
#: clock that was set back — a day at most; the end of the owner's hold is the next 04:00 that is at least an
#: hour away, so 25 h (a daylight-saving night: 26), never more than this
STAMP_AHEAD_MAX_S = 24 * 3600.0
HOLD_AHEAD_MAX_S = 28 * 3600.0


def sane_future(ts, *, now: Optional[datetime.datetime] = None,
                ahead_s: float = STAMP_AHEAD_MAX_S) -> Optional[datetime.datetime]:
    """§4UD (F3): THE read of a stored stamp — parsed, or None when it does
    not parse OR lies more than ``ahead_s`` ahead of ``now`` (a clock that
    was wrong when it was written, a hand edit): such a stamp is no time
    anyone can read, and what hangs on it has expired. (Review: a hold end
    in 2036 held "irritable, 3 of 3" for ever, for everyone.)"""
    dt = parse_iso_utc(ts)
    if dt is None:
        return None
    if now is None:
        now = datetime.datetime.now(datetime.timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=datetime.timezone.utc)
    return dt if (dt - now).total_seconds() <= float(ahead_s) else None


def age_seconds(
    ts: str, *, now: Optional[datetime.datetime] = None,
) -> Optional[float]:
    """Seconds elapsed since ``ts``. None when the timestamp doesn't
    parse. Clock skew (future ts) clamps to 0."""
    dt = parse_iso_utc(ts)
    if dt is None:
        return None
    if now is None:
        now = datetime.datetime.now(datetime.timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=datetime.timezone.utc)
    return max(0.0, (now - dt).total_seconds())


# ── the manner's day (2026-11-08, §4TS) ─────────────────────────────────────
#
# A manner used to stay until the owner cleared it. One "be sarcastic" said
# once and forgotten coloured every reply for weeks — a Slack member's, a
# public channel's, a scheduled report's included (everyone hears the tone).
# It now lasts until the END OF THE DAY it was set on (operator's choice),
# and on the way there it steps down, 3 → 2 → 1 → off, never in between, so
# the tone line changes at most once per step. Read-time only, like boredom:
# nothing is stored when it steps, and saying it again starts a new day.

#: the day ends at this local hour (04:00, not midnight: a manner set in the
#: evening keeps going into the night instead of vanishing at 00:00)
MANNER_DAY_END_HOUR = 4
#: a manner set this close to the day's end (03:15, say) lasts until the NEXT
#: day's end instead of a few minutes
MANNER_MIN_LIFE_S = 3600.0
#: each step down lasts this long: a manner at 3 is 3 until 4 h before the
#: end, 2 until 2 h before, 1 until the end. A manner set later than that
#: spreads its steps evenly over the time it has.
MANNER_STEP_S = 2 * 3600.0


def _local_at(day: datetime.date, hour: int, tz) -> datetime.datetime:
    """``hour``:00 on ``day`` in ``tz`` (None = this machine's local time,
    daylight saving included), as an aware datetime."""
    if tz is None:
        return datetime.datetime.combine(day, datetime.time(hour)).astimezone()
    return datetime.datetime.combine(day, datetime.time(hour), tzinfo=tz)


def mood_day(when: Optional[datetime.datetime] = None, *, tz=None) -> datetime.date:
    """§4UD (F7): THE day a moment belongs to, for everything about the mood
    — the owner's hold, the manner, "today" in the timeline and the diary.
    It ends at local ``MANNER_DAY_END_HOUR``:00, not at midnight: 00:10 is
    still the evening before. (Review: the hold and the manner ended at
    04:00 while the timeline cut at midnight — a mood set at 23:30 and asked
    about at 00:10 read "Today: no change so far".) ``when`` None = now; a
    naive time is UTC."""
    if when is None:
        when = datetime.datetime.now(datetime.timezone.utc)
    elif when.tzinfo is None:
        when = when.replace(tzinfo=datetime.timezone.utc)
    local = when.astimezone(tz) if tz is not None else when.astimezone()
    return (local - datetime.timedelta(hours=MANNER_DAY_END_HOUR)).date()


def mood_day_end(day: datetime.date, *, tz=None) -> datetime.datetime:
    """When mood day ``day`` ends: the next calendar day's local 04:00 (UTC, aware)."""
    return _local_at(day + datetime.timedelta(days=1), MANNER_DAY_END_HOUR, tz).astimezone(datetime.timezone.utc)


def manner_ends_at(set_at: str, *, tz=None) -> Optional[datetime.datetime]:
    """When a manner set at ``set_at`` (the on-disk stamp) is over: the end
    of its mood day (``mood_day``) — or of the next one when that is less
    than ``MANNER_MIN_LIFE_S`` away. None when the stamp does not parse."""
    start = parse_iso_utc(set_at)
    if start is None:
        return None
    day = mood_day(start, tz=tz)
    for _ in range(3):
        end = mood_day_end(day, tz=tz)
        if (end - start).total_seconds() >= MANNER_MIN_LIFE_S:
            return end
        day += datetime.timedelta(days=1)
    return None                                  # unreachable for a sane clock


def manner_schedule(intensity, set_at: str, *, tz=None) -> List[Tuple[datetime.datetime, int]]:
    """The steps of a manner set at ``intensity`` at ``set_at``: ``(when,
    level from then on)``, in time order, the last one ``(end, 0)``. Empty
    when there is no manner to fade (an unreadable stamp, no intensity)."""
    try:
        n = max(0, min(3, int(intensity)))
    except (TypeError, ValueError):
        n = 0
    start = parse_iso_utc(set_at)
    end = manner_ends_at(set_at, tz=tz)
    if n == 0 or start is None or end is None:
        return []
    span = min(n * MANNER_STEP_S, (end - start).total_seconds())
    fade_from = end - datetime.timedelta(seconds=span)
    step = span / n
    out = [(fade_from + datetime.timedelta(seconds=k * step), n - k) for k in range(1, n)]
    out.append((end, 0))
    return out


def manner_level(intensity, set_at: str, *, now: Optional[datetime.datetime] = None, tz=None) -> int:
    """The level a manner set at ``intensity`` at ``set_at`` has at ``now``:
    the set level, then one less at each step, 0 once its day is over — and
    0 for a stamp that does not parse (a way of talking is never kept on a
    time nobody can read)."""
    steps = manner_schedule(intensity, set_at, tz=tz)
    if not steps:
        return 0
    if now is None:
        now = datetime.datetime.now(datetime.timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=datetime.timezone.utc)
    # §4UD (F3): one rule for every stored stamp — more than a day ahead is no time anyone can read
    start = sane_future(set_at, now=now)
    if start is None:
        return 0
    level = max(0, min(3, int(intensity)))
    if (start - now).total_seconds() > MANNER_MIN_LIFE_S:
        # set in the FUTURE: a clock set back keeps the manner at its set level until the clock catches up
        # (§4TX review: it read 0 and the next write dropped it for good)
        return level
    for at, lvl in steps:
        if now >= at:
            level = lvl
    return level



# ── the one label a face shows (§4UD, W1) ───────────────────────────────────

def rest_label(rest) -> str:
    """§4UA: the region of a resting point — ``NEUTRAL`` at (0, 0) or when
    unreadable. A character that is only unhurried is not bored (boredom is a
    quiet, not a temperament): that region reads "calm"."""
    try:
        rp, re_ = rest
        rp, re_ = float(rp), float(re_)
    except (TypeError, ValueError):
        return NEUTRAL
    if not (rp or re_) or rp != rp or re_ != re_:
        return NEUTRAL
    got = region(rp, re_)
    # §4UP: the low-energy axis reads "tired" now (it was "bored"); a resting point there is still only
    # unhurried — on the pleasant side of it, or even, it is calm (a rest never leans unpleasant, `rest_units`)
    return "calm" if got in (BORED, "tired") and rp >= 0 else got


def face_label(label, intensity, rest=(0.0, 0.0)) -> str:
    """THE label a face shows: the mood's while it has a level; with no mood,
    the region its resting point lies in (shown faintly by the faces); else
    ``NEUTRAL``. One rule for the health endpoint, the web face and the
    handheld (review W1: it lived in three places)."""
    try:
        n = int(intensity)
    except (TypeError, ValueError):
        n = 0
    if n > 0 and isinstance(label, str) and label in LABELS:
        return label
    return rest_label(rest)
