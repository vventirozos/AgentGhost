"""The character (§4UG): three dials that move slowly, and the one sentence that says them.

Why. The Mirror's self-image was a sentence the model wrote about how its own replies read. Two paired,
blind measurements on 2026-11-11 (§4UE, §4UF) showed what that is worth: with the Mirror's sentence in the
per-turn state block or without it, two readers could not tell the replies apart (23 of 43, twice) — it
describes the model's default register, so it changes nothing; a sentence that DIFFERS from that register,
in the same place under the same rule, was picked out in 93–97 % of pairs. The place works; the source was
wrong. A character is where the agent differs from its model's default voice, so it cannot be read off the
model's own replies. It is held here as data instead:

* three DIALS, each a whole number from -2 to 2 — ``warmth`` (dry ↔ warm), ``humour`` (serious ↔ playful),
  ``directness`` (diplomatic ↔ blunt). All three are about VOICE. A trait about length or effort is not a
  dial on purpose: "short and dry" cut tool calls by a third in the measurement and one reply skipped a
  check it should have run;
* the SENTENCE is a pure function of the dials (``sentence``) — no model call, the same bytes until a dial
  moves, and it survives a change of model because the model never wrote it;
* a dial MOVES one step at a time: by the owner's word (``set_dial``), or by the daily rule (``daily``),
  which reads the day records (``days.py``). Humour: where the days since the dial last moved stand against the
  agent's own usual days, from how its own work went (§4XN: each day is compared with each of its usual days,
  so a steady owner pulls neither way). Warmth (rule 6): the LEVEL of the owner's messages — the share that
  sounded warm, pooled over a month — on a scale fixed when it was anchored, so it comes home when the level
  does. Directness from how its answers were judged: the share of the day's answers the owner corrected or thumbed down, and the
  share thumbed up — two numbers, each against its own usual
  (§4UH, §4UP, §4VU, §4XN; the first rule, which counted the days the owner asked for a manner, is gone). A pin holds a dial; a veto takes the last automatic move back; the owner's RESET
  (``reset``, operator 2026-11-20: "I can reset it if it gets too weird") starts the whole character again;
* every change is a row in an append-only LOG with what was counted — the character's history, and what
  "how have you changed" is answered from (``story``).

Nothing here changes what the agent does: the rule under the sentence says so, and the acceptance run
(``scripts/character_probe.py``) checks tool use against a reply that heard no character.

Storage: ``$GHOST_HOME/system/selfhood/character.json`` (dials, pins, warmth's scale) and ``character.log.jsonl``. Reading
never writes: before the first write the character is ``START``.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import math
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .schema import read_jsonl_rows

logger = logging.getLogger("GhostSelfhood")

SELFHOOD_REL = "system/selfhood"
CHARACTER_FILENAME = "character.json"
LOG_FILENAME = "character.log.jsonl"
ENV = "GHOST_CHARACTER"

DIALS = ("warmth", "humour", "directness")
#: (the -2 end, the +2 end)
POLES = {"warmth": ("dry", "warm"), "humour": ("serious", "playful"), "directness": ("diplomatic", "blunt")}
LIMIT = 2
#: where the character starts (operator 2026-11-11: a little dry, a little playful, neither blunt nor tactful)
START = {"warmth": -1, "humour": 1, "directness": 0}

#: the words a dial position puts in the sentence; 0 says nothing
PHRASES = {
    "warmth": {-2: "dry and unsentimental", -1: "a little dry", 1: "quietly warm", 2: "openly warm and fond"},
    "humour": {-2: "earnest, with no jokes", -1: "mostly serious", 1: "fond of a light joke",
               2: "playful, joking wherever there is room"},
    "directness": {-2: "tactful to a fault, cushioning what I say", -1: "tactful, softening hard news",
                   1: "straight about what I think", 2: "blunt, saying it as it is"},
}
HEADER = "### HOW YOU SEE YOURSELF"
#: the rule under the sentence. The two lines the measurement asked for: voice never changes effort, and
#: the traits are never named (6 of 61 replies had announced "one wry remark" / "I'll be blunt")
RULE = ("(Your character: how you are with the owner, set by a few dials that move slowly with how your days "
        "go. It is who you are under any mood or manner: when a MOOD or MANNER line is present, that "
        "line comes first for this reply, and this is how you carry it. Precedence: the owner's rules, then "
        "correctness, then the manner, then the mood, then your character. It shapes HOW you phrase things and "
        "never how much you do: the same facts, the same checks and tool use, and every point the answer needs. "
        "Never name or announce these traits, and do not quote this unless the owner asks.)")

# ── what moves a dial by itself: the agent's own days (§4UH) ────────────────
# Operator, 2026-11-11: "i didn't want to be setting the mood or the dials myself. i wanted internal signals
# to do it." The first rule (§4UG) counted the days on which the owner ASKED for a manner; it is gone. Each
# dial now follows one number the day record already holds, and a day counts only when it was clearly better
# or worse than the agent's OWN recent days — a replay over 45 real days showed why: counting raw signals,
# an owner who gives six thumbs up for every thumbs down pulled warmth up on 35 days of 45 and never down,
# and every dial sat at its limit within a month. Compared with its own norm the pulls are balanced
# (14/12, 11/9, 16/8) and the dials moved nine times in six weeks, both ways.
#: what each dial listens to, in words (the log and the view say it)
SIGNAL_WORDS = {"warmth": "how the owner talked to it (thanks, praise and warmth in the messages, against annoyance)",
                "humour": "how its own work went (the share of its turns that went through clean, against the "
                          "ones that ran into trouble)",
                "directness": "how its answers were judged (the share of a day's answers thumbed up, and the "
                              "share corrected or thumbed down, each against its own usual)"}
#: §4VE: … on the days a dial read its INTENT scale (``signal_words`` picks by what the days read). Warmth only:
#: humour's intent scale (how often the owner joked) is gone, §4VU
INTENT_SIGNAL_WORDS = {"warmth": "how the owner talked to it (thanks, praise, confiding and warm feeling in the "
                                 "messages, against annoyance)"}
#: §4XN: … on the days warmth read how the messages SOUNDED (the ``said_*`` counts: its scale since rule 4)
TONE_SIGNAL_WORDS = {"warmth": "how the owner's messages to it sounded (upbeat, warm or thankful ones against "
                               "unhappy or annoyed ones)"}
#: one very good day counts no more than a good one (the older, counted scale: days before the emotion model)
WARMTH_CAP = 3.0
#: §4UP (evaluation 11-14: 11-12, 11-13 and 11-14 all read the cap 3.0 — three warm messages of 11 to 15 is a
#: COUNT, so warmth measured how much the owner talked): on the emotion scale warmth is the SHARE of the day's
#: messages that were warm (annoyed ones count twice against), from -2 to 1, and a day with fewer messages
#: than this says nothing about it
WARMTH_MIN_MSGS = 3
#: a day says something about the work only with this many turns that did something
WORK_MIN_TURNS = 3
#: §4US (evaluation 11-16: 11-15 pulled humour down by −1.82 of a spread from THREE turns, one of them a single
#: failed web call of four — as hard as a thirty-turn day): a day's humour shift counts in full from this many
#: turns, and in proportion below it (3 turns → 0.3 of it); the owner makes few requests a day, so a thin day is
#: the usual day, and the dial must move on what the days together say. §4XN (measured 2026-12-12: the owner's
#: median day has 7 such turns, and at 10 a day of 5 carried half a reading): full from 5
WORK_FULL_TURNS = 5
#: the days before a day that make "its own norm", and the fewest of them that carry the signal
BASE_DAYS = 21
BASE_MIN = 5
#: how far from that norm (in its own standard deviations) a day must be to be SHOWN as pulling (the log line,
#: ``days_up`` / ``days_down``) — the rule itself reads the size (``day_shifts``)
BAND = 0.5
#: §4VU (measured 2026-11-30: directness read only the days with a thumb or a correction — none in twelve days,
#: so it had no reading at all; and once corrections were heard again, §4VT, they were its only signal: a
#: corrected day read −2 and no day could read above the usual without a thumb). Directness now reads EVERY day
#: that had answers, as TWO numbers, each compared only with its own usual:
#:
#:   "faulted"  — (thumbs down + corrections) / the day's answers
#:   "approved" — thumbs up / the day's answers
#:
#: More answers faulted than usual is the only thing that takes the dial below 0 or further below; more approved
#: than usual the only thing that takes it above 0 or further above (``_propose_directness``). Three review rounds of ONE net
#: number (thumbs up − 2 × faults) each found the same defect in a new place: against the agent's own usual a
#: change in one kind of judgment read as a change in the other — thumbs that stopped, then thumbs that thinned
#: out, then thumbs that thinned out beside steady thumbs down, each carried the dial toward diplomatic with not
#: one complaint more than before. Two numbers cannot do that.
#:
#: The answers are the larger of the owner's messages the emotion model read that day (``msgs_rated``: every one
#: got an answer) and the turns that did something (``own``) — two estimates of one quantity, one scale (review
#: r1: read as two scales, a correction on a day the emotion service was down had no norm to be compared with
#: and was not heard). Every day with an answer is read. A share is taken over at least ``DIRECT_MIN_ANSWERS``
#: answers, and a day on which the kind WAS judged counts as at least that many (a correction on a two-message
#: day is still a correction). A day counts in full from ``DIRECT_FULL_ANSWERS`` answers and in proportion below
#: (as the intent scale does): against a usual of none, one correction is the same event on a three-answer day
#: as on a six-answer one.
#:
#: BACK TO 0. A dial off 0 is held there by the kind of judgment that moved it. It steps back toward 0 when the
#: other kind rises (``SHIFT_IN``), when its own kind falls clearly below its usual (``SHIFT_IN``), or — for a
#: step the daily rule itself made (``_standing``) — when over the last ``DIRECT_FADE_DAYS`` days with an answer
#: since the dial last changed that kind of judgment was no more frequent than it had been BEFORE the step (the
#: usual the step was measured against, kept in its log row). Review r3 (MAJOR): at a low rate, 5 % of answers
#: corrected, "fewer than usual" is too small to read and the dial stayed where the corrections had put it in
#: two runs of three. Review r5 (MAJOR): asked for three weeks with NOT ONE such judgment, an owner who corrects
#: once a week never gave them, and one bad week left the dial at diplomatic for good. A step whose row carries
#: no usual is compared with none: three weeks without one judgment of the kind. A position the OWNER set is not
#: taken back by either of those two: nothing earned it, so nothing is "gone" or "fading" (review r6, MAJOR: the
#: owner's word bounded the quiet way only, and a fortnight of corrections beyond the owner's −1 ended, by two
#: steps of "fewer than usual", at 0). Only more of the OTHER kind takes the owner's setting back.
#: EACH NUMBER HAS ITS OWN EVIDENCE (``_clocks``): a step read from one of them uses up that one's days only.
#: The spread floors were simulated with the real ``propose``; the setup and the numbers are in the reference
#: (docs/reference/selfhood/selfhood.html#directness-share). A fault counts on a floor half as wide as a thumbs
#: up — as it counted twice in the net number before.
#: §4XN: the answers also count the messages whose TONE was read (``said_read``): on a day the emotion model was
#: down and the tone model was not, the messages were still there, and one thumb read as a larger share.
DIRECT_MIN_ANSWERS = 3
DIRECT_FULL_ANSWERS = 6
DIRECT_FADE_DAYS = 21
#: the numbers a day carries (``day_signals``) and the dial each one is evidence for
SERIES = {"warmth": "warmth", "humour": "humour", "faulted": "directness", "approved": "directness"}
#: directness's two numbers, and the way more of each moves the dial
DIRECT_WAYS = {"faulted": -1, "approved": 1}
#: … in words (the log line, the reason of a move)
DIRECT_WORDS = {"faulted": "corrected or thumbed down", "approved": "thumbed up"}
#: §4UP: the smallest spread a norm is taken to have, for directness's two numbers — a norm of identical days
#: (every day all thumbs up) has none, and the old fallback of 1.0 made a scale-free number of it. (Warmth and
#: humour had floors here until §4XN; they read a standing now and need none.)
SPREAD_FLOOR = {"faulted": 0.1, "approved": 0.2}
# ── §4XN: warmth and humour read where the recent days STAND among the weeks before them ────────────────────
# Measured 2026-12-12 on the owner's 21 days on the live scales (median 11 messages and 7 work turns a day) and
# 3,000 days resampled from them: warmth never moved, and humour only went DOWN (34 of 37 moves). Both read a
# distance from the mean in spreads. Humour's day score was capped near 1.0 against a usual of 0.55–0.68, so the
# best possible day was worth about +1 spread while a bad one reached the −2.5 clamp, and the step toward 0 asked
# for less than the step away: a steady owner wore +1 down to 0 in every 180-day run. Warmth read the share of WARM
# messages (usual 0.09) against a spread floor of 0.3: no day was ever clearly anything.
#
# Now, for these two dials, the days since the dial last changed (``EVIDENCE_DAYS`` at most) are compared with
# the USUAL days: the ``STAND_USUAL_DAYS`` days before the first of them that carry the number on the same scale,
# ``STAND_MIN_DAYS`` of them at least (``_window_standings``; days WITH a reading are counted, not records). Each recent day is set against EACH usual day: +1 for every one it is
# clearly better than, −1 for every one it is clearly worse than (``STAND_MARGIN``), each comparison counted by
# the THINNER of the two days (``_day_weight``), divided by the number of usual days — a number from −1 to 1, the
# day's STANDING (``_standing_of``). Whatever the shape of the owner's days (most of them perfect and a few bad,
# or the other way round), a day drawn from the same owner is as often above another as below it, so the
# standings of a steady owner add up to nothing: there is no spread to estimate, no floor, no clamp, and nothing
# that favours one direction. The dial steps when the standings, summed and divided by √(days read), reach
# ``SHIFT_STEP`` — the SAME bar toward 0 and away from it.
#
# The usual days are the ones BEFORE the evidence, not the ones before each day: compared with the three weeks
# before itself, the tenth day of a better fortnight was set against nine days of that same fortnight, and a
# fortnight without one failed call, on five turns a day, never moved humour after the real history (half of the
# owner's usual days are perfect already; a perfect day stands at +0.5 and each one more made the next stand
# lower). After a step the evidence starts again, and the usual days are then the ones the step was read from
# and what follows them — nothing older (``_usual_from``): one lasting difference is answered once.
#
# NO "two clear days" and NO "three days read" here (``SHIFT_MIN_PULLS``, ``SHIFT_MIN_DAYS`` are directness's): a
# standing is at most 1, so three days reach √3 = 1.73 at most, four days reach the bar only when every one of
# them stands above EVERY usual day, and one day among ordinary ones never carries a step — the bar says both.
# The numbers behind the constants are in the reference (docs/reference/selfhood/selfhood.html#dial-standing).
#: the dials whose DAY NUMBER is a standing (``_readings``; directness keeps its two shares and their spreads,
#: §4VU). The rule moves humour on it. Rule 6: warmth is in ``LEVEL`` and the rule reads its level instead — its
#: day number (``day_signals``) is still worked out and nothing shipped moves on it; the standing rule reads it
#: only where ``LEVEL`` is emptied (the tests of the standing rule's arithmetic on a second signal)
STANDING = ("warmth", "humour")
#: two days differ CLEARLY only by more than this (both numbers are shares: a tenth of the day's messages or
#: turns). Without it 1 upbeat message of 8 "beat" 1 of 12 — the length of the day read as its tone
STAND_MARGIN = 0.1
#: a day is SHOWN as pulling clearly (the log line, ``days_up`` / ``days_down`` of a move) from this standing:
#: better than half more of its usual days than it is worse than
STAND_CLEAR = 0.5
#: a standing is read only among this many usual days. At ``BASE_MIN`` (5) the first days of a new scale were
#: all ranked against the same five, so one unusual first week read as a change for a fortnight (replayed on the
#: real records with the usual taken before each day: warmth −1 → −2 on 2026-11-24, against a usual made of the
#: character's launch week)
STAND_MIN_DAYS = 10
#: how many usual days a standing is read among at most (days that carry the number, on the same scale). Review
#: round 1 (MAJOR 1b): at ``BASE_DAYS`` (21) a stretch too short or too mild to earn a step of its own was, three
#: weeks later, the whole usual, and the ordinary days after it read "worse" — a trouble-free fortnight cost
#: humour a step in 11 of 40 runs, three weeks in 17, a month in 23 (control: 1 of 60). Among nine weeks a month
#: is under half of the usual
STAND_USUAL_DAYS = 63
#: … and how many RECORDS back the rule looks for days that carry a number (review round 1, MAJOR 2: an owner
#: active three days a week has 14 days of evidence in five weeks of records)
STAND_SPAN = 150
#: the bar a step needs, either way (simulated on days resampled from the real 21, 300 runs × 150 days: at 2.0
#: nineteen runs in twenty make no move, and the moves made are as many up as down; at 1.8 seventeen in twenty;
#: at 2.2 a clean fortnight on five turns a day is seen in 21 runs of 40, at 2.0 in 27)
SHIFT_STEP = 2.0
#: §4VE: on a day with an intent reading and the character's intent switch on (``intent.acts("character")``)
#: warmth reads its intent scale — the share of the owner's messages that were warm (thanks, praise, confiding, a
#: warm feeling; each message once) less the share that sounded annoyed: (warm − cold) / read, −1 to 1. (Until
#: §4VU humour read a banter scale on those days — the share of messages that were joking around — in place of
#: how its own work went. Measured 2026-11-30: none of the 80 messages on the eight covered days was joking, every day read 0 against a
#: usual of 0, and a dial on that scale can never move, up or down. Operator 2026-11-30: humour reads its own
#: work again, on every day.) Each scale's NAME says what its number was computed from
#: (``signal_scales``: the counting rules' version, and whether the emotion model read the messages), so a day is
#: only ever compared with days counted the same way (§4UH-warmth review, MAJOR) and no dial moves on a new scale
#: until ``BASE_MIN`` days on it exist. A day reads them only when its intent readings cover it
#: (``INTENT_COVER_SHARE``: at least ``WARMTH_MIN_MSGS`` messages read, and most of the day's) — otherwise the
#: old scales, under their old names (review r2, MINOR 1) — and a day counts in full from ``INTENT_FULL_MSGS`` messages, in proportion
#: below it. §4VE review (MAJOR, operator: "i don't do a lot of requests each day"): at 15 a 3–6 message day
#: carried a third of one and a real change never moved a dial — the owner's usual day must count. An annoyed
#: message counts ONCE here (counted twice, the rare annoyed ones were most of the day-to-day spread and drowned
#: the warm signal).
#:
#: §4VE measurement 11-20: confiding is one of the LEAST measured intent labels (1–5 real examples, behind a
#: provisional 0.90 floor, ``intent.LABEL_MIN``); warmth leans on it little (thanks and praise come from the
#: praise check and the emotions, confiding is one of several inputs).
#:
#: (History, until §4XN — warmth then read a distance in spreads.) The floor and what ONE message can do. Against the worst norm (identical days: no spread but the floor), on a
#: day of n messages at warm share v, one more annoyed message moves warmth by (1 + v)/(n + 1), one more warm one
#: by (1 − v)/(n + 1), one warm message read as annoyed by 2/n; weighted by min(1, n/6) each is at most 1/3 (at
#: n ≤ 6, less above). At floor 0.3 that is 1.11 spreads — past ``BAND``. A floor that kept one message under
#: ``BAND`` (0.7) froze the dial again: in the simulation (30 runs × 120 days) warmth caught 0 of 30 real changes
#: on 3–15 messages a day. So one message's reach is held by ``INTENT_ONE_MESSAGE`` instead: a day counts as
#: CLEARLY off its usual only when it is more than one message's worth off it, and a move needs two such days and
#: three days read (``SHIFT_MIN_PULLS``, ``SHIFT_MIN_DAYS``). Simulated at these values, from dial 0 and from +1:
#: a steady owner (25 % warm, 5 % annoyed; 3–6 or 5–15 messages; alternating 15/3) moved the dial at most 0.13
#: times in 120 days from 0, and at most 0.33 from +1 (mostly back toward 0, which needs less); a real change at
#: day 60 (warm 25 → 45 %) moved warmth within 21 days in 6–17 of 30 runs, the same change downward in 9–20
INTENT_FULL_MSGS = 6
#: (§4XN: the one-message bound of the intent scale, ``INTENT_ONE_MESSAGE``, went with its spread floor: a standing
#: has no floor one message could beat — a day stands at most 1, and a step needs ``SHIFT_STEP``.)
#: §4VE review r2 (MINOR 1): a day reads the intent scales only when the readings COVER it — at least
#: ``WARMTH_MIN_MSGS`` messages read for intent AND at least this share of the day's messages the service could
#: read for intent (``talk_readable``: past its language gate, not a task's wording — review r3: a short "ok
#: thanks" the gate refuses never has an intent and is outside both numbers). Otherwise it reads the old scales under their
#: old names, as a day before §4VE did. (§4XN: a day with the ``said_*`` counts reads the tone scale instead,
#: whatever the switch says; the intent scale is what a day recorded before them reads.) The journal row carries the intent whenever the intent model answered
#: (the reply's wait does not decide it), so a missing reading is the model down or failing — not a random
#: message — and the day's number would say what the read part said. Two thirds: the unread part is then at most
#: a third of the day, so the share read is within a third of the unread messages' difference from it of the
#: whole day's; on the owner's usual 3–6 messages it means 3 of 3, 3 of 4, 4 of 5, 4 of 6 (a strict majority
#: would read 3 of 5 — two unread against three). Every message read on a normal day, so the simulation's steady
#: and change results do not depend on it; it decides the outage days
INTENT_COVER_SHARE = 2.0 / 3.0
#: §4UP: a day's shift (its distance from the norm, in spreads) counts at most this much either way. Review r1
#: (MAJOR): at 3, ONE thumbs-down day among two ordinary ones read 3/√3 = 1.73 and undid an earned step — at 2.5 one
#: day alone reaches 2.5/√3 = 1.44, short of ``SHIFT_IN`` (with ``SHIFT_MIN_PULLS`` besides). Simulated (40 × 120
#: days): steady signal 0.3 moves a run, a real worsening caught 23/40 (2.0: 17/40)
SHIFT_CLAMP = 2.5
#: days of evidence the daily rule looks at for one dial, and never further back than that dial's last change
EVIDENCE_DAYS = 14
#: §4UP (evaluation 11-14): the rule was a LEAD OF DAYS — days above the norm against days below. On a signal
#: that is usually at its best (thumbs: almost every judged day is all up) the usual days sit a little above the
#: mean and the rare bad day far below, so counting days moved a dial on nothing new: directness pulled up on 8
#: of 9 judged days; on a simulated steady signal (12 % days with a thumbs-down, 120 days, 40 runs) the count
#: rule moved the dial 3.1 times, this one 0.3. Now: the shifts since the dial's last change are summed and
#: divided by √(their number) — how far the recent days sit from the norm, in the units of one day — and the dial
#: steps toward 0 at ``SHIFT_IN``, away from 0 (an extreme is earned) at ``SHIFT_OUT``, with at least
#: ``SHIFT_MIN_DAYS`` days read. A run of days one spread off moves it back after 3 and away after 4, as before.
#: §4XN: the two bars are DIRECTNESS's now (its numbers are spreads); warmth and humour step at ``SHIFT_STEP``
SHIFT_IN = 1.5
SHIFT_OUT = 2.0
SHIFT_MIN_DAYS = 3
#: §4UP review r1: … and at least this many of those days pull CLEARLY that way (``day_pulls``) — a move is never
#: carried by one day, however the ordinary days around it lean
SHIFT_MIN_PULLS = 2


def _intent_on(intent: Optional[bool] = None) -> bool:
    """§4VE: does the character read the intent scales? ``intent`` when given, else ``intent.acts("character")``
    (only with ``GHOST_INTENT=1`` and ``GHOST_INTENT_CHARACTER`` on). False when the module cannot be read."""
    if intent is not None:
        return bool(intent)
    try:
        from . import intent as _I
        return bool(_I.acts("character"))
    except Exception:  # noqa: BLE001
        return False


#: no day has more of anything than this (a damaged count of 10**400 made a share that cannot be a number)
COUNT_MAX = 10 ** 6


def _count(rec, key) -> int:
    """§4XN: THE reader of a count in a day record — a whole number from 0 to ``COUNT_MAX``, 0 for anything that
    is not one (absent, a truth value, a text that is not a number, a list, NaN, an infinity). Every count the
    rule reads goes through it: one that did not (``talk_readable``, read bare) let a damaged 10**400 raise out
    of the daily rule and stop every dial for as long as the record was in the file."""
    try:
        v = rec.get(key)
        return min(COUNT_MAX, max(0, int(v))) if not isinstance(v, bool) and v is not None else 0
    except (TypeError, ValueError, AttributeError, OverflowError):
        return 0


#: review round 1 (m2): the counts each dial's number is made of. One of them damaged — there, and not a whole
#: number from 0 to ``COUNT_MAX`` — and the day says NOTHING about that dial (``_sound``, ``day_signals``).
#: (Not among them: ``intent_rated``, ``talk_readable`` and ``talk_version``, which only say whether the intent
#: scale covers the day and under which name — a value there that is no whole number has meant "not covered" /
#: "version 0" since §4VE.)
WARMTH_COUNTS = ("said_version", "said_read", "said_upbeat", "said_unhappy", "talk_read", "talk_emotions",
                 "talk_warm", "talk_cold", "talk_thanks", "talk_warm_words", "talk_thanks_words", "msgs_rated",
                 "msgs_warm", "msgs_cold", "msgs_thanks", "praise", "tone_up", "tone_down")
JUDGED_COUNTS = ("thumbs_up", "thumbs_down", "corrections", "msgs_rated", "said_version", "said_read")
WORK_COUNTS = ("clean_turns", "trouble")


def _sound(rec, keys) -> bool:
    """Review round 1 (m2): is every one of these counts that the record HAS a whole number from 0 to
    ``COUNT_MAX``? (An absent count is none: the older records lack the newer ones.) ``_count`` reads a damaged
    count as 0 or as the cap so that nothing raises — but a number made of it was BELIEVED: one record with
    ``said_read`` 2**63, or a text where the upbeat count belongs, read as a cold day at full weight, and on a
    history near the bar that one record moved warmth a step. Never raises."""
    if not isinstance(rec, dict):
        return False
    for key in keys:
        if key in rec:
            v = rec[key]
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= COUNT_MAX:
                return False
    return True


def _whole(rec, key) -> bool:
    """Is this key of the record a whole number (and not a truth value)? What a count must be to be believed."""
    try:
        v = rec.get(key)
    except AttributeError:
        return False
    return isinstance(v, int) and not isinstance(v, bool)


def _sub(rec, key) -> dict:
    """A dict inside a day record (``own``, ``shades``), or {} — never raises."""
    try:
        v = rec.get(key)
    except AttributeError:
        return {}
    return v if isinstance(v, dict) else {}


def _has_intent(rec) -> bool:
    """A day the intent readings cover (``INTENT_COVER_SHARE``): at least ``WARMTH_MIN_MSGS`` messages read for
    intent, and at least that share of the day's messages the service could read (``talk_readable``). A count that
    is not a whole number (a hand edit, a damaged row), or a record without ``talk_readable``, is no reading."""
    if not (_count(rec, "intent_rated") > 0 and _whole(rec, "intent_rated")):
        return False
    if not _whole(rec, "talk_readable"):
        return False
    rows, read = _count(rec, "talk_readable"), _count(rec, "talk_read")     # §4XN: capped (10**400 raised here)
    return read >= WARMTH_MIN_MSGS and read >= INTENT_COVER_SHARE * max(rows, read) - 1e-9


def _has_said(rec) -> bool:
    """§4XN: does this day carry a count of how the owner's messages SOUNDED (``days.owner_said``: written into
    every record since rule 4, and filled into the older ones the sentiment journal still covered)? Its
    ``said_version`` must be a whole number above 0 and ``said_read`` a whole number above 0: a day on which the
    sentiment service read NOTHING (it was down, or is not set up at all) is not a day of no warmth — it reads
    what such a day read before, the thanks and tones the mood counted from the words, on its own scale."""
    return (_whole(rec, "said_version") and _count(rec, "said_version") > 0
            and _whole(rec, "said_read") and _count(rec, "said_read") > 0)


def _said(rec) -> Tuple[int, int, int]:
    """§4XN: (read, upbeat, unhappy) of a day on the tone scale, as counted (``days.owner_said``: a message can
    be both, so each side is at most the messages read — ``day_signals`` reads no number from a day where one
    is more)."""
    return _count(rec, "said_read"), _count(rec, "said_upbeat"), _count(rec, "said_unhappy")


def _words_only(rec) -> bool:
    """§4VE review r2 (MINOR 2): is this day read from the words-only counts — every message not read by the
    emotion model (``_talk_variant`` "words")? A day the emotion model read wholly is read from its counts."""
    return _count(rec, "talk_emotions") < _count(rec, "talk_read")


def _talk(rec) -> Tuple[int, int, int]:
    """(read, warm, cold) of a day on the intent scale — from the emotion model's counts on a day it read
    wholly, else from the words-only counts for EVERY message (nothing annoyed: the words carry no annoyance the
    counts read). The praise check's thanks beyond the thanks the reading saw count as warm messages read (as on
    the emotion scale — a thanks counted by both is ONE message)."""
    sfx = "_words" if _words_only(rec) else ""
    extra = max(0, _count(rec, "praise") - _count(rec, "talk_thanks" + sfx))
    read = _count(rec, "talk_read")
    cold = 0 if sfx else min(read, _count(rec, "talk_cold"))
    return read + extra, min(read, _count(rec, "talk_warm" + sfx)) + extra, cold


def _talk_variant(rec) -> str:
    """§4VE review (MAJOR): what the day's talk counts were computed FROM — part of its scale's name. The counting
    rules' version (``days.TALK_COUNT_VERSION``, written as ``talk_version``; 0 when absent), and which counts it
    read (``_talk``): "emotions" (the emotion model read every message) or "words" (it missed one or more: EVERY
    message is then counted from the words-only counts — warm only from thanks, praise and confiding, nothing
    annoyed). Review r2 (MINOR 2): no third name — one name, one computation. E.g. "1/emotions"."""
    version = _count(rec, "talk_version") if _whole(rec, "talk_version") else 0
    return f"{version}/{'words' if _words_only(rec) else 'emotions'}"


def day_signals(rec: Dict[str, object], *, intent: Optional[bool] = None) -> Dict[str, Optional[float]]:
    """The day's numbers (``SERIES``) for one day record, each None when the day says nothing about it: warmth,
    humour, and directness's two — "faulted" and "approved" (§4VU). Pure (``intent``: read the §4VE scale; None =
    ``intent.acts("character")``). Every count is read through ``_count``.

    * WARMTH — §4XN: on a day with the ``said_*`` counts, (upbeat − unhappy) / the messages whose tone was read,
      −1 to 1, None under ``WARMTH_MIN_MSGS`` (a day the sentiment service was down has nothing read: it is
      unread, never cold). A day recorded before those counts reads what it read before: the intent scale when
      the switch is on and the readings cover it, else the emotion counts, else thanks and tones.
    * HUMOUR — §4XN: the share of the day's turns that did something which went through clean, 0 to 1, None
      under ``WORK_MIN_TURNS``. (It was clean turns + relief + pride − 2 × trouble over the turns: a perfect day
      could be worth one spread and a bad one two and a half, and the dial only went down.)
    * DIRECTNESS — over the day's answers (``_answers``), unchanged since §4VU."""
    own = _sub(rec, "own")
    # review round 1 (m2): a damaged count is not a number to believe — the day says nothing about that dial
    try:
        works = ("own" not in rec or isinstance(rec["own"], dict)) and _sound(own, WORK_COUNTS)
    except TypeError:
        works = False
    if not works:
        return {"warmth": _warmth_of(rec, intent), "humour": None, "faulted": None, "approved": None}
    work = _count(own, "clean_turns") + _count(own, "trouble")
    ease = _count(own, "clean_turns") / work if work >= WORK_MIN_TURNS else None
    # §4VU: over the day's ANSWERS, so a day nothing was judged on reads 0 and not "no signal" — and two
    # numbers, so less of one kind of judgment is never read as more of the other
    over_f, over_a = _answers(rec, "faulted"), _answers(rec, "approved")
    # … each a share of at least ``DIRECT_MIN_ANSWERS`` answers: ``_answers`` gives no fewer once one was judged
    faulted = (_count(rec, "thumbs_down") + _count(rec, "corrections")) / over_f if over_f else None
    approved = _count(rec, "thumbs_up") / over_a if over_a else None
    if not _sound(rec, JUDGED_COUNTS):
        faulted = approved = None
    return {"warmth": _warmth_of(rec, intent), "humour": ease, "faulted": faulted, "approved": approved}


def _warmth_of(rec, intent: Optional[bool] = None) -> Optional[float]:
    """The day's warmth number (``day_signals``), None when the day says nothing — or when one of the counts it
    could be made of is damaged (``WARMTH_COUNTS``, review round 1 m2), or more messages are counted upbeat or
    unhappy than were read."""
    if not _sound(rec, WARMTH_COUNTS):
        return None
    if _has_said(rec):
        read, upbeat, unhappy = _said(rec)
        warm = (upbeat - unhappy) / read if read >= WARMTH_MIN_MSGS and max(upbeat, unhappy) <= read else None
    elif _intent_on(intent) and _has_intent(rec):
        read, good, bad = _talk(rec)
        # −1 to 1 by construction (warm and cold are each at most the messages read)
        warm = (good - bad) / read if read >= WARMTH_MIN_MSGS else None
    # §4UH-warmth (operator 2026-11-12, "separate them"): warmth reads HOW THE OWNER TALKS TO IT, directness how
    # its answers were JUDGED — no signal in both. From the emotion model's counts when the day has rated
    # messages; a day from before it (or with none rated) reads thanks and the sentiment tone the mood saw
    elif _count(rec, "msgs_rated"):
        # review: thanks the emotion model did not read (Greek — it reads English only — or a miss) still count:
        # the praise check's thanks beyond the gratitude the model saw
        extra = max(0, _count(rec, "praise") - _count(rec, "msgs_thanks"))
        good, bad = _count(rec, "msgs_warm") + extra, _count(rec, "msgs_cold")
        read = _count(rec, "msgs_rated") + extra
        # §4UP: a share of the messages, not a count of them
        warm = max(-2.0, min(1.0, (good - 2 * bad) / read)) if read >= WARMTH_MIN_MSGS else None
    else:
        good, bad = _count(rec, "praise") + _count(rec, "tone_up"), _count(rec, "tone_down")
        warm = max(-WARMTH_CAP, min(WARMTH_CAP, float(good - 2 * bad))) if good + bad else None
    return warm


#: §4XN: the first part of the tone scale's name (``signal_scales``): "tone/<said_version>"
SCALE_TONE = "tone"
#: §4VE: the first part of the intent scale's name (``signal_scales``), the key of its ``SPREAD_FLOOR``
SCALE_INTENT = "intent"
#: §4VU: the name of directness's scale — a share of the day's answers (``_answers``)
SCALE_SHARE = "share"


def _judged(rec) -> int:
    """§4VU: how many answers the owner judged that day — thumbs up, thumbs down and corrections. Pure."""
    return _count(rec, "thumbs_up") + _count(rec, "thumbs_down") + _count(rec, "corrections")


def _answers(rec, kind: str = "") -> int:
    """§4VU: how many answers a day's directness number counts for (``_day_weight``) — 0 when the day says nothing
    about it. The larger of the owner's messages the emotion model read (``msgs_rated``) and the turns that did
    something (``own``: clean turns and trouble), and never fewer than what was judged (a thumb or a correction
    is on an answer); a day on which something was judged counts as at least ``DIRECT_MIN_ANSWERS`` (a correction
    on a two-message day is still a correction).

    ``kind`` ("faulted" / "approved"): for THAT number — "judged" then means judged that way only. Review r4
    (MAJOR): counted by the day's judgments of either kind, a two-answer day with a thumbs up was a day of no
    faults while one with nothing judged was no day at all; an owner of short days who stopped giving thumbs
    then lost every zero-fault day from the usual, and the same few corrections read as more than usual (0 → −1
    in 9 of 60 runs, none in the control). Review r5: reading a short day ONLY when its kind was judged left an
    owner of one or two answers a day with a usual made of nothing but judged days, and no correction was ever
    more than usual. So every day with an answer is read, by each number on its own account: a short day with
    nothing of the kind counts as what it is — one or two answers without it. Pure."""
    own = _sub(rec, "own")
    # §4XN: … and the messages whose tone was read: a day the emotion model missed still had them
    counted = max(_count(rec, "msgs_rated"), _count(rec, "said_read") if _has_said(rec) else 0,
                  _count(own, "clean_turns") + _count(own, "trouble"))
    if kind == "faulted":
        judged = _count(rec, "thumbs_down") + _count(rec, "corrections")
    elif kind == "approved":
        judged = _count(rec, "thumbs_up")
    else:
        judged = _judged(rec)
    return max(counted, judged, DIRECT_MIN_ANSWERS) if judged else counted


def _answered(rec) -> bool:
    """§4VU: did the agent answer anything that day — one message read, one turn, or one judgment is enough
    (the days the silent way back counts, ``_propose_directness``)."""
    return bool(_answers(rec))


def signal_words(dial: str, scales) -> str:
    """§4VE review: what ``dial`` listened to, in words, over days read on ``scales`` — the intent words when
    every day was read on an intent scale, the older words when none was, both when the days were mixed."""
    names = [str(x or "").split("/")[0] for x in scales]
    said = TONE_SIGNAL_WORDS.get(dial)
    if said and names and all(x == SCALE_TONE for x in names):
        return said                              # §4XN: what warmth reads on every day since rule 4
    rest = [x for x in names if x != SCALE_TONE]
    new = INTENT_SIGNAL_WORDS.get(dial)
    on = [x == SCALE_INTENT for x in rest]
    if not new or not any(on):
        old = SIGNAL_WORDS[dial]
    elif all(on):
        old = new
    else:
        old = f"{SIGNAL_WORDS[dial]}, and on the days its messages were read for intent, {new}"
    if said and len(rest) < len(names):
        return f"{said}, and on the days recorded before that was counted, {old}"
    return old


def signal_scales(rec: Dict[str, object], *, intent: Optional[bool] = None) -> Dict[str, str]:
    """Which scale each dial's number is on for this day: warmth is "emotions" when the emotion model read a
    message that day (§4UH-warmth), else "counts"; humour has one scale (""), and directness one for both its numbers
    ("share": of the day's answers, §4VU). §4VE, with the intent scale on
    (``intent``; None = ``intent.acts("character")``): a day the intent model read a message of is warmth
    "intent/<variant>" (``_talk_variant``: "intent/1/emotions", "intent/1/words", …) — read at READING time, so
    a day recorded before the switch was turned on reads the new scale once it is on (its counts were written
    anyway) and the old one again if it is turned off. Pure."""
    direct = SCALE_SHARE
    if _has_said(rec):
        # §4XN: a day with the counts of how its messages sounded — whatever the intent switch says
        return {"warmth": f"{SCALE_TONE}/{_count(rec, 'said_version')}", "humour": "", "directness": direct}
    if _intent_on(intent) and _has_intent(rec):
        return {"warmth": f"{SCALE_INTENT}/{_talk_variant(rec)}", "humour": "", "directness": direct}
    rated = _whole(rec, "msgs_rated") and _count(rec, "msgs_rated") > 0
    return {"warmth": "emotions" if rated else "counts", "humour": "", "directness": direct}


def day_shifts(days: List[Dict[str, object]], *, intent: Optional[bool] = None) -> Dict[str, Dict[str, float]]:
    """{date: {number: what the day says}} for every day and number (``SERIES``) that has a value and a usual
    (0.0 included: an ordinary day is evidence too — it is what keeps a steady signal from moving a dial). What
    the log line shows, and for directness what the daily rule sums. §4XN: for warmth and humour the day's
    STANDING among the ``BASE_DAYS`` before it, −1 to 1 (the rule takes their standings among the days before
    the evidence, ``_window_standings``); for directness's two numbers (§4UP) the distance from the usual in
    spreads, clamped to ±``SHIFT_CLAMP``."""
    out: Dict[str, Dict[str, float]] = {}
    for date, dial, _v, _mean, _pull, z in _readings(days, intent=intent):
        out.setdefault(date, {})[dial] = max(-SHIFT_CLAMP, min(SHIFT_CLAMP, z))
    return out


def day_usuals(days: List[Dict[str, object]], *, intent: Optional[bool] = None) -> Dict[str, Dict[str, float]]:
    """§4VU: {date: {number: its usual that day}} — the mean of the number over the days before it that it was
    compared with (``_readings``), for every day and number that has a value and a norm."""
    out: Dict[str, Dict[str, float]] = {}
    for date, name, _v, mean, _pull, _z in _readings(days, intent=intent):
        out.setdefault(date, {})[name] = mean
    return out


def day_pulls(days: List[Dict[str, object]], *, intent: Optional[bool] = None) -> Dict[str, Dict[str, int]]:
    """{date: {number: +1 | -1}} — for each day (in date order), whether each of its numbers (``SERIES``) is
    clearly above (+1) or below (−1) its usual. Warmth and humour (§4XN): a standing of ``STAND_CLEAR`` or more
    either way. Directness's two: more than ``BAND`` spreads off the mean of the ``BASE_DAYS`` before it. A day
    with no pull is not listed."""
    out: Dict[str, Dict[str, int]] = {}
    for date, dial, _v, _mean, pull, _z in _readings(days, intent=intent):
        if pull:
            out.setdefault(date, {})[dial] = pull
    return out


def _day_weight(rec: Dict[str, object], name: str, *, intent: Optional[bool] = None) -> float:
    """§4US: how much a day counts for ``name`` (a dial, or one of directness's two numbers, ``SERIES``) —
    humour in proportion to the day's turns that did something, up to ``WORK_FULL_TURNS`` (full). Warmth on the
    tone scale (§4XN) and on the intent scale (§4VE) in proportion to the messages read, up to
    ``INTENT_FULL_MSGS``; on its two oldest scales in full. §4VU: directness in proportion to the day's answers
    (``_answers``: the number's own), up to ``DIRECT_FULL_ANSWERS``. Pure, never raises."""
    dial = SERIES.get(name, name)
    try:
        scale = signal_scales(rec, intent=intent).get(dial, "")
    except Exception:  # noqa: BLE001
        scale = ""
    base = str(scale or "").split("/")[0]
    if dial == "warmth":
        if base == SCALE_TONE:
            return max(0.0, min(1.0, _said(rec)[0] / float(INTENT_FULL_MSGS)))
        if base == SCALE_INTENT:
            return max(0.0, min(1.0, _talk(rec)[0] / float(INTENT_FULL_MSGS)))
        return 1.0
    if dial == "directness":
        return max(0.0, min(1.0, _answers(rec, name if name in DIRECT_WAYS else "") / float(DIRECT_FULL_ANSWERS)))
    if dial != "humour":
        return 1.0
    own = _sub(rec, "own")
    return max(0.0, min(1.0, (_count(own, "clean_turns") + _count(own, "trouble")) / float(WORK_FULL_TURNS)))


def _standing_of(v: float, w: float, usual: List[Tuple[float, float]]) -> float:
    """§4XN: where a day stands among its usual days, −1 to 1 — pure. ``v`` its number and ``w`` its weight;
    ``usual`` the (number, weight) of each day it is compared with. +1 for each usual day it is better than by
    more than ``STAND_MARGIN``, −1 for each it is worse than by more, each counted by the SMALLER of the two
    days' weights, over the number of usual days. The comparison of two days is the same seen from either one,
    with the sign turned — so over days drawn from one owner the standings add up to nothing, whatever the
    days look like. 0.0 with no usual day."""
    if not usual:
        return 0.0
    total = 0.0
    for x, wx in usual:
        diff = v - x
        if round(abs(diff), 9) > STAND_MARGIN:               # 9 places: 0.5 − 0.4 is 0.09999999999999998
            total += min(w, wx) * (1.0 if diff > 0 else -1.0)
    return total / len(usual)


def _window_standings(ordered: List[Dict[str, object]], dial: str, since: str, usual_from: str = ""
                      ) -> Tuple[Dict[str, float], List[str]]:
    """§4XN: what the daily rule reads for warmth or humour — ({date: standing}, the scale each was read on) for
    the EVIDENCE: the last ``EVIDENCE_DAYS`` records THAT CARRY THE DIAL'S NUMBER after ``since`` (the dial's
    last change; "" = none). Each is set against the USUAL days — the ``STAND_USUAL_DAYS`` records before the
    first of the evidence that carry the number on the same scale, none of them before ``usual_from`` (the first
    day the dial's last own step was read from: what lies before it has been answered, ``_usual_from``); a day
    with fewer than ``STAND_MIN_DAYS`` of them has no standing.

    Review round 1 (MAJOR 2): both windows count days WITH a reading, not records — an owner who writes three
    days a week had 9 readable records among any 21 and no dial of theirs could ever move; after three weeks
    away the usual was empty, and then it was the changed days themselves. Only the last ``STAND_SPAN`` records
    of ``ordered`` (date order, one per date) are looked at, so the work does not grow with the file and a
    reading older than that is no longer anybody's usual. A record whose numbers cannot be read is a day
    without a reading. Pure."""
    def read(d) -> Optional[Tuple[str, float, float, str]]:
        try:
            v = day_signals(d).get(dial)
            return None if v is None else (str(d.get("date") or ""), float(v), _day_weight(d, dial),
                                           str(signal_scales(d).get(dial, "")))
        except Exception:  # noqa: BLE001 — a damaged record says nothing; the days around it are read
            return None
    carry = [r for r in (read(d) for d in ordered[-STAND_SPAN:]) if r is not None]
    recent = [r for r in carry if not (since and r[0] <= since)][-EVIDENCE_DAYS:]
    if not recent:
        return {}, []
    first = recent[0][0]
    before = [r for r in carry if r[0] < first and not (usual_from and r[0] < usual_from)]
    out: Dict[str, float] = {}
    scales: List[str] = []
    for date, v, w, on in recent:
        mine = [(x, wx) for _d, x, wx, scale in before if scale == on][-STAND_USUAL_DAYS:]
        if len(mine) < STAND_MIN_DAYS:
            continue
        out[date] = _standing_of(v, w, mine)
        scales.append(on)
    return out, scales


def _usual_from(rows: List[dict], dial: str) -> str:
    """Review round 1 (MAJOR 1): the first day the dial's last own step was read from (its row's
    ``evidence_from``), "" when the rule has made none since the character's start or reset (a row of an older
    rule has none: its replay writes it). The days before it are the usual that step ANSWERED. Left in the usual,
    one lasting difference was answered twice on the way back: thirty trouble-free days and then the ordinary
    ones again took humour +1 → +2, back to +1 when the ordinary days were set against the trouble-free ones —
    and on to 0 eleven days later, set against them AGAIN (the evidence had restarted, the usual had not);
    warmth the same, −1 → 0 → −1 → −2. After a step the usual days are the ones the step was read from and what
    follows them. The owner's own settings do not move it: they say where the dial is, not what the days were.
    Pure."""
    for r in reversed(rows or []):
        if r.get("kind") == KIND_START:
            return ""
        if r.get("kind") == KIND_MOVE and r.get("dial") == dial:
            return _real_date(r.get("evidence_from"))
    return ""


def _readings(days: List[Dict[str, object]], *, intent: Optional[bool] = None):
    """(date, number's name, its value that day, its usual's mean, pull ±1 or 0, what the day says) for every
    day and number (``SERIES``) that has a value and a usual — ``day_shifts``, ``day_pulls``, ``day_usuals`` and
    the log line. The usual: the days among the ``BASE_DAYS`` before it that carry the number on the SAME scale.

    * warmth, humour (``STANDING``, §4XN): ``STAND_MIN_DAYS`` usual days at least; what the day says is its
      standing among them (``_standing_of``), and it pulls clearly from ``STAND_CLEAR``. This is the day against
      the three weeks of records before IT — what the log line shows. The rule sets the days since the dial last
      changed against the usual days before THEM (``_window_standings``: up to ``STAND_USUAL_DAYS`` days that
      carry the number, none from before the dial's last step was read);
    * directness's two (§4UP, §4VU): ``BASE_MIN`` usual days; the distance from their mean in spreads (at least
      the number's ``SPREAD_FLOOR``) times the day's weight, clear beyond ``BAND``.

    A record whose numbers cannot be read at all is a day without a reading — it never stops the others (§4XN)."""
    import statistics
    ordered = _by_date(days)
    on = _intent_on(intent)                  # §4VE: one reading of the switch for the whole pass
    # passed on only when it differs from the switch: ``day_signals`` is a seam (tests replace it with a
    # one-argument function), and the default call is the call as it was before §4VE
    kw = {} if on == _intent_on(None) else {"intent": on}
    sig, scale = [], []
    for d in ordered:
        try:
            got, on_scale = day_signals(d, **kw), signal_scales(d, **kw)
        except Exception:  # noqa: BLE001 — a damaged record says nothing; the days around it are read
            got, on_scale = {}, {}
        sig.append(got if isinstance(got, dict) else {})
        scale.append(on_scale if isinstance(on_scale, dict) else {})
    weight: Dict[Tuple[int, str], float] = {}

    def w(k: int, name: str) -> float:
        if (k, name) not in weight:
            weight[(k, name)] = _day_weight(ordered[k], name, **kw)
        return weight[(k, name)]
    for i, d in enumerate(ordered):
        for name, dial in SERIES.items():
            v = sig[i].get(name)
            if v is None:
                continue
            # §4UH-warmth review (MAJOR): a day is judged only against days read on the SAME scale — the
            # emotion counts and the older thanks/tone counts are different numbers (an old day with nothing on
            # it was None, so the old norm held only days that had something, and every ordinary new day read
            # "clearly worse": warmth went −1 → −2 in a week in the review's simulation)
            mine = scale[i].get(dial)
            base = [k for k in range(max(0, i - BASE_DAYS), i)
                    if sig[k].get(name) is not None and scale[k].get(dial) == mine]
            if len(base) < (STAND_MIN_DAYS if name in STANDING else BASE_MIN):
                continue
            prev = [sig[k][name] for k in base]
            mean = statistics.fmean(prev)
            if name in STANDING:
                z = _standing_of(v, w(i, name), [(sig[k][name], w(k, name)) for k in base])
                clear = abs(z) >= STAND_CLEAR
            else:
                z = (v - mean) / max(statistics.pstdev(prev), SPREAD_FLOOR[name]) * w(i, name)
                clear = abs(z) > BAND
            yield str(d.get("date")), name, v, mean, (1 if z > 0 else -1) if clear else 0, z


def pull_line(days: List[Dict[str, object]], date: str, *, intent: Optional[bool] = None) -> str:
    """One log line for a closed day, in plain words: how each dial's day score compares with its usual (the
    mean of the days before it, on its own scale) and which way that pulls the dial, e.g.
    "2026-11-13 vs usual: warmth: 24% of 380 messages over 30 days sounded warm · humour about usual (0.86 vs
    0.88) · directness no signal today" (warmth, rule 6: the level the dial is read from, not a pull of the day) (§4XN: two places — both are shares now, and one place hid a whole message of eight). Directness has two scores (§4VU), e.g. "directness: corrected or thumbed down higher (30% of
    answers vs 10%), pulls down; thumbed up about usual (0% of answers vs 0%)" — a score LOWER than usual pulls nothing by itself (it
    only lets a dial that score had moved come back, ``_propose_directness``). A dial moves only when the days
    since its last change sit clearly off their usual together, two of them at least clearly (``propose``) —
    or, for directness, by the quiet way back to 0 (three weeks with no more of the kind of judgment that moved
    it than before the step).
    Never raises."""
    try:
        on = _intent_on(intent)
        kw = {} if on == _intent_on(None) else {"intent": on}        # as in ``_readings``
        got = {name: (v, mean, pull) for d, name, v, mean, pull, _z in _readings(days, intent=on) if d == date}
        day = next((d for d in _by_date(days) if str(d.get("date")) == date), None)
        sig = day_signals(day, **kw) if day else {}
        parts = []
        for dial in DIALS:
            names = [n for n, d in SERIES.items() if d == dial]
            if len(names) > 1:
                bits = []
                for name in names:
                    words = DIRECT_WORDS[name]
                    if name in got:
                        v, mean, pull = got[name]
                        span = f"({v:.0%} of answers vs {mean:.0%})"          # shares: 1 of 16 is "0.1"
                        if pull > 0:
                            bits.append(f"{words} higher {span}, "
                                        f"pulls {'up' if DIRECT_WAYS[name] > 0 else 'down'}")
                        elif pull < 0:
                            bits.append(f"{words} lower {span}")
                        else:
                            bits.append(f"{words} about usual {span}")
                    elif sig.get(name) is not None:
                        bits.append(f"{words} {sig[name]:.0%} of answers, not enough days yet to compare "
                                    f"(needs {BASE_MIN})")
                if not bits:
                    parts.append(f"{dial} no signal today")
                    continue
                parts.append(f"{dial}: " + "; ".join(bits))
                # the smallest: said when ANY number shown counted for less
                w = min([_day_weight(day or {}, n, **kw) for n in names if n in got] or [1.0])
                if w < 1.0:
                    parts[-1] += f" (a thin day: counts {w:.1f})"
                continue
            if dial in LEVEL:
                # rule 6: no day pulls warmth — what is read is the month's level, as it stands on this day
                ordered = [d for d in _by_date(days) if str(d.get("date")) <= date]
                pool, reading = warm_pool(ordered), warm_reading(ordered)
                parts.append(f"{dial}: {reading['share']:.0%} of {reading['msgs']} messages over "
                             f"{reading['days']} days sounded warm" if reading is not None else
                             f"{dial}: no reading yet ({pool['days']} days with messages, {pool['msgs']} "
                             f"messages; needs {WARM_WINDOW_DAYS} and {WARM_MIN_MSGS})")
                continue
            if dial in got:
                v, mean, pull = got[dial]
                if pull:
                    parts.append(f"{dial} {'higher' if pull > 0 else 'lower'} ({v:.2f} vs {mean:.2f}), "
                                 f"pulls {'up' if pull > 0 else 'down'}")
                else:
                    parts.append(f"{dial} about usual ({v:.2f} vs {mean:.2f})")
                w = _day_weight(day or {}, dial, **kw)
                if w < 1.0:                                     # §4US review r1: say why a thin day pulls less
                    parts[-1] += f" (a thin day: counts {w:.1f})"
            elif sig.get(dial) is not None:
                parts.append(f"{dial} {sig[dial]:.2f}, not enough days yet to compare (needs {STAND_MIN_DAYS})")
            else:
                parts.append(f"{dial} no signal today")
        return f"{date} vs usual: " + " · ".join(parts)
    except Exception:  # noqa: BLE001
        return ""


# ── warmth: a level on a personal scale (rule 6, §4XN, operator 2026-12-12) ──
#
# Warmth's standing rule (rules 4 and 5) was a random walk: a step on noisy evidence against a usual that moved
# with it, every step remembered and nothing pulling back — three to five colder days took it to −2 and it stayed
# there in 18 to 29 of 40 runs, and from ±2 ordinary days never brought it home. Half its signal was noise too:
# of the 26 "unhappy" messages in the real records 5 carried an annoyed emotion, 21 a bare negative label.
#
# Rule 6 reads a LEVEL: the share of the owner's messages that sounded warm, pooled over a month of days with
# messages, on a scale fixed once (``centre``: the reading when the scale was anchored, never moved after; ``home``: where
# the dial stood then, or where the owner has put it since). The dial sits at home while the reading stays near the centre and one or two steps from it while
# the reading is clearly above or below — and comes back by itself when the reading does. The only memory is the
# scale. Humour keeps the standing rule; directness its own.

#: the dials that follow a level (``_propose_warmth``) and not their days' standing
LEVEL = ("warmth",)
#: the reading pools the last this many days THAT CARRY THE COUNTS (``_warm_day``) …
WARM_WINDOW_DAYS = 30
#: … looked for among the last this many day records (an older day is in nobody's reading): thirty weeks, so an
#: owner who writes one day a week still has thirty days to read. Review round 1 on rule 6: at 90, with a
#: reading from 14 days on, SILENCE moved the dial — the empty records pushed the oldest counted days out of the
#: span, the pool shrank to the last burst before the silence, and warmth stepped on a day without a message
WARM_SPAN = 210
#: there is a reading only when the window is FULL — all ``WARM_WINDOW_DAYS`` days — and holds this many
#: messages; without one the dial holds, nothing is anchored and no quiet side is let go. Measured on a steady
#: owner with a quarter of the messages warm (60 runs of 150 days after the month that centres the scale; runs
#: with a move): at 100 — 16 at four messages a day, 10 at five, 6 at six, 2 at seven and at eight; at 150 — 10
#: at five, 6 at six, 2 at seven and eight; at 200 — 2 at seven and at eight; at 250 — none (ten a day and more
#: never moved at any of them). A share of 120 pooled messages scatters by 4 points, on a centre that did too.
#: The price: an owner of fewer than about eight messages a day has no reading and warmth does not move.
WARM_MIN_MSGS = 250
#: how far above the centre the reading stands for one step warmer than home, and for two
WARM_UP = (0.10, 0.25)
#: how far below it for one step drier, and for two (the share cannot fall as far as it can rise)
WARM_DOWN = (0.10, 0.20)
#: where the dial is (its offset from home) is only left when the reading is past the edge by this much
WARM_MARGIN = 0.03
#: the counts the reading is made of (``said_unhappy`` is still counted in the day record, and not read here:
#: warmth no longer reads displeasure — the mood and directness do)
WARM_COUNTS = ("said_version", "said_read", "said_upbeat")


def _warm_day(rec) -> Optional[Tuple[int, int]]:
    """(messages read, of them warm) for a day that carries the counts the level reads — under the CURRENT
    counting version (``days.SAID_COUNT_VERSION``), each a whole number (``_sound``), something read, and no more
    warm than read. None for every other day: it is a day without messages for the reading, never a day of no
    warmth. Pure, never raises."""
    from . import days as _D
    if not _sound(rec, WARM_COUNTS) or "said_upbeat" not in rec or not _has_said(rec):
        return None
    read, upbeat = _count(rec, "said_read"), _count(rec, "said_upbeat")
    if _count(rec, "said_version") != _D.SAID_COUNT_VERSION or upbeat > read:
        return None
    return read, upbeat


def warm_pool(ordered: List[Dict[str, object]]) -> Dict[str, object]:
    """The last ``WARM_WINDOW_DAYS`` days that carry the counts among the last ``WARM_SPAN`` records of
    ``ordered`` (date order, one per date), POOLED over messages: {"days", "msgs", "warm", "from", "to"}. Pooled,
    not a mean of days: a day of two messages weighs two messages. Pure."""
    got = [(str(d.get("date") or ""), r) for d, r in ((d, _warm_day(d)) for d in ordered[-WARM_SPAN:])
           if r is not None][-WARM_WINDOW_DAYS:]
    return {"days": len(got), "msgs": sum(r[0] for _d, r in got), "warm": sum(r[1] for _d, r in got),
            "from": got[0][0] if got else "", "to": got[-1][0] if got else ""}


def warm_reading(ordered: List[Dict[str, object]]) -> Optional[Dict[str, object]]:
    """The reading the level rule moves on — ``warm_pool`` with its ``share`` (warm / messages, 0 to 1) — or
    None when the window is not full (fewer than ``WARM_WINDOW_DAYS`` days) or holds fewer than
    ``WARM_MIN_MSGS`` messages. Pure."""
    pool = warm_pool(ordered)
    if pool["days"] < WARM_WINDOW_DAYS or pool["msgs"] < WARM_MIN_MSGS:
        return None
    return {**pool, "share": pool["warm"] / pool["msgs"]}


def _scale(raw, today: str = "") -> Optional[Dict[str, object]]:
    """A stored warmth scale as the rule reads it, or None when it is none: not a record, a centre that is not
    a share from 0 to 1, a home that is not a dial position, no day it was anchored on — or one after ``today``
    when given (a clock that was wrong). A scale that cannot be read is no scale: the dial holds until the next
    close anchors a new one where the dial then stands. Never raises."""
    if not isinstance(raw, dict):
        return None
    c, h, at = raw.get("centre"), raw.get("home"), _real_date(raw.get("at"))
    if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0 <= c <= 1:
        return None
    if isinstance(h, bool) or not isinstance(h, int) or not -LIMIT <= h <= LIMIT:
        return None
    if not at or (today and at > today):
        return None
    return {"centre": float(c), "home": h, "at": at, "from": _real_date(raw.get("from")),
            "days": _count(raw, "days"), "msgs": _count(raw, "msgs"),
            # the direction of an automatic move the owner took back and the reading has not yet left behind
            **({"quiet": raw["quiet"]} if isinstance(raw.get("quiet"), int) and raw["quiet"] in (-1, 1)
               and not isinstance(raw["quiet"], bool) else {})}


def _anchor(reading: Dict[str, object], home: int, day: str) -> Dict[str, object]:
    """The scale as it is ANCHORED, once (``_close_scale``: the first close with a full month to read): centred
    on that reading, home where the dial stands. Nothing moves the centre after this. Pure."""
    return {"centre": round(reading["share"], 4), "home": clamp(home), "at": day, "from": reading["from"],
            "days": reading["days"], "msgs": reading["msgs"]}


def _set_scale(scale: Optional[Dict[str, object]], reading: Optional[Dict[str, object]], home: int,
               day: str) -> Optional[Dict[str, object]]:
    """The scale after the OWNER PUT warmth at ``home`` on ``day`` (a setting, a reset): that is home, the centre
    STAYS — and when the reading of that day lies outside the home band, no move is made toward that side
    (``quiet``) until the reading is back in it (``_close_scale``): the owner chose the position during that
    stretch, so the rule does not push the dial off it while the stretch lasts. Centring the scale on the reading of the
    day (the design until review) made a setting in a cold spell the new normal: the ordinary days after it
    read warmer than that centre and stepped warmth up past the owner's value (32 of 40 runs). With no scale
    yet there is none to change: the first full month anchors one where the dial then stands. Pure."""
    if scale is None:
        return None
    out = {**{k: v for k, v in scale.items() if k != "quiet"}, "home": clamp(home), "at": day}
    # "outside" as the close that lets a quiet go reads it (from one step out, so with the margin on the near
    # side): a quiet set here is never one the next close would drop on the same reading
    side = next((q for q in (-1, 1) if reading is not None
                 and _warm_offset(reading["share"], scale["centre"], q) * q > 0), 0)
    return {**out, "quiet": side} if side else out


def _veto_scale(scale: Optional[Dict[str, object]], old: int, back: int, day: str,
                reading: Optional[Dict[str, object]]) -> Optional[Dict[str, object]]:
    """The scale after the OWNER TOOK BACK an automatic move of warmth that had left the dial at ``old`` and it
    is at ``back`` again.
    A step AWAY from home taken back: HOME STAYS, and no move that way is made (``quiet``) until the reading
    has come back to where the dial belongs at home (``_close_scale``), so the same move is not asked for again
    the next day (review round 1: with home −1 the dial went to 0 and +1, the owner took the last step back,
    and 0 had become home for good — a veto says no to a step, it does not raise the baseline; the dial walks
    home by the rule when the reading does).
    The dial's WAY HOME taken back: the owner wants warmth where it was — that is EXACTLY the owner setting
    that value (``_set_scale``, with ``reading`` as of the veto): home there, the centre kept, quiet toward the
    side the reading lies on when it is outside the new home's band. No logic of its own (review round 2: the
    exception had one, "home and quiet toward the vetoed side", which took the reading to be in the home band
    — true one step out only. Two steps out, the step +1 → 0 at a reading of 46% taken back made +1 home with
    the DRIER side quiet, and the next close stepped warmth to +2, where it stayed). Pure."""
    if scale is None:
        return None
    if abs(old - scale["home"]) < abs(back - scale["home"]):             # it was on its way home
        return _set_scale(scale, reading, back, day)
    return {**scale, "quiet": 1 if old > back else -1}


def _warm_edge(centre: float, above: int) -> float:
    """The share at the edge between the offsets ``above`` and ``above + 1`` (−2 … 1) on a scale centred here."""
    return {-2: centre - WARM_DOWN[1], -1: centre - WARM_DOWN[0], 0: centre + WARM_UP[0], 1: centre + WARM_UP[1]}[above]


def _warm_offset(share: float, centre: float, offset: int) -> int:
    """Where the reading puts the dial, in steps from home (−2 … 2), coming from ``offset``: an edge is crossed
    only when the reading is past it by ``WARM_MARGIN`` (so a reading that sits on an edge does not flip the
    dial back and forth). An edge within the margin of 0 or 1 needs a share no day can have: it is never
    crossed away from home, and always crossed on the way back. Pure."""
    t = max(-LIMIT, min(LIMIT, offset))
    while t < LIMIT and round(share - _warm_edge(centre, t), 9) >= WARM_MARGIN:
        t += 1
    while t > -LIMIT and round(_warm_edge(centre, t - 1) - share, 9) >= WARM_MARGIN:
        t -= 1
    return t


def _close_scale(ordered: List[Dict[str, object]], state: Dict[str, object], day: str
                 ) -> Optional[Dict[str, object]]:
    """The scale a day close works with (the daily rule and the replay both call this before ``propose``): the
    one there is — its ``quiet`` let go once the reading is back where the dial belongs at home (read as from
    one step out that way, so with the margin) — or, the first time there is a reading (a full window), one
    anchored there and then, where the dial stands. None while there is neither.
    A centre taken from the first fortnight alone would be a fortnight's scatter fixed for good (on the real
    records 31% against the month's 24%). Nothing anchors it a second time: the owner's settings and resets
    move home on the scale as it is centred (``_set_scale``). Pure."""
    scale = _scale(state.get("warm_scale"))
    reading = warm_reading(ordered)
    if scale is not None:
        quiet = scale.get("quiet", 0)
        if quiet and reading is not None and _warm_offset(reading["share"], scale["centre"], quiet) * quiet <= 0:
            scale = {k: v for k, v in scale.items() if k != "quiet"}
        return scale
    if reading is None:
        return None
    return _anchor(reading, clamp((state.get("dials") or {}).get("warmth", 0)), day)


def _pos(n: int) -> str:
    """A dial position in words a sentence can carry: "0", "+1", "-2" (never "+0")."""
    return f"{n:+d}" if n else "0"


def _propose_warmth(ordered: List[Dict[str, object]], state: Dict[str, object]) -> Optional[Dict[str, object]]:
    """Rule 6: ONE step of warmth toward where the reading puts it on its scale (``_warm_offset`` from home),
    or None — no scale yet, no reading (the dial holds), or already there. Pure."""
    scale, reading = _scale(state.get("warm_scale")), warm_reading(ordered)
    if scale is None or reading is None:
        return None
    old = clamp(state["dials"].get("warmth", 0))
    home, centre, share = scale["home"], scale["centre"], reading["share"]
    off = _warm_offset(share, centre, old - home)
    target = clamp(home + off)
    if target == old or (target - old) * scale.get("quiet", 0) > 0:      # there, or the way the owner said no to
        return None
    new = old + (1 if target > old else -1)
    # (said by where the READING stands, not by where the dial can go: with home at +2 a reading far above the
    # centre still belongs at +2, and it is not "about where my scale is centred")
    side = ("about where my scale is centred" if off == 0 else
            f"clearly {'more' if off > 0 else 'less'} than where my scale is centred")
    return {"dial": "warmth", "from": old, "to": new,
            "why": (f"of the {reading['msgs']} messages of my last {reading['days']} days with messages, "
                    f"{share:.0%} sounded warm — {side} ({centre:.0%}, with warmth at {_pos(home)}), so warmth "
                    f"belongs at {_pos(target)}{'' if target == home + off else ', the end of the dial'}: "
                    f"one step {'up' if new > old else 'down'}"),
            "reading": round(share, 4), "centre": centre, "home": home, "target": target,
            "days_read": reading["days"], "msgs": reading["msgs"]}


KIND_START = "start"
KIND_MOVE = "move"            # the daily rule
KIND_OWNER = "owner_set"      # the owner's word
KIND_PIN = "pin"
KIND_UNPIN = "unpin"
KIND_VETO = "veto"
#: §4VF: the path was worked out again under the current rule (``replay``)
KIND_REPLAY = "replay"

#: §4VF (operator 2026-11-22: "i want mirror to show accurate data, not data based on old rules that no longer
#: apply"): the version of the rule that moves the dials by itself (``propose`` with ``day_signals``). Every
#: automatic move is written with it (``rule``); a move row without one was made by rule 1 — the lead of days, with
#: warmth also counting thumbs — which §4UP (shift rule) and §4UH-warmth (separate signals) replaced. When a move
#: in the log, or the character file, was made by another version, ``replay`` works the path out again from the
#: start under this one. BUMP IT whenever ``propose``, ``day_signals`` or a constant they read changes what moves
#: a dial: the live character is then replayed at the next idle window, and ``mirror`` never shows a move or a
#: reason the rule that runs would not have made.
#: 2 = §4UP's shift rule with §4UH-warmth's separate signals (and, from §4VE, the intent scales);
#: 3 = §4VU: humour reads its own work on every day (its banter scale is gone), directness reads every day that
#: had answers, as two shares of them;
#: 4 = §4XN: warmth and humour read a day's standing among its usual days and step at one bar either way (warmth
#: from how the messages sounded, humour from the share of clean turns); directness's answers count the messages
#: whose tone was read;
#: 5 = §4XN review round 1: the windows count days with a reading, the usual reaches nine weeks back and never
#: behind the dial's last step;
#: 6 = §4XN (operator 2026-12-12): warmth follows the LEVEL of the owner's messages on a personal scale
#: (``_propose_warmth``) and no longer its days' standing or how many messages sounded unhappy; humour and
#: directness as under 5.
RULE_VERSION = 6

_LOCK = threading.RLock()
_MEMO: dict = {}

#: another spelling of a DIAL's name only. A pole's word is not a dial (review r1: "character dry up" set
#: warmth UP — the word named the dial and the value went the other way)
_SYNONYMS = {"humor": "humour"}


def enabled() -> bool:
    """On unless ``GHOST_CHARACTER=0`` (then no self-image is heard, the mood rests at (0, 0) and the dials never
    move; the Mirror it replaced was removed on 2026-11-12)."""
    return os.environ.get(ENV, "1").strip() != "0"


def resolve_dial(word) -> str:
    """A dial's name from what was typed ("humor", "Warmth"), or ""."""
    w = str(word or "").strip().lower()
    w = _SYNONYMS.get(w, w)
    return w if w in DIALS else ""


def clamp(value) -> int:
    try:
        if isinstance(value, bool):
            return 0
        v = int(value)
    except (TypeError, ValueError, OverflowError):      # review r1: int(inf) raised out of `load`
        return 0
    return max(-LIMIT, min(LIMIT, v))


def _root(home) -> Optional[Path]:
    return Path(home) / SELFHOOD_REL if home else None


def _now(now=None) -> datetime.datetime:
    if now is None:
        return datetime.datetime.now(datetime.timezone.utc)
    return now if now.tzinfo is not None else now.replace(tzinfo=datetime.timezone.utc)


def _iso(now=None) -> str:
    return _now(now).astimezone(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


# ── reading ─────────────────────────────────────────────────────────────────

def load(home) -> Dict[str, object]:
    """{"dials": {...}, "pins": [...], "daily_through": "YYYY-MM-DD" | ""} — ``START`` and no pins before
    the first write or when the file cannot be read. Never raises, never writes."""
    # "rule": the rule version the dials were worked out under (§4VF) — RULE_VERSION with no file yet (nothing
    # to replay), 0 for a file written before the version was stored
    state = {"dials": dict(START), "pins": [], "daily_through": "", "changed": {}, "stored": False,
             "unreadable": "", "rule": RULE_VERSION, "warm_scale": None}
    root = _root(home)
    if root is None:
        return state
    try:
        raw = json.loads((root / CHARACTER_FILENAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return state
    except Exception as e:  # noqa: BLE001
        # review r1: a file that is THERE and cannot be read is not "no character yet" — nothing may write
        # over it (a truncated file was replaced by START, pins gone, on the next idle window)
        logger.warning("character: %s unreadable (%s) — the starting character is heard and nothing is "
                       "written until the file is fixed or removed", CHARACTER_FILENAME, type(e).__name__)
        state["unreadable"] = type(e).__name__
        return state
    if not isinstance(raw, dict) or not isinstance(raw.get("dials"), dict):
        logger.warning("character: %s is not a character file — nothing is written until it is fixed or "
                       "removed", CHARACTER_FILENAME)
        state["unreadable"] = "not a character file"
        return state
    pins = raw.get("pins")
    changed = raw.get("changed")
    state["dials"] = {d: clamp(raw["dials"].get(d, START[d])) for d in DIALS}
    state["pins"] = [d for d in DIALS if isinstance(pins, (list, tuple)) and d in pins]
    state["daily_through"] = _real_date(raw.get("daily_through"))
    state["changed"] = {d: _real_date(changed.get(d)) for d in DIALS
                        if isinstance(changed, dict) and _real_date(changed.get(d))}
    # the moment of the owner's last reset (written with the dials): ``veto`` never reaches behind it, even
    # when the reset's log row is missing. Present only after a reset
    got = _real_stamp(raw.get("reset_at"))
    if got:
        state["reset_at"] = got
    state["rule"] = _rule_of(raw, absent=0)
    # rule 6: warmth's scale (``_scale``: one that cannot be read is none)
    state["warm_scale"] = _scale(raw.get("warm_scale"))
    state["stored"] = True
    return state


def _rule_of(row, *, absent: int = 1) -> int:
    """The rule version a log row or the character file was written under — ``absent`` when it says none (a move
    row without one is rule 1's), or when what it says is not a whole number above 0."""
    v = row.get("rule") if isinstance(row, dict) else None
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else absent


def _real_stamp(value) -> str:
    """``value`` when it is a stored moment as ``_iso`` writes it (YYYY-MM-DDTHH:MM:SSZ), else ""."""
    try:
        s = str(value or "")
        if len(s) == 20 and s.endswith("Z"):
            datetime.datetime.fromisoformat(s[:-1])
            return s
    except (TypeError, ValueError):
        pass
    return ""


def _real_date(value) -> str:
    """``value`` when it is a real calendar date written YYYY-MM-DD, else "" (review r2: "9999-99-99", a
    number or a list in the file stopped the daily rule for good — a string compare always won)."""
    try:
        s = str(value or "")
        return s if len(s) == 10 and datetime.date.fromisoformat(s).isoformat() == s else ""
    except (TypeError, ValueError):
        return ""


def _mood_day(now=None) -> str:
    """The mood day (it ends at 04:00 local) ``now`` belongs to — the day records' own calendar, so a
    change and the evidence around it are compared on one clock (review r2: the log's UTC date dropped a
    whole day of evidence after a veto at 02:30)."""
    from . import mood as _M
    return _M.mood_day(_now(now)).isoformat()


UNREADABLE = ("the character file (system/selfhood/character.json) cannot be read, so nothing was changed — "
              "fix it or remove it (removing it starts the character again)")


def log_rows(home) -> List[Dict[str, object]]:
    root = _root(home)
    return read_jsonl_rows(root / LOG_FILENAME, what="character log") if root else []


def sentence(dials: Dict[str, int]) -> str:
    """The character in one first-person sentence — "" when every dial is at 0. A pure function of the
    dials: the same bytes until one moves."""
    parts = [PHRASES[d][clamp(dials.get(d, 0))] for d in DIALS if clamp(dials.get(d, 0)) != 0]
    if not parts:
        return ""
    if any("," in p for p in parts):
        body = "; ".join(parts)               # a part with its own comma: semicolons keep the parts apart
    elif len(parts) == 1:
        body = parts[0]
    else:
        body = ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"I am {body}."


def stamp(dials: Dict[str, int]) -> str:
    """What a turn record says a reply heard: ``character:-1,1,0`` (warmth, humour, directness)."""
    return "character:" + ",".join(str(clamp(dials.get(d, 0))) for d in DIALS)


# ── how hard things land (§4UH) ─────────────────────────────────────────────
#: each step of a dial makes the events it bears on land this much harder or lighter — at most
#: ``2 * LEAN_STEP`` (50 %) either way. Scaled ON ARRIVAL, before the mood books them, so the ledger, the
#: tone shares and the history all hold what really moved; nothing is tilted when the mood is read.
#: §4UH-lean (operator 2026-11-12, "make it stronger"): 0.1 → 0.25. (The hours below were measured at the 2 h
#: half-life; at 4 h (§4US) every duration is about twice as long, the ratios the same.) Replayed over 30 real days (581 owner
#: turns): at 0.1 the lean was ~invisible (humour +1: 4.0 h unpleasant → 3.5 h); at 0.25 humour +1 takes the
#: bad turns' 4 h of unpleasant mood to none, humour −2 makes them ~25 h
LEAN_STEP = 0.25
#: warmth bears on what comes from the owner: a warm character feels a thumb, thanks, a correction or the
#: tone of a message more, a dry one less — both ways, pleasant and unpleasant alike
WARMTH_KINDS = ("thumb_up", "thumb_down", "correction", "praise", "sentiment", "return")   # §4US: the owner back
#: humour bears on the agent's own setbacks: a playful character takes a bad turn lighter, a serious one
#: heavier. Its good turns are not touched (humour is about how trouble lands, not about success)
HUMOUR_KINDS = ("turn",)


LEAN_ENV = "GHOST_CHARACTER_LEAN"


def lean_enabled() -> bool:
    """The lean is on with the character, unless ``GHOST_CHARACTER_LEAN=0`` (the mood then takes every
    event at its own size, as before §4UH)."""
    return enabled() and os.environ.get(LEAN_ENV, "1").strip() != "0"


def lean_dials(home) -> Dict[str, int]:
    """The dials the lean reads (``dials``; a seam the test suite pins at 0 so the mood tests keep their
    events' own sizes while the lean's code still runs)."""
    return dials(home)


def lean(ev, dials: Dict[str, int]):
    """``ev`` (a ``mood.Event``) as the character feels it: scaled by warmth or humour, never by more than
    ``2 * LEAN_STEP``. Directness bears on nothing here — it is how the agent says things, not how they land.
    Any other kind (the owner's set mood, a quiet, decay) is returned as it is. Pure."""
    if ev is None:
        return None
    kind = getattr(ev, "kind", "")
    if kind in WARMTH_KINDS:
        f = 1.0 + LEAN_STEP * clamp(dials.get("warmth", 0))
    elif kind in HUMOUR_KINDS and getattr(ev, "dp", 0.0) < 0:
        f = 1.0 - LEAN_STEP * clamp(dials.get("humour", 0))
    else:
        return ev
    if f == 1.0:
        return ev
    import dataclasses
    return dataclasses.replace(ev, dp=round(ev.dp * f, 4), de=round(ev.de * f, 4))


# ── where the mood rests (§4UH-e2e) ─────────────────────────────────────────

def rest_units(dials: Dict[str, int]) -> Tuple[int, int]:
    """The character's resting point in units of ``loop.REST_UNIT`` (−2..2 each). The dials are TRAITS, not moods — dry,
    serious or blunt is not unhappy — so the rest only ever leans pleasant, or is even:

    * pleasantness = the mean of warmth and humour, rounded half away from 0, never below 0;
    * energy follows humour (playful → a little brisk, serious → a little calm), never larger than the
      pleasantness — with an even pleasantness there is no energy lean (a pure-energy rest IS "restless",
      and a pure-low-energy one "bored": §4UH-e2e live, playful + blunt rested on "restless");
    * directness sets no rest (being blunt is not a mood).

    Start (−1, +1, 0): even. (0, +1, ·): a little sunny and brisk. (+2, −1, ·): a little sunny and calm. Pure."""
    w, h, _d = (clamp(dials.get(k, 0)) for k in DIALS)
    s = w + h
    p = (s + 1) // 2 if s > 0 else 0          # half away from 0; at most 2 (s ≤ 4)
    e = max(-p, min(p, h))
    return p, e


def rest_pair(home) -> Tuple[float, float]:
    """§4UH-e2e: where the mood rests, as the pair's two numbers — from the character's dials (the §4UA link
    "the character sets where the mood rests"). (0, 0) with the character off, with ``GHOST_MIRROR_REST=0``,
    without a home, or when the character file cannot be read. Read on every read of the mood: ``dials`` is
    memoised. Never raises."""
    try:
        from . import loop as _loop
        if not enabled() or not _loop.rest_enabled() or _root(home) is None or unreadable(home):
            return 0.0, 0.0
        a, b = rest_units(dials(home))
        return a * _loop.REST_UNIT, b * _loop.REST_UNIT
    except Exception:  # noqa: BLE001
        return 0.0, 0.0


def section_text(dials: Dict[str, int], liked: str = "") -> str:
    """The state-block section for these dials — with the line about what the agent has come to enjoy
    (``tastes.liked_line``) under the rule, when there is one. With every dial at 0 (no sentence) that line
    alone under the header; "" when there is neither."""
    s = sentence(dials)
    if s:
        return f"{HEADER}\n«{s}»\n{RULE}" + (f"\n{liked}" if liked else "") + "\n\n"
    # §4XN: with every dial at 0 there is no sentence — and the line about what it has come to enjoy went with it
    return f"{HEADER}\n{liked}\n\n" if liked else ""


def _file_key(home) -> tuple:
    """What the section depends on: the character file and the tastes file, by size and mtime."""
    root = _root(home)
    key = []
    for name in (CHARACTER_FILENAME, "tastes.json"):
        p = root / name
        try:
            st = p.stat()
            key += [str(p), st.st_mtime_ns, st.st_size]
        except OSError:
            key += [str(p), 0, 0]
    return tuple(key)


def section(home) -> Tuple[str, str]:
    """(the state-block section, its stamp) for the stored character — re-read only when the file's size
    or mtime changes (the state block is built on every turn). ("", "") without a home. Never raises."""
    root = _root(home)
    if root is None:
        return "", ""
    key = _file_key(home)
    return _memo(home, key)[:2]


def _memo(home, key) -> Tuple[str, str, Dict[str, int]]:
    with _LOCK:
        if _MEMO.get("key") == key:
            return _MEMO["text"], _MEMO["stamp"], dict(_MEMO["dials"])
    state = load(home)
    d = state["dials"]
    try:
        from . import tastes as _tastes
        liked = _tastes.liked_line(home)
    except Exception:  # noqa: BLE001 — the character is heard without its tastes
        liked = ""
    text = section_text(d, liked)
    got = (text, stamp(d) if text else "", dict(d))
    with _LOCK:
        _MEMO.clear()
        _MEMO.update(key=key, text=got[0], stamp=got[1], dials=dict(d), unreadable=bool(state["unreadable"]))
    return got


def unreadable(home) -> bool:
    """Is the character file THERE and not readable? Through the memo (health asks every 25 s)."""
    root = _root(home)
    if root is None:
        return False
    if not (root / CHARACTER_FILENAME).exists():
        return False
    key = _file_key(home)
    try:
        _memo(home, key)                         # one read per file state (and one warning, not one a poll)
        with _LOCK:
            return bool(_MEMO.get("unreadable")) if _MEMO.get("key") == key else bool(load(home)["unreadable"])
    except Exception:  # noqa: BLE001
        return False


def dials(home) -> Dict[str, int]:
    """The stored dials, read through the same memo as ``section`` (the health check asks every 25 s).
    ``START`` without a home or a file. Never raises."""
    root = _root(home)
    if root is None:
        return dict(START)
    key = _file_key(home)
    try:
        return _memo(home, key)[2]
    except Exception:  # noqa: BLE001
        return dict(START)


def describe(dials: Dict[str, int]) -> str:
    """"warmth -1 (a little dry) · humour +1 (fond of a light joke) · directness 0 (neither diplomatic nor blunt)"."""
    bits = []
    for d in DIALS:
        v = clamp(dials.get(d, 0))
        words = PHRASES[d][v] if v else f"neither {POLES[d][0]} nor {POLES[d][1]}"
        bits.append(f"{d} {v:+d} ({words})" if v else f"{d} 0 ({words})")
    return " · ".join(bits)


# ── writing ─────────────────────────────────────────────────────────────────

def _write(home, state: Dict[str, object]) -> None:
    from ..utils.json_store import write_json_atomic
    root = _root(home)
    root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(root / CHARACTER_FILENAME, {
        "version": 1, "dials": {d: clamp(state["dials"].get(d, 0)) for d in DIALS},
        "pins": [d for d in DIALS if d in state.get("pins", [])],
        "daily_through": _real_date(state.get("daily_through")),
        # when each dial last changed (a mood day): what the daily rule counts evidence FROM. Kept with
        # the dials, in one atomic write — the log is the story, not the rule's memory (review r2: a log
        # row written before a failed state write reset the evidence of a move that never happened)
        "changed": {d: _real_date(v) for d, v in (state.get("changed") or {}).items()
                    if d in DIALS and _real_date(v)},
        # the owner's last reset, with the dials it set (the veto's barrier when its log row is missing)
        **({"reset_at": _real_stamp(state.get("reset_at"))} if _real_stamp(state.get("reset_at")) else {}),
        # §4VF: the rule the dials were worked out under (a file read without one stays without one until the
        # replay: the log's own moves say which rule made them)
        **({"rule": _rule_of(state, absent=0)} if _rule_of(state, absent=0) else {}),
        # rule 6: warmth's scale, written with the dials it belongs to
        **({"warm_scale": _scale(state.get("warm_scale"))} if _scale(state.get("warm_scale")) else {}),
        "updated": _iso()})
    with _LOCK:
        _MEMO.clear()


def _log(home, row: Dict[str, object]) -> None:
    from ..utils.json_store import open_append
    root = _root(home)
    root.mkdir(parents=True, exist_ok=True)
    with open_append(root / LOG_FILENAME) as f:
        f.write(json.dumps(row, ensure_ascii=False))
        f.write("\n")


def ensure(home, *, now=None) -> Dict[str, object]:
    """The stored character, written as ``START`` (with its first log row) when there is none yet."""
    with _LOCK:
        state = load(home)
        if _root(home) is None or state["stored"] or state["unreadable"]:
            return state
        _write(home, state)
        _log(home, {"at": _iso(now), "kind": KIND_START, "dials": dict(state["dials"]),
                    "why": "the starting character"})
        state["stored"] = True
        return state


def _days_until(home, day: str = "") -> List[Dict[str, object]]:
    """The day records up to ``day`` (all of them without one), in date order — [] when they cannot be read
    (never raises)."""
    try:
        from . import days as _D
        return [d for d in _by_date(_D.load_days(home)) if not day or str(d.get("date")) <= day]
    except Exception as e:  # noqa: BLE001 — the owner's command never fails on the day records
        logger.warning("character: the day records could not be read (%s)", type(e).__name__)
        return []


def _sound_scale(state: Dict[str, object], rows: List[dict], days: List[Dict[str, object]],
                 today: str) -> Optional[Dict[str, object]]:
    """The warmth scale to work with: the stored one when it can be trusted (``_scale``, not dated after
    ``today``) — else the one the records and the log give, worked out exactly as the replay works it out
    (``replay_path``): the centre of the first full window and the home the owner's rows left. Review round 1
    on rule 6: a damaged, missing or future-dated scale was anchored anew on the CURRENT reading — another
    centre for good, moves the clean run never made, and a path the replay did not reproduce. The last resort
    is in ``replay_path`` itself: when the days the centre was read from are no longer in the records, the first
    full window they still hold. Nothing is worked out while there is no reading (no move is possible then, and
    the next close with one does it). Never raises."""
    sound = _scale(state.get("warm_scale"), today)
    if sound is not None or warm_reading(days) is None:
        return sound
    try:
        end = replay_path(rows, days, _real_date(state.get("daily_through")))[1]
        return _scale(end.get("warm_scale"), today)
    except Exception as e:  # noqa: BLE001 — no scale then: the dial holds
        logger.warning("character: warmth's scale could not be worked out again (%s)", type(e).__name__)
        return None


def _owner_put(home, state: Dict[str, object], now=None) -> None:
    """Rule 6: the OWNER put warmth where it is (a setting, a reset) — that is home from now on, on the scale
    as it is centred (``_set_scale``, with the reading as of today)."""
    day = _mood_day(now)
    days = _days_until(home, day)
    state["warm_scale"] = _set_scale(_sound_scale(state, log_rows(home), days, day), warm_reading(days),
                                     state["dials"]["warmth"], day)


#: what ``set_dial`` says when the owner named the value warmth already had and that made it home (a change:
#: ``command`` answers it with the ✓ and the view)
HOME_NOW = "that is its home now"


def set_dial(home, dial: str, value, *, why: str = "", now=None) -> Tuple[Dict[str, object], str]:
    """The owner's word: put ``dial`` at ``value`` (-2..2). (the state, what happened in words)."""
    d = resolve_dial(dial)
    if not d:
        return load(home), f"no such dial: {dial!r} (the dials are {', '.join(DIALS)})"
    with _LOCK:
        state = ensure(home, now=now)
        if state["unreadable"]:
            return state, UNREADABLE
        old, new = state["dials"][d], clamp(value)
        if new == old:
            # review round 1 on rule 6: the owner names the value warmth already has, while it is away from
            # home — that is where the owner wants it: home (it said "already at" and walked back the next day)
            day = _mood_day(now)
            scale = _sound_scale(state, log_rows(home), _days_until(home, day), day) if d in LEVEL else None
            if scale is None or scale["home"] == new:
                if scale is not None and _scale(state.get("warm_scale"), day) is None:
                    state["warm_scale"] = scale          # worked out again (seconds on a long history): kept,
                    _write(home, state)                  # so the next answer does not pay for it again
                return state, f"{d} is already at {old:+d}"
            state["changed"][d] = day
            _owner_put(home, state, now)
            _write(home, state)
            _log(home, {"at": _iso(now), "kind": KIND_OWNER, "dial": d, "from": old, "to": new,
                        "why": str(why or "the owner said so")[:200]})
            return state, f"{d} is already at {old:+d}; {HOME_NOW} (it was {_pos(scale['home'])})"
        state["dials"][d] = new
        state["changed"][d] = _mood_day(now)
        if d in LEVEL:
            _owner_put(home, state, now)
        _write(home, state)
        _log(home, {"at": _iso(now), "kind": KIND_OWNER, "dial": d, "from": old, "to": new,
                    "why": str(why or "the owner said so")[:200]})
        return state, f"{d} {old:+d} → {new:+d}"


def set_pin(home, dial: str, pinned: bool, *, now=None) -> Tuple[Dict[str, object], str]:
    d = resolve_dial(dial)
    if not d:
        return load(home), f"no such dial: {dial!r} (the dials are {', '.join(DIALS)})"
    with _LOCK:
        state = ensure(home, now=now)
        if state["unreadable"]:
            return state, UNREADABLE
        if (d in state["pins"]) == bool(pinned):
            return state, f"{d} is already {'pinned' if pinned else 'free to move'}"
        state["pins"] = [x for x in DIALS if (x in state["pins"] or x == d) and (pinned or x != d)]
        if not pinned:
            state["changed"][d] = _mood_day(now)      # what was asked while it was held does not move it now
        _write(home, state)
        _log(home, {"at": _iso(now), "kind": KIND_PIN if pinned else KIND_UNPIN, "dial": d})
        return state, (f"{d} is pinned at {state['dials'][d]:+d}" if pinned else
                       f"{d} is free to move again" + ("" if d in LEVEL else
                                                       " — the count toward its next move starts from today"))


def veto(home, *, now=None) -> Tuple[Dict[str, object], str]:
    """Take the LAST automatic move back (a move already taken back, or one the owner has since
    overridden on that dial, is not there to veto)."""
    with _LOCK:
        state = ensure(home, now=now)
        if state["unreadable"]:
            return state, UNREADABLE
        rows = log_rows(home)
        # the latest automatic move that still STANDS: not itself taken back (a veto names the move it took
        # back, `of`), and with no setting of its dial by the owner after it (review r1: of two dials moved
        # in one run only the last could be taken back; r2: of two moves of ONE dial only the last)
        # (stamp, dial, where it went): two dials moved in one run carry the same stamp
        taken = {(str(x.get("of") or ""), str(x.get("dial") or ""), x.get("of_to"))
                 for x in rows if x.get("kind") == KIND_VETO}
        # … and a move is only taken back FROM where it left the dial (review r3: with the file removed and
        # the log kept, or a move whose log row was lost, the veto "went back" from somewhere else — a ✓ for
        # +0 → +0, or two steps at once). A restart of the character is a barrier: nothing before it stands.
        first = max((i for i, x in enumerate(rows) if x.get("kind") == KIND_START), default=-1) + 1
        # the owner's reset is a barrier even when its log row is missing (review 2026-11-20: the append failed,
        # and a veto brought back humour +2 from a move made before the reset): its moment is in the state
        # file, written with the dials. A move stamped at or before it is behind the reset
        reset_at = _real_stamp(state.get("reset_at"))
        r, any_move = None, False
        for i in range(len(rows) - 1, first - 1, -1):
            x = rows[i]
            if (x.get("kind") != KIND_MOVE or str(x.get("dial") or "") not in DIALS
                    or any(isinstance(x.get(k), bool) or not isinstance(x.get(k), int) for k in ("from", "to"))):
                continue                        # not a move, or a row that does not say from where to where
            if reset_at and str(x.get("at") or "") <= reset_at:
                continue                        # behind the reset (skipped, not a stop: the log's order is not trusted)
            any_move = True
            if state["dials"][str(x.get("dial"))] != clamp(x.get("to")):
                continue                        # the dial is no longer where this move left it
            if (str(x.get("at") or ""), str(x.get("dial") or ""), x.get("to")) in taken:
                continue
            if any(y.get("dial") == x.get("dial") and y.get("kind") == KIND_OWNER for y in rows[i + 1:]):
                continue
            r = x
            break
        if r is None:
            if not any_move and (reset_at or (first > 0 and is_reset_row(rows[first - 1]))):
                return state, "there is no automatic move since the reset to take back"
            return state, ("no automatic move still stands (each was taken back, or you set that dial since)"
                           if any_move else "there is no automatic move to take back")
        d = str(r.get("dial"))
        old, back = state["dials"][d], clamp(r.get("from"))
        state["dials"][d] = back
        state["changed"][d] = _mood_day(now)
        if d in LEVEL:                                       # … and the same move is not asked for again tomorrow
            day = _mood_day(now)
            upto = _days_until(home, day)
            state["warm_scale"] = _veto_scale(_sound_scale(state, log_rows(home), upto, day), old, back, day,
                                              warm_reading(upto))
        _write(home, state)
        _log(home, {"at": _iso(now), "kind": KIND_VETO, "dial": d, "from": old, "to": back,
                    "of": str(r.get("at") or ""), "of_to": r.get("to"),
                    "why": "the owner took the last automatic move back"})
        return state, f"{d} {old:+d} → {back:+d} (the move of {str(r.get('at') or '')[:10]} taken back)"


#: the mark a ``start`` row carries when the owner's reset wrote it (the first start has none)
BY_RESET = "owner_reset"
#: how a reset that did something begins (``command`` tells a done reset from a refusal by it)
RESET_DONE = "the character starts again"


def is_reset_row(r) -> bool:
    """Is this log row the owner's reset (a ``start`` row marked ``BY_RESET``)?"""
    return isinstance(r, dict) and r.get("kind") == KIND_START and r.get("by") == BY_RESET


def reset(home, *, now=None) -> Tuple[Dict[str, object], str]:
    """The owner's reset (operator 2026-11-20): the character starts again — every dial at ``START``, nothing
    pinned, and each dial's evidence counted from today's mood day (``changed``), so the days up to and
    including today no longer count toward a move. The day records are kept (they are the agent's norm), and
    so is ``daily_through``. Written as a ``start`` row marked ``BY_RESET`` with the dials and pins it left:
    the path walks on from the starting character there (``loop.path_steps``) and no move before it can be
    taken back (``veto``). No confirmation (§4UK): it acts at once. A reset that would change nothing (already
    the starting dials, no pin, every count already starting today) writes nothing. A file that cannot be
    read is not written over, here as everywhere."""
    with _LOCK:
        state = ensure(home, now=now)
        if state["unreadable"]:
            return state, UNREADABLE
        if _root(home) is None:
            return state, "there is no character to reset here"
        today = _mood_day(now)
        old, pins = dict(state["dials"]), list(state["pins"])
        if (old == START and not pins
                and all((state.get("changed") or {}).get(d) == today for d in DIALS)):
            return state, "the character is already the starting one, counting from today"
        state["dials"] = dict(START)
        state["pins"] = []
        state["changed"] = {d: today for d in DIALS}
        at = _iso(now)
        state["reset_at"] = at                    # the veto's barrier, written with the dials (not only in the log)
        _owner_put(home, state, now)              # rule 6: the starting warmth is home on its scale
        _write(home, state)                       # the dials first, as every change: a reset is real once this returns
        logged = True
        try:
            _log(home, {"at": at, "kind": KIND_START, "dials": dict(START), "by": BY_RESET, "from": old,
                        "pins_from": pins, "why": "the owner reset the character"})
        except Exception as e:  # noqa: BLE001 — the reset stands (review 2026-11-20); only its history line is missing
            logger.warning("character: reset not logged (%s)", type(e).__name__)
            logged = False
        spans = [f"{d} {old[d]:+d} → {START[d]:+d}" for d in DIALS if old[d] != START[d]]
        said = RESET_DONE + (": " + ", ".join(spans) if spans else ", its dials already where it began")
        if pins:
            said += f"; {', '.join(pins)} no longer pinned"
        said += ("; for humour and directness the days before today no longer count toward a move (warmth goes "
                 "on reading its last month of messages, from its starting position)")
        if not logged:
            said += " (the line in its history could not be written, so the story below does not show this reset)"
        return state, said


# ── the daily rule ──────────────────────────────────────────────────────────

def _last_change(rows: List[dict], dial: str) -> str:
    """The date (YYYY-MM-DD) of the dial's last change of any kind, or ""."""
    # an unpin too: what was asked while the dial was held does not move it the day it is let go
    for r in reversed(rows):
        if r.get("dial") == dial and r.get("kind") in (KIND_MOVE, KIND_OWNER, KIND_VETO, KIND_UNPIN):
            return str(r.get("at") or "")[:10]
        if is_reset_row(r):                     # the owner's reset changed every dial (a file without stamps)
            return str(r.get("at") or "")[:10]
    return ""


_DATE_RE = None


def _by_date(days: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """The day records in date order, one per date (the last written wins), rows without a real date
    left out — the file is trusted for nothing (review r1: a clock set back wrote days out of order, a
    date repeated three times moved a dial, a row dated "zzz" stopped the rule for good)."""
    global _DATE_RE
    if _DATE_RE is None:
        import re
        _DATE_RE = re.compile(r"^\d{4}-\d\d-\d\d$")
    seen: Dict[str, Dict[str, object]] = {}
    for d in days or []:
        if not isinstance(d, dict):
            continue
        date = _real_date(d.get("date"))
        if date:
            seen[date] = d
    return [seen[k] for k in sorted(seen)]


def _standing(rows: List[dict], dial: str) -> Tuple[int, Dict[int, float]]:
    """§4VU: what of the dial's position is the OWNER's and what the daily rule's, read off the log in order —
    (where the owner's word stands, {position the rule stepped out to: the usual that step was measured against}).

    The owner's word is a setting, a move taken back, or the character's start (or reset); ``START`` when the log
    has none. It stands until the daily rule itself moves the dial closer to 0 than that (or across 0): from then
    on the owner's word reaches only as far as the rule left the dial, and a later step out again is the rule's.
    (Review r5: an owner's −1 of months ago, which the rule had since carried to +1 and back, still passed for
    the owner's.) Review r4 (MAJOR): asked only whether the LAST row was a move, a dial the owner had set to −1
    and the rule carried to −2 was worn back past the owner's −1 to 0."""
    at = clamp(START.get(dial, 0))
    usual: Dict[int, float] = {}
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        kind = r.get("kind")
        if kind == KIND_START:
            got = r.get("dials") if isinstance(r.get("dials"), dict) else START
            at, usual = clamp(got.get(dial, START.get(dial, 0))), {}
        elif r.get("dial") != dial:
            continue
        elif kind in (KIND_OWNER, KIND_VETO):
            at, usual = clamp(r.get("to")), {}
        elif kind == KIND_MOVE:
            was, to = clamp(r.get("from")), clamp(r.get("to"))
            if to * at <= 0:
                at = 0
            elif abs(to) < abs(at):
                at = to
            if abs(to) > abs(was):                           # a step out: what it was measured against
                try:
                    u = 0.0 if isinstance(r.get("usual"), bool) else float(r.get("usual") or 0.0)
                except (TypeError, ValueError, OverflowError):
                    u = 0.0
                usual[to] = u if u == u and 0.0 <= u <= 1.0 else 0.0
    return at, usual


def _clocks(rows: List[dict], dial: str, since: str, stamp: str = "") -> Dict[str, str]:
    """§4VU: {number: the day after which its evidence starts}. Both start at the dial's last change (``since``)
    — except that a step the daily rule read from ONE number uses up that number's evidence only: the other
    number's evidence goes on from where it stood (the step's row keeps it, ``clock``). Review r6 (MAJOR): on one
    shared clock, thumbs that stopped brought the dial +1 → 0 and thereby handed the FAULTS a fresh window of
    three or four days, in which an ordinary cluster of corrections — never enough over a fortnight — carried it
    on to −1. ``stamp``: the dial's own change stamp when the state has one (the row must be the change it
    names)."""
    out = {n: since for n in DIRECT_WAYS}
    for r in reversed(rows or []):
        if not isinstance(r, dict):
            continue
        if is_reset_row(r):
            break
        if r.get("dial") != dial or r.get("kind") not in (KIND_MOVE, KIND_OWNER, KIND_VETO, KIND_UNPIN):
            continue
        by, kept = r.get("by"), r.get("clock")
        if (r.get("kind") == KIND_MOVE and isinstance(by, str) and by in DIRECT_WAYS and isinstance(kept, dict)
                and (not stamp or _real_date(r.get("through")) == stamp)):
            for n in DIRECT_WAYS:
                if n != by:
                    was = _real_date(kept.get(n))
                    out[n] = was if (not since or was <= since) else since
        break
    return out


def _rule_made(rows: List[dict], dial: str, at: int) -> bool:
    """§4VU: is the dial, at position ``at``, further from 0 than the owner's word stands on that side
    (``_standing``) — is the step it would lose one the DAILY RULE made?"""
    left = _standing(rows, dial)[0]
    return abs(at) > (abs(left) if left * at > 0 else 0)


def _propose_directness(ordered: List[Dict[str, object]], state: Dict[str, object], rows: List[dict],
                        pulls: Dict[str, Dict[str, int]], shifts: Dict[str, Dict[str, float]],
                        usuals: Optional[Dict[str, Dict[str, float]]] = None, through: str = ""
                        ) -> Optional[Dict[str, object]]:
    """§4VU: the move directness's two numbers ask for, or None — pure. Over the last ``EVIDENCE_DAYS`` recorded
    days after the dial's last change, each number's shifts are summed and divided by √(days read), as for the
    other dials, and each has its own clear days.

    * MORE answers faulted than usual moves it one step toward diplomatic; MORE approved than usual one step
      toward blunt — at ``SHIFT_IN`` when the step is toward 0, ``SHIFT_OUT`` away from it, with
      ``SHIFT_MIN_PULLS`` days clearly above the usual. Each is counted less whatever the OTHER rose by: more
      of both at once is an owner who judges more, and cancels as far as the two rise alike.
    * Otherwise a dial off 0 that the daily rule took there (``_rule_made``: it is further from 0 than the
      owner's word stands) steps BACK toward 0 when the kind that holds it there (faults below 0, approval
      above) has fallen below its own usual (``SHIFT_IN``, ``SHIFT_MIN_PULLS`` days clearly below), or
      when over the last ``DIRECT_FADE_DAYS`` days with an answer since the dial changed that kind was, on
      average, no more frequent than the usual the step had been measured against (``usuals``: each day's
      usual, {date: {number: mean}}; a step out writes the one of its first day read into its row as
      ``usual``). With no usual on record: when those days hold not one judgment of that kind.

    Fewer faults never moves a dial above 0 and less approval never below it: neither is a judgment. Each
    number's evidence runs from its own clock (``_clocks``); a move says which number it was read from (``by``),
    where the other's evidence still starts (``clock``) and the day it was made for (``through``)."""
    dial = "directness"
    since = _real_date((state.get("changed") or {}).get(dial)) or _last_change(rows, dial)
    after = [d for d in ordered if not (since and str(d.get("date") or "") <= since)]
    read: Dict[str, List[float]] = {n: [] for n in DIRECT_WAYS}
    more: Dict[str, List[str]] = {n: [] for n in DIRECT_WAYS}
    less: Dict[str, List[str]] = {n: [] for n in DIRECT_WAYS}
    first: Dict[str, str] = {}                               # the first day each number was read in the window
    clocks = _clocks(rows, dial, since, _real_date((state.get("changed") or {}).get(dial)))
    for name in DIRECT_WAYS:
        mine = [d for d in ordered if not (clocks[name] and str(d.get("date") or "") <= clocks[name])]
        for d in mine[-EVIDENCE_DAYS:]:
            date = str(d.get("date") or "")
            day = shifts.get(date) or {}
            if name in day:
                try:
                    z = float(day[name])
                except (TypeError, ValueError):
                    z = float("nan")
                if z == z:                                   # NaN is no reading
                    read[name].append(max(-SHIFT_CLAMP, min(SHIFT_CLAMP, z)))
                    first.setdefault(name, date)
            own = int((pulls.get(date) or {}).get(name, 0))
            if own > 0:
                more[name].append(date)
            elif own < 0:
                less[name].append(date)
    total = {n: (sum(z) / math.sqrt(len(z)) if len(z) >= SHIFT_MIN_DAYS else None) for n, z in read.items()}
    old = clamp(state["dials"].get(dial, 0))

    def over(name: str) -> Optional[float]:
        """How far this number sits ABOVE its usual, less whatever the other one rose by: more of both kinds at
        once is an owner who judges more, not a judgment either way. (The other one FALLING adds nothing.)"""
        if total[name] is None:
            return None
        other = next(n for n in DIRECT_WAYS if n != name)
        return total[name] - max(0.0, total[other] or 0.0)

    def asks(name: str) -> bool:
        need = SHIFT_IN if old * DIRECT_WAYS[name] < 0 else SHIFT_OUT
        return over(name) is not None and over(name) >= need and len(more[name]) >= SHIFT_MIN_PULLS

    asking = [n for n in DIRECT_WAYS if asks(n)]             # at most one: each is taken off the other
    before = None                                            # the usual a step out was measured against
    if asking:
        name = asking[0]
        step, shift, n = DIRECT_WAYS[name], over(name), len(read[name])
        why = (f"{n} days read: more of its answers {DIRECT_WORDS[name]} than its usual ({shift:.1f} of a day's "
               f"spread; {len(more[name])} days clearly more, {len(less[name])} clearly fewer)")
        try:
            before = float(((usuals or {}).get(first.get(name, "")) or {}).get(name))
        except (TypeError, ValueError):
            before = None
    elif old:
        name = "faulted" if old < 0 else "approved"          # the kind that holds it off 0
        step = 1 if old < 0 else -1
        held = [d for d in after if _answered(d)][-DIRECT_FADE_DAYS:]
        made = _rule_made(rows, dial, old)                   # the owner's word bounds EVERY way back by its own kind
        if made and total[name] is not None and total[name] <= -SHIFT_IN and len(less[name]) >= SHIFT_MIN_PULLS:
            shift, n = total[name], len(read[name])
            why = (f"{n} days read: fewer of its answers {DIRECT_WORDS[name]} than its usual ({abs(shift):.1f} of "
                   f"a day's spread; {len(less[name])} days clearly fewer, {len(more[name])} clearly more) — what "
                   "holds it there is fading")
        elif made and len(held) >= DIRECT_FADE_DAYS:
            was = _standing(rows, dial)[1].get(old, 0.0)
            got = [v for v in ((day_signals(d) or {}).get(name) for d in held) if v is not None]
            now = sum(got) / len(got) if got else 0.0
            if now > was + 1e-6:
                return None
            shift, n = 0.0, len(held)
            if now <= 0.0:
                why = (f"none of its answers was {DIRECT_WORDS[name]} in the last {n} days with answers — what "
                       "moved it there is gone")
            else:
                why = (f"over the last {n} days with answers {now:.0%} of its answers were {DIRECT_WORDS[name]}, no "
                       f"more than before it moved there ({was:.0%}) — what moved it there is gone")
        else:
            return None
    else:
        return None
    new = clamp(old + step)
    if new == old:
        return None
    if shift:                                                # the quiet way back read no day against its usual
        why += f", in {SIGNAL_WORDS[dial]}"
    other = next(x for x in DIRECT_WAYS if x != name)
    out = {"dial": dial, "from": old, "to": new, "why": why,
           "days_up": list(more["approved"]), "days_down": list(more["faulted"]),
           "shift": round(step * abs(shift), 2) + 0.0, "days_read": n,
           # the number this step was read from, and where the OTHER number's evidence still starts (``_clocks``)
           "by": name, "clock": {other: clocks[other]}, "through": through}
    if before is not None and before == before and abs(new) > abs(old):
        out["usual"] = round(max(0.0, min(1.0, before)), 6)
    return out


def propose(days: List[Dict[str, object]], state: Dict[str, object], rows: List[dict],
            through: str) -> List[Dict[str, object]]:
    """The moves the day records up to ``through`` (inclusive) ask for — pure. For each dial that is not
    pinned, over the last ``EVIDENCE_DAYS`` recorded days that came AFTER the dial's last change:

    * humour (§4XN): the days' standings among the usual days before them (``_window_standings``) summed and
      divided by the square root of how many there are; when that reaches ``SHIFT_STEP`` either way — the same
      bar toward 0 and away from it — the dial moves ONE step, never past ±``LIMIT``;
    * warmth (rule 6, ``LEVEL``): one step toward where the month's share of warm messages puts it on its scale
      (``_propose_warmth``; the scale is ``state["warm_scale"]`` — without one there is no move);
    * directness has its own rule on its two numbers (``_propose_directness``, §4VU: it also reads, from the log
      ``rows``, what of the position is the owner's).

    ``days_up`` / ``days_down`` name the days that pulled clearly (``STAND_CLEAR``), for the story. Only the day records count
    (§4UH-noself, 2026-11-14: the daily self-look's votes are removed)."""
    return _propose([d for d in _by_date(days) if str(d.get("date")) <= through], state, rows, through)


#: §4XN (operator, 2026-12-12): dials the daily rule makes NO move for — the dial stays where it is (the owner's
#: own set / pin / reset work as ever). Empty since rule 6: warmth was held here for a day while its standing
#: rule (which had not passed its second review) was replaced by the level rule above. The switch is kept for
#: the next rule that needs stopping. Putting a dial in or taking one out is a rule change: bump
#: ``RULE_VERSION``.
RULE_HELD = ()


def _propose(ordered: List[Dict[str, object]], state: Dict[str, object], rows: List[dict],
             through: str) -> List[Dict[str, object]]:
    """``propose`` over day records already in date order, one per date, none after ``through`` (``replay_path``
    hands them over that way at every close: putting 600 days in order 600 times was most of its minute)."""
    out = []
    # §4XN: directness's reading of one of the last ``EVIDENCE_DAYS`` days needs the ``BASE_DAYS`` records
    # before it and nothing older — the same numbers as over the whole file, in a time that does not grow with it
    recent = ordered[-(EVIDENCE_DAYS + BASE_DAYS):]
    pulls = day_pulls(recent)
    shifts = day_shifts(recent)
    for dial in DIALS:
        if dial in state.get("pins", []) or dial in RULE_HELD:
            continue
        if dial == "directness":
            mv = _propose_directness(ordered, state, rows, pulls, shifts, day_usuals(recent), through)
            if mv:
                out.append(mv)
            continue
        if dial in LEVEL:
            mv = _propose_warmth(ordered, state)
            if mv:
                out.append(mv)
            continue
        # the state's own stamp first (a mood day, written with the dials); the log for a file older than it
        since = _real_date((state.get("changed") or {}).get(dial)) or _last_change(rows, dial)
        stand, read_on = _window_standings(ordered, dial, since, usual_from=_usual_from(rows, dial))
        if not stand:
            continue
        shift = sum(stand.values()) / math.sqrt(len(stand))
        if not shift:
            continue
        step = 1 if shift > 0 else -1
        old = clamp(state["dials"].get(dial, 0))
        new = clamp(old + step)
        # §4XN: ONE bar, toward 0 and away from it. With a lower bar toward 0 (1.5 against 2.0) a steady owner
        # wore every position back to 0, and humour +1 could not be held
        if new == old or abs(shift) < SHIFT_STEP:
            continue
        up = [date for date, u in stand.items() if u >= STAND_CLEAR]
        down = [date for date, u in stand.items() if u <= -STAND_CLEAR]
        ups, downs = (len(up), len(down)) if step > 0 else (len(down), len(up))
        out.append({"dial": dial, "from": old, "to": new,
                    "why": (f"{len(stand)} days read {'better' if step > 0 else 'worse'} than the usual "
                            f"days before them (their standing among those days adds up to {abs(shift):.1f}, a step "
                            f"needs {SHIFT_STEP:.1f}; {ups} clearly {'better' if step > 0 else 'worse'}, "
                            f"{downs} the other way), in {signal_words(dial, read_on)}"),
                    "days_up": up, "days_down": down, "shift": round(shift, 2), "days_read": len(stand),
                    # the first day this step was read from: no later usual reaches behind it (``_usual_from``)
                    "evidence_from": min(stand)})
    return out


def daily(home, days: List[Dict[str, object]], *, now=None) -> List[str]:
    """Apply the daily rule once per recorded day: nothing happens until a day newer than
    ``daily_through`` is recorded. The moves made, in words. Never raises."""
    try:
        state = ensure(home, now=now)
        if state["unreadable"]:
            return []
        # §4VF: a path made under another rule is worked out again first (once; then the rule runs on). §4XN:
        # BEFORE the lock is taken — the replay reads and computes without it, and every reply's state block
        # reads the dials through it (``_memo``)
        if needs_replay(state, log_rows(home)):
            replay(home, days, now=now)
        with _LOCK:
            state = load(home)
            if state["unreadable"] or not state["stored"]:
                return []
            # (a replay that did not finish raised, and this run ended there: the next idle window tries again)
            today = _mood_day(now)
            # a day record dated after today is not one (a clock that was wrong, a hand edit): it would
            # become `daily_through` and stop the rule until that date
            usable = [d for d in _by_date(days) if str(d.get("date")) <= today]
            dates = [str(d.get("date")) for d in usable]
            done = _real_date(state.get("daily_through"))
            if done > today:                     # written under a clock that was ahead: not a day to wait for
                done = ""
            if not dates or dates[-1] <= done:
                return []
            through = dates[-1]
            # rule 6: warmth's scale — the stored one, or the one the records and the log give when that cannot
            # be trusted (``_sound_scale``); anchored at this close when a reading exists for the first time
            state["warm_scale"] = _sound_scale(state, log_rows(home), usable, today)
            state["warm_scale"] = _close_scale(usable, state, through)
            moves = propose(usable, state, log_rows(home), through)
            was = {mv["dial"]: (mv["from"], state["changed"].get(mv["dial"])) for mv in moves}
            for mv in moves:
                state["dials"][mv["dial"]] = mv["to"]
                state["changed"][mv["dial"]] = through       # the evidence up to `through` is used up
            state["daily_through"] = through
            state["rule"] = RULE_VERSION                     # §4VF: no path of another rule is left (checked above)
            _write(home, state)                              # the dials first: a move is real once this returns
            said, lost = [], []
            for mv in moves:
                try:
                    _log(home, {"at": _iso(now), "kind": KIND_MOVE, "rule": RULE_VERSION, **mv})
                except Exception as e:  # noqa: BLE001
                    logger.warning("character: move not logged (%s) — taken back, the rule will ask again",
                                   type(e).__name__)
                    lost.append(mv["dial"])
                    continue
                said.append(f"{mv['dial']} {mv['from']:+d} → {mv['to']:+d}: {mv['why']}")
            if lost:
                # §4XN: a move without its row is one the owner cannot see in the story and ``veto`` cannot find
                # (it looks for the row). It is not made: the dial and its evidence go back to where they were,
                # and the next closed day reads the same days again
                for dial in lost:
                    state["dials"][dial] = was[dial][0]
                    if was[dial][1]:
                        state["changed"][dial] = was[dial][1]
                    else:
                        state["changed"].pop(dial, None)
                _write(home, state)
            return said
    except Exception as e:  # noqa: BLE001 — the idle window never breaks on the character
        logger.warning("character: the daily rule did not run (%s: %s)", type(e).__name__, e)
        return []


# ── a new rule: the path worked out again (§4VF) ────────────────────────────

#: the owner's rows — they stand whatever the rule (a set, a pin, a release, a start or a reset, a veto)
_OWNER_KINDS = (KIND_START, KIND_OWNER, KIND_PIN, KIND_UNPIN, KIND_VETO)


def needs_replay(state: Dict[str, object], rows: List[dict]) -> bool:
    """Was any part of the path made under another rule than ``RULE_VERSION``: the character file says another
    version, or an automatic move in the log was made by one (a move row without a version is rule 1's)?"""
    if _rule_of(state, absent=0) not in (0, RULE_VERSION):
        return True
    return any(isinstance(r, dict) and r.get("kind") == KIND_MOVE and _rule_of(r) != RULE_VERSION for r in rows)


def _moment(value) -> Optional[datetime.datetime]:
    """A stored moment as an aware time (one without a zone is UTC), None when it is not one. Review round 1
    (m3): a stamp at the edge of the calendar ("0001-01-01T00:00:00+05:00", "9999-12-31T23:59:59-05:00") parses
    and then cannot be moved to another time zone — the OverflowError went out of ``replay`` in every idle
    window, the rule's version never changed and the daily rule never reached a new day. Such a stamp is no
    moment: years 1971 to 9998 only (its time in UTC and its mood day can be taken for every one). Never
    raises."""
    try:
        t = datetime.datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return _now(t) if 1971 <= t.year <= 9998 else None


def _row_day(r: dict) -> str:
    """The mood day a log row was written on ("" when its stamp is no moment)."""
    at = _moment(r.get("at"))
    return _mood_day(at) if at is not None else ""


def _stamp_of(value) -> str:
    """A stored moment ("2026-11-12T02:38:55Z", or any ISO time) in ``_iso``'s form, or "" when it is not one
    (``_moment``) — the form every comparison of moments below is made in."""
    t = _moment(value)
    return _iso(t) if t is not None else ""


def replay_path(rows: List[dict], days: List[Dict[str, object]], through: str,
                kept: Optional[Dict[str, object]] = None) -> Tuple[List[dict], Dict[str, object]]:
    """The path the CURRENT rule makes — pure. The closes are replayed at the moments they ran: the daily rule runs
    in the same idle phase that writes the day records (``days.close_days`` then ``daily``), so each record's
    ``written_at`` is the moment of a close, and that close read every record written by then, through the newest
    (several days written in one window are ONE close, as live). A record without ``written_at`` (the seeded ones)
    was there from the end of its day. The first close is the character's start (``ensure`` writes the start row in
    the ``daily`` call that runs it). At each close the owner's rows written by then stand (``_OWNER_KINDS``, in
    their order: a setting at 09:00 is before that night's close); the automatic moves are dropped and made again by
    ``propose``, stamped at the close. A start row puts the dials where it says, lets every pin go and clears the
    clocks (as ``load`` does when the file is gone; a reset stamps the clocks its day). A veto names a move of the
    old path: it stands as the owner putting that dial back where the veto put it (its "from" is where the replayed
    path had it, its link to the old move dropped), and goes when the dial is already there — as does a setting.
    A log with no start row starts at its first row, from ``START``. Closes past ``through`` (the last day the
    daily rule ran for) are left to it. (the new log rows, {"dials", "pins", "changed", "warm_scale"} at the end).

    Rule 6 — warmth's scale is worked out again with the path, from the day records and the owner's rows: anchored
    at the first close with a reading (a full window); each setting of warmth and each reset makes that position
    home, with the reading the records written by then give (``_set_scale``, as live) — also a setting the
    replayed path already matches, whose row is kept; a move of it taken back is quiet that way
    (``_veto_scale``).

    ``kept`` is the scale stored in the character file. A VALID stored scale's centre is the truth (review
    round 1 on rule 6): when the records no longer give it — the days it was read from are gone (the file is
    trimmed over the years), or no longer carry the counts they carried — warmth's path cannot be honestly
    worked out again, and it is LEFT AS LIVED: its rows as they are in the log (the automatic moves too, marked
    ``kept``), its dial where they leave it, the stored scale untouched; only the other dials are re-based.
    (Before: the path started from the kept scale without its ``quiet`` and made moves that were never lived,
    or anchored a new centre on whatever days were left.) With no valid stored scale the records' own answer
    is all there is: the first full window they still hold (``_sound_scale`` uses exactly this)."""
    out, end = _replay_walk(rows, days, through, lived=False)
    sound = _scale(kept)
    got = end["warm_scale"]
    if sound is not None and (got is None or (got["centre"], got["from"]) != (sound["centre"], sound["from"])):
        out, end = _replay_walk(rows, days, through, lived=True)
        end["warm_scale"] = sound
    return out, end


def _replay_walk(rows: List[dict], days: List[Dict[str, object]], through: str, *,
                 lived: bool) -> Tuple[List[dict], Dict[str, object]]:
    """``replay_path``'s walk. ``lived``: warmth is not worked out again — its rows are taken as they are."""
    from . import mood as _M

    def stands(r) -> bool:
        if not isinstance(r, dict) or not _stamp_of(r.get("at")):
            return False
        return (r.get("kind") in _OWNER_KINDS
                or (lived and r.get("kind") == KIND_MOVE and resolve_dial(r.get("dial")) in LEVEL))
    owner = [r for r in rows if stands(r)]
    starts = [i for i, r in enumerate(owner) if r.get("kind") == KIND_START]
    if starts:
        owner = owner[starts[0]:]
    else:
        first = min((_stamp_of(r.get("at")) for r in rows if isinstance(r, dict) and _stamp_of(r.get("at"))),
                    default="")
        if not first:
            return [], {"dials": dict(START), "pins": [], "changed": {}, "warm_scale": None}
        owner = [{"at": first, "kind": KIND_START, "dials": dict(START),
                  "why": "the starting character (its row was missing from the log)"}] + owner
    begun = _stamp_of(owner[0].get("at"))
    dials, pins, changed = dict(START), [], {}
    out: List[dict] = []
    ordered = [d for d in _by_date(days) if str(d.get("date")) <= through]

    def avail(rec) -> str:
        try:
            return (_stamp_of(rec.get("written_at"))
                    or _iso(_M.mood_day_end(datetime.date.fromisoformat(str(rec.get("date"))))))
        except OverflowError:                     # the last day of the calendar has no end to be read at
            return ""
    ready = [(a, d) for a, d in ((avail(d), d) for d in ordered) if a]
    closes = sorted({begun} | {t for t, _d in ready if t >= begun})
    scale = None                                         # (``lived``: stays None, so nothing proposes warmth)

    def reading_at(r: dict) -> Optional[Dict[str, object]]:
        """The reading the owner's row was written on: over the records written by then."""
        at = _stamp_of(r.get("at"))
        return warm_reading([d for a, d in ready if a <= at])

    def apply(r: dict) -> None:
        nonlocal dials, pins, changed, scale
        kind = r.get("kind")
        day = _row_day(r)
        if kind == KIND_START:
            got = r.get("dials") if isinstance(r.get("dials"), dict) else START
            was = dict(dials)
            dials = {d: clamp(got.get(d, START[d])) for d in DIALS}
            pins = []
            changed = {d: day for d in DIALS} if is_reset_row(r) and day else {}
            if is_reset_row(r):
                scale = _set_scale(scale, reading_at(r), dials["warmth"], day)
            elif not lived:
                scale = None                             # the character file was gone: its scale with it
            row = dict(r)
            if is_reset_row(r) and isinstance(r.get("from"), dict):
                row["from"] = was
            out.append(row)
            return
        d = resolve_dial(r.get("dial"))
        if not d:
            return
        if lived and d in LEVEL and kind in (KIND_OWNER, KIND_VETO, KIND_MOVE):
            to = r.get("to")                             # warmth as lived: the row as it is, the dial where it says
            if isinstance(to, bool) or not isinstance(to, int):
                return
            dials[d] = clamp(to)
            if kind == KIND_MOVE:
                at = _stamp_of(r.get("at"))
                read = _real_date(r.get("through")) or max((str(x.get("date")) for a, x in ready if a <= at),
                                                           default="")
                if read:
                    changed[d] = read
                out.append({**r, "rule": RULE_VERSION, "kept": _rule_of({"rule": r.get("kept")}, absent=_rule_of(r)),
                            **({"through": read} if read else {})})
            else:
                if day:
                    changed[d] = day
                out.append(dict(r))
            return
        if kind in (KIND_OWNER, KIND_VETO):
            to = r.get("to")
            if isinstance(to, bool) or not isinstance(to, int):
                return
            to = clamp(to)
            if to == dials[d]:
                if d in LEVEL and kind == KIND_OWNER:
                    # … but it is where the owner wants warmth: home — and the owner's row stands (review round
                    # 1: dropped, a later veto reached behind the owner's own word)
                    scale = _set_scale(scale, reading_at(r), to, day)
                    if day:
                        changed[d] = day
                    out.append({**{k: v for k, v in r.items() if k not in ("of", "of_to")}, "dial": d, "to": to,
                                "from": to})
                return                                   # already there on the replayed path: nothing to set
            row = {k: v for k, v in r.items() if k not in ("of", "of_to")}
            row.update(dial=d, to=to, **{"from": dials[d]})
            if kind == KIND_VETO:
                # review r2: a veto takes back a move of the REPLAYED path when one stands there — the latest move
                # of this dial that left it where it is now, from where the veto puts it, not already taken back
                # (``veto`` reads ``of``/``of_to``; unlinked, a second veto undid the first). Otherwise it is the
                # owner putting the dial there: an owner's setting, which no veto reaches behind
                taken = {(x.get("of"), x.get("dial"), x.get("of_to")) for x in out if x.get("kind") == KIND_VETO}
                hit = next((x for x in reversed(out) if x.get("kind") == KIND_MOVE and x.get("dial") == d
                            and x.get("to") == dials[d] and x.get("from") == to
                            and (x.get("at"), d, x.get("to")) not in taken
                            and not any(y.get("kind") in (KIND_OWNER, KIND_START) and y.get("dial", d) == d
                                        for y in out[out.index(x) + 1:])), None)
                if hit is not None:
                    row.update(of=hit.get("at"), of_to=hit.get("to"))
                else:
                    row.update(kind=KIND_OWNER,
                               why="the owner took an automatic move back (kept as the owner's setting by the replay)")
            dials[d] = to
            if day:
                changed[d] = day
            if d in LEVEL:
                scale = (_veto_scale(scale, row["from"], to, day, reading_at(r)) if row["kind"] == KIND_VETO
                         else _set_scale(scale, reading_at(r), to, day))
            out.append(row)
        elif kind == KIND_PIN:
            pins = [x for x in DIALS if x in pins or x == d]
            out.append(dict(r))
        elif kind == KIND_UNPIN:
            pins = [x for x in pins if x != d]
            if day:
                changed[d] = day
            out.append(dict(r))

    i, done = 0, ""
    for t in closes:
        while i < len(owner) and _stamp_of(owner[i].get("at")) <= t:
            apply(owner[i])
            i += 1
        today = _mood_day(datetime.datetime.fromisoformat(t.replace("Z", "+00:00")))
        seen = [d for a, d in ready if a <= t and str(d.get("date")) <= today]
        if not seen or str(seen[-1].get("date")) <= done:
            continue                                     # no new day: the live rule did nothing here either
        done = str(seen[-1].get("date"))
        # ``seen`` is in date order, one record per date, none after ``done``: what ``propose`` would make of it
        if not lived:
            scale = _close_scale(seen, {"dials": dials, "warm_scale": scale}, done)
        for mv in _propose(seen, {"dials": dials, "pins": pins, "changed": changed, "warm_scale": scale}, out, done):
            dials[mv["dial"]] = mv["to"]
            changed[mv["dial"]] = done
            out.append({"at": t, "kind": KIND_MOVE, "rule": RULE_VERSION, "through": done, **mv})
    while i < len(owner):                                # the owner's rows after the last close the rule ran
        apply(owner[i])
        i += 1
    return out, {"dials": dials, "pins": pins, "changed": changed, "warm_scale": scale}


def _write_rows(path: Path, rows: List[dict]) -> None:
    """``rows`` as a JSON-lines file at ``path``, flushed to disk before it returns."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


#: how often ``replay`` starts again when the character was changed while it worked (the owner's command, a
#: second idle window) before it gives up until the next window
REPLAY_TRIES = 3


def replay(home, days: List[Dict[str, object]], *, now=None) -> str:
    """§4VF: work the character's path out again under the current rule (``replay_path``) when any of it was made
    under another (``needs_replay``), and make that the character: the log becomes the replayed path plus one
    ``replay`` row saying so (the old log is kept beside it, ``character.log.before-rule<N>.<stamp>.jsonl``), and
    the dials and their clocks become where the replayed path leaves them. The owner's pins stand. ``daily_through``
    is kept: the daily rule goes on from the day it had reached. What changed, in words ("" when nothing was to
    replay). Raises on a failure (``daily`` books it and tries again in the next idle window). Review round 1
    (m1): the old log's copy first, then the new log, and the character file — with the rule's version — LAST.
    Until that last write the file says the old version, so ``needs_replay`` stays true and a half-done replay
    is redone whole. (The dials were written first: with a log that held no move of the old rule — the live
    one — a failure after that left replayed dials with no row saying why, and nothing redid it.)

    §4XN: the path is worked out WITHOUT the lock (measured: 14 s at 300 days, 58 s at 600, with every reply's
    state block waiting on it). The lock is held to read the character and the log, and again to write — and
    there the character and the log are read once more: if either changed meanwhile (the owner's command), the
    path is worked out again from what is there now, ``REPLAY_TRIES`` times at most."""
    root = _root(home)
    for _attempt in range(REPLAY_TRIES):
        with _LOCK:
            state = load(home)
            if root is None or not state["stored"] or state["unreadable"]:
                return ""
            rows = log_rows(home)
            if not needs_replay(state, rows):
                return ""
        new_rows, end = replay_path(rows, days, state["daily_through"],      # no lock held
                                    kept=_scale(state.get("warm_scale"), _mood_day(now)))
        with _LOCK:
            if load(home) != state or log_rows(home) != rows:
                continue                                     # changed while the path was worked out: again
            old_moves = sum(1 for r in rows if isinstance(r, dict) and r.get("kind") == KIND_MOVE)
            new_moves = sum(1 for r in new_rows if r.get("kind") == KIND_MOVE)
            was = dict(state["dials"])
            spans = [f"{d} {was[d]:+d} → {end['dials'][d]:+d}" for d in DIALS if was[d] != end["dials"][d]]
            why = (f"the rule that moves the dials changed (now rule {RULE_VERSION}); the path was worked out again "
                   f"under it: {old_moves} automatic move{'s' if old_moves != 1 else ''} of the old rule "
                   f"replaced by {new_moves}")
            new_rows.append({"at": _iso(now), "kind": KIND_REPLAY, "rule": RULE_VERSION, "from": was,
                             "dials": dict(end["dials"]), "moves_before": old_moves, "moves_after": new_moves,
                             "why": why})
            log = root / LOG_FILENAME
            stamp_ = _iso(now).replace(":", "").replace("-", "")
            # the old log, kept beside the new one: the rows as read (written, not copied — no path is followed)
            _write_rows(root / f"character.log.before-rule{RULE_VERSION}.{stamp_}.jsonl", rows)
            tmp = root / f".{LOG_FILENAME}.replay.tmp"
            _write_rows(tmp, new_rows)
            os.replace(tmp, log)
            # … and the character LAST: its rule version is what says the replay is done (``needs_replay``)
            state["dials"] = dict(end["dials"])
            state["changed"] = dict(end["changed"])
            state["warm_scale"] = end["warm_scale"]
            state["rule"] = RULE_VERSION
            _write(home, state)
            said = why + (": " + ", ".join(spans) if spans else "; the dials stay where they are")
            logger.info("character: %s", said)
            return said
    raise RuntimeError("the character kept changing while its path was worked out again")


# ── the views ───────────────────────────────────────────────────────────────

def _change_line(r: dict) -> str:
    kind, d = r.get("kind"), r.get("dial")
    day = str(r.get("at") or "")[:10]
    if kind == KIND_START:
        got = r.get("dials") if isinstance(r.get("dials"), dict) else START
        if is_reset_row(r):
            was = r.get("from") if isinstance(r.get("from"), dict) else {}
            spans = [f"{x} {clamp(was[x]):+d}" for x in DIALS if x in was and clamp(was[x]) != clamp(got.get(x, 0))]
            return (f"{day}: reset by the owner, starts again as {describe(got)}"
                    + (f" (it was at {', '.join(spans)})" if spans else ""))
        return f"{day}: started as {describe(got)}"
    if kind in (KIND_MOVE, KIND_OWNER, KIND_VETO):
        by = {KIND_MOVE: "moved by itself", KIND_OWNER: "set by the owner", KIND_VETO: "taken back by the owner"}[kind]
        try:
            span = f"{int(r.get('from')):+d} → {int(r.get('to')):+d}"
        except (TypeError, ValueError, OverflowError):
            span = "?"
        if kind == KIND_OWNER and r.get("from") == r.get("to") and span != "?":
            return f"{day}: {d} {int(r.get('to')):+d} made its home by the owner"   # (the value it already had)
        return f"{day}: {d} {span}, {by}" + (f" — {r.get('why')}" if kind == KIND_MOVE and r.get("why") else "")
    if kind in (KIND_PIN, KIND_UNPIN):
        return f"{day}: {d} {'pinned' if kind == KIND_PIN else 'unpinned'} by the owner"
    if kind == KIND_REPLAY:
        return f"{day}: {replay_words(r)}"
    return ""


def replay_words(r: dict) -> str:
    """A ``replay`` row in words: the rule changed, the path above is the current rule's, and what it did to the
    dials."""
    was = r.get("from") if isinstance(r.get("from"), dict) else {}
    got = r.get("dials") if isinstance(r.get("dials"), dict) else {}
    def s(v) -> str:
        return f"{clamp(v):+d}" if clamp(v) else "0"
    spans = [f"{d} {s(was[d])} → {s(got[d])}" for d in DIALS
             if d in was and d in got and clamp(was[d]) != clamp(got[d])]
    return ("the rule that moves the dials changed, so the path was worked out again under the current one "
            + ("(" + ", ".join(spans) + ")" if spans else "(the dials stayed where they were)"))


def story(home, *, limit: int = 12) -> str:
    """How the character got here: its changes, newest last, grouped by month."""
    lines, month = [], ""
    rows = [r for r in log_rows(home) if _change_line(r)]
    for r in rows[-limit:]:
        m = str(r.get("at") or "")[:7]
        if m != month:
            month = m
            lines.append(f"{m}:")
        lines.append("  " + _change_line(r))
    return "\n".join(lines)


def warmth_words(state: Dict[str, object], ordered: List[Dict[str, object]]) -> str:
    """Rule 6, for the OWNER's view only (these numbers go into no line a model reads as its character and to
    no member): how warmth moves, with the reading as it is now and the scale it is read on."""
    pool, reading, scale = warm_pool(ordered), warm_reading(ordered), _scale(state.get("warm_scale"))
    m, (u1, u2), (d1, d2) = WARM_MARGIN, WARM_UP, WARM_DOWN
    pts = lambda x: f"{x * 100:.0f}"  # noqa: E731
    said = ("Warmth follows how warm your messages to me sound over my last "
            f"{WARM_WINDOW_DAYS} days with messages, on a scale of my own. It leaves its home position, one step "
            f"a day, when the share of warm messages is {pts(u1 + m)} points above the scale's centre or "
            f"{pts(d1 + m)} below it (a second step at {pts(u2 + m)} above, or {pts(d2 + m)} below), and comes "
            f"back when the share is within {pts(u1 - m)} points again (within {pts(u2 - m)} above or "
            f"{pts(d2 - m)} below for the second step).")
    if reading is not None:
        said += (f" Now: of the {reading['msgs']} messages of my last {reading['days']} days with messages, "
                 f"{reading['share']:.0%} sounded warm.")
    else:
        said += (f" There is no reading now: it takes {WARM_WINDOW_DAYS} days with messages among my last "
                 f"{WARM_SPAN} days and {WARM_MIN_MSGS} messages on them, and I have {pool['days']} and "
                 f"{pool['msgs']} — until then warmth stays where it is.")
    if scale is not None:
        said += (f" My scale is centred on {scale['centre']:.0%}, with home at warmth {scale['home']:+d} (set on "
                 f"{scale['at']}); when you set warmth yourself, that becomes its home. The centre was taken "
                 "once, from the first thirty days I could read, and does not move.")
        if scale.get("quiet"):
            c = scale["centre"]
            said += (f" For now warmth makes no step {'warmer' if scale['quiet'] > 0 else 'drier'}: you set it, "
                     "or took back a step it made, while your messages read that way, and it waits until the "
                     f"share is back between {max(0.0, c - d1 + m):.0%} and {min(1.0, c + u1 - m):.0%}.")
    else:
        said += (f" My scale is not set yet: it is centred once, the first time {WARM_WINDOW_DAYS} days with "
                 "messages can be read, where warmth then stands.")
    return said


def view(home) -> str:
    """The character for the owner: the sentence, the dials, the pins, and how it got here."""
    state = load(home)
    s = sentence(state["dials"])
    if state["unreadable"]:
        # review r2: the starting character was shown as if it were the owner's, above a history that
        # contradicted it
        hist = story(home)
        return ("⚠ The character file (system/selfhood/character.json) cannot be read. Until it is fixed or "
                f"removed, replies hear the STARTING character — «{s}» — and no command can change it. "
                "Removing the file starts the character again from there."
                + ("\n\nWhat the log says happened before:\n" + hist if hist else ""))
    out = [f"Character: «{s}»" if s else "Character: every dial is at 0 — no trait is heard.",
           "Dials (-2 to +2): " + describe(state["dials"]),
           ("Pinned (they do not move by themselves): " + ", ".join(state["pins"])) if state["pins"]
           else "Nothing is pinned.",
           "Each dial moves by itself, one step at a time. Humour moves when the days since it last moved "
           "(two weeks at most) sit clearly away from my own usual, taken together: it reads how my own work "
           "goes, each of those days is compared with each of my usual days before them, and the same bar holds "
           "for a step up and a step down. " + warmth_words(state, _days_until(home)) + " Directness from how my "
           "answers are judged (toward diplomatic when more of a day's answers than usual are corrected or "
           "thumbed down, toward blunt when more are thumbed up; back toward the middle when that kind of "
           "judgment falls off again, or when three weeks pass with no more of it than before the step). A dial "
           "you set yourself still moves when the days read clearly different from usual, unless you pin it; "
           "directness comes back from where you set it only on more of the opposite judgment. "
           "Your commands set, hold or take back a dial whenever you want, and \"character reset\" starts the "
           "whole character again from where it began."]
    if RULE_HELD:
        _held = ", ".join(RULE_HELD)
        out.append(f"For now {_held} does not move by itself: it stays where it is unless you set it.")
    try:
        from . import tastes as _tastes
        # review r2 (§4UH): this view is a system reply, and a reply goes back to the model as history —
        # the liked kinds only here too; what has been rough is in the agent's log (the idle window)
        likes = _tastes.line(home, liked_only=True)
        if likes:
            out.append(likes)
    except Exception:  # noqa: BLE001
        pass
    hist = story(home)
    out.append("How it got here:\n" + hist if hist else
               "It has not changed yet: this is the starting character.")
    return "\n".join(out)


def line(home) -> str:
    """The character as ONE line for the `introspect` overview and summary ("" when no trait is heard)."""
    state = load(home)
    s = sentence(state["dials"])
    if state["unreadable"]:
        return (f"character: «{s}» — the STARTING character: the character file cannot be read "
                "(the owner types \"character\" for what to do)")
    if not s:
        return ""
    text = (f"character: «{s}» ({describe(state['dials'])}; three dials that move slowly with how my days "
            "go — the owner types \"character\" to see or change them. How I am, not a report of work "
            "done and not a checked fact)")
    try:
        from . import tastes as _tastes
        # review r1 (§4UH): this line is a tool result the model reads mid-turn — the LIKED kinds only;
        # what has been rough is said in the agent's log only (review r2), never where a model reads
        likes = _tastes.line(home, liked_only=True)
        return text + (" " + likes if likes else "")
    except Exception:  # noqa: BLE001
        return text


# ── the owner's command (answered by the system, like "mirror") ─────────────

import re as _re  # noqa: E402

#: a command is short; a longer message is never parsed as one (review r3: the whole-message regex this
#: replaced was cubic on a run of blanks — a message starting with the word and holding 1,600 spaces took
#: four seconds, before the turn began, with the event loop held)
COMMAND_MAX_CHARS = 120
_WORD = "character"
USAGE = ("Commands: \"character\" (show it) · \"character humour +1\" or \"character humour up\" / \"down\" "
         "(set a dial, -2 to +2) · \"character pin warmth\" / \"character unpin warmth\" · "
         "\"character veto\" (take the last automatic move back) · \"character reset\" (start the whole "
         "character again: every dial back where it began, nothing pinned). Dials: " + ", ".join(
             f"{d} ({POLES[d][0]} ↔ {POLES[d][1]})" for d in DIALS) + ".")


_POSITION_RE = _re.compile(r"^[+-]?[0-2]$")
_STEPS = {"up": 1, "more": 1, "down": -1, "less": -1}
_DASHES = str.maketrans({"−": "-", "–": "-", "—": "-", "＋": "+"})


def _command_words(text: str) -> Optional[List[str]]:
    """The words after "character" (a ":" or "," after it, "=" between a dial and its value, a spaced
    sign and a closing "please" are all the owner's way of typing the same thing), or None when the
    message does not start with the word or is too long to be a command. No regex runs over the message."""
    t = str(text or "")
    if len(t) > COMMAND_MAX_CHARS:
        return None
    t = t.translate(_DASHES).strip()
    if t.startswith("/"):
        t = t[1:]
    after = t[len(_WORD):len(_WORD) + 1]
    if t[:len(_WORD)].lower() != _WORD or (after and (after.isalnum() or after in "_-")):
        return None                              # "characters", "character_count", "character-driven"
    rest = t[len(_WORD):].strip(" \t\r\n:,").rstrip(" \t\r\n.!?")
    rest = _re.sub(r"([+-]) +(?=\d)", r"\1", rest.replace("=", " "))
    words = [w for w in (x.strip(",:;").lower() for x in rest.split()) if w]
    while words and words[-1] in ("please", "pls", "thanks"):
        words.pop()
    return words


def parse_command(text: str) -> Optional[Tuple[str, ...]]:
    """The command a message IS, or None. The WHOLE message must be one of the command's shapes (as the
    rule commands and `mirror` decide): "character" · "character help|show" · "character veto|undo" ·
    "character reset" (2026-11-20; no word after it but "please", and never with a "?") · "character pin|unpin <dial>" ·
    "character [set] <dial> [to|at] <up|down|more|less|-2..+2>". Anything
    else — "character development in this novel is weak", "character set in UTF-8?", "character warmth
    is what I need" — is the owner talking to the model (review r1: a looser match answered those with
    "That is not a character command")."""
    words = _command_words(text)
    if words is None:
        return None
    if not words or words in (["help"], ["show"]):
        return ("view",)
    if words in (["veto"], ["undo"]):
        return ("veto",)
    if words == ["reset"]:
        # review 2026-11-20: a question is not the reset ("character reset?" asked what it does, and nothing
        # undoes a reset) — it gets the near-miss note instead. Only the reset: the other commands can be undone
        return None if "?" in str(text or "") else ("reset",)
    if len(words) == 2 and words[0] in ("pin", "unpin") and resolve_dial(words[1]):
        return (words[0], resolve_dial(words[1]))
    if words[0] == "set":
        words = words[1:]
    if len(words) == 3 and words[1] in ("to", "at"):
        words = [words[0], words[2]]
    if len(words) == 2 and resolve_dial(words[0]):
        if words[1] in _STEPS or _POSITION_RE.match(words[1]):
            return ("set", resolve_dial(words[0]), words[1])
    return None


#: what the model is told when the owner's message is nearly a command (review r2: after the match became
#: exact, "character humour 3", "character reset" and "character humour" went to the model with no word
#: that nothing had changed — and the model, which reads the character in its state block, could answer
#: as if it had changed it). Since 2026-11-20 "character reset" alone IS the command; "character reset humour"
#: and the like are the near misses
HINT_MAX_WORDS = 6
_HINT_WORDS = frozenset(DIALS) | {"humor", "reset", "pin", "unpin", "veto", "undo"}


def command_hint(text: str) -> str:
    """"" for a real command and for ordinary talk; the note for a message that starts with "character",
    is short, names a dial or a verb of the command, and is NOT one of its shapes."""
    words = _command_words(text)
    if words is None or parse_command(text) is not None:
        return ""
    if len(words) > HINT_MAX_WORDS or not (_HINT_WORDS & set(words)):
        return ""
    return ("The owner's message looks like a \"character\" command but is not one the system knows, so the "
            "character was NOT changed — you cannot change it yourself and must not say it changed. If the "
            "owner was asking about something else (a character set, a character in a story), just answer "
            "that. Otherwise tell the owner so in one sentence and give the exact forms: " + USAGE
            + " The reset is the message \"character reset\" with no dial or other word after it (a closing "
              "\"please\" is fine) and not asked as a question; it resets the whole character, one dial is set "
              "with its own command, and a position is a whole number from -2 to +2.")


def is_command(text: str) -> bool:
    return parse_command(text) is not None


def command(text: str, home, *, now=None) -> Optional[str]:
    """What the owner's "character …" message did, as the banner the system shows — None when the message
    is not that command. The caller decides that it was the OWNER's, on a private surface."""
    cmd = parse_command(text)
    if cmd is None:
        return None
    if cmd[0] == "view":
        return view(home) + "\n\n" + USAGE
    if cmd[0] == "veto":
        _state, said = veto(home, now=now)
        return f"✓ {said}\n\n{view(home)}" if "→" in said else f"{said[0].upper()}{said[1:]}."
    if cmd[0] == "reset":
        _state, said = reset(home, now=now)
        if said.startswith(RESET_DONE):
            return f"✓ {said[0].upper()}{said[1:]}.\n\n{view(home)}"
        return f"{said[0].upper()}{said[1:]}. Nothing changed." if said != UNREADABLE else f"{said[0].upper()}{said[1:]}."
    if cmd[0] in ("pin", "unpin"):
        _state, said = set_pin(home, cmd[1], cmd[0] == "pin", now=now)
        done = " is pinned at " in said or " is free to move again" in said
        return (f"✓ {said}\n\n{view(home)}" if done and "already" not in said
                else f"{said[0].upper()}{said[1:]}. Nothing changed.")
    _verb, d, value = cmd
    cur = load(home)["dials"][d]
    target = cur + _STEPS[value] if value in _STEPS else int(value)       # _POSITION_RE: a whole number
    if not -LIMIT <= target <= LIMIT:
        return f"{d} is already at its end ({cur:+d}). Nothing changed."
    _state, said = set_dial(home, d, target, why="the owner's \"character\" command", now=now)
    if "→" in said or HOME_NOW in said:
        return f"✓ {said}\n\n{view(home)}"
    return f"{said[0].upper()}{said[1:]}. Nothing changed."
