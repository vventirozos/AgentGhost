"""§4VE: what the owner's message is DOING — asking advice, giving an instruction, asking a question, confiding,
venting, joking around, correcting the reply, thanking — whether it is urgent, and what that does: how the reply is
pitched, a small mood event, a message put before the correction judge, the day record's counts. Pure: no agent code,
no file, no network; the reading (``reading.as_answer``, one short call to the model since §5CC) arrives as a dict.

Until 2027-01-01 three small classifiers made the reading and every effect needed a second witness from the words
(hurry words, unsure words, a laugh, sarcasm patterns). The model reads those itself, in any language, so the word
rules are gone; do not add them back — correct the prompt (``reading.PROMPT``) and measure it instead.

Switches (all read from the environment at each call):

* ``GHOST_INTENT`` = ``0`` | ``journal`` (the default) | ``1``. ``0``: the intent is dropped from the answer.
  ``journal``: journalled and logged, and it moves NOTHING — what it would have done is written next to the reading.
  ``1``: the effects run, each with its own switch below.
* ``GHOST_INTENT_REGISTER``, ``GHOST_INTENT_MOOD``, ``GHOST_INTENT_JUDGE``, ``GHOST_INTENT_CHARACTER`` default on;
  ``GHOST_INTENT_MEMBERS`` defaults OFF (a member's words are not read until the operator says so). Effective only with
  ``GHOST_INTENT=1`` (``acts``); ``would`` says what they would do in journal.

The register's clauses:

* urgent — the person presses for speed.
* patient — advice or a question from somebody confused or worried.
* acknowledge — confiding or venting with something unhappy behind it; or the owner's OWN bad news, whatever the intent
  except one answered as such (``ANSWERED_AS_SUCH``), in a message that is not amused ("lol I totally embarrassed
  myself" is humour, not bad news).
* joke — banter, not under an unhappy tone, and the owner's humour dial above −1.
* brief — an instruction, no distress, no text asked for; never beside another clause. It is about the agent's own
  remarks: a text or a detail that was asked for keeps its length (§5BH).

COMBINING (``register``, ``_admits``): "brief" is never said beside another clause; and "acknowledge it before anything
else" is never said beside "answer first, then anything else" — one reply cannot do both first, and the owner asked for
speed, so "answer first" wins.

The reading every function takes is a dict with any of the keys ``label`` (the tone), ``emotions``, ``intent``
({label: score}, labels of ``LABELS``) and ``urgent`` (a score). A missing or malformed key is no reading.

``register(reading, *, audience, humour=None, text="")``:

* ``audience``: who reads the reply — ``"owner"``, ``"others"`` (a member) or ``"public"`` (the agent's
  ``_mood_audience()``); anything else gives no line.
* ``humour``: for the owner, the character's humour dial (−2..2) when the character is heard; ``None`` when it is not.
  The light-joke clause is not offered to the owner at −1 or lower; for members and public the dial is ignored.
* ``text``: the words of the message (only to see whether a text or a length was asked for).

Returns ``(key, line)``: ``key`` names the clauses ("urgent+patient", "" for none); ``line`` ends in a blank line, or is
"" for none. The line never carries a number, the mood or anything about the owner."""
from __future__ import annotations

import math
import os
import re
from typing import Dict, Optional, Tuple

from . import mood as M

#: every intent a reading may carry ("reply": telling something or answering in conversation — ``reading``'s "chat")
LABELS = ("instruction", "question", "advice", "greeting", "reply", "thanks", "correcting", "banter", "confiding",
          "venting")
#: a label (and the urgency) counts from here. The model names one word, kept as 1.0
TAKEN_MIN = 0.5
#: how long the reply waits for the reading before its first state block (the request path, which bounds it by
#: ``sentiment.READING_WAIT_S``). Measured 2026-12-31 on 582 messages: half in 0.3 s, nine of ten in 0.5 s;
#: beside another call on the same server nine of ten in 1.3 s
REGISTER_WAIT_S = 1.5

#: the mood events (operator decision 5: banter through the tone path and its caps, no cap raised). Advice is
#: the SMALLEST: asking for an opinion is hardly a feeling
EV_ASKED = (+0.02, +0.005)
EV_CONFIDED = (+0.05, +0.0125)
EV_BANTER = (+0.03, +0.03)
EV_VENTING = (-0.05, -0.0125)
CAUSE_ASKED = "the owner asked for my opinion"
CAUSE_CONFIDED = "the owner confided in me"
CAUSE_BANTER = "the owner was joking around"
CAUSE_VENTED = "the owner vented"
#: the intent's events are TONES (kind ``mood.KIND_SENTIMENT``: the ledger's one tone slot, the private shares
#: members never hear) — their cause sentence is what tells them from the sentiment's own on the events log
EVENT_CAUSES = frozenset((CAUSE_ASKED, CAUSE_CONFIDED, CAUSE_BANTER, CAUSE_VENTED))
#: the 💗 line's short form of each cause (``sentiment.rating_line``: "mood nudged up +0.02 (asked for my
#: opinion)"). Every cause of EVENT_CAUSES has one (a test enumerates them)
CAUSE_SHORT = {CAUSE_ASKED: "asked for my opinion", CAUSE_CONFIDED: "confided in me",
               CAUSE_BANTER: "joking around", CAUSE_VENTED: "vented"}

ENV = "GHOST_INTENT"
MODE_OFF, MODE_JOURNAL, MODE_ON = "0", "journal", "1"
EFFECTS = ("register", "mood", "judge", "character", "members")
_DEFAULT_ON = {"register": True, "mood": True, "judge": True, "character": True, "members": False}

#: why no mood event (the ``why`` of ``mood_event``)
WHY_NO_READING = "no intent reading"
WHY_NO_EFFECT = "this intent moves nothing"
#: an intent that is a tone, read under a tone of the other sign ("haha, useless again")
WHY_TONE_AGAINST = "the message's tone says otherwise"

#: what each label does to the mood (None: nothing). Every label of LABELS has an entry (a test enumerates it)
MOOD_OUTCOMES: Dict[str, Optional[str]] = {
    "advice": CAUSE_ASKED, "confiding": CAUSE_CONFIDED, "banter": CAUSE_BANTER, "venting": CAUSE_VENTED,
    "instruction": None, "question": None, "correcting": None, "thanks": None, "greeting": None, "reply": None}
_EVENTS = {CAUSE_ASKED: EV_ASKED, CAUSE_CONFIDED: EV_CONFIDED, CAUSE_BANTER: EV_BANTER, CAUSE_VENTED: EV_VENTING}
#: the tone under which an intent that is itself a tone is not believed
_AGAINST = {"banter": "negative", "venting": "positive"}

#: the register's clauses, in the order they are said
REG_URGENT, REG_PATIENT, REG_ACKNOWLEDGE, REG_JOKE, REG_BRIEF = "urgent", "patient", "acknowledge", "joke", "brief"
CLAUSES = {
    REG_URGENT: "answer first, then anything else",
    REG_PATIENT: "be patient and explain your reasoning, unless a short answer was asked for",
    REG_ACKNOWLEDGE: "acknowledge it before anything else",
    REG_JOKE: "a light joke is welcome",
    # §5BH: "keep the prose brief" was said to "write a detailed report" too. Lists of such requests always miss some:
    # the clause itself leaves what was asked for its length
    REG_BRIEF: "keep your own remarks brief; a text or a detail that was asked for gets its full length",
}
#: what each label may add to the register (None: nothing); every label has an entry (a test enumerates it)
REGISTER_OUTCOMES: Dict[str, Optional[str]] = {
    "advice": REG_PATIENT, "instruction": REG_BRIEF, "confiding": REG_ACKNOWLEDGE, "venting": REG_ACKNOWLEDGE,
    "banter": REG_JOKE, "question": REG_PATIENT, "correcting": None, "thanks": None, "greeting": None,
    "reply": None}
#: the labels whose message is answered AS SUCH — a task, a factual question, a correction — and never gets
#: "acknowledge it" from the owner's own bad news alone (``_own_bad_news``)
ANSWERED_AS_SUCH = frozenset(("instruction", "question", "correcting"))
REGISTER_HEAD = "HOW TO PITCH THIS REPLY (read from the message you are answering): "
REGISTER_TAIL = (". A MANNER or MOOD line above comes first. This changes how you pitch the reply only: the same "
                 "facts, checks, tool use and every point the answer needs.")
AUDIENCES = ("owner", "others", "public")
#: at or below this humour dial the owner is not offered the joke clause
HUMOUR_NO_JOKE = -1

_UNSURE_EMOTIONS = frozenset(("confusion", "nervousness"))
#: the owner's OWN bad news: the unhappy emotions that are not aimed at the assistant
_OWN_BAD_NEWS = M.SENTIMENT_UNHAPPY - M.SENTIMENT_COLD


def _env_on(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "off", "false", "no")


def mode() -> str:
    """``"0"``, ``"journal"`` or ``"1"`` from ``GHOST_INTENT``. Anything unreadable is ``journal`` (the safe
    default: it reads and moves nothing)."""
    v = str(os.environ.get(ENV, MODE_JOURNAL) or "").strip().lower()
    if v in ("0", "off", "false", "no"):
        return MODE_OFF
    if v in ("1", "on", "true", "yes"):
        return MODE_ON
    return MODE_JOURNAL


def would(effect: str) -> bool:
    """Would ``effect`` run once the mode is ``1`` — read (mode not ``0``) and its own switch on? What journal
    mode writes down. Unknown effect: False."""
    if effect not in EFFECTS or mode() == MODE_OFF:
        return False
    return _env_on(f"{ENV}_{effect.upper()}", _DEFAULT_ON[effect])


def acts(effect: str) -> bool:
    """Does ``effect`` ("register" | "mood" | "judge" | "character" | "members") run now? Only with
    ``GHOST_INTENT=1`` and its own switch on. Unknown effect: False."""
    return mode() == MODE_ON and would(effect)


def _prob(v) -> Optional[float]:
    """A probability: a real number (not a bool, not a string) in [0, 1]; None otherwise. Never raises."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        v = float(v)
    except (OverflowError, ValueError):          # 10**400
        return None
    if not math.isfinite(v) or not 0.0 <= v <= 1.0:
        return None
    return v


def _parse_intent(raw) -> Optional[Dict[str, float]]:
    """A non-empty dict of ``LABELS`` → probability, rounded; None when any key or value is not one."""
    if not isinstance(raw, dict) or not raw:
        return None
    if not all(isinstance(k, str) and k in LABELS for k in raw):
        return None
    vals = {k: _prob(v) for k, v in raw.items()}
    if any(v is None for v in vals.values()):
        return None
    return {k: round(v, 4) for k, v in vals.items()}


def parse(body) -> Optional[dict]:
    """The intent part of an answer or a journal row: ``{"intent": {label: p}, "urgent": p}``, each key present only
    when its field is good. None when neither is there. Never raises."""
    if not isinstance(body, dict):
        return None
    out: dict = {}
    got = _intent_of(body)
    if got is not None:
        out["intent"] = got
    u = _prob(body.get("urgent"))
    if u is not None:
        out["urgent"] = round(u, 4)
    return out or None


def _intent_of(reading) -> Optional[Dict[str, float]]:
    """The reading's intent, validated as ``parse`` does (a reading may come from anywhere)."""
    if not isinstance(reading, dict):
        return None
    try:
        return _parse_intent(reading.get("intent"))
    except Exception:  # noqa: BLE001
        return None


def top(reading) -> str:
    """What the message is doing: the reading's label (the highest one, at ``TAKEN_MIN`` or more), or ""."""
    got = _intent_of(reading)
    if not got:
        return ""
    lab = max(got, key=got.get)
    return lab if got[lab] >= TAKEN_MIN else ""


def urgent(reading) -> bool:
    """Does the owner press for speed?"""
    u = _prob(reading.get("urgent")) if isinstance(reading, dict) else None
    return u is not None and u >= TAKEN_MIN


def _felt(reading, names) -> bool:
    emo = reading.get("emotions") if isinstance(reading, dict) else None
    if not isinstance(emo, dict):
        return False
    return any(k in names and _prob(v) is not None and v >= M.SENTIMENT_EMOTION_MIN for k, v in emo.items())


def may_correct(reading) -> bool:
    """§5CC: may this message be a correction of the last reply — is the judge, who reads that reply, worth asking?
    Every message that was read, except plain thanks and greetings. (The reading sees the message alone and finds a
    third of the corrections; the judge, asked about every message, found 9 of 9, with 5 false ones in 531.)"""
    lab = top(reading)
    return bool(lab) and (lab not in ("thanks", "greeting") or displeased(reading))


def displeased(reading) -> bool:
    """Is the owner displeased with the agent in this message?"""
    return _felt(reading, M.SENTIMENT_COLD)


def second_sign(reading) -> bool:
    """§5CC: does the reading back the judge's yes: displeasure, or a message that reads as a correction by itself?"""
    return top(reading) == "correcting" or displeased(reading)


def _unhappy(reading) -> bool:
    """Something unhappy is felt in the message."""
    return isinstance(reading, dict) and M.sentiment_backing("negative", reading.get("emotions")) is True


def mood_event(reading) -> Tuple[Optional["M.Event"], str]:
    """``(event, "")`` — the mood event the message's intent makes, of kind ``mood.KIND_SENTIMENT`` (a TONE: booked as
    the message's one tone, ``SelfModel.note_owner_sentiment(event=...)``) — or ``(None, why)``. Never raises."""
    lab = top(reading)
    if not lab:
        return None, WHY_NO_READING
    cause = MOOD_OUTCOMES[lab]
    if cause is None:
        return None, WHY_NO_EFFECT
    if reading.get("label") == _AGAINST.get(lab, ""):
        return None, WHY_TONE_AGAINST
    dp, de = _EVENTS[cause]
    return M.Event(dp, de, cause, M.KIND_SENTIMENT), ""


#: §4YI: a message that asks a question anywhere, asks for an explanation, or sets a length — "keep the prose brief"
#: contradicted each of them ("explain why … in 300 words", "Which replica lagged? Use the logs below.")
_WORDS_WANTED = re.compile(
    r"\?(?=[\s\"'”’)\]]|$)|\b(?:explain|describe|compare|elaborate|walk me through|in (?:detail|depth))\b"
    r"|\b\d+(?:\s*[-–]\s*\d+)?[\s-](?:words?|sentences?|paragraphs?|lines?|pages?)\b", re.I)


def _asks_for_words(text: str) -> bool:
    return bool(M._is_question(text) or _WORDS_WANTED.search(text or ""))


def _clause(lab: str, reading, text: str, audience: str, humour) -> str:
    """The register clause of the message's label, or ""."""
    key = REGISTER_OUTCOMES.get(lab)
    if key == REG_PATIENT:
        return key if _felt(reading, _UNSURE_EMOTIONS) else ""
    if key == REG_BRIEF:
        return key if text and not _asks_for_words(text) and not _unhappy(reading) else ""
    if key == REG_ACKNOWLEDGE:
        return key if _unhappy(reading) else ""
    if key == REG_JOKE:
        if reading.get("label") == "negative":
            return ""
        if audience == "owner" and humour is not None:
            # review r2: only a real dial (an int in −2..2, not a bool) is the character; anything else is "the
            # character is not known" — the joke is withheld rather than guessed
            if isinstance(humour, bool) or not isinstance(humour, int) or not HUMOUR_NO_JOKE < humour <= 2:
                return ""
        return key
    return ""


def _own_bad_news(reading) -> bool:
    """The owner's own bad news: a negative tone with an emotion of ``_OWN_BAD_NEWS`` — annoyance at the assistant
    alone is not it — and not amused at it. Register only: the tone already moved the mood."""
    return (isinstance(reading, dict) and reading.get("label") == "negative" and _felt(reading, _OWN_BAD_NEWS)
            and not _felt(reading, ("amusement",)))


def tells_bad_news(reading) -> bool:
    """§5CD: does the message tell of the owner's own trouble or worry — whatever else it asks, and however urgent?
    Not annoyance with the agent: that is no news."""
    return _own_bad_news(reading) and not displeased(reading)


def step_back(reading) -> str:
    """Why a bright mood steps back for the reply to this message: ``mood.BACK_NEWS`` (§5CD), ``mood.BACK_ANNOYED``
    (§5CE: the owner is annoyed with the agent, and not laughing about it), or ""."""
    if tells_bad_news(reading):
        return M.BACK_NEWS
    return M.BACK_ANNOYED if displeased(reading) and not _felt(reading, ("amusement", "joy")) else ""


#: COMBINING (module head): the clauses never said beside each other, as pairs — "brief" beside anything is
#: handled in ``_admits`` itself
NEVER_BESIDE = frozenset((frozenset((REG_URGENT, REG_ACKNOWLEDGE)),))


def _admits(keys, k: str) -> bool:
    """COMBINING, the one rule (module head): may clause ``k`` join ``keys``? Not a repeat; "brief" never beside
    another clause (either way round); never a pair of ``NEVER_BESIDE`` ("answer first" and "acknowledge it
    before anything else": the first one in wins, and the urgent clause is always considered first)."""
    if not k or k in keys:
        return False
    if keys and (k == REG_BRIEF or REG_BRIEF in keys):
        return False
    return not any(frozenset((k, other)) in NEVER_BESIDE for other in keys)


def register(reading, *, audience: str, humour: Optional[int] = None, text: str = "") -> Tuple[str, str]:
    """``(key, line)`` — how to pitch the reply to this message (see the module's head for the arguments), or
    ``("", "")``. Never raises."""
    try:
        if audience not in AUDIENCES or not isinstance(reading, dict):
            return "", ""
        keys = []
        if urgent(reading):
            keys.append(REG_URGENT)
        lab = top(reading)
        k = _clause(lab, reading, text, audience, humour) if lab else ""
        if _admits(keys, k):
            keys.append(k)
        if lab and lab not in ANSWERED_AS_SUCH and _own_bad_news(reading) and _admits(keys, REG_ACKNOWLEDGE):
            keys.append(REG_ACKNOWLEDGE)
        if not keys:
            return "", ""
        said = "; ".join(CLAUSES[k] for k in keys)
        return "+".join(keys), REGISTER_HEAD + said[0].upper() + said[1:] + REGISTER_TAIL + "\n\n"
    except Exception:  # noqa: BLE001
        return "", ""


def event_nudge(cause: str) -> float:
    """The mood step of the intent event with this cause (``EV_*``), 0.0 for any other."""
    return float(_EVENTS.get(cause, (0.0, 0.0))[0])


def line_part(reading) -> str:
    """The 💗 line's intent part, never the words: ``" · intent: advice"``, ``" · intent: instruction, urgent"``. ""
    with no (or a malformed) reading."""
    parts = [x for x in (top(reading), "urgent" if urgent(reading) else "") if x]
    return (" · intent: " + ", ".join(parts)) if parts else ""
