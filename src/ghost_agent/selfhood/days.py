"""The day record (§4UG): what one day was like, as counts — no model call, no words of a message.

Until now nothing kept a day. The mood halves every two hours, its journal is a list of label changes, and
the only thing that looked back further was the Mirror's note about a mood that lasted three days of seven
(which counted a mood the owner's thumb had made as the agent's own: a journal row carries the kind of the
event that crossed a boundary, not of the events that built the mood). The day record is the layer between
the mood (hours) and the character (weeks): one row per mood day (``mood.mood_day`` — it ends at 04:00),
written once the day is over, from the two files the mood already keeps:

* ``mood.events.jsonl`` — every event that moved or tried to move the pair, with its kind and size. Counted
  BY KIND, so what the agent's own work did and what the owner did stay apart;
* ``mood.history.jsonl`` — the label changes, for how long each mood was held (the arc) and the day's peak;
* ``sentiment.jsonl`` (§4XN) — how each of the owner's messages SOUNDED, as counts: ``said_read`` /
  ``said_upbeat`` / ``said_unhappy`` (``owner_said``; what the warmth dial reads since rule 4);
* ``sentiment.jsonl`` (§4UH-warmth) — the emotion labels of the owner's rated messages, counted as messages
  that sounded warm (gratitude, admiration, approval…) and messages that sounded annoyed (annoyance, anger,
  disapproval…): ``msgs_rated`` / ``msgs_warm`` / ``msgs_cold`` / ``msgs_thanks``. Counts only — never a word of a message.
  §4VE: the same journal's INTENT readings (what a message was doing — advice, banter, confiding, thanks…), on a
  day that has one: ``intent_rated``, ``intent`` {label: n}, ``urgent`` and the ``talk_*`` counts the character
  reads (``owner_intents``). Written whenever a reading exists, whatever the intent switches say, so the
  character's norm on its new scales is there the day they are switched on; a day without one has no such key.

A row holds numbers, labels, manner names and the events' own cause sentences (the system's words: "2 tool
calls failed (of 5) in this turn"). It never holds a message, a task name or a subject, so it can be shown
to the character's rules and, later, to a model without carrying the owner's work along.

Storage: ``$GHOST_HOME/system/selfhood/days.jsonl``, one row per day, appended by ``close_days`` from the idle
window (which also, once, gives older rows the ``said_*`` counts: ``fill_said``). Reading never writes.
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import mood as M
from .schema import read_jsonl_rows

logger = logging.getLogger("GhostSelfhood")

DAYS_FILENAME = "days.jsonl"
SELFHOOD_REL = "system/selfhood"
#: how far back ``close_days`` goes for days nobody recorded (the agent was off, or this is the first run)
BACKFILL_DAYS = 14
#: the biggest events kept per day (the owner's own set_mood is not one: it is the owner's word, not an event)
BIGGEST = 3
DAYS_MAX_ROWS = 800
DAYS_KEEP_ROWS = 600

_LOCK = threading.Lock()

#: the manner an owner's manner event names — ``state.set_manner`` writes "the owner set the manner: X, n of 3"
_MANNER_SET_RE = re.compile(r"^the owner set the manner: ([a-z]+), \d of 3$")
#: the label an owner's set_mood left — the event's ``after`` reads "cheerful, 2 of 3" or "neutral"
_AFTER_RE = re.compile(r"^([a-z]+)(?:, (\d) of 3)?$")
#: the parts of a turn's cause sentence (``mood.turn_events`` joins them with "; ")
#: Order matters: the clean-turn sentence may itself say "… went through, 1 of them failed" (review r1: it
#: was counted as trouble twice). The trouble sentence is the one that ends "in this turn".
_OWN_PARTS = (
    ("clean_turns", re.compile(r"^a turn of \d+ tool calls? went through")),
    ("research", re.compile(r"^read \d+ sources in a research turn$")),
    ("tasks_done", re.compile(r"^finished \d+ project tasks?(?: \(in a background job\))?$")),
    ("long_turns", re.compile(r"^a very long turn \(")),
    ("trouble", re.compile(r"(?:failed\b.*|a loop guard stepped in .*|the context ran out of room .*) in this turn$")),
)


def _root(home) -> Optional[Path]:
    return Path(home) / SELFHOOD_REL if home else None


def _moment(ts) -> Optional[datetime.datetime]:
    """``mood.parse_iso_utc`` for a stamp read from a file: None too for one at the edge of the calendar. Review
    round 1 (m3): "0001-01-01T00:00:00+05:00" parses and then cannot be moved to another time zone, and the
    OverflowError stopped the day's close. Years 1971 to 9998 only (the mood day of every one can be taken).
    Never raises."""
    try:
        at = M.parse_iso_utc(ts)
    except OverflowError:
        return None
    return at if at is not None and 1971 <= at.year <= 9998 else None


def _when(row) -> Optional[datetime.datetime]:
    return _moment(str((row or {}).get("at") or ""))


def _own_counts(cause: str) -> Dict[str, int]:
    """What one turn event's cause says happened: each part of the sentence counted once."""
    out: Dict[str, int] = {}
    for part in str(cause or "").split("; "):
        for name, rx in _OWN_PARTS:
            if rx.search(part.strip()):
                out[name] = out.get(name, 0) + 1
                break
    return out


def owner_thumbs(home, day: datetime.date, *, tz=None) -> Tuple[int, int]:
    """(👍, 👎) the owner gave on mood day ``day``, from the label store (``corrections.jsonl``): each
    turn counts once, by the owner's LAST thumb on it, on the day that thumb was given. §4UH review r2: the
    mood journal cannot say this — a thumb sent again, re-booked after the character's lean changed, or
    given at the mood's limit is journalled with whatever size it moved, so its size cannot tell a new
    thumb from the same one. Two limits (review r3): a thumb taken back (web, handheld, Slack) writes no
    row here and so still counts; and a thumb changed on a later day counts on both days (a day record is
    written once)."""
    from .tastes import OWNER_FEEDBACK
    if not home:
        return 0, 0
    last: Dict[str, Tuple[str, str]] = {}
    for r in read_jsonl_rows(Path(home) / "system" / "trajectories" / "corrections.jsonl", what="labels"):
        # review: matched as the mood matches it (`feedback.is_owner_label_source` lowercases)
        if str(r.get("source") or "").strip().lower() in OWNER_FEEDBACK and r.get("outcome") in ("passed", "failed"):
            last[str(r.get("trajectory_id") or "")] = (str(r.get("outcome")), str(r.get("timestamp") or ""))
    up = down = 0
    for outcome, ts in last.values():
        at = _moment(ts)
        if at is None or M.mood_day(at, tz=tz) != day:
            continue
        if outcome == "passed":
            up += 1
        else:
            down += 1
    return up, down


#: held reasons that still say something HAPPENED that day (the owner's hold, the mood at its limit)
#: — the owner's hold, and a tone refused only because sentiment's share was full (a cap on NEW messages, not
#: a repeat: review). Not "already counted for this reply" (a repeat). (The same strings as
#: ``SelfStateThread.HELD_OWNER_HOLD`` / ``HELD_OWNER_LATER`` and ``SelfModel.HELD_SENTIMENT_FULL`` — pinned
#: equal in the tests; literals here so this reader imports neither. An event at the mood's limit is journalled
#: as applied, so it is counted already.) Known: under the owner's hold the reaction ledger is not asked, so a
#: tone on a reply that also has a thumb counts on a held day and not on another — WARMTH_CAP bounds it.
EVIDENCE_HELD = frozenset({"the owner set the mood (held until the day ends)",
                           "the owner set the mood after the message",
                           "sentiment's share of the mood is full"})


def _is_intent_cause(cause: str) -> bool:
    """§4VE: is this a mood event the INTENT reading made (``intent.EVENT_CAUSES``), not the sentiment's tone? §5CC: or
    the judge's "maybe corrected": the message's own tone is counted already."""
    try:
        from .intent import EVENT_CAUSES
    except Exception:  # noqa: BLE001
        return False
    c = str(cause or "").strip()
    return any(c == x or (c.startswith(x) and c[len(x)] in " ,;:.") for x in (*EVENT_CAUSES, M.CAUSE_MAYBE_CORRECTED))


def _count_evidence(rec: Dict[str, object], kind: str, cause: str, dp: float, ev: dict) -> None:
    """What one event says about the day: corrections, praise, tones, the owner's moods and manners, the
    agent's own work. Thumbs are counted from the label store (``owner_thumbs``)."""
    if kind in (M.KIND_THUMB_UP, M.KIND_THUMB_DOWN, M.KIND_THUMB_OFF):
        pass                                        # counted from the label store below (§4UH review r2)
    elif kind == M.KIND_CORRECTION:
        rec["corrections"] = int(rec["corrections"]) + 1
    elif kind == M.KIND_PRAISE:
        rec["praise"] = int(rec["praise"]) + 1
    elif kind == M.KIND_SENTIMENT:
        # §4VE: an intent's mood event is booked as a tone (the same kind, the private shares) but it is not the
        # tone of the owner's words: venting is the owner's own bad news, not coldness toward Ghost, and banter or
        # confiding are counted from the sentiment journal (``owner_intents``) — counted here too they would be
        # counted twice. Told apart by its cause sentence (the ledger may add to its end: matched at the start)
        if _is_intent_cause(cause):
            return
        if dp:
            rec["tone_up" if dp > 0 else "tone_down"] = int(rec["tone_up" if dp > 0 else "tone_down"]) + 1
    elif kind == M.KIND_OWNER:
        m = _AFTER_RE.match(str(ev.get("after") or ""))
        # "neutral" is the owner taking the mood OFF, not a mood the owner asked for
        if m and m.group(1) in M.LABELS and m.group(1) not in rec["owner_moods"]:
            rec["owner_moods"].append(m.group(1))
    elif kind == M.KIND_MANNER:
        m = _MANNER_SET_RE.match(cause)
        if m and m.group(1) in M.MANNERS and m.group(1) not in rec["manners"]:
            rec["manners"].append(m.group(1))
    elif kind == M.KIND_TURN:
        for name, n in _own_counts(cause).items():
            rec["own"][name] = int(rec["own"].get(name, 0)) + n


#: the classifiers' rows (no ``reader``) whose tone the word rules of their time did not believe
_OLD_DOUBTS = ("upbeat words about trouble (it may be sarcasm)", "the wording of a task, not a feeling")


def _old_doubt(r) -> bool:
    """A row of before §5CC that was held as sarcasm or as the wording of a task: no count reads its tone."""
    return "reader" not in r and (r.get("held") in _OLD_DOUBTS or r.get("intent_held") in _OLD_DOUBTS)


def _feels_warm(label) -> bool:
    """May a warm emotion make this message warm? Not under a negative tone: the unhappy side is then the message's own
    (thanks still count there: "I'm so sad but thank you for staying with me")."""
    return label != "negative"


def owner_tones(home, day: datetime.date, *, tz=None) -> Tuple[int, int, int, int]:
    """(rated, warm, cold, thanks): the owner's messages of mood day ``day`` that the emotion model read, how many
    of them sounded warm / annoyed (a label of ``sentiment.WARM_EMOTIONS`` / ``COLD_EMOTIONS`` at
    ``EMOTION_COUNT_MIN`` or more; a message can be both), and how many of the warm ones were thanks (gratitude) —
    so the thanks said in words the reading missed can be told from the ones it found. Rows without emotions are not
    counted. Reads the rotated journal (``.1``) too. (0, 0, 0, 0) when unreadable."""
    from .sentiment import COLD_EMOTIONS, EMOTION_COUNT_MIN, JOURNAL_FILENAME, WARM_EMOTIONS
    if not home:
        return 0, 0, 0, 0
    path = Path(home) / SELFHOOD_REL / JOURNAL_FILENAME
    rows = (read_jsonl_rows(path.with_name(path.name + ".1"), what="sentiment journal")
            + read_jsonl_rows(path, what="sentiment journal"))
    rated = warm = cold = thanks = 0
    for r in rows:
        emo = r.get("emotions")
        if not isinstance(emo, dict) or _old_doubt(r):
            continue
        at = _moment(str(r.get("ts") or ""))
        if at is None or M.mood_day(at, tz=tz) != day:
            continue

        def felt(names) -> bool:
            return any(isinstance(emo.get(k), (int, float)) and not isinstance(emo.get(k), bool)
                       and emo[k] >= EMOTION_COUNT_MIN for k in names)
        rated += 1
        cold += 1 if felt(COLD_EMOTIONS) else 0
        grateful = felt(("gratitude",))
        if grateful or (_feels_warm(r.get("label")) and felt(WARM_EMOTIONS)):
            warm += 1
            thanks += 1 if grateful else 0
    return rated, warm, cold, thanks


#: §4VE: which intents count toward the day's warm messages and which toward joking; the others count toward nothing
#: (a question, a task, a greeting; the owner's own trouble, which the mood hears; a correction, which the judge
#: books; thanks count by the gratitude). A test lists every intent, so a new one needs a decision here. No dial
#: reads the jokes since §4VU; they are shown in the day's line.
TALK_WARM_INTENTS = ("confiding",)
TALK_BANTER_INTENTS = ("banter",)
#: §4VE review: the version of the counting rules behind the ``talk_*`` counts, written into every record that has
#: them (``talk_version``) and part of the character's scale name — so days counted under different rules never
#: share a norm. BUMP IT whenever what ``owner_intents`` counts changes (these rules, the constants above, what
#: ``intent.top`` / ``mood_event`` or ``mood.has_praise`` decide). A test pins the counts of a fixed table of rows to
#: this number. 1, 2 = the classifiers' scores behind word rules (2026-11-21); 3 = §5CC: the model's reading as it is
TALK_COUNT_VERSION = 3
#: the tone labels of a message that was read
_READABLE = ("positive", "negative", "neutral")


def owner_intents(home, day: datetime.date, *, tz=None) -> Optional[Dict[str, object]]:
    """§4VE: the intent readings of the owner's messages of mood day ``day`` (``sentiment.jsonl`` and its
    rotated ``.1``, the same day boundaries as ``owner_tones``) — or None when no message of that day carries an
    intent or urgency reading (the record then gets no intent key at all). Counts only, never a word.

    Written whenever a reading exists, whatever the switches say: rows the journal mode wrote before the owner
    set ``GHOST_INTENT=0`` still give their day these keys (the readings were made; the character reads them only
    while ``intent.acts("character")`` — review r2, MINOR 4: kept on purpose, a test pins it).

    * ``intent_rated`` / ``talk_read`` — messages with an intent reading;
    * ``intent`` {label: n} — each message under its label (``intent.top``), every label listed;
    * ``urgent`` — messages whose urgency reading ``intent.urgent`` accepts (with or without an intent);
    * ``talk_readable`` — the day's messages with a tone label;
    * ``talk_emotions`` — of ``talk_read``, the ones whose emotions were read too;
    * ``talk_warm`` — of ``talk_read``, each message ONCE when it was thanks or praise (gratitude felt, or the praise
      check on the words, ``mood.has_praise``), confided in the agent, or carried a warm emotion (``_feels_warm``);
    * ``talk_thanks`` — of the warm ones, those that were thanks or praise;
    * ``talk_cold`` — of ``talk_read``, the messages annoyed with the agent (a cold emotion);
    * ``talk_banter`` — of ``talk_read``, the messages that were joking around;
    * ``talk_version`` — ``TALK_COUNT_VERSION``.

    Never raises: an unreadable journal or a damaged row counts as no reading."""
    try:
        from . import intent as I
        from .sentiment import COLD_EMOTIONS, EMOTION_COUNT_MIN, JOURNAL_FILENAME, WARM_EMOTIONS
    except Exception:  # noqa: BLE001 — no intent module: no intent reading
        return None
    if not home:
        return None
    try:
        path = Path(home) / SELFHOOD_REL / JOURNAL_FILENAME
        rows = (read_jsonl_rows(path.with_name(path.name + ".1"), what="sentiment journal")
                + read_jsonl_rows(path, what="sentiment journal"))
        counts = {lab: 0 for lab in I.LABELS}
        out = {"intent_rated": 0, "urgent": 0, "talk_readable": 0, "talk_read": 0, "talk_emotions": 0, "talk_warm": 0,
               "talk_thanks": 0, "talk_cold": 0, "talk_banter": 0}
        seen = False
        for r in rows:
            if not isinstance(r, dict) or _old_doubt(r):
                continue
            at = _moment(str(r.get("ts") or ""))
            if at is None or M.mood_day(at, tz=tz) != day:
                continue
            if r.get("label") in _READABLE:
                out["talk_readable"] += 1
            if "intent" not in r and "urgent" not in r:
                continue
            # the journal is trusted for nothing: the reading is re-checked
            got = I.parse({"intent": r.get("intent"), "urgent": r.get("urgent")}) or {}
            if not got:
                continue
            seen = True
            emo = r.get("emotions") if isinstance(r.get("emotions"), dict) else None
            reading = {"label": r.get("label"), **({"emotions": emo} if emo is not None else {}), **got}
            if "urgent" in got and I.urgent(reading):
                out["urgent"] += 1
            if "intent" not in got:
                continue
            out["intent_rated"] += 1
            out["talk_read"] += 1
            lab = I.top(reading)
            if lab in counts:
                counts[lab] += 1
            out["talk_emotions"] += 1 if emo is not None else 0

            def felt(names) -> bool:
                return emo is not None and any(
                    isinstance(emo.get(k), (int, float)) and not isinstance(emo.get(k), bool)
                    and emo[k] >= EMOTION_COUNT_MIN for k in names)
            out["talk_cold"] += 1 if felt(COLD_EMOTIONS) else 0
            cause = getattr(I.mood_event(reading)[0], "cause", "")
            thanks = felt(("gratitude",)) or M.has_praise(str(r.get("text") or ""))
            if thanks or cause == I.CAUSE_CONFIDED or (_feels_warm(r.get("label")) and felt(WARM_EMOTIONS)):
                out["talk_warm"] += 1
                out["talk_thanks"] += 1 if thanks else 0
            out["talk_banter"] += 1 if cause == I.CAUSE_BANTER else 0
        if not seen:
            return None
        out["intent"] = counts
        out["talk_version"] = TALK_COUNT_VERSION
        return out
    except Exception as e:  # noqa: BLE001
        logger.debug("day records: intent readings not counted (%s)", type(e).__name__)
        return None


#: §4XN: the version of the counting rules behind the ``said_*`` counts (``owner_said``), written into every record
#: that has them (``said_version``) and part of the name of warmth's scale (``character.signal_scales``), so days
#: counted under different rules never share a usual. BUMP IT whenever what ``owner_said`` counts changes: these
#: rules, ``_feels_warm``, ``mood.has_praise``, the emotion sides and their cut in ``sentiment`` / ``mood``.
#: 1 = shipped 2026-12-12. §5CC left it at 2 on purpose: a raise counts the old days again from the journal, and the
#: rows of the old classifiers need the doubt rules that went with them. On the same 582 messages the two readers give
#: 19 % and 15 % warm, less than half of the 10 points that move the dial
SAID_COUNT_VERSION = 2


def _said_row(r) -> Optional[Tuple[bool, bool]]:
    """§4XN: how ONE journal row sounded, as (upbeat, unhappy) — None for a row without a tone label. Pure.

    * UNHAPPY — annoyed with the agent (``sentiment.COLD_EMOTIONS``), or a negative tone that is not the owner's own
      bad news (an unhappy emotion without annoyance is the owner telling of trouble, not how they are with the agent);
    * UPBEAT — a positive tone, a warm emotion (``_feels_warm``), or thanks.

    A message can be both (thanks beside annoyance): it then counts on both sides and nets to nothing."""
    from .sentiment import COLD_EMOTIONS, EMOTION_COUNT_MIN, WARM_EMOTIONS
    if not isinstance(r, dict) or r.get("label") not in _READABLE or _old_doubt(r):
        return None
    emo = r.get("emotions") if isinstance(r.get("emotions"), dict) else None
    label = r.get("label")

    def felt(names) -> bool:
        return emo is not None and any(isinstance(emo.get(k), (int, float)) and not isinstance(emo.get(k), bool)
                                       and emo[k] >= EMOTION_COUNT_MIN for k in names)
    unhappy = felt(COLD_EMOTIONS) or (label == "negative" and not felt(M.SENTIMENT_UNHAPPY))
    upbeat = (label == "positive" or (_feels_warm(label) and felt(WARM_EMOTIONS)) or felt(("gratitude",))
              or M.has_praise(r.get("text")))
    return bool(upbeat), bool(unhappy)


def owner_said(home, day: datetime.date, *, tz=None, rows: Optional[List[dict]] = None) -> Dict[str, int]:
    """§4XN: how the owner's messages of mood day ``day`` SOUNDED, as counts — what the warmth dial reads
    (measured 2026-12-12 on 21 real days: the share of warm messages it read before was 0 on most days and could
    not move it; the tone of the messages is non-zero on 17 days of 19).

    * ``said_read`` — the messages that were read (a tone label of positive, negative or neutral). A day
      without the reading has none: it is UNREAD, never cold;
    * ``said_upbeat`` / ``said_unhappy`` — of those, how many sounded each way (``_said_row``);
    * ``said_version`` — ``SAID_COUNT_VERSION``.

    Reads ``sentiment.jsonl`` and its rotated ``.1`` (``rows``: the journal already read). Counts only, never a
    word. Never raises: an unreadable journal is a day with nothing read."""
    out = {"said_read": 0, "said_upbeat": 0, "said_unhappy": 0, "said_version": SAID_COUNT_VERSION}
    try:
        for r in (_sentiment_rows(home) if rows is None else rows):
            at = _moment(str(r.get("ts") or "")) if isinstance(r, dict) else None
            if at is None or M.mood_day(at, tz=tz) != day:
                continue
            got = _said_row(r)
            if got is None:
                continue
            out["said_read"] += 1
            out["said_upbeat"] += 1 if got[0] else 0
            out["said_unhappy"] += 1 if got[1] else 0
    except Exception as e:  # noqa: BLE001
        logger.debug("day records: the messages' tone not counted (%s)", type(e).__name__)
        return {"said_read": 0, "said_upbeat": 0, "said_unhappy": 0, "said_version": SAID_COUNT_VERSION}
    return out


def _sentiment_rows(home) -> List[dict]:
    """The sentiment journal, its rotated file first ([] without a home)."""
    from .sentiment import JOURNAL_FILENAME
    if not home:
        return []
    path = Path(home) / SELFHOOD_REL / JOURNAL_FILENAME
    return (read_jsonl_rows(path.with_name(path.name + ".1"), what="sentiment journal")
            + read_jsonl_rows(path, what="sentiment journal"))


def fill_said(home, *, tz=None, now: Optional[datetime.datetime] = None) -> List[str]:
    """§4XN: give the days recorded BEFORE the ``said_*`` counts existed those counts, from the sentiment journal
    while it still holds them — so warmth has a usual on its new scale the day the rule changes, and the replay
    of the character's path (``character.replay``) reads the days it reads. A record is filled when it has no
    ``said_version`` and its day is AFTER the journal's first day (that first day may be cut by a rotation; a day
    before it cannot be counted and stays as it was: warmth reads its older scale there). Every other key of a
    record is left as it was; the file is rewritten once, atomically, and a second call finds nothing to do.
    The dates filled. The caller holds ``_LOCK``. Never raises."""
    root = _root(home)
    if root is None:
        return []
    try:
        path = root / DAYS_FILENAME
        recs = read_jsonl_rows(path, what="day records")
        # … and the ones counted under an older version of the rules (review round 1: version 2), once
        want = [r for r in recs if isinstance(r, dict) and _date_of(r.get("date")) is not None
                and not (_is_int(r.get("said_version")) and r.get("said_version") == SAID_COUNT_VERSION)]
        if not want:
            return []
        rows = _sentiment_rows(home)
        first = next((M.mood_day(at, tz=tz) for at in (_moment(str(r.get("ts") or ""))
                                                      for r in rows if isinstance(r, dict)) if at is not None), None)
        if first is None:
            return []
        stamp = (now or datetime.datetime.now(datetime.timezone.utc)).astimezone(
            datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        filled = []
        before = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
        for r in want:
            day = _date_of(r.get("date"))
            if day <= first:
                continue
            r.update(owner_said(home, day, tz=tz, rows=rows))
            r["said_filled_at"] = stamp
            filled.append(day.isoformat())
        if filled:
            # review round 1: the records as they were, kept once per count version beside the file, and both
            # files on the disk before the rename (the replay of the character keeps its old log the same way)
            keep = path.with_name(f"{path.name}.before-said{SAID_COUNT_VERSION}")
            if not keep.exists():
                _write_synced(keep, before)
            tmp = path.with_name(path.name + ".tmp")
            _write_synced(tmp, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
            tmp.replace(path)
        return sorted(set(filled))
    except Exception as e:  # noqa: BLE001 — the idle window never breaks on a diary
        logger.warning("day records: the messages' tone not filled in (%s: %s)", type(e).__name__, e)
        return []


def _write_synced(path: Path, text: str) -> None:
    """``text`` at ``path``, flushed to the disk before it returns."""
    import os
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _date_of(value) -> Optional[datetime.date]:
    try:
        s = str(value or "")
        d = datetime.date.fromisoformat(s)
        return d if d.isoformat() == s else None
    except (TypeError, ValueError):
        return None


def build_day(home, day: datetime.date, *, tz=None, now: Optional[datetime.datetime] = None) -> Dict[str, object]:
    """The record of mood day ``day``, computed from the mood's two journals. Pure reading; never raises
    past an unreadable file (an absent journal is an empty day)."""
    root = _root(home)
    events = read_jsonl_rows(root / "mood.events.jsonl", what="mood events") if root else []
    history = read_jsonl_rows(root / "mood.history.jsonl", what="mood journal") if root else []
    rec: Dict[str, object] = {
        "date": day.isoformat(), "events": 0, "held": 0, "by_kind": {},
        "thumbs_up": 0, "thumbs_down": 0, "corrections": 0, "praise": 0, "tone_up": 0, "tone_down": 0,
        "msgs_rated": 0, "msgs_warm": 0, "msgs_cold": 0, "msgs_thanks": 0,
        "owner_moods": [], "manners": [],
        "own": {"trouble": 0, "clean_turns": 0, "research": 0, "tasks_done": 0, "long_turns": 0},
        "arc": {}, "peak": None, "biggest": [], "shades": {},
    }
    by_kind: Dict[str, Dict[str, float]] = {}
    candidates = []
    for ev in events:
        at = _when(ev)
        if at is None or M.mood_day(at, tz=tz) != day:
            continue
        kind = str(ev.get("kind") or "")
        held = ev.get("held")
        try:
            dp, de = float(ev.get("dp") or 0.0), float(ev.get("de") or 0.0)
        except (TypeError, ValueError):
            dp = de = 0.0
        cause = str(ev.get("cause") or "")
        # §4UW: ``dp``/``de`` are the event's SIZE; ``moved`` (when the row has it) is what the pair moved by —
        # a tone fitted to its cap, the ±1 limit, a reaction that replaced another. The day's sums and its biggest events are about what
        # moved; what the event says about the day (``_count_evidence``) reads its size
        mp, me = dp, de
        mv = ev.get("moved")
        if (isinstance(mv, (list, tuple)) and len(mv) == 2
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in mv)):
            mp, me = float(mv[0]), float(mv[1])
        if held:
            rec["held"] = int(rec["held"]) + 1          # it happened, it did not move the mood
            # §4UH-e2e review (MAJOR): a day the owner set the mood held every event until 04:00, and the
            # record skipped them — that day's corrections, tones and turns were lost to the character (a day
            # of corrections could pull the dials UP). What the owner's hold or the mood's limit refused still
            # HAPPENED: it is evidence about the day. What was refused as a repeat (already counted) is not
            # counted twice.
            if str(held) not in EVIDENCE_HELD:
                continue
            _count_evidence(rec, kind, cause, dp, ev)
            continue
        rec["events"] = int(rec["events"]) + 1
        slot = by_kind.setdefault(kind, {"n": 0, "dp": 0.0, "de": 0.0})
        slot["n"] += 1
        slot["dp"] = round(slot["dp"] + mp, 4)
        slot["de"] = round(slot["de"] + me, 4)
        _count_evidence(rec, kind, cause, dp, ev)
        if kind not in (M.KIND_OWNER, M.KIND_MANNER):
            candidates.append((abs(mp) + abs(me), {"at": str(ev.get("at") or ""), "kind": kind,
                                                   "dp": round(mp, 4), "de": round(me, 4), "cause": cause[:160]}))
    rec["by_kind"] = by_kind
    rec["thumbs_up"], rec["thumbs_down"] = owner_thumbs(home, day, tz=tz)
    rec["msgs_rated"], rec["msgs_warm"], rec["msgs_cold"], rec["msgs_thanks"] = owner_tones(home, day, tz=tz)
    rec.update(owner_said(home, day, tz=tz))            # §4XN: how the messages sounded (what warmth reads)
    # §4VE: only on a day with an intent reading — a record without one is exactly what it was before
    talk = owner_intents(home, day, tz=tz)
    if talk:
        rec.update(talk)
    candidates.sort(key=lambda c: -c[0])
    rec["biggest"] = [c[1] for c in candidates[:BIGGEST] if c[0] > 0]
    rec["arc"], rec["peak"] = _arc(history, day, tz, now)
    shades: Dict[str, int] = {}
    for row in (read_jsonl_rows(root / "shades.jsonl", what="shades") if root else []):
        at = _when(row)
        if at is not None and M.mood_day(at, tz=tz) == day and row.get("shade"):
            shades[str(row["shade"])] = shades.get(str(row["shade"]), 0) + 1
    rec["shades"] = shades
    return rec


def _arc(history: List[dict], day: datetime.date, tz, now: Optional[datetime.datetime] = None):
    """(minutes held per label that day, the day's peak) from the journal's label changes. The label held
    when the day began is the last row before it; the last label runs to the day's end (or to now)."""
    start = M.mood_day_end(day - datetime.timedelta(days=1), tz=tz)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=datetime.timezone.utc)
    end = min(M.mood_day_end(day, tz=tz), now)
    rows = []
    for r in history:
        at = _when(r)
        if at is None or str(r.get("kind") or "") == M.KIND_MANNER:      # a manner row repeats the mood as it stood
            continue
        try:
            level = int(r.get("intensity") or 0)
        except (TypeError, ValueError):
            level = 0
        rows.append((at, str(r.get("label") or M.NEUTRAL), level, str(r.get("kind") or "")))
    rows.sort(key=lambda r: r[0])
    # a day is [start, end): a row stamped exactly 04:00 is the NEW day's, as its event is (review r1)
    label, level, kind0 = M.NEUTRAL, 0, ""
    for at, lab, lev, kind in rows:
        if at >= start:
            break
        label, level, kind0 = lab, lev, kind
    arc: Dict[str, int] = {}
    peak: Optional[Dict[str, object]] = None
    peak_level = 0
    cursor, kind_now = start, kind0
    for at, lab, lev, kind in [r for r in rows if start <= r[0] < end] + [(end, "", 0, "")]:
        seconds = max(0.0, (at - cursor).total_seconds())
        if seconds > 0 and label != M.NEUTRAL and level > 0:
            if seconds >= 60:
                arc[label] = arc.get(label, 0) + int(seconds // 60)
            # the peak is the strongest mood HELD that day — the one carried in from the day before
            # included, a label replaced the instant it was written not; the boredom of a long quiet is
            # in the arc, never the peak (it is read over a neutral mood)
            if seconds >= 60 and kind_now != M.KIND_QUIET and level > peak_level:
                peak_level = level
                peak = {"label": label, "intensity": level, "at": cursor.isoformat().replace("+00:00", "Z")}
        cursor, label, level, kind_now = at, lab, lev, kind
    return arc, peak


def load_days(home, *, limit: int = 0) -> List[Dict[str, object]]:
    """The recorded days, oldest first by date (the newest ``limit`` when given); a date recorded twice
    counts once, its first row (§4UH: rows seeded at deploy were written before ones already there).
    [] when there are none."""
    root = _root(home)
    if root is None:
        return []
    seen, rows = set(), []
    for r in read_jsonl_rows(root / DAYS_FILENAME, what="day records"):
        d = str(r.get("date") or "")
        if d and d not in seen:
            seen.add(d)
            rows.append(r)
    rows.sort(key=lambda r: str(r.get("date")))
    return rows[-limit:] if limit else rows


def close_days(home, *, now: Optional[datetime.datetime] = None, tz=None) -> List[str]:
    """Write the record of every mood day that is OVER and not yet recorded (at most ``BACKFILL_DAYS``
    back, and never a day before the mood's journals begin). The dates written, oldest first. Idempotent:
    a recorded day is never written again. Never raises."""
    root = _root(home)
    if root is None:
        return []
    try:
        today = M.mood_day(now, tz=tz)
        with _LOCK:
            # §4XN: before anything reads the records — the days recorded before the ``said_*`` counts get them
            fill_said(home, tz=tz, now=now)
            have = {str(r.get("date")) for r in load_days(home)}
            first = _first_journal_day(root, tz)
            if first is None:
                return []
            written = []
            for back in range(BACKFILL_DAYS, 0, -1):
                day = today - datetime.timedelta(days=back)
                if day < first or day.isoformat() in have:
                    continue
                rec = build_day(home, day, tz=tz, now=now)
                rec["written_at"] = (now or datetime.datetime.now(datetime.timezone.utc)).astimezone(
                    datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
                _append(root / DAYS_FILENAME, rec)
                written.append(day.isoformat())
            return written
    except Exception as e:  # noqa: BLE001 — the idle window never breaks on a diary
        logger.warning("day records: not written (%s: %s)", type(e).__name__, e)
        return []


def _first_journal_day(root: Path, tz) -> Optional[datetime.date]:
    """The mood day of the oldest event the journal still holds — nothing before it can be told."""
    for row in read_jsonl_rows(root / "mood.events.jsonl", what="mood events"):
        at = _when(row)
        if at is not None:
            return M.mood_day(at, tz=tz)
    return None


def _append(path: Path, row: dict) -> None:
    from ..utils.json_store import open_append
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_append(path) as f:
        f.write(json.dumps(row, ensure_ascii=False))
        f.write("\n")
    rows = read_jsonl_rows(path, what="day records")
    if len(rows) > DAYS_MAX_ROWS:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[-DAYS_KEEP_ROWS:]),
                       encoding="utf-8")
        tmp.replace(path)


def day_line(rec: Dict[str, object]) -> str:
    """One line a person can read (operator 11-12: easy to read but informative):
    "2026-11-10 · moods: irritable 40 min, content 3 h · my turns: 1 ran into trouble, 4 went fine · from you:
    2 👍, 1 correction(s), asked for a sarcastic manner · your messages: 6 read for emotion, 2 warm, 1 annoyed"."""
    def _span(minutes: int) -> str:
        return f"{minutes} min" if minutes < 90 else f"{minutes / 60:.1f} h".replace(".0 h", " h")
    arc = rec.get("arc") or {}
    moods = ", ".join(f"{lab} {_span(int(m))}" for lab, m in sorted(arc.items(), key=lambda kv: -int(kv[1]))) \
        or "none recorded"
    if rec.get("shades"):
        moods += " (shades: " + ", ".join(f"{k} ×{v}" if v > 1 else k for k, v in sorted(rec["shades"].items())) + ")"
    own = rec.get("own") or {}
    own_bits = [f"{own[k]} {name}" for k, name in (("trouble", "ran into trouble"), ("clean_turns", "went fine"),
                                                   ("tasks_done", "task(s) done"), ("research", "research"))
                if own.get(k)]
    you = []
    for key, name in (("thumbs_up", "👍"), ("thumbs_down", "👎"), ("corrections", "correction(s)"),
                      ("praise", "thank-you(s)")):
        if rec.get(key):
            you.append(f"{rec[key]} {name}")
    if rec.get("owner_moods"):
        you.append("set my mood to " + "/".join(rec["owner_moods"]))
    if rec.get("manners"):
        you.append("asked for a " + "/".join(rec["manners"]) + " manner")
    # §4UH-warmth: how the owner talked (what warmth reads), counts only
    talk = ""
    if rec.get("msgs_rated"):
        talk = (f" · your messages: {rec['msgs_rated']} read for emotion, "
                f"{rec.get('msgs_warm') or 0} warm, {rec.get('msgs_cold') or 0} annoyed")
    # §4VE: what the messages were doing, briefly (only a day with intent readings has these)
    if isinstance(rec.get("intent_rated"), int) and not isinstance(rec.get("intent_rated"), bool) \
            and rec["intent_rated"] > 0:
        got = rec.get("intent") if isinstance(rec.get("intent"), dict) else {}
        bits = [f"{rec.get('talk_banter') or 0} joking", f"{rec.get('talk_warm') or 0} warm (thanks, praise, confiding or a warm feeling)"]
        # review r2 (MINOR 3): what the messages were READ as — counted whether or not their effects were refused
        if got.get("advice"):
            bits.append(f"{got['advice']} read as asking my view")
        if rec.get("urgent"):
            bits.append(f"{rec['urgent']} read as urgent")
        talk += f" · read for intent: {rec['intent_rated']}, " + ", ".join(bits)
    return (f"{rec.get('date')} · moods: {moods}"
            + (" · my turns: " + ", ".join(own_bits) if own_bits else "")
            + (" · from you: " + ", ".join(you) if you else "") + talk)
