"""§4VE WP-4: the day record's intent counts and the character's intent scales.

* the day record gains ``intent_rated``, ``intent`` {label: n}, ``urgent`` and the ``talk_*`` counts — only on a
  day the intent model read a message of; any other record is exactly what it was;
* the intent's own mood events (kind ``sentiment``) are not counted as the sentiment's tones;
* with ``intent.acts("character")`` on, warmth reads its intent scale and humour its banter scale on those days until §4VU (it reads its own work again);
  off, every record reads exactly as before. A scale's name says what its number was computed from (the
  counting version, whether emotions were read) and norms never mix names.
"""
from __future__ import annotations

import datetime
import itertools
import json
import random

import pytest

from ghost_agent.selfhood import character as C
from ghost_agent.selfhood import days as D
from ghost_agent.selfhood import intent as I
from ghost_agent.selfhood import mood as M
from ghost_agent.selfhood import sentiment as SE

UTC = datetime.timezone.utc
DAY = datetime.date(2026, 11, 13)

#: the record's keys before §4VE (a record without an intent reading must carry exactly these)
OLD_KEYS = {"date", "events", "held", "by_kind", "thumbs_up", "thumbs_down", "corrections", "praise", "tone_up",
            "tone_down", "msgs_rated", "msgs_warm", "msgs_cold", "msgs_thanks", "owner_moods", "manners", "own",
            "arc", "peak", "biggest", "shades",
            # §4XN: how the day's messages sounded — in every record, with or without an intent reading
            "said_read", "said_upbeat", "said_unhappy", "said_version"}
INTENT_KEYS = {"intent_rated", "intent", "urgent", "talk_readable", "talk_read", "talk_emotions", "talk_warm",
               "talk_thanks", "talk_cold", "talk_banter",
               "talk_version"}


def _journal(home, *rows, name=SE.JOURNAL_FILENAME):
    p = home / D.SELFHOOD_REL / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _dist(label, p=0.95):
    """A reading as the service sends it: each label scored ON ITS OWN (not a distribution) — the chosen label
    high, the others low."""
    return {k: (p if k == label else 0.05) for k in I.LABELS}


_NO = object()


def _row(ts, label=None, *, text="ok", emotions=None, held="", sent="neutral", urgent=None, intent=None,
         effect=_NO, iheld=""):
    """A journal row as ``score_message`` writes it. ``effect``: the live path's ``intent_effect`` (absent: a row
    from before the field, whose witnesses are read at day close)."""
    r = {"ts": ts, "label": sent, "held": held, "text": text}
    if emotions is not None:
        r["emotions"] = emotions
    if intent is not None:
        r["intent"] = intent
    elif label is not None:
        r["intent"] = _dist(label)
    if urgent is not None:
        r["urgent"] = urgent
    if effect is not _NO:
        r["intent_effect"], r["intent_held"], r["register"] = effect, iheld, ""
    return r


def _at(minute):
    return f"2026-11-13T09:{minute:02d}:00+00:00"


@pytest.fixture(autouse=True)
def _intent_env(monkeypatch):
    for k in ("GHOST_INTENT", "GHOST_INTENT_CHARACTER"):
        monkeypatch.delenv(k, raising=False)
    # rule 6 (§4XN): warmth is read as a LEVEL now (tests/test_4xn_character.py). The intent scale of a day's
    # warmth number and the standing rule on it are tested here as they were built: warmth is read by the
    # standing rule in this file, as humour is in the shipped rule
    monkeypatch.setattr(C, "LEVEL", ())


def _count(home, *rows):
    _journal(home, *rows)
    return D.owner_intents(home, DAY, tz=UTC)


# ── the day record ──────────────────────────────────────────────────────────

def test_a_day_without_an_intent_reading_has_exactly_the_old_keys(tmp_path):
    # catches: intent keys written with zeros on every day (old and new records would differ in shape)
    _journal(tmp_path, {"ts": "2026-11-13T09:00:00+00:00", "label": "positive", "emotions": {"gratitude": 0.9},
                        "held": "", "text": "thanks Elena's note helped"},
             _row("2026-11-14T09:00:00+00:00", "banter", text="haha"))       # a reading, but another day
    rec = D.build_day(tmp_path, DAY, tz=UTC)
    assert set(rec) == OLD_KEYS
    assert D.owner_intents(tmp_path, DAY, tz=UTC) is None


def test_a_day_with_readings_carries_the_counts_and_no_words(tmp_path):
    # catches: counts missing from the record, a word of a message in it, the urgent cut ignored
    _journal(tmp_path,
             _row(_at(0), "thanks", text="thanks, that fixed it", emotions={"gratitude": 0.95}),
             _row(_at(10), "banter", text="haha nice one Markos would say", emotions={}),
             _row(_at(20), "advice", text="should I move to the new flat?", urgent=0.9),
             _row(_at(30), "question", text="what time is it in Kosmas's city", urgent=0.0),
             _row(_at(40), "instruction", text="run it", emotions={"annoyance": 0.7}))
    rec = D.build_day(tmp_path, DAY, tz=UTC)
    assert set(rec) == OLD_KEYS | INTENT_KEYS
    assert rec["intent_rated"] == 5 and rec["urgent"] == 1 and rec["talk_version"] == D.TALK_COUNT_VERSION
    assert rec["intent"] == {**{k: 0 for k in I.LABELS}, "thanks": 1, "banter": 1, "advice": 1, "question": 1,
                             "instruction": 1}
    assert (rec["talk_read"], rec["talk_emotions"], rec["talk_warm"], rec["talk_thanks"], rec["talk_cold"],
            rec["talk_banter"]) == (5, 3, 1, 1, 1, 1)
    blob = json.dumps(rec)
    assert "Markos" not in blob and "flat" not in blob
    line = D.day_line(rec)
    # review r2 (MINOR 3): what a message was READ as — not that it was accepted
    assert "read for intent: 5" in line and "1 joking" in line and "1 read as asking my view" in line
    assert "1 warm (" in line and "1 read as urgent" in line


def test_day_boundary_at_four_and_the_rotated_journal(tmp_path):
    # catches: a calendar day instead of the mood day; the rotated `.1` journal not read
    _journal(tmp_path, _row("2026-11-13T09:00:00+00:00", "question"))
    p = tmp_path / D.SELFHOOD_REL / SE.JOURNAL_FILENAME
    p.rename(p.with_name(p.name + ".1"))
    got = _count(tmp_path,
                 _row("2026-11-14T03:30:00+00:00", "question"),     # before 04:00: still the 13th
                 _row("2026-11-14T04:30:00+00:00", "question"),     # the 14th
                 _row("2026-11-13T03:59:00+00:00", "question"))     # the 12th
    assert got["intent_rated"] == 2 and got["intent"]["question"] == 2


def test_urgency_counts_without_an_intent_label(tmp_path):
    # catches: urgency counted only on rows with an intent; an urgent-only day dropped as "no reading"
    got = _count(tmp_path, _row(_at(0), urgent=0.95, text="now please"),
                 _row(_at(1), intent={"flirting": 0.9}, urgent=0.9))           # a bad intent, a good urgency
    assert got is not None and got["urgent"] == 2 and got["intent_rated"] == 0
    rec = D.build_day(tmp_path, DAY, tz=UTC)
    assert set(rec) == OLD_KEYS | INTENT_KEYS


def test_praise_read_under_another_label_is_counted_as_thanks(tmp_path):
    # MINOR 7. catches: "great job!" (the praise check fires; the top label is not thanks; admiration, no
    # gratitude) counted warm and again as the praise check's extra — one message, counted twice
    got = _count(tmp_path, *[_row(_at(i), "banter", text="great job!", emotions={"admiration": 0.9})
                             for i in range(3)])
    assert (got["talk_warm"], got["talk_thanks"]) == (3, 3)
    rec = {**got, "praise": 3, "date": DAY.isoformat()}
    assert C.day_signals(rec, intent=True)["warmth"] == pytest.approx(1.0)
    assert C._talk(rec)[0] == 3                                   # three messages, not six


def test_a_damaged_or_unclear_reading_is_not_a_label(tmp_path):
    # catches: a journal row trusted (an unknown label, a number out of range); an unclear top label counted
    _journal(tmp_path,
             _row(_at(0), intent={"flirting": 0.9}),
             _row(_at(1), intent={"banter": 7}))
    assert D.owner_intents(tmp_path, DAY, tz=UTC) is None
    got = _count(tmp_path, _row(_at(2), intent={**{k: 0.0 for k in I.LABELS}, "advice": 0.45, "question": 0.4}))
    assert got["intent_rated"] == 1 and sum(got["intent"].values()) == 0


def test_every_label_is_decided_for_the_character():
    # catches: a label added to intent.LABELS (or renamed) with no decision about which dial it feeds
    nothing = ("advice", "instruction", "question", "greeting", "reply", "thanks", "venting", "correcting")
    groups = (D.TALK_WARM_INTENTS, D.TALK_BANTER_INTENTS, nothing)
    named = [lab for g in groups for lab in g]
    assert sorted(named) == sorted(I.LABELS) and len(named) == len(set(named))


@pytest.mark.parametrize("label", I.LABELS)
def test_each_label_counts_where_its_group_says(tmp_path, label):
    # catches: a group constant that does not match what the counting really does; a witness that never fails
    got = _count(tmp_path, _row(_at(0), label, text="ok then"))
    assert got["talk_warm"] == (1 if label in D.TALK_WARM_INTENTS else 0)
    assert got["talk_banter"] == (1 if label in D.TALK_BANTER_INTENTS else 0)


def test_intent_mood_events_are_not_the_sentiments_tones(tmp_path):
    # catches: venting (the owner's own bad news) counted as tone_down — on a "counts" day it lowered warmth;
    # an intent cause matched by any prefix (a sentiment cause that merely starts with the same words is a tone)
    events = [{"at": "2026-11-13T09:00:00Z", "kind": "sentiment", "dp": -0.05, "de": -0.0125,
               "cause": I.CAUSE_VENTED},
              {"at": "2026-11-13T09:05:00Z", "kind": "sentiment", "dp": 0.05, "de": 0.0125,
               "cause": I.CAUSE_CONFIDED + " (in a background job)"},
              {"at": "2026-11-13T09:10:00Z", "kind": "sentiment", "dp": 0.08, "de": 0.02,
               "cause": "the owner sounded pleased"},
              {"at": "2026-11-13T09:15:00Z", "kind": "sentiment", "dp": 0.08, "de": 0.02,
               "cause": I.CAUSE_BANTER + "ly cheerful"},
              {"at": "2026-11-13T09:20:00Z", "kind": "praise", "dp": 0.1, "de": 0.0, "cause": "thanks"}]
    _journal(tmp_path, *events, name="mood.events.jsonl")
    rec = D.build_day(tmp_path, DAY, tz=UTC)
    assert (rec["tone_up"], rec["tone_down"]) == (2, 0)
    assert rec["events"] == 5                                   # they still moved the mood
    # counted as tones, the day's warmth would read 1+3−2 = 2, not 3
    assert C.day_signals(rec, intent=False)["warmth"] == 3.0


# ── the character ───────────────────────────────────────────────────────────

def _rec(i, **kw):
    base = {"date": (datetime.date(2026, 9, 1) + datetime.timedelta(days=i)).isoformat(), "thumbs_up": 0,
            "thumbs_down": 0, "corrections": 0, "praise": 0, "tone_up": 0, "tone_down": 0, "msgs_rated": 0,
            "msgs_warm": 0, "msgs_cold": 0, "msgs_thanks": 0, "own": {}, "shades": {}}
    base.update(kw)
    return base


def _talk(i, read=10, warm=2, cold=0, banter=1, emotions=None, version=None, **kw):
    """A covered intent day (every message read for intent; the words-only counts equal to the full ones unless
    given)."""
    got = dict(intent_rated=read, intent={k: 0 for k in I.LABELS}, urgent=0, talk_readable=read, talk_read=read,
               talk_emotions=read if emotions is None else emotions, talk_warm=warm, talk_thanks=0, talk_cold=cold,
               talk_banter=banter, talk_warm_words=warm, talk_thanks_words=0, talk_banter_words=banter,
               talk_version=D.TALK_COUNT_VERSION if version is None else version)
    got.update(kw)
    return _rec(i, **got)


def _strip(rec):
    return {k: v for k, v in rec.items() if k not in INTENT_KEYS}


TABLE = [
    _rec(0),
    _rec(1, praise=2, tone_down=1),
    _rec(2, msgs_rated=6, msgs_warm=2, msgs_cold=1, praise=1),
    _rec(3, own={"clean_turns": 5, "trouble": 1}, shades={"proud": 1}, thumbs_up=2, corrections=1),
    _talk(4, msgs_rated=8, msgs_warm=3, own={"clean_turns": 4}),
    _talk(5, read=2, warm=2, banter=2, praise=1, own={"clean_turns": 6}),
    _talk(6, read=12, warm=0, cold=3, banter=0, thumbs_down=1, own={"trouble": 4}),
]


def _with_intent(on):
    import os
    old = os.environ.get("GHOST_INTENT")
    os.environ["GHOST_INTENT"] = "1" if on else "journal"
    return old


@pytest.mark.parametrize("mode", ["0", "journal", None])
def test_switch_off_every_record_reads_as_before(monkeypatch, mode):
    # catches: the new keys read with the switch off; journal mode (the default) acting on the character
    if mode is not None:
        monkeypatch.setenv("GHOST_INTENT", mode)
    for rec in TABLE:
        assert C.day_signals(rec) == C.day_signals(_strip(rec), intent=False)
        assert C.signal_scales(rec) == C.signal_scales(_strip(rec), intent=False)
        for dial in C.DIALS:
            assert C._day_weight(rec, dial) == C._day_weight(_strip(rec), dial, intent=False)
    monkeypatch.setenv("GHOST_INTENT", "1")
    monkeypatch.setenv("GHOST_INTENT_CHARACTER", "0")
    assert C.signal_scales(TABLE[4]) == C.signal_scales(_strip(TABLE[4]), intent=False)


def test_switch_on_reads_the_new_scales_on_days_with_readings(monkeypatch):
    # catches: the new scale on a day without readings; a thin day given a number; §4VU: humour reading anything
    # but its own work on an intent day (it read the share of joking messages until then)
    monkeypatch.setenv("GHOST_INTENT", "1")
    v = f"{D.TALK_COUNT_VERSION}/emotions"
    assert C.signal_scales(TABLE[2]) == C.signal_scales(TABLE[2], intent=False)
    # directness: one scale, a share of the day's answers
    assert C.signal_scales(TABLE[4]) == {"warmth": f"intent/{v}", "humour": "", "directness": "share"}
    s = C.day_signals(TABLE[4])
    # warmth (2 − 0) / 10; humour the WORK: 4 clean turns of 4 = 1.0 (1 joking message of 10 is not read)
    assert s["warmth"] == pytest.approx(0.2) and s["humour"] == 1.0
    assert s["humour"] == C.day_signals(TABLE[4], intent=False)["humour"]
    # review r2 (MINOR 1): 2 messages read for intent is too few to cover a day — it reads the OLD scales, under
    # their old names (the praise count; the work's 6 clean turns; directness over those 6 turns)
    assert C.signal_scales(TABLE[5]) == C.signal_scales(TABLE[5], intent=False) == {
        "warmth": "counts", "humour": "", "directness": "share"}
    assert C.day_signals(TABLE[5]) == C.day_signals(TABLE[5], intent=False)
    s6 = C.day_signals(TABLE[6])
    # an annoyed message counts once: (0 − 3) / 12; humour the work: none of the 4 turns went through clean (§4XN)
    assert s6["warmth"] == pytest.approx(-0.25) and s6["humour"] == 0.0
    # §4VU: one thumbs-down over the 4 turns that did something — a quarter of the answers faulted, none
    # approved — the same with the switch off
    off6 = C.day_signals(TABLE[6], intent=False)
    assert (s6["faulted"], s6["approved"]) == (off6["faulted"], off6["approved"]) == (0.25, 0.0)


def test_the_counts_are_clamped_to_the_messages_read():
    # catches: a damaged record (more warm or annoyed messages than read) reading past ±1; a count that is not a
    # whole number taken as an intent day
    assert C.day_signals(_talk(0, read=4, warm=9, cold=0), intent=True)["warmth"] == 1.0
    assert C.day_signals(_talk(0, read=4, warm=0, cold=9), intent=True)["warmth"] == -1.0
    # §4VU: no dial reads the joking count, damaged or not — humour is the day's work (none here: no number)
    assert C.day_signals(_talk(0, read=4, warm=0, cold=0, banter=9), intent=True)["humour"] is None
    odd = dict(_talk(0), intent_rated="10")
    assert C.signal_scales(odd, intent=True) == C.signal_scales(odd, intent=False)


def test_a_thanks_counted_by_the_praise_check_and_the_reading_is_one_message():
    # catches: praise added on top of the thanks the reading already counted (counted twice)
    day = _talk(0, read=4, warm=1, banter=0, praise=1)
    day["talk_thanks"] = 1
    assert C.day_signals(day, intent=True)["warmth"] == pytest.approx(0.25)


# the reference: how each scale's number is computed, by its NAME — a scale name the code can return that is not
# here, or a number that is not computed the way its name says, fails
def _n(rec, k):
    v = rec.get(k)
    return max(0, int(v)) if isinstance(v, int) and not isinstance(v, bool) else 0


def _ref_covered(rec):
    rows, read = rec.get("talk_readable"), _n(rec, "talk_read")
    return (isinstance(rec.get("intent_rated"), int) and _n(rec, "intent_rated") > 0 and isinstance(rows, int)
            and read >= C.WARMTH_MIN_MSGS and 3 * read >= 2 * max(rows, read))


def _ref_variant(rec):
    v = rec.get("talk_version")
    v = v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0
    read, emo = _n(rec, "talk_read"), _n(rec, "talk_emotions")
    return f"{v}/" + ("emotions" if emo >= read else "words")


def _ref_intent_warmth(rec, sfx=""):
    extra = max(0, _n(rec, "praise") - _n(rec, "talk_thanks" + sfx))
    read = _n(rec, "talk_read") + extra
    warm = min(_n(rec, "talk_read"), _n(rec, "talk_warm" + sfx)) + extra
    cold = 0 if sfx else min(_n(rec, "talk_read"), _n(rec, "talk_cold"))
    return (warm - cold) / read if read >= C.WARMTH_MIN_MSGS else None


def _ref_share(rec):
    """§4VU, worked out again here: directness's TWO numbers — (the answers faulted: 👎 + corrections; the
    answers approved: 👍), each over the day's answers — the larger of the messages the emotion model read and the
    turns that did something; at least what was judged THAT way; under 3 answers, over 3; no number only on a day
    with no answer at all and nothing of that kind judged."""
    own = rec.get("own") or {}
    counted = max(_n(rec, "msgs_rated"), _n(own, "clean_turns") + _n(own, "trouble"))
    up, bad = _n(rec, "thumbs_up"), _n(rec, "thumbs_down") + _n(rec, "corrections")

    def share(n):                       # each number over the counted answers and its OWN kind (review r4)
        if n:
            return n / max(counted, n, 3)
        return 0.0 if counted else None     # review r5: every day with an answer is read
    return share(bad), share(up)


def _ref_emotions(rec):
    extra = max(0, _n(rec, "praise") - _n(rec, "msgs_thanks"))
    read = _n(rec, "msgs_rated") + extra
    return max(-2.0, min(1.0, (_n(rec, "msgs_warm") + extra - 2 * _n(rec, "msgs_cold")) / read)) \
        if read >= C.WARMTH_MIN_MSGS else None


def _ref_counts(rec):
    good, bad = _n(rec, "praise") + _n(rec, "tone_up"), _n(rec, "tone_down")
    return max(-C.WARMTH_CAP, min(C.WARMTH_CAP, float(good - 2 * bad))) if good + bad else None


def _ref_work(rec):
    own, sh = rec.get("own") or {}, rec.get("shades") or {}
    work = _n(own, "clean_turns") + _n(own, "trouble")
    # §4XN: the share of the turns that went through clean (it was clean + relief + pride − 2 × trouble)
    return _n(own, "clean_turns") / work if work >= C.WORK_MIN_TURNS else None


#: keyed by (dial, the name without its counting version): review r2 (MINOR 2) — one name, one computation
SCALE_REFERENCE = {
    ("warmth", "emotions"): _ref_emotions, ("warmth", "counts"): _ref_counts,
    ("warmth", "intent/emotions"): _ref_intent_warmth,
    ("warmth", "intent/words"): lambda r: _ref_intent_warmth(r, "_words"),
    ("humour", ""): _ref_work,
    ("directness", "share"): _ref_share,
}


def _unversioned(name):
    parts = str(name).split("/")
    return f"{parts[0]}/{parts[2]}" if len(parts) == 3 else name


def _fuzz_records(k=600):
    rng = random.Random(4)
    out = []
    for i in range(k):
        read = rng.choice([0, 1, 2, 3, 4, 6, 9, 15])
        rec = _rec(i, praise=rng.randint(0, 3), tone_up=rng.randint(0, 2), tone_down=rng.randint(0, 2),
                   msgs_rated=rng.choice([0, 0, 2, 3, 7]), msgs_warm=rng.randint(0, 4), msgs_cold=rng.randint(0, 2),
                   msgs_thanks=rng.randint(0, 2),
                   own={"clean_turns": rng.randint(0, 6), "trouble": rng.randint(0, 3)},
                   shades={"proud": rng.randint(0, 1)})
        if rng.random() < 0.7:
            rec.update(intent_rated=rng.choice([read, read, 0, 1]), talk_read=read,
                       talk_readable=rng.choice([read, read, read + 1, read + 2, 2 * read + 1, None]),
                       talk_emotions=rng.choice([read, 0, max(0, read - 1)]), talk_warm=rng.randint(0, read + 1),
                       talk_cold=rng.randint(0, 2), talk_thanks=rng.randint(0, 2), talk_banter=rng.randint(0, read + 1),
                       talk_warm_words=rng.randint(0, read + 1), talk_thanks_words=rng.randint(0, 2),
                       talk_banter_words=rng.randint(0, read + 1), talk_version=rng.choice([1, 2, None, "x"]))
        out.append(rec)
    judged = random.Random(5)                      # §4VU: its own stream, so the records above stay what they were
    for rec in out:
        if judged.random() < 0.5:
            rec.update(thumbs_up=judged.randint(0, 3), thumbs_down=judged.randint(0, 2),
                       corrections=judged.randint(0, 2))
    return out


@pytest.mark.parametrize("on", [False, True])
def test_every_scale_name_says_how_its_number_was_computed(on):
    # MAJOR 2. catches: a fallback that returns another scale's number under this scale's name (a thin intent day
    # reading the emotions; §4VU: humour reading anything but the work, directness counting its answers from the
    # turns under the messages' name, or its two numbers folded into one), and a new scale name nobody decided how
    # to compute
    seen = set()
    for rec in _fuzz_records():
        scales, sig = C.signal_scales(rec, intent=on), C.day_signals(rec, intent=on)
        assert set(scales) == set(C.DIALS)
        for dial in C.DIALS:
            name = scales[dial]
            base = name.split("/")[0]
            key = (dial, _unversioned(name))
            assert key in SCALE_REFERENCE, name
            if dial == "warmth":
                # MINOR 1: the intent scale exactly on a day the readings cover
                assert (base == "intent") == (on and _ref_covered(rec)), (name, rec)
                if base == "intent":
                    assert name == f"{base}/{_ref_variant(rec)}"
            elif dial == "directness":
                # §4VU: one scale, whatever the answers were counted from
                assert name == "share", (name, rec)
            want = SCALE_REFERENCE[key](rec)
            # the numbers the dial reads (``C.SERIES``): one named as the dial, or directness's two
            numbers = [n for n, d in C.SERIES.items() if d == dial]
            wants = list(want) if isinstance(want, tuple) else [want]
            assert len(numbers) == len(wants) and set(sig) == set(C.SERIES)
            for n, w in zip(numbers, wants):
                assert sig[n] == (pytest.approx(w) if w is not None else None), (n, name, rec)
            seen.add(key)
    intent_keys = {k for k in SCALE_REFERENCE if k[1].startswith("intent/")}
    assert seen == (set(SCALE_REFERENCE) - intent_keys if not on else set(SCALE_REFERENCE))


def test_a_day_without_emotions_or_on_another_count_version_starts_its_own_norm():
    # MAJOR 2. catches: an emotion-model outage (warm only from words, nothing annoyed) judged against days read
    # with emotions — a warm owner read as colder; days counted under old witness rules in the new rules' norm
    emo = [_talk(i, read=10, warm=4, cold=1) for i in range(21)]
    words = [_talk(21 + i, read=10, warm=1, cold=0, emotions=0) for i in range(6)]
    shifts = C.day_shifts(emo + words, intent=True)
    assert not any("warmth" in shifts.get(d["date"], {}) for d in words[:C.BASE_MIN])
    assert C.signal_scales(words[0], intent=True)["warmth"].endswith("/words")
    assert C.signal_scales(_talk(0, emotions=5), intent=True)["warmth"].endswith("/words")    # MINOR 2: no "mixed"
    bumped = [_talk(21 + i, read=10, warm=1, cold=0, version=D.TALK_COUNT_VERSION + 1) for i in range(6)]
    shifts = C.day_shifts(emo + bumped, intent=True)
    assert not any("warmth" in shifts.get(d["date"], {}) for d in bumped[:C.BASE_MIN])
    state = {"dials": {"warmth": 1, "humour": 0, "directness": 0}, "pins": [], "changed": {}}
    old = _with_intent(True)
    try:
        assert [m for m in C.propose(emo + words, state, [], words[-1]["date"]) if m["dial"] == "warmth"] == []
    finally:
        import os
        os.environ.pop("GHOST_INTENT", None) if old is None else os.environ.__setitem__("GHOST_INTENT", old)


def test_norms_never_mix_scales():
    # catches: an intent day judged against emotion days (warmth). The old days read warmth 0.8, the new days a
    # steady 0.2. Mixed, every new day would read far below and pull it down. §4VU: humour (the work, 1.0 on every
    # day) and directness (0 of 5 answers faulted, 0 approved) are on ONE scale across the switch — their norm is there at
    # once, and a banter day is no longer split off from the work days
    old = [_rec(i, msgs_rated=5, msgs_warm=4, own={"clean_turns": 5}) for i in range(21)]
    new = [_talk(21 + i, read=10, warm=2, banter=1, msgs_rated=5, msgs_warm=4, own={"clean_turns": 5})
           for i in range(12)]
    days = old + new
    pulls = C.day_pulls(days, intent=True)
    assert not any(pulls.get(d["date"]) for d in new)
    shifts = C.day_shifts(days, intent=True)
    # §4XN: warmth reads a standing among ``STAND_MIN_DAYS`` usual days on its own scale, and has none before
    assert all("warmth" not in shifts.get(d["date"], {}) for d in new[:C.STAND_MIN_DAYS])
    assert shifts[new[0]["date"]] == {"humour": 0.0, "faulted": 0.0, "approved": 0.0}
    assert shifts[new[C.STAND_MIN_DAYS]["date"]] == {"warmth": 0.0, "humour": 0.0, "faulted": 0.0, "approved": 0.0}
    state = {"dials": {"warmth": 0, "humour": 0, "directness": 0}, "pins": [], "changed": {}}
    old_env = _with_intent(True)
    try:
        assert C.propose(days, state, [], days[-1]["date"]) == []
    finally:
        import os
        os.environ.pop("GHOST_INTENT", None) if old_env is None else os.environ.__setitem__("GHOST_INTENT", old_env)


def _flat_then_warm(flat=24, warm=8, before=0):
    """``before`` days on the emotion scale (no intent reading), then ``flat`` covered intent days with nothing
    warm in 10 messages, then ``warm`` with 6 warm. §4XN: the rule sets the last fortnight against the days
    before it — eight warm days of fourteen, each above every usual day, read 8 / √14 = 2.14, past SHIFT_STEP."""
    return ([_rec(i, msgs_rated=10, msgs_warm=0) for i in range(before)]
            + [_talk(before + i, warm=0) for i in range(flat)]
            + [_talk(before + flat + i, warm=6) for i in range(warm)])


def test_no_dial_moves_on_a_new_scale_before_it_has_its_usual_days(monkeypatch):
    # catches: a standing among fewer than STAND_MIN_DAYS usual days on the new scale (a dial moved on its first
    # intent fortnight: the days before the evidence are mostly the OLD scale's and are not its usual)
    monkeypatch.setenv("GHOST_INTENT", "1")
    state = {"dials": {"warmth": 0, "humour": 0, "directness": 0}, "pins": [], "changed": {}}
    # 21 old-scale days, 9 flat intent days, 8 warm: the fortnight's usual holds 3 days of its own scale
    early = _flat_then_warm(flat=9, before=21)
    assert C.propose(early, state, [], early[-1]["date"]) == []
    # one usual day short: 15 flat days — the evidence starts at the 10th, with 9 before it
    short = _flat_then_warm(flat=C.STAND_MIN_DAYS + 5)
    assert C.propose(short, state, [], short[-1]["date"]) == []
    days = _flat_then_warm(flat=C.STAND_MIN_DAYS + 6)
    moved = C.propose(days, state, [], days[-1]["date"])
    assert [m["dial"] for m in moved] == ["warmth"] and moved[0]["to"] == 1 and moved[0]["shift"] == 2.14


def test_the_switch_flip_rereads_recorded_days_on_the_new_scale():
    # decided: the record holds the counts whatever the switch said; the scale is chosen when it is READ. Ten
    # days recorded with the switch off read the old scales then, and the new ones once it is on — the norm on
    # the new scale is there at once (days 6–10 have shifts), and a dial's `changed` stamp still bounds the
    # evidence. catches: a flip that leaves the recorded days unreadable for three weeks, or reads them twice
    days = [_talk(i, msgs_rated=6, msgs_warm=2, banter=1, own={"clean_turns": 5}) for i in range(15)]
    assert {C.signal_scales(d, intent=False)["warmth"] for d in days} == {"emotions"}
    assert {C.signal_scales(d, intent=True)["warmth"] for d in days} == {f"intent/{D.TALK_COUNT_VERSION}/emotions"}
    on = C.day_shifts(days, intent=True)
    assert sorted(on) == [d["date"] for d in days[C.BASE_MIN:]]
    # every number a day carries has a usual: directness's two from BASE_MIN days, the standings from STAND_MIN_DAYS
    assert all(set(on[d["date"]]) == set(C.DIRECT_WAYS) for d in days[C.BASE_MIN:C.STAND_MIN_DAYS])
    assert all(set(on[d["date"]]) == set(C.SERIES) for d in days[C.STAND_MIN_DAYS:])
    # §4VU: the flip changes warmth's scale only — humour and directness read the same with it on or off
    for d in days:
        a, b = C.signal_scales(d, intent=True), C.signal_scales(d, intent=False)
        assert (a["humour"], a["directness"]) == (b["humour"], b["directness"]) == ("", "share")


def test_one_day_never_carries_a_move_and_a_tenth_of_the_day_is_a_tie():
    # §4XN (it was "one message never makes a clear day", by a bound in messages beside a spread floor). A day is
    # set against each usual day: it stands at most 1 — at most its own weight — so ONE day, whatever was said on
    # it, is never a step (the bar is SHIFT_STEP = 2.0); and a difference of a tenth of the day's messages or less
    # is a tie, so on a day of twenty messages or more no single message makes any difference at all. Against the
    # WORST usual (identical days) at every share and day size. catches: a standing above the day's weight; a tie
    # margin that lets the length of the day read as its tone; a move from one day
    assert C.STAND_MARGIN == 0.1 and not hasattr(C, "INTENT_ONE_MESSAGE")
    state = {"dials": {"warmth": 0, "humour": 0, "directness": 0}, "pins": ["humour", "directness"], "changed": {}}
    old = _with_intent(True)
    try:
        for n in range(C.WARMTH_MIN_MSGS, 31):
            for w, c in itertools.product(range(n + 1), range(3)):
                if w + c > n:
                    continue
                norm = [_talk(i, read=n, warm=w, cold=c, banter=w) for i in range(C.BASE_DAYS)]
                days = [_talk(C.BASE_DAYS, read=n + 1, warm=w, cold=c + 1, banter=w),            # one more annoyed
                        _talk(C.BASE_DAYS, read=n + 1, warm=w + 1, cold=c, banter=w + 1),        # one more warm
                        _talk(C.BASE_DAYS, read=n + 1, warm=w, cold=c, banter=w)]               # one more plain
                if w:
                    days.append(_talk(C.BASE_DAYS, read=n, warm=w - 1, cold=c + 1, banter=w - 1))  # warm → annoyed
                if w < n - c:
                    days.append(_talk(C.BASE_DAYS, read=n, warm=w + 1, cold=c, banter=w + 1))     # plain → warm
                for day in days:
                    z = (C.day_shifts(norm + [day], intent=True).get(day["date"]) or {}).get("warmth", 0.0)
                    assert abs(z) <= min(1.0, n / C.INTENT_FULL_MSGS) + 1e-9, (n, w, c, day)
                    if n >= 20:
                        assert z == 0.0 and not C.day_pulls(norm + [day], intent=True), (n, w, c, day)
                    assert C.propose(norm + [day], state, [], day["date"]) == []
    finally:
        import os
        os.environ.pop("GHOST_INTENT", None) if old is None else os.environ.__setitem__("GHOST_INTENT", old)
    # the length of the day is not its tone: 1 warm of 8 against 1 warm of 12 is a tie
    norm = [_talk(i, read=12, warm=1) for i in range(C.BASE_DAYS)]
    assert C.day_shifts(norm + [_talk(C.BASE_DAYS, read=8, warm=1)], intent=True)[_talk(C.BASE_DAYS)["date"]]["warmth"] == 0.0


def test_two_messages_off_the_usual_make_a_clear_day():
    # catches: the one-message rule set so high that no thin day can ever pull (the dial frozen on 3–6 messages)
    norm = [_talk(i, read=4, warm=1, cold=0, banter=0) for i in range(C.BASE_DAYS)]
    jokes = _talk(C.BASE_DAYS, read=4, warm=1, cold=0, banter=2)
    warmer = _talk(C.BASE_DAYS, read=4, warm=4, cold=0, banter=0)
    colder = _talk(C.BASE_DAYS, read=4, warm=0, cold=2, banter=0)
    assert C.day_pulls(norm + [jokes], intent=True) == {}        # §4VU: joking pulls no dial
    assert C.day_pulls(norm + [warmer], intent=True) == {warmer["date"]: {"warmth": 1}}    # 3 messages off 0.25
    assert C.day_pulls(norm + [colder], intent=True) == {colder["date"]: {"warmth": -1}}   # (−0.5 − 0.25) × 4 = 3


def test_one_warm_message_from_an_owner_who_is_never_warm_moves_nothing():
    # catches: norm 0, spread 0 → the scale-free fallback (one message = a huge shift); a move carried by one day.
    # (§4VU: on warmth's intent scale; first written for one joke on humour's banter scale, which is gone)
    days = [_talk(i, warm=0) for i in range(40)]
    days[30] = _talk(30, warm=1)
    # §4XN: one warm message of ten is a tenth of the day — a tie with a day that had none (it was 0.1 / the floor)
    assert C.day_shifts(days[:31], intent=True)[days[30]["date"]]["warmth"] == 0.0
    state = {"dials": {"warmth": 0, "humour": 0, "directness": 0}, "pins": [], "changed": {}}
    old = _with_intent(True)
    try:
        for k in range(31, 41):
            assert C.propose(days[:k], state, [], days[k - 1]["date"]) == []
    finally:
        import os
        os.environ.pop("GHOST_INTENT", None) if old is None else os.environ.__setitem__("GHOST_INTENT", old)


def test_a_thin_day_counts_in_proportion_to_its_messages():
    # catches: a 3-message day carrying as much as a full one; the warmth weight not counting the praise check's
    # thanks the reading missed (they are messages read too)
    full_n = C.INTENT_FULL_MSGS
    assert C._day_weight(_talk(0, read=3), "warmth", intent=True) == pytest.approx(3 / full_n)
    assert C._day_weight(_talk(0, read=3, praise=2), "warmth", intent=True) == pytest.approx(5 / full_n)
    assert C._day_weight(_talk(0, read=full_n + 5), "warmth", intent=True) == 1.0
    # §4VU: on an intent day humour counts by the day's TURNS (its own work), never by the messages read …
    assert C._day_weight(_talk(0, read=3), "humour", intent=True) == 0.0
    assert C._day_weight(_talk(0, read=full_n + 5, own={"clean_turns": 3}), "humour",
                         intent=True) == pytest.approx(3 / C.WORK_FULL_TURNS)
    # … and directness by the day's answers (the messages the emotion model read), in full from 6
    assert C._day_weight(_talk(0, read=3, msgs_rated=3), "directness", intent=True) == pytest.approx(3 / 6)
    assert C._day_weight(_talk(0, read=3, msgs_rated=9), "directness", intent=True) == 1.0
    # the same share (a third warm) on a thin day and a full one: the thin one carries its share of messages
    norm = [_talk(i, read=full_n, warm=0) for i in range(10)]
    thin = C.day_shifts(norm + [_talk(10, read=3, warm=1)], intent=True)[_talk(10)["date"]]["warmth"]
    full = C.day_shifts(norm + [_talk(10, read=2 * full_n, warm=2 * full_n // 3)],
                        intent=True)[_talk(10)["date"]]["warmth"]
    assert 0 < thin == pytest.approx(full * 3 / full_n)


def test_the_view_says_what_humour_listens_to(tmp_path, monkeypatch):
    # catches (§4VU): the view still saying humour follows the owner's joking — it reads its own work again,
    # with the intent switch on or off — or not saying which judgments move directness which way
    for mode in (None, "1"):
        if mode:
            monkeypatch.setenv("GHOST_INTENT", mode)
        v = C.view(tmp_path)
        assert "it reads how my own work goes" in v and "you joke" not in v and "joking" not in v
        assert "toward diplomatic when more of a day's answers than usual are corrected or thumbed down" in v
        assert "toward blunt when more are thumbed up" in v


def test_a_moves_words_say_what_its_days_were_read_on(monkeypatch):
    # MINOR 6. catches: a warmth move with the switch OFF saying it read "confiding" (not read then), and an
    # intent move saying it read the work
    assert C.signal_words("warmth", ["emotions", "counts"]) == C.SIGNAL_WORDS["warmth"]
    assert "confiding" not in C.SIGNAL_WORDS["warmth"]
    # §4VU: humour and directness have one sentence each, whatever their days were read on
    assert set(C.INTENT_SIGNAL_WORDS) == {"warmth"}
    assert C.signal_words("humour", ["", ""]) == C.SIGNAL_WORDS["humour"] and "work" in C.SIGNAL_WORDS["humour"]
    assert C.signal_words("warmth", ["intent/1/emotions"]) == C.INTENT_SIGNAL_WORDS["warmth"]
    mixed = C.signal_words("warmth", ["emotions", "intent/1/emotions"])
    assert C.SIGNAL_WORDS["warmth"] in mixed and C.INTENT_SIGNAL_WORDS["warmth"] in mixed
    assert C.signal_words("directness", ["share", "share"]) == C.SIGNAL_WORDS["directness"]
    monkeypatch.setenv("GHOST_INTENT", "1")
    # the move of `test_no_dial_moves_on_a_new_scale_before_it_has_its_usual_days`: every day on the intent scale
    days = _flat_then_warm()
    state = {"dials": {"warmth": 0, "humour": 0, "directness": 0}, "pins": [], "changed": {}}
    (mv,) = C.propose(days, state, [], days[-1]["date"])
    assert mv["dial"] == "warmth" and mv["why"].endswith("in " + C.INTENT_SIGNAL_WORDS["warmth"])


def test_after_the_flip_a_dials_last_change_still_bounds_the_evidence(monkeypatch):
    # catches: re-read days from before the dial's last change counted again once the scale changes
    monkeypatch.setenv("GHOST_INTENT", "1")
    # (§4VU: on warmth's intent scale; humour's banter scale is gone)
    days = _flat_then_warm()
    fresh = {"dials": {"warmth": 0, "humour": 0, "directness": 0}, "pins": [], "changed": {}}
    assert [m["dial"] for m in C.propose(days, fresh, [], days[-1]["date"])] == ["warmth"]
    # a change twelve days back: the twelve days after it are the evidence (8 / √12 = 2.31) …
    earlier = dict(fresh, changed={"warmth": days[-13]["date"]})
    assert [(m["days_read"], m["shift"]) for m in C.propose(days, earlier, [], days[-1]["date"])] == [(12, 2.31)]
    # … and one four days back leaves four warm days, set against the three weeks before THEM — four of those
    # were as warm (ties): 4 × 17/21 / √4 = 1.62
    assert C.propose(days, dict(fresh, changed={"warmth": days[-5]["date"]}), [], days[-1]["date"]) == []
    moved_late = dict(fresh, changed={"warmth": days[-3]["date"]})        # only two days after it
    assert C.propose(days, moved_late, [], days[-1]["date"]) == []


def test_the_log_line_says_a_thin_intent_day_counts_less(monkeypatch):
    # catches: the log line's weight read on the old scale (the work turns) on a day read by its messages
    monkeypatch.setenv("GHOST_INTENT", "1")
    days = [_talk(i) for i in range(C.STAND_MIN_DAYS)] + [_talk(C.STAND_MIN_DAYS, read=4, warm=1, banter=1)]
    line = C.pull_line(days, days[-1]["date"])
    assert f"a thin day: counts {4 / C.INTENT_FULL_MSGS:.1f}" in line
    monkeypatch.setenv("GHOST_INTENT", "journal")
    assert "thin day" not in C.pull_line(days, days[-1]["date"])


# ── review r2 ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("read,rows,covered", [(3, 3, True), (3, 4, True), (4, 5, True), (3, 5, False),
                                               (4, 6, True), (3, 6, False), (2, 2, False), (6, 9, True),
                                               (5, 8, False)])
def test_a_day_reads_the_intent_scales_only_when_its_readings_cover_it(read, rows, covered):
    # MINOR 1. catches: a day read on the intent scales from a few of its messages (the intent model out for the
    # rest of the day), the coverage share or the message minimum off by one — and a day under the cover read on
    # anything but the old scales under the old names
    rec = _talk(0, read=read, talk_readable=rows, msgs_rated=5, msgs_warm=2, own={"clean_turns": 5})
    old = C.signal_scales(rec, intent=False)
    assert old == {"warmth": "emotions", "humour": "", "directness": "share"}
    if covered:
        # §4VU: warmth alone changes its scale; humour and directness read what they read on any day
        assert C.signal_scales(rec, intent=True) == dict(old, warmth=C.signal_scales(rec, intent=True)["warmth"])
        assert C.signal_scales(rec, intent=True)["warmth"].startswith("intent/")
    else:
        assert C.signal_scales(rec, intent=True) == old
        assert C.day_signals(rec, intent=True) == C.day_signals(rec, intent=False)


def test_the_day_counts_every_owner_message_for_the_cover(tmp_path):
    # MINOR 1. catches: ``talk_readable`` counting only the rows with a reading (every day "covered"), or counting a message the service's language gate refused (label "unknown": never an intent)
    got = _count(tmp_path, _row(_at(0), "question"), _row(_at(1), "question"), _row(_at(2), "question"),
                 _row(_at(3)), _row(_at(4)),
                 _row(_at(7), text="ok thanks", sent="unknown", held="not English"))
    assert (got["talk_readable"], got["talk_read"]) == (5, 3)
    assert not C._has_intent({**got, "date": DAY.isoformat()})
    assert C._has_intent({**got, "talk_readable": 4, "date": DAY.isoformat()})


def _strip_emotions(rows):
    return [{k: v for k, v in r.items() if k != "emotions"} for r in rows]


#: rows of every kind the counts read, with and without emotions
_COVER_ROWS = [
    _row(_at(0), "banter", text="haha nice one", emotions={"amusement": 0.9}, effect=I.CAUSE_BANTER),
    _row(_at(1), "banter", text="haha ok", emotions={"annoyance": 0.8}, sent="positive", effect=""),
    _row(_at(2), "confiding", text="I feel worn out about my sister's move", emotions={"sadness": 0.7}),
    _row(_at(3), "question", text="great job, what next?", emotions={"admiration": 0.9}),
    _row(_at(4), "instruction", text="run it", emotions={"annoyance": 0.9}),
    _row(_at(5), "thanks", text="that fixed it", emotions={"gratitude": 0.9}),
]


@pytest.mark.parametrize("pattern", list(itertools.product([True, False], repeat=len(_COVER_ROWS))))
def test_two_days_with_the_same_scale_name_are_computed_the_same_way(tmp_path, pattern):
    # MINOR 2. catches: a third bucket (some messages read with emotions, some without, in one number), or a
    # "words" day that reads the emotions its messages happened to have. For every pattern of which messages
    # the emotion model read: a day named "words" reads exactly what the same day reads with NO emotions at all;
    # a day named "emotions" had every message read by it
    rows = [r if keep else _strip_emotions([r])[0] for r, keep in zip(_COVER_ROWS, pattern)]
    rec = {**_count(tmp_path / "a", *rows), "date": DAY.isoformat(), "praise": 1}
    bare = {**_count(tmp_path / "b", *_strip_emotions(rows)), "date": DAY.isoformat(), "praise": 1}
    scales, sig = C.signal_scales(rec, intent=True), C.day_signals(rec, intent=True)
    # §4VU: warmth's is the one scale named for it (humour reads its own work, under one name)
    assert scales["warmth"].split("/")[-1] == ("emotions" if all(pattern) else "words") and scales["humour"] == ""
    if not all(pattern):
        assert scales == C.signal_scales(bare, intent=True)
        assert (sig["warmth"], sig["humour"]) == (C.day_signals(bare, intent=True)["warmth"],
                                                  C.day_signals(bare, intent=True)["humour"])


def test_the_records_keys_stay_after_the_switch_is_turned_off(tmp_path, monkeypatch):
    # MINOR 4 (decided: kept). catches: a day closed after GHOST_INTENT=0 dropping the readings the journal mode
    # made that day — they were made; the character reads them only while its switch is on
    _journal(tmp_path, _row(_at(0), "question"), _row(_at(1), "banter", text="haha"), _row(_at(2), "advice"))
    monkeypatch.setenv("GHOST_INTENT", "0")
    rec = D.build_day(tmp_path, DAY, tz=UTC)
    assert set(rec) == OLD_KEYS | INTENT_KEYS and rec["intent_rated"] == 3
    assert C.signal_scales(rec) == C.signal_scales(_strip(rec), intent=False)


def test_the_one_message_rule_counts_the_praise_checks_thanks_as_messages():
    # MINOR 5. catches: the one-message rule reading ``talk_read`` for warmth — the praise check's thanks the
    # reading missed are messages read too: 3 read + 2 such thanks, warm 1 + 2 → 0.6 over 5 messages = 3
    # messages off a usual 0 (clear); over 3 it would be 1.8, under one message's reach
    norm = [_talk(i, read=4, warm=0, cold=0, banter=0) for i in range(C.BASE_DAYS)]
    day = _talk(C.BASE_DAYS, read=3, warm=1, cold=0, banter=0, praise=2)
    assert C.day_signals(day, intent=True)["warmth"] == pytest.approx(0.6)
    assert C.day_pulls(norm + [day], intent=True) == {day["date"]: {"warmth": 1}}


def _gate(minute, text="ok thanks"):
    """A message the service's language gate refused: sentiment "unknown", never an intent reading."""
    return _row(_at(minute), text=text, sent="unknown", held="not English")


@pytest.mark.parametrize("rows,new", [
    ([_row(_at(i), "question") for i in range(4)] + [_gate(10 + i) for i in range(3)], True),
    ([_row(_at(i), "question") for i in range(2)] + [_row(_at(10 + i)) for i in range(4)], False),
    ([_row(_at(i), "question") for i in range(3)] + [_row(_at(10 + i)) for i in range(2)], False),
    ([_row(_at(i), "question") for i in range(3)] + [_row(_at(10))] + [_gate(20 + i) for i in range(5)], True),
    ([_row(_at(i), "question") for i in range(2)] + [_gate(10 + i) for i in range(4)], False),
    ([_row(_at(i), "question") for i in range(2)] + [_row(_at(10))], False),      # 2 of 3 covered, but 2 read
])
def test_the_cover_counts_the_messages_the_service_could_read(tmp_path, rows, new):
    # review r3 (1). catches: the gate's refusals ("great", "do it", "ok thanks" — never an intent, by design)
    # counted as unread messages, so a day of short messages falls back to the old scales; the minimum counting
    # unread or refused messages instead of the ones read (2 read is never enough, whatever else the day held)
    rec = {**_count(tmp_path, *rows), "date": DAY.isoformat(), "own": {"clean_turns": 5}}
    scales = C.signal_scales(rec, intent=True)
    assert scales["warmth"].startswith("intent/") is new and scales["humour"] == ""      # §4VU: warmth's scale only
    if not new:
        assert scales == C.signal_scales(rec, intent=False)


@pytest.mark.parametrize("emotions", [None, 0])
@pytest.mark.parametrize("read", [3, 4])
def test_warmth_has_a_number_from_three_messages_on_either_count(read, emotions):
    # review r3 (2). catches: the intent scale's floor of WARMTH_MIN_MSGS messages moved (on the emotion counts
    # or on the words-only counts): a 3-message day is the owner's usual and must have its number. (§4VU: first
    # written for humour's banter scale, which is gone — the joking counts give humour no number)
    rec = _talk(0, read=read, warm=2, banter=2, emotions=emotions, talk_warm_words=1, talk_banter_words=1)
    name = C.signal_scales(rec, intent=True)["warmth"]
    assert name.endswith("/emotions" if emotions is None else "/words")
    assert C.day_signals(rec, intent=True)["warmth"] == pytest.approx((2 if emotions is None else 1) / read)
    assert C.day_signals(rec, intent=True)["humour"] is None


