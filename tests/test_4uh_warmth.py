"""§4UH-warmth / §4UH-lean (2026-11-12, operator: "separate them", "make it stronger", "proceed" on the emotion model).

* the day record counts the owner's rated messages, the warm ones and the annoyed ones (``owner_tones``) —
  never a word;
* warmth reads those counts (thanks and tone on days before them); thumbs and corrections are directness only;
* the lean is 0.25 a step.
"""
from __future__ import annotations

import datetime
import json

import pytest

from ghost_agent.selfhood import character as C  # noqa: E402
from ghost_agent.selfhood import days as D  # noqa: E402
from ghost_agent.selfhood import mood as M  # noqa: E402
from ghost_agent.selfhood import sentiment as SE  # noqa: E402

UTC = datetime.timezone.utc
# ── the day record: how the owner talked ───────────────────────────────────

def _journal(home, *rows):
    p = home / D.SELFHOOD_REL / SE.JOURNAL_FILENAME
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _row(ts, emotions, held="", label="positive"):
    return {"ts": ts, "label": label, "emotions": emotions, "held": held, "text": "SECRET WORDS"}


DAY = datetime.date(2026, 11, 13)


def test_owner_tones_counts_rated_warm_and_cold_messages_of_the_mood_day(tmp_path):
    home = tmp_path
    _journal(home,
             _row("2026-11-13T09:00:00+00:00", {"gratitude": 0.99}),
             _row("2026-11-13T10:00:00+00:00", {"annoyance": 0.7, "approval": 0.6}),     # both sides
             _row("2026-11-13T11:00:00+00:00", {"curiosity": 0.8, "neutral": 0.3}),     # read, neither side
             _row("2026-11-13T12:00:00+00:00", {"gratitude": 0.49}),                    # under the line
             _row("2026-11-14T03:30:00+00:00", {"gratitude": 0.9}),                     # before 04:00: still the 13th
             _row("2026-11-14T04:30:00+00:00", {"gratitude": 0.9}),                     # the next mood day
             _row("2026-11-13T14:00:00+00:00", None, label="unknown"),                    # not read by the model
             {"ts": "2026-11-13T15:00:00+00:00", "label": "positive"},                    # before §4UH-warmth
             _row("2026-11-13T16:00:00+00:00", {"gratitude": "x"}),                       # a damaged number
             _row("not a time", {"gratitude": 0.9}))
    # rated: 09, 10, 11, 12, 03:30, damaged (16:00) = 6; warm: 09, 10, 03:30 = 3; cold: 10 = 1; thanks: 09, 03:30 = 2
    assert D.owner_tones(home, DAY, tz=UTC) == (6, 3, 1, 2)


def test_the_rotated_journal_is_read_too(tmp_path):
    _journal(tmp_path, _row("2026-11-13T09:00:00+00:00", {"gratitude": 0.9}))
    p = tmp_path / D.SELFHOOD_REL / SE.JOURNAL_FILENAME
    p.rename(p.with_name(p.name + ".1"))
    _journal(tmp_path, _row("2026-11-13T10:00:00+00:00", {"joy": 0.9}))
    assert D.owner_tones(tmp_path, DAY, tz=UTC) == (2, 2, 0, 1)


def test_owner_tones_without_a_journal_or_a_home(tmp_path):
    assert D.owner_tones(tmp_path, DAY, tz=UTC) == (0, 0, 0, 0)
    assert D.owner_tones(None, DAY, tz=UTC) == (0, 0, 0, 0)


def test_the_day_record_carries_the_counts_and_no_words(tmp_path):
    home = tmp_path
    _journal(home, _row("2026-11-13T09:00:00+00:00", {"gratitude": 0.99}))
    rec = D.build_day(home, DAY, tz=UTC)
    assert (rec["msgs_rated"], rec["msgs_warm"], rec["msgs_cold"], rec["msgs_thanks"]) == (1, 1, 0, 1)
    assert "SECRET" not in json.dumps(rec)


# ── warmth and directness read different things ────────────────────────────

def _rec(**kw):
    base = {"date": "2026-11-13", "thumbs_up": 0, "thumbs_down": 0, "corrections": 0, "praise": 0, "tone_up": 0,
            "tone_down": 0, "own": {}, "shades": {}}
    base.update(kw)
    return base


def test_no_signal_feeds_both_warmth_and_directness():
    for key in ("thumbs_up", "thumbs_down", "corrections"):
        s = C.day_signals(_rec(**{key: 3}))
        assert s["warmth"] is None, key
        # §4VU: directness reads two numbers — the answers faulted and the answers approved — and a thumb or a
        # correction is on exactly one of them
        mine = "approved" if key == "thumbs_up" else "faulted"
        other = "faulted" if mine == "approved" else "approved"
        # … and on a day with no answer counted the other number says nothing (review r4: three thumbs up are
        # not three answers without a fault)
        assert s[mine] == 1.0 and s[other] is None, key
        full = C.day_signals(_rec(**{key: 3, "msgs_rated": 6}))
        assert full[mine] == 0.5 and full[other] == 0.0, key
    for key, kw in (("praise", {"praise": 3}), ("tone", {"tone_up": 3}), ("emotions", {"msgs_rated": 3, "msgs_warm": 3})):
        s = C.day_signals(_rec(**kw))
        # §4VU: directness reads every day that had answers, so it is "no signal" only without them; what it
        # must not do is change with the warm side — the same day with nothing warm on it reads the same
        plain = C.day_signals(_rec(**{k: (v if k == "msgs_rated" else 0) for k, v in kw.items()}))
        assert s["warmth"] is not None, key
        for name in ("faulted", "approved"):
            assert s[name] == plain[name], (key, name)
            assert s[name] == (0.0 if "msgs_rated" in kw else None), (key, name)


def test_a_good_thumbs_day_moves_directness_and_not_warmth():
    start = datetime.date(2026, 10, 1)
    usual = [dict(_rec(thumbs_up=1, thumbs_down=1, msgs_rated=4, msgs_warm=1),
                  date=(start + datetime.timedelta(days=i)).isoformat()) for i in range(6)]
    good = dict(_rec(thumbs_up=6, msgs_rated=4, msgs_warm=1), date=(start + datetime.timedelta(days=6)).isoformat())
    pulls = C.day_pulls(usual + [good])
    # §4VU: six thumbs up and no thumbs down, against a usual of one each in four answers — clearly more approved,
    # clearly fewer faulted; warmth (one warm message in four, as every day) is not pulled at all
    assert pulls == {good["date"]: {"approved": 1, "faulted": -1}}


def test_the_signal_words_say_what_each_dial_reads():
    assert "thumbs" not in C.SIGNAL_WORDS["warmth"] and "talked" in C.SIGNAL_WORDS["warmth"]
    assert "thumb" not in C.SIGNAL_WORDS["warmth"]
    assert "thumbed up" in C.SIGNAL_WORDS["directness"] and "corrected or thumbed down" in C.SIGNAL_WORDS["directness"]


# ── the lean is stronger ───────────────────────────────────────────────────

def test_the_lean_step_is_a_quarter_and_bounded_at_half():
    assert C.LEAN_STEP == 0.25
    ev = M.Event(-0.2, 0.0, "a call failed", M.KIND_TURN)
    assert C.lean(ev, {"warmth": 0, "humour": 2, "directness": 0}).dp == pytest.approx(-0.1)
    assert C.lean(ev, {"warmth": 0, "humour": -9, "directness": 0}).dp == pytest.approx(-0.3)
    thanks = M.Event(0.2, 0.0, "thanks", M.KIND_PRAISE)
    assert C.lean(thanks, {"warmth": 2, "humour": 0, "directness": 0}).dp == pytest.approx(0.3)
    assert C.lean(thanks, {"warmth": -2, "humour": 0, "directness": 0}).dp == pytest.approx(0.1)


# ── review: the two warmth scales are never compared with each other ────────

def _dated(recs, start=datetime.date(2026, 10, 1)):
    return [dict(r, date=(start + datetime.timedelta(days=i)).isoformat()) for i, r in enumerate(recs)]


def test_ordinary_new_days_do_not_read_worse_than_an_old_norm_of_good_days():
    """The review's case: old days carry warmth only when they had thanks (None otherwise), so their norm is
    high; new days are read every day. Judged only against their own scale, a week of ordinary new days pulls
    nothing until it has ``BASE_MIN`` of its own, and then only against itself."""
    old = [_rec(praise=2) if i % 2 else _rec() for i in range(21)]
    new = [_rec(msgs_rated=8, msgs_warm=w) for w in (2, 1, 2, 0, 1, 2, 1)]
    days = _dated(old + new)
    pulls = C.day_pulls(days)
    first_new = {d["date"] for d in days[21:21 + C.BASE_MIN]}
    assert not any(p.get("warmth") for date, p in pulls.items() if date in first_new)
    downs = sum(1 for d in days[21:] if (pulls.get(d["date"]) or {}).get("warmth") == -1)
    assert downs <= 1
    state = {"dials": {"warmth": -1, "humour": 0, "directness": 0}, "pins": [], "changed": {}}
    assert [m for m in C.propose(days, state, [], days[-1]["date"]) if m["dial"] == "warmth"] == []


def test_a_new_day_is_judged_against_new_days():
    days = _dated([_rec(msgs_rated=6, msgs_warm=1)] * C.STAND_MIN_DAYS + [_rec(msgs_rated=6, msgs_warm=3)])
    assert C.day_pulls(days) == {days[-1]["date"]: {"warmth": 1}}
    assert C.day_pulls(days[1:]) == {}                         # §4XN: one usual day short of a standing
    assert C.signal_scales(days[0])["warmth"] == "emotions" and C.signal_scales(_rec())["warmth"] == "counts"
    assert C.signal_scales({"msgs_rated": True})["warmth"] == "counts"


def test_thanks_the_model_did_not_read_still_count():
    """Greek thanks: the praise check counts them, the English-only emotion model does not."""
    # §4UP: a share — the Greek thanks are messages too (3 of 1 + 3 read)
    greek_day = _rec(praise=3, msgs_rated=1, msgs_warm=0, msgs_thanks=0)
    assert C.day_signals(greek_day)["warmth"] == 0.75
    english_day = _rec(praise=2, msgs_rated=3, msgs_warm=2, msgs_thanks=2)     # the same thanks, read: once
    assert C.day_signals(english_day)["warmth"] == pytest.approx(2 / 3)


# ── the logs (operator: "would be nice to have it") ──────────────────────────

def test_the_day_record_line_says_how_the_owner_talked_in_counts():
    line = D.day_line(dict(_rec(msgs_rated=6, msgs_warm=2, msgs_cold=1, msgs_thanks=1), shades={}))
    assert "your messages: 6 read for emotion, 2 warm, 1 annoyed" in line
    assert "your messages: 1 read for emotion, 1 warm, 0 annoyed" in D.day_line(_rec(msgs_rated=1, msgs_warm=1))
    assert "your messages" not in D.day_line(_rec())


def test_the_pull_line_matches_the_rule_and_says_when_there_is_no_norm(monkeypatch):
    monkeypatch.setattr(C, "LEVEL", ())      # rule 6: the standing rule's line, read on warmth as it was built
    days = _dated([_rec(msgs_rated=6, msgs_warm=1)] * C.STAND_MIN_DAYS + [_rec(msgs_rated=6, msgs_warm=3)])
    line = C.pull_line(days, days[-1]["date"])
    assert line.startswith(days[-1]["date"] + " vs usual: ")
    assert "warmth 0.50, not enough days yet to compare (needs 10)" in C.pull_line(days[1:], days[-1]["date"])
    # §4VU: six answers and nothing judged is an ordinary day for directness (0 against a usual of 0)
    assert "warmth higher (0.50 vs 0.17), pulls up" in line and ("directness: corrected or thumbed down about usual (0% of answers vs 0%); "
                                                               "thumbed up about usual (0% of answers vs 0%)") in line
    # §4VU review r5: two answers and nothing judged is a day too — an ordinary one, counted for a third
    thin = _dated([_rec(msgs_rated=6, msgs_warm=1)] * 6 + [_rec(msgs_rated=2, msgs_warm=2)])
    assert C.pull_line(thin, thin[-1]["date"]).endswith(
        "thumbed up about usual (0% of answers vs 0%) (a thin day: counts 0.3)")
    none = _dated([_rec(msgs_rated=6, msgs_warm=1)] * 6 + [_rec()])
    assert "directness no signal today" in C.pull_line(none, none[-1]["date"])    # no answer at all
    assert C.day_pulls(days) == {days[-1]["date"]: {"warmth": 1}}
    first = C.pull_line(days, days[0]["date"])
    assert "warmth 0.17, not enough days yet to compare (needs 10)" in first
    more = _dated([_rec(msgs_rated=6, msgs_warm=1)] * (C.STAND_MIN_DAYS + 1))
    usual = C.pull_line(more, more[-1]["date"])
    assert "warmth about usual (0.17 vs 0.17)" in usual


def test_the_pull_line_never_raises(monkeypatch):
    monkeypatch.setattr(C, "LEVEL", ())      # rule 6: the standing rule's line, read on warmth as it was built
    assert isinstance(C.pull_line(None, "2026-11-13"), str)
    assert isinstance(C.pull_line([{"date": "2026-11-13", "msgs_rated": "x", "praise": object()}], "2026-11-13"), str)
    assert C.pull_line([], "2026-11-13") == "2026-11-13 vs usual: warmth no signal today · humour no signal today · directness no signal today"
