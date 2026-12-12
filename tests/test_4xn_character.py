"""§4XN (review 2026-12-12): the character's dials on real days.

Measured on the owner's 21 days on the live scales and 3,000 days resampled from them: warmth and directness never
moved and humour only went down. Rules 4 to 6:

* humour reads where the days since the dial's last change STAND among its usual days before them
  (``character._window_standings``) — one bar both ways, nothing that favours a direction;
* warmth (rule 6, the last part of this file) follows the LEVEL of the owner's messages — the share that sounded
  warm (``days.owner_said``: the ``said_*`` counts of a day record), pooled over a month, on a scale of its own.
  Rules 4 and 5 read warmth by its days' standing too; the tests that still do ask for ``by_standing``;
* humour reads the share of its turns that went through clean;
* directness keeps its rule; its answers also count the messages whose tone was read;
* the replay of the path computes without the lock; every count goes through one capping reader; a move whose log
  row cannot be written is not made; the tastes line is heard when every dial is at 0.

Every name and message here is invented (the tree is published)."""
from __future__ import annotations

import copy
import datetime
import itertools
import json
import logging
import os
import random
import threading

import pytest

from ghost_agent.selfhood import character as C
from ghost_agent.selfhood import days as D
from ghost_agent.selfhood import sentiment as SE
from ghost_agent.selfhood import tastes as T

UTC = datetime.timezone.utc
DAY0 = datetime.date(2027, 3, 1)
V = D.SAID_COUNT_VERSION


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("GHOST_CHARACTER", raising=False)
    monkeypatch.delenv("GHOST_INTENT", raising=False)
    C._MEMO.clear()


@pytest.fixture
def by_standing(monkeypatch):
    """Rule 6 reads warmth as a LEVEL (the tests at the end of this file). The STANDING rule — humour's — does
    not care which dial it moves, and warmth's own day number (``day_signals``) is still worked out: the tests
    that ask for this fixture read warmth by the standing rule too, as rules 4 and 5 did, so that the rule's
    arithmetic is pinned on two signals of different shape. What ships for warmth is tested without it."""
    monkeypatch.setattr(C, "LEVEL", ())


def _date(i) -> str:
    return (DAY0 + datetime.timedelta(days=i)).isoformat()


def _day(i, *, said=None, clean=0, trouble=0, **kw):
    """A day record as rule 4 reads it. ``said``: (read, upbeat, unhappy) of the owner's messages."""
    rec = {"date": _date(i), "thumbs_up": 0, "thumbs_down": 0, "corrections": 0, "praise": 0, "tone_up": 0,
           "tone_down": 0, "manners": [], "own": {"trouble": trouble, "clean_turns": clean}, "shades": {}}
    if said is not None:
        rec.update(said_read=said[0], said_upbeat=said[1], said_unhappy=said[2], said_version=V)
    rec.update(kw)
    return rec


def _redate(recs):
    return [dict(copy.deepcopy(r), date=_date(i)) for i, r in enumerate(recs)]


def _state(warmth=0, humour=0, directness=0, pins=(), changed=None):
    return {"dials": {"warmth": warmth, "humour": humour, "directness": directness}, "pins": list(pins),
            "changed": dict(changed or {})}


def _walk(days, dial, start=0, since="", rows=None):
    """The daily rule run day after day for ONE dial (the others pinned): (where it ends, [(day index, from,
    to)]) — each move starts the dial's evidence again and is in the log the next day reads (``rows``), as the
    live rule does."""
    others = [d for d in C.DIALS if d != dial]
    at, changed, moves = start, ({dial: since} if since else {}), []
    rows = [] if rows is None else rows
    for i in range(len(days)):
        state = {"dials": {**{d: 0 for d in others}, dial: at}, "pins": others, "changed": dict(changed)}
        for mv in C.propose(days[:i + 1], state, rows, days[i]["date"]):
            assert mv["dial"] == dial
            at, changed[dial] = mv["to"], days[i]["date"]
            moves.append((i, mv["from"], mv["to"]))
            rows.append({"at": days[i]["date"] + "T12:00:00Z", "kind": C.KIND_MOVE, "rule": C.RULE_VERSION, **mv})
    return at, moves


def _home(tmp_path):
    (tmp_path / C.SELFHOOD_REL).mkdir(parents=True, exist_ok=True)
    return tmp_path


def _now_after(days, hours=3):
    last = datetime.date.fromisoformat(days[-1]["date"]) + datetime.timedelta(days=1)
    return datetime.datetime(last.year, last.month, last.day, 12, tzinfo=UTC) + datetime.timedelta(hours=hours)


# ── a day's standing among its usual days ───────────────────────────────────

def test_a_standing_counts_the_usual_days_a_day_is_clearly_better_and_worse_than():
    usual = [(0.5, 1.0)] * 4
    assert C._standing_of(0.8, 1.0, usual) == 1.0 and C._standing_of(0.2, 1.0, usual) == -1.0
    # better than two, worse than one, a tie with one: (2 − 1) / 4 — over ALL the usual days, the ties included
    assert C._standing_of(0.5, 1.0, [(0.2, 1.0), (0.3, 1.0), (0.9, 1.0), (0.5, 1.0)]) == 0.25
    assert C._standing_of(0.5, 1.0, []) == 0.0
    # a tenth of the day is a tie; more than a tenth is not (catches: > read as >=, the margin dropped or doubled)
    assert C.STAND_MARGIN == 0.1
    assert C._standing_of(0.5, 1.0, [(0.4, 1.0)]) == 0.0 and C._standing_of(0.4, 1.0, [(0.5, 1.0)]) == 0.0
    assert C._standing_of(0.51, 1.0, [(0.4, 1.0)]) == 1.0 and C._standing_of(0.39, 1.0, [(0.5, 1.0)]) == -1.0
    assert C._standing_of(0.5, 1.0, [(0.45, 1.0)]) == 0.0
    assert C._standing_of(0.8, 1.0, [(0.7, 1.0)]) == 0.0                     # 0.8 − 0.7 is 0.10000000000000009
    # each comparison counts by the THINNER of the two days
    assert C._standing_of(0.8, 0.6, usual) == pytest.approx(0.6)
    assert C._standing_of(0.8, 1.0, [(0.5, 0.2), (0.5, 1.0)]) == pytest.approx(0.6)
    assert C._standing_of(0.2, 0.5, [(0.5, 0.2), (0.5, 1.0)]) == pytest.approx(-0.35)


def test_two_days_compared_read_the_same_from_either_side():
    # what makes a steady owner add up to nothing: a against b is b against a with the sign turned, at any weights.
    # catches: a weight taken from one side only, a margin applied one way
    rnd = random.Random(7)
    for _ in range(300):
        a, b = (round(rnd.random(), 2), round(rnd.random(), 2)), (round(rnd.random(), 2), round(rnd.random(), 2))
        assert C._standing_of(a[0], a[1], [b]) == -C._standing_of(b[0], b[1], [a])


def test_the_usual_days_are_the_ones_before_the_evidence_not_before_each_day(by_standing):
    # world it fails in: the usual taken before EACH day — the second better day is then set against the first
    # (a tie) and stands lower, and a better fortnight after a mostly-good history never added up to a step
    days = [_day(i, clean=5, trouble=5) for i in range(21)] + [_day(21 + i, clean=8, trouble=2) for i in range(4)]
    stand, scales = C._window_standings(days, "humour", days[20]["date"])
    assert stand == {days[i]["date"]: 1.0 for i in range(21, 25)} and scales == [""] * 4
    # with no change recorded the evidence is the last EVIDENCE_DAYS days, the usual the days before THOSE
    long = [_day(i, clean=5, trouble=5) for i in range(30)] + [_day(30 + i, clean=8, trouble=2) for i in range(10)]
    stand, _ = C._window_standings(long, "humour", "")
    assert list(stand) == [d["date"] for d in long[-C.EVIDENCE_DAYS:]] and C.EVIDENCE_DAYS == 14
    assert [stand[d["date"]] for d in long[-14:]] == [0.0] * 4 + [1.0] * 10
    # … and no further back than STAND_USUAL_DAYS days before the evidence: a bad stretch older than that is not
    # its usual (review round 1: nine weeks — at three, a short better stretch WAS the usual three weeks later)
    assert C.STAND_USUAL_DAYS == 63
    old = ([_day(i, clean=0, trouble=10) for i in range(10)] + [_day(10 + i, clean=5, trouble=5) for i in range(63)]
           + [_day(73 + i, clean=5, trouble=5) for i in range(14)])
    assert set(C._window_standings(old, "humour", "")[0].values()) == {0.0}
    shorter = old[:20] + old[21:]                      # one day fewer: the 63 now reach ONE of the bad days
    got = C._window_standings(shorter, "humour", "")[0]
    assert len(got) == 14 and list(got.values()) == [pytest.approx(1 / 63)] * 14


def test_the_evidence_is_only_the_days_after_the_dials_last_change(by_standing):
    days = [_day(i, clean=5, trouble=5) for i in range(21)] + [_day(21 + i, clean=8, trouble=2) for i in range(6)]
    # changed on the third better day: three days of evidence, set against the 24 before THEM (three better ones
    # among those: ties)
    stand, _ = C._window_standings(days, "humour", days[23]["date"])
    assert list(stand) == [d["date"] for d in days[24:]]
    assert list(stand.values()) == [pytest.approx(21 / 24)] * 3
    assert C._window_standings(days, "humour", days[-1]["date"]) == ({}, [])


def test_a_standing_needs_ten_usual_days_on_the_same_scale(by_standing):
    assert C.STAND_MIN_DAYS == 10
    for usual, has in ((9, False), (10, True)):
        days = [_day(i, clean=5, trouble=5) for i in range(usual)] + [_day(usual + i, clean=9, trouble=1)
                                                                      for i in range(4)]
        stand, _ = C._window_standings(days, "humour", days[usual - 1]["date"])
        assert bool(stand) is has, usual
        assert bool(C.propose(days, _state(pins=["warmth", "directness"], changed={"humour": days[usual - 1]["date"]}),
                              [], days[-1]["date"])) is has
    # usual days that carry no number (two turns) are not usual days
    thin = [_day(i, clean=1, trouble=1) for i in range(15)] + [_day(15 + i, clean=5, trouble=5) for i in range(9)]
    days = thin + [_day(24 + i, clean=9, trouble=1) for i in range(4)]
    assert C._window_standings(days, "humour", days[23]["date"]) == ({}, [])
    # warmth: a day on another scale (counted under other rules) is no usual day of this one
    tone = [_day(i, said=(8, 1, 0)) for i in range(12)]
    other = [_day(12 + i, said=(8, 4, 0), said_version=V + 1) for i in range(4)]
    assert C._window_standings(tone + other, "warmth", tone[-1]["date"]) == ({}, [])
    same = [_day(12 + i, said=(8, 4, 0)) for i in range(4)]
    stand, scales = C._window_standings(tone + same, "warmth", tone[-1]["date"])
    assert set(stand.values()) == {1.0} and scales == [f"tone/{V}"] * 4


# ── the rule: one bar both ways ─────────────────────────────────────────────

def test_a_step_needs_the_bar_and_the_bar_is_the_same_up_and_down_from_every_position(by_standing):
    # world it fails in (rule 3): the step toward 0 asked for less than the step away, so a steady owner wore
    # every position back to 0. catches: SHIFT_STEP changed, >= read as >, a second bar for either direction
    assert C.SHIFT_STEP == 2.0
    usual = [_day(i, clean=5, trouble=5) for i in range(21)]
    since = {"humour": usual[-1]["date"]}
    for better, way in (((8, 2), 1), ((2, 8), -1)):
        three = usual + [_day(21 + i, clean=better[0], trouble=better[1]) for i in range(3)]
        four = usual + [_day(21 + i, clean=better[0], trouble=better[1]) for i in range(4)]
        for at in range(-C.LIMIT, C.LIMIT + 1):
            state = _state(humour=at, pins=["warmth", "directness"], changed=since)
            assert C.propose(three, state, [], three[-1]["date"]) == []                     # √3 = 1.73
            got = [(m["from"], m["to"], m["shift"]) for m in C.propose(four, state, [], four[-1]["date"])]
            assert got == ([] if at == way * C.LIMIT else [(at, at + way, way * 2.0)]), (at, way)   # √4 = 2.0
    # … and just under it nothing moves: four days above 20 of the 21 usual days read 4 × 20/21 / 2 = 1.90
    mixed = usual[:20] + [_day(20, clean=8, trouble=2)] + [_day(21 + i, clean=8, trouble=2) for i in range(4)]
    assert C.propose(mixed, _state(humour=1, pins=["warmth", "directness"], changed=since), [],
                     mixed[-1]["date"]) == []


def test_a_tone_move_is_worded_from_the_tone_and_lists_its_clear_days(by_standing):
    usual = [_day(i, said=(8, 1, 0)) for i in range(21)]
    days = usual + [_day(21 + i, said=(8, 4, 0)) for i in (0, 1, 2)] + [_day(24, said=(8, 0, 2))] + [
        _day(25 + i, said=(8, 4, 0)) for i in range(4)]
    state = _state(warmth=-1, pins=["humour", "directness"], changed={"warmth": usual[-1]["date"]})
    (mv,) = C.propose(days, state, [], days[-1]["date"])
    # 7 days above every usual day, 1 below every one: (7 − 1) / √8 = 2.12
    assert mv["why"] == ("8 days read better than the usual days before them (their standing among those days "
                         "adds up to 2.1, a step needs 2.0; 7 clearly better, 1 the other way), in "
                         "how the owner's messages to it sounded (upbeat, warm or thankful ones against unhappy "
                         "or annoyed ones)")
    assert (mv["from"], mv["to"], mv["days_read"], mv["shift"]) == (-1, 0, 8, 2.12)
    assert mv["days_down"] == [days[24]["date"]] and mv["days_up"] == [d["date"] for d in days[21:24] + days[25:]]
    # the same days the other way round, from the other side: the mirror move
    flipped = ([_day(i, said=(8, 0, 1)) for i in range(21)] + [_day(21 + i, said=(8, 0, 4)) for i in (0, 1, 2)]
               + [_day(24, said=(8, 2, 0))] + [_day(25 + i, said=(8, 0, 4)) for i in range(4)])
    (dn,) = C.propose(flipped, dict(state, dials={"warmth": 1, "humour": 0, "directness": 0}), [],
                      flipped[-1]["date"])
    assert (dn["from"], dn["to"], dn["shift"]) == (1, 0, -2.12) and "8 days read worse than" in dn["why"]
    assert "7 clearly worse, 1 the other way" in dn["why"]
    assert dn["days_up"] == [flipped[24]["date"]] and len(dn["days_down"]) == 7
    # days read on the tone scale and days from before it: both said
    assert C.signal_words("warmth", [f"tone/{V}", "emotions"]) == (
        C.TONE_SIGNAL_WORDS["warmth"] + ", and on the days recorded before that was counted, "
        + C.SIGNAL_WORDS["warmth"])
    assert C.signal_words("warmth", ["emotions"]) == C.SIGNAL_WORDS["warmth"]
    assert C.signal_words("humour", ["", ""]) == C.SIGNAL_WORDS["humour"]


#: a steady owner, as skewed as the real one: most days all clean and a few bad; most days a little upbeat
_POOL_WORK = [(5, 0)] * 9 + [(7, 0)] * 3 + [(6, 1)] * 3 + [(4, 1)] * 2 + [(3, 2)] * 2 + [(5, 5)] + [(2, 0)]
_POOL_SAID = [(8, 1, 0)] * 6 + [(10, 2, 0)] * 4 + [(6, 0, 0)] * 4 + [(9, 3, 0)] * 2 + [(8, 1, 1)] * 2 + [
    (12, 0, 2)] + [(5, 2, 0)] + [(2, 0, 0)]


def _steady(seed, n):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        (c, t), s = rnd.choice(_POOL_WORK), rnd.choice(_POOL_SAID)
        out.append(_day(i, said=s, clean=c, trouble=t))
    return out


def test_a_steady_owner_wears_no_dial_down_and_none_up(by_standing):
    # THE finding (F1). World it fails in (rule 3): humour's best day was worth one spread and a bad one two and a
    # half, and the way back to 0 asked for less — on days drawn from ONE pool humour went +1 → 0 in every long
    # run and never up. Here: 10 runs × 100 days a dial, from a position the owner might have set. Pinned on fixed
    # seeds; the full simulation (200 runs × 150 days resampled from real days) is in the reference
    ups = {"warmth": 0, "humour": 0}
    downs = dict(ups)
    still = dict(ups)
    for seed in range(10):
        days = _steady(seed, 100)
        for dial, start in (("warmth", -1), ("humour", 1)):
            at, moves = _walk(days, dial, start=start)
            ups[dial] += sum(1 for _i, a, b in moves if b > a)
            downs[dial] += sum(1 for _i, a, b in moves if b < a)
            still[dial] += 0 if moves else 1
            assert abs(at - start) <= 1, (seed, dial, moves)
    for dial in ups:
        assert still[dial] >= 7, (dial, still)                               # most runs: no move at all
        assert ups[dial] + downs[dial] <= 4 and abs(ups[dial] - downs[dial]) <= 2, (dial, ups, downs)


def test_a_position_the_owner_set_is_not_worn_back_by_ordinary_days(by_standing):
    # catches: a pull toward 0 (or toward the start) — on a steady owner an extreme position stays where it is
    for seed in range(6):
        days = _steady(100 + seed, 80)
        for dial, start in (("humour", 2), ("humour", -2), ("warmth", 2), ("warmth", -2)):
            at, moves = _walk(days, dial, start=start, since=days[24]["date"])
            assert abs(at - start) <= 1 and len(moves) <= 1, (seed, dial, moves)
    back = sum(1 for seed in range(6) for dial, start in (("humour", 2), ("warmth", -2))
               if _walk(_steady(100 + seed, 80), dial, start=start, since=_date(24))[1])
    assert back <= 1


# ── humour: the share of its turns that went through clean ──────────────────

def test_humour_is_the_share_of_clean_turns_and_counts_in_full_from_five():
    assert C.day_signals(_day(0, clean=4, trouble=1))["humour"] == 0.8
    assert C.day_signals(_day(0, clean=5, trouble=0))["humour"] == 1.0
    assert C.day_signals(_day(0, clean=0, trouble=3))["humour"] == 0.0
    # pride and relief are not turns (they made a perfect day worth more than 1 and the scale lopsided)
    assert C.day_signals(_day(0, clean=4, trouble=1, shades={"proud": 3, "relieved": 2}))["humour"] == 0.8
    assert C.WORK_MIN_TURNS == 3 and C.day_signals(_day(0, clean=2, trouble=0))["humour"] is None
    assert C.day_signals(_day(0, clean=2, trouble=1))["humour"] == pytest.approx(2 / 3)
    assert C.WORK_FULL_TURNS == 5
    assert [C._day_weight(_day(0, clean=c, trouble=1), "humour") for c in (1, 2, 3, 4, 9)] == [
        0.4, 0.6, 0.8, 1.0, 1.0]


#: the history the humour stretches start from: three weeks of 5-turn days, a third without one failed call
_WORK_HISTORY = [(5, 0), (4, 1), (4, 1)] * 8


def _work_days(pattern, n=24):
    hist = [_day(i, clean=c, trouble=t) for i, (c, t) in enumerate(_WORK_HISTORY)]
    return hist + [_day(len(hist) + i, clean=pattern[i % len(pattern)][0], trouble=pattern[i % len(pattern)][1])
                   for i in range(n)]


def test_humour_moves_up_on_a_better_stretch_and_down_on_a_worse_one_at_five_turns_a_day():
    # acceptance (2): reachable on days of 5 work turns. World it fails in (rule 3): "up" never happened
    since = _date(len(_WORK_HISTORY) - 1)
    for start in (-1, 0, 1):
        at, moves = _walk(_work_days([(5, 0)]), "humour", start=start, since=since)
        assert moves and moves[0][1:] == (start, start + 1), (start, moves)
        assert moves[0][0] - len(_WORK_HISTORY) + 1 <= 10                    # within ten days of the change
        at, moves = _walk(_work_days([(3, 2)]), "humour", start=start, since=since)
        assert moves and moves[0][1:] == (start, start - 1), (start, moves)
        assert moves[0][0] - len(_WORK_HISTORY) + 1 <= 6
    # … and realistic days that are NOT a change move nothing: the history going on, a bad day among good ones,
    # days too short to say anything
    for pattern in ([(5, 0), (4, 1), (4, 1)], [(4, 1)], [(5, 0), (5, 0), (1, 4), (4, 1), (4, 1), (5, 0), (4, 1)],
                    [(2, 0)], [(1, 1)], [(10, 2), (8, 2), (4, 1)]):
        for start in (-1, 1):
            assert _walk(_work_days(pattern, 30), "humour", start=start, since=since) == (start, []), pattern


def test_one_terrible_day_or_one_perfect_one_never_moves_humour():
    hist = [_day(i, clean=4, trouble=1) for i in range(24)]
    for odd in ((0, 9), (9, 0)):
        days = hist + [_day(24, clean=odd[0], trouble=odd[1])] + [_day(25 + i, clean=4, trouble=1)
                                                                  for i in range(13)]
        for start in (-2, 0, 2):
            assert _walk(days, "humour", start=start, since=hist[-1]["date"]) == (start, [])


# ── warmth: how the owner's messages sounded ────────────────────────────────

def test_warmth_reads_the_net_share_of_upbeat_messages_on_a_day_with_the_counts():
    rec = _day(0, said=(8, 3, 1), msgs_rated=8, msgs_warm=0, msgs_cold=4, praise=5)
    assert C.day_signals(rec)["warmth"] == 0.25                              # (3 − 1) / 8, whatever the older counts say
    assert C.signal_scales(rec)["warmth"] == f"tone/{V}" == "tone/2"
    for intent in (True, False):                                             # … and whatever the intent switch says
        covered = dict(rec, intent_rated=8, talk_readable=8, talk_read=8, talk_emotions=8, talk_warm=8,
                       talk_cold=0, talk_thanks=0, talk_version=D.TALK_COUNT_VERSION)
        assert C.day_signals(covered, intent=intent)["warmth"] == 0.25
        assert C.signal_scales(covered, intent=intent)["warmth"] == "tone/2"
    assert C.day_signals(_day(0, said=(8, 0, 8)))["warmth"] == -1.0
    assert C.day_signals(_day(0, said=(8, 8, 0)))["warmth"] == 1.0
    # a side is at most the messages read: a day with more is damaged, and says nothing (review round 1, m2)
    assert C.day_signals(_day(0, said=(4, 9, 0)))["warmth"] is None
    assert C.day_signals(_day(0, said=(4, 0, 5)))["warmth"] is None
    assert C.day_signals(_day(0, said=(4, 4, 4)))["warmth"] == 0.0           # (one message can be both)
    # fewer than three messages read say nothing; a day counts in full from six
    assert C.WARMTH_MIN_MSGS == 3 and C.day_signals(_day(0, said=(2, 2, 0)))["warmth"] is None
    assert C.day_signals(_day(0, said=(3, 1, 0)))["warmth"] == pytest.approx(1 / 3)
    assert [C._day_weight(_day(0, said=(n, 0, 0)), "warmth") for n in (3, 6, 30)] == [0.5, 1.0, 1.0]


def test_a_day_the_service_read_nothing_is_unread_never_cold():
    # acceptance (4). catches: said_read 0 read as "no upbeat message" (a share of 0, a cold day against a warm
    # usual) — a day with the service down, a seeded day, a day the agent was off
    down = _day(0, said=(0, 0, 0))
    assert not C._has_said(down) and C.signal_scales(down)["warmth"] == "counts"
    assert C.day_signals(down)["warmth"] is None
    usual = [_day(i, said=(8, 3, 0), clean=5) for i in range(24)]
    for quiet in (lambda i: _day(i, said=(0, 0, 0)),                         # the service down, no turn
                  lambda i: _day(i),                                         # a record with no counts at all
                  lambda i: {"date": _date(i)},                              # a seeded day
                  lambda i: _day(i, said=(2, 0, 2), clean=2)):               # two messages, two turns
        days = usual + [quiet(24 + i) for i in range(14)]
        assert C._window_standings(days, "warmth", usual[-1]["date"]) == ({}, [])
        assert C._window_standings(days, "humour", usual[-1]["date"]) == ({}, [])
        assert C.propose(days, _state(warmth=1, humour=1, changed={"warmth": usual[-1]["date"],
                                                                 "humour": usual[-1]["date"]}),
                         [], days[-1]["date"]) == []
        assert not any(n in C.STANDING for v in C.day_shifts(days).values() for n in v
                       ) or all(not (set(C.day_shifts(days).get(d["date"], {})) & set(C.STANDING))
                                for d in days[24:])
    # a version that is not a whole number above 0, or a count that is not one, is no count
    for bad in ({"said_version": 0}, {"said_version": True}, {"said_version": "1"}, {"said_version": 1.0},
                {"said_read": True}, {"said_read": "8"}, {"said_read": 8.0}, {"said_read": None}):
        assert not C._has_said(dict(_day(0, said=(8, 3, 0)), **bad)), bad
    assert C._has_said(_day(0, said=(8, 3, 0)))


def test_the_owner_being_chattier_is_not_the_owner_being_warmer():
    # acceptance (5). catches: a count read where a share belongs; a usual of identical days (no spread) turning
    # the length of a day into a reading
    usual = [_day(i, said=(8, 2, 0), clean=4, trouble=1) for i in range(24)]
    since = {"warmth": usual[-1]["date"], "humour": usual[-1]["date"]}
    for said, work in (((16, 4, 0), (8, 2)), ((24, 6, 0), (12, 3)), ((4, 1, 0), (4, 1)), ((40, 9, 0), (20, 6))):
        days = usual + [_day(24 + i, said=said, clean=work[0], trouble=work[1]) for i in range(14)]
        assert set(C._window_standings(days, "warmth", since["warmth"])[0].values()) == {0.0}, said
        assert set(C._window_standings(days, "humour", since["humour"])[0].values()) == {0.0}, work
        assert C.propose(days, _state(warmth=-1, humour=1, changed=since), [], days[-1]["date"]) == []


#: the history the warmth stretches start from: 8 messages a day, mostly one upbeat, now and then one unhappy
_SAID_HISTORY = [(8, 1, 0), (8, 0, 0), (8, 1, 0), (8, 2, 0), (8, 1, 1), (8, 0, 0)] * 4


def _said_days(pattern, n=24):
    hist = [_day(i, said=s) for i, s in enumerate(_SAID_HISTORY)]
    return hist + [_day(len(hist) + i, said=pattern[i % len(pattern)]) for i in range(n)]


def test_warmth_moves_on_a_clearly_warmer_or_colder_fortnight_at_eight_messages_a_day(by_standing):
    # acceptance (2). World it fails in (rule 3): warmth read the share of WARM messages (usual 0.09) against a
    # spread floor of 0.3 — no day was ever clearly anything, and three of eight upbeat for a fortnight moved nothing
    since = _date(len(_SAID_HISTORY) - 1)
    first = len(_SAID_HISTORY)
    for start in (-1, 0):
        at, moves = _walk(_said_days([(8, 3, 0)]), "warmth", start=start, since=since)
        assert moves and moves[0][1:] == (start, start + 1) and moves[0][0] - first + 1 <= 8, moves
        at, moves = _walk(_said_days([(8, 0, 2)]), "warmth", start=start, since=since)
        assert moves and moves[0][1:] == (start, start - 1) and moves[0][0] - first + 1 <= 8, moves
    # realistic days that are NOT a change: the history going on, one upbeat message a day, one bad day, a burst
    # of three good days, short days, the service down, a week of nothing read
    for pattern in (_SAID_HISTORY[:6], [(8, 1, 0)], [(8, 0, 4)] + [(8, 1, 0)] * 23,
                    [(8, 4, 0)] * 3 + _SAID_HISTORY[:6] * 4, [(2, 2, 0)], [(0, 0, 0)],
                    [(8, 1, 0), (0, 0, 0)], [(3, 0, 0), (4, 1, 0)]):
        for start in (-1, 1):
            assert _walk(_said_days(pattern, 30), "warmth", start=start, since=since) == (start, []), pattern


def _srow(ts, label="neutral", *, text="ok", emotions=None, held="", iheld=""):
    r = {"ts": ts, "label": label, "held": held, "text": text}
    if emotions is not None:
        r["emotions"] = emotions
    if iheld:
        r["intent_held"] = iheld
    return r


def _journal(home, *rows, name=SE.JOURNAL_FILENAME):
    p = home / D.SELFHOOD_REL / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


HI = SE.EMOTION_COUNT_MIN + 0.01
LO = SE.EMOTION_COUNT_MIN - 0.01

SAID_TABLE = [
    # (row, what it counts as: None = not read, else (upbeat, unhappy))
    (_srow("t", "neutral", text="what time is the ferry to Kos"), (False, False)),
    (_srow("t", "positive", text="that looks lovely"), (True, False)),
    (_srow("t", "negative", text="this is not what I asked for"), (False, True)),
    (_srow("t", "unknown", text="τι ώρα είναι"), None),                                  # the language gate
    (_srow("t", "", text="hm"), None),
    ({"ts": "t", "text": "no label at all"}, None),
    (_srow("t", "positive", text="run the nice build", held=SE.HELD_TASK), None),       # a task's wording
    (_srow("t", "negative", text="delete the failed jobs", held=SE.HELD_TASK), None),
    # review round 1 (MINOR 3): … also when the live path never got as far as asking (the label was under the
    # mood's gate, or no emotion backed it: ``held`` then says that, and the row was counted unhappy)
    (_srow("t", "negative", text="delete the failed jobs on Kos", held="below 0.85"), None),
    (_srow("t", "negative", text="delete the failed jobs", held=SE.HELD_UNBACKED), None),
    (_srow("t", "negative", text="delete the failed jobs"), None),
    # … an instruction that carries a feeling of its own is the owner's feeling
    (_srow("t", "negative", text="please check the date, it is wrong again", held="below 0.85"), (False, True)),
    # … and an upbeat label on words that correct the reply is read, never upbeat
    (_srow("t", "positive", text="nice try, but that is not what I asked", held="below 0.80"), (False, False)),
    (_srow("t", "positive", text="lovely, but you missed the second file"), (False, False)),
    (_srow("t", "positive", text="lovely, but you missed the second file", emotions={"annoyance": HI}),
     (False, True)),
    # the emotion model's reading
    (_srow("t", "neutral", text="hm", emotions={"annoyance": HI}), (False, True)),
    (_srow("t", "neutral", text="hm", emotions={"annoyance": LO}), (False, False)),
    (_srow("t", "neutral", text="hm", emotions={"annoyance": True}), (False, False)),
    (_srow("t", "neutral", text="that helps a lot", emotions={"joy": HI}), (True, False)),
    (_srow("t", "neutral", text="that helps a lot", emotions={"joy": LO}), (False, False)),
    # the owner's own bad news is not how they are with the agent …
    (_srow("t", "negative", text="Markos is in hospital again", emotions={"sadness": HI}), (False, False)),
    (_srow("t", "negative", text="I am scared about tomorrow", emotions={"fear": HI}), (False, False)),
    # … unless they are also annoyed
    (_srow("t", "negative", text="so sad and so fed up", emotions={"sadness": HI, "annoyance": HI}), (False, True)),
    (_srow("t", "negative", text="not again", emotions={"sadness": LO}), (False, True)),
    (_srow("t", "negative", text="not again", emotions={}), (False, True)),
    # sarcasm the live path held: read, never upbeat; its annoyance still counts
    (_srow("t", "positive", text="great, you broke it again", held=SE.HELD_SARCASM), (False, False)),
    (_srow("t", "positive", text="great, lovely", iheld=SE.HELD_SARCASM), (False, False)),
    (_srow("t", "positive", text="oh brilliant, just brilliant", held=SE.HELD_SARCASM), (False, False)),
    (_srow("t", "positive", text="oh brilliant, just brilliant"), (True, False)),
    (_srow("t", "positive", text="great, you broke it again", held=SE.HELD_SARCASM,
           emotions={"annoyance": HI}), (False, True)),
    # the routes of ``_warm_routes``: trouble that is not gone — no upbeat tone, thanks still count
    (_srow("t", "positive", text="oh wonderful, another error"), (False, False)),
    (_srow("t", "neutral", text="thank you for catching that bug", emotions={"gratitude": HI}), (True, False)),
    (_srow("t", "positive", text="the error is gone, lovely"), (True, False)),
    # a negative label: no warm emotion makes it upbeat, thanks do — and it is on both sides
    (_srow("t", "negative", text="you would make a terrible weatherman", emotions={"amusement": HI}), (False, True)),
    (_srow("t", "negative", text="thanks", emotions={}), (True, True)),
    # … but not about trouble that is not gone (no route is open there: "great, you broke it again, thanks")
    (_srow("t", "negative", text="great, you broke it again, thanks", emotions={"gratitude": HI}), (False, True)),
    # a warm feeling under a negative label does not excuse it as the owner's own bad news
    (_srow("t", "negative", text="not what I asked for", emotions={"amusement": HI, "joy": HI}), (False, True)),
    (_srow("t", "neutral", text="thanks!"), (True, False)),                              # the praise check on the words
    # other holds leave the message read
    (_srow("t", "positive", text="good morning", held=SE.HELD_UNBACKED), (True, False)),
    (_srow("t", "positive", text="nice one", held=SE.HELD_PRAISED), (True, False)),
    # a message that is no text (a damaged journal row) is read by its label, and stops nothing
    ({"ts": "t", "label": "negative", "text": 5}, (False, True)),
    ({"ts": "t", "label": "positive", "text": ["x"]}, (True, False)),
]


@pytest.mark.parametrize("row,want", SAID_TABLE, ids=[str(i) for i in range(len(SAID_TABLE))])
def test_how_one_message_sounded(row, want):
    assert D._said_row(row) == want


def test_a_row_that_is_not_a_row_is_not_read():
    for junk in (None, "x", 3, [], {"label": ["positive"]}, {"label": "positive", "emotions": "joy"}):
        got = D._said_row(junk) if not (isinstance(junk, dict) and isinstance(junk.get("label"), list)) else None
        assert got is None or got == (True, False)
    assert D._said_row({"label": "positive", "emotions": "joy", "text": "fine"}) == (True, False)


WHEN = datetime.date(2027, 3, 10)


def _at(minute, day=WHEN):
    return datetime.datetime(day.year, day.month, day.day, 10, minute, tzinfo=UTC).isoformat()


def test_the_day_record_counts_how_the_days_messages_sounded(tmp_path):
    home = _home(tmp_path)
    _journal(home, _srow(_at(0), "positive", text="that looks lovely"),
             _srow(_at(1), "neutral", text="where does Elena's train leave from"),
             _srow(_at(2), "negative", text="this is not what I asked for"),
             _srow(_at(3), "negative", text="thanks", emotions={}),                      # both sides
             _srow(_at(4), "unknown", text="καλημέρα"),                                   # not read
             _srow(_at(5), "positive", text="run the nice build", held=SE.HELD_TASK),    # not read
             _srow(_at(0, WHEN + datetime.timedelta(days=1)), "positive", text="another day"),
             {"ts": "not a time", "label": "positive", "text": "no day"})
    _journal(home, _srow(_at(30), "positive", text="from the rotated file"), name=SE.JOURNAL_FILENAME + ".1")
    want = {"said_read": 5, "said_upbeat": 3, "said_unhappy": 2, "said_version": V}
    assert D.owner_said(home, WHEN, tz=UTC) == want
    rec = D.build_day(home, WHEN, tz=UTC)
    assert {k: rec[k] for k in want} == want
    assert C.signal_scales(rec)["warmth"] == f"tone/{V}" and C.day_signals(rec)["warmth"] == pytest.approx(0.2)
    # no word of a message in the record
    assert "lovely" not in json.dumps(rec) and "Elena" not in json.dumps(rec)
    # a day with no journal: the counts are there, zero — and the day reads its older scale
    empty = D.build_day(_home(tmp_path / "b"), WHEN, tz=UTC)
    assert {k: empty[k] for k in want} == dict(want, said_read=0, said_upbeat=0, said_unhappy=0)
    assert C.signal_scales(empty)["warmth"] == "counts"
    assert D.owner_said(None, WHEN, tz=UTC)["said_read"] == 0
    # an unreadable journal is a day with nothing read
    (home / D.SELFHOOD_REL / SE.JOURNAL_FILENAME).write_bytes(b"\xff\xfe not json\n")
    (home / D.SELFHOOD_REL / (SE.JOURNAL_FILENAME + ".1")).unlink()
    assert D.owner_said(home, WHEN, tz=UTC) == dict(want, said_read=0, said_upbeat=0, said_unhappy=0)


def test_a_journal_that_cannot_be_opened_never_stops_the_day_record(tmp_path, monkeypatch):
    # the belt under it: the reader of the journal failing outright (a disk error) is a day with nothing read
    home = _home(tmp_path)
    _journal(home, _srow(_at(0), "positive", text="that looks lovely"))

    def broken(_home):
        raise OSError("input/output error")
    monkeypatch.setattr(D, "_sentiment_rows", broken)
    zero = {"said_read": 0, "said_upbeat": 0, "said_unhappy": 0, "said_version": V}
    assert D.owner_said(home, WHEN, tz=UTC) == zero
    rec = D.build_day(home, WHEN, tz=UTC)
    assert {k: rec[k] for k in zero} == zero and rec["date"] == WHEN.isoformat()


def _old_rec(day, **kw):
    return dict({"date": day.isoformat(), "thumbs_up": 0, "praise": 1, "own": {"clean_turns": 4, "trouble": 0},
                 "written_at": "2027-03-01T03:00:00Z"}, **kw)


def test_older_records_get_the_counts_once_from_the_journal_that_still_holds_them(tmp_path, caplog):
    # world it fails in: without the fill, warmth has no usual on its new scale for three weeks after the deploy
    # and the replay of the path reads other numbers than the days had
    home = _home(tmp_path)
    d = [WHEN + datetime.timedelta(days=i) for i in range(-2, 4)]
    path = home / D.SELFHOOD_REL / D.DAYS_FILENAME
    recs = [_old_rec(x) for x in d[:5]] + [dict(_old_rec(d[5]), said_read=7, said_upbeat=7, said_unhappy=0,
                                                said_version=V)]
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    # the journal starts on d[1]: d[0] is before it, d[1] may be cut by the rotation — neither can be counted
    _journal(home, _srow(_at(0, d[1]), "positive", text="fine"),
             _srow(_at(0, d[2]), "positive", text="lovely"), _srow(_at(1, d[2]), "neutral", text="where is Kos"),
             _srow(_at(0, d[4]), "negative", text="not that"), _srow(_at(0, d[5]), "negative", text="not that"))
    now = datetime.datetime(2027, 3, 20, 3, tzinfo=UTC)
    with D._LOCK:
        assert D.fill_said(home, tz=UTC, now=now) == [x.isoformat() for x in d[2:5]]
    got = {r["date"]: r for r in D.load_days(home)}
    assert "said_version" not in got[d[0].isoformat()] and "said_version" not in got[d[1].isoformat()]
    said = lambda r: (r["said_read"], r["said_upbeat"], r["said_unhappy"], r["said_version"])   # noqa: E731
    assert said(got[d[2].isoformat()]) == (2, 1, 0, V)
    assert said(got[d[3].isoformat()]) == (0, 0, 0, V)                       # a day with nothing in the journal
    assert said(got[d[4].isoformat()]) == (1, 0, 1, V)
    assert said(got[d[5].isoformat()]) == (7, 7, 0, V) and "said_filled_at" not in got[d[5].isoformat()]
    assert got[d[2].isoformat()]["said_filled_at"] == "2027-03-20T03:00:00Z"
    # every other key as it was, the order kept
    for before, after in zip(recs, [json.loads(x) for x in path.read_text().splitlines()]):
        assert {k: v for k, v in after.items() if not k.startswith("said_")} == {
            k: v for k, v in before.items() if not k.startswith("said_")}
    # a second call changes nothing (the file is not rewritten)
    text, mtime = path.read_text(), path.stat().st_mtime_ns
    with D._LOCK:
        assert D.fill_said(home, tz=UTC, now=now + datetime.timedelta(days=1)) == []
    assert path.read_text() == text and path.stat().st_mtime_ns == mtime
    assert not list(path.parent.glob("*.tmp"))
    # no journal, no home, no records: nothing to do, nothing raised
    assert D.fill_said(None) == [] and D.fill_said(_home(tmp_path / "c")) == []
    lone = _home(tmp_path / "d")
    (lone / D.SELFHOOD_REL / D.DAYS_FILENAME).write_text(json.dumps(_old_rec(d[2])) + "\n")
    with caplog.at_level(logging.WARNING):
        assert D.fill_said(lone, tz=UTC) == []
    assert not caplog.records                    # an install without the service: nothing to fill is not a failure
    assert "said_version" not in D.load_days(lone)[0]


def test_closing_the_days_fills_the_older_records_first(tmp_path):
    # catches: the fill not called from the idle window (written, never run)
    home = _home(tmp_path)
    d = [WHEN + datetime.timedelta(days=i) for i in range(3)]
    (home / D.SELFHOOD_REL / D.DAYS_FILENAME).write_text(
        "".join(json.dumps(_old_rec(x)) + "\n" for x in d[:2]))
    _journal(home, _srow(_at(0, d[0]), "neutral", text="first"), _srow(_at(0, d[1]), "positive", text="lovely"),
             _srow(_at(0, d[2]), "positive", text="lovely"), _srow(_at(1, d[2]), "positive", text="great"))
    (home / D.SELFHOOD_REL / "mood.events.jsonl").write_text(
        json.dumps({"at": _at(0, d[0]), "kind": "turn", "units": 0}) + "\n")
    now = datetime.datetime(2027, 3, 13, 12, tzinfo=UTC)
    assert D.close_days(home, now=now, tz=UTC) == [d[2].isoformat()]
    got = {r["date"]: r for r in D.load_days(home)}
    assert got[d[1].isoformat()]["said_read"] == 1 and got[d[1].isoformat()]["said_upbeat"] == 1
    assert "said_version" not in got[d[0].isoformat()]
    assert (got[d[2].isoformat()]["said_read"], got[d[2].isoformat()]["said_upbeat"]) == (2, 2)
    assert "said_filled_at" not in got[d[2].isoformat()]


# ── directness: its answers count the messages whose tone was read ──────────

def test_a_thumb_is_a_share_of_the_messages_read_when_the_emotion_model_was_down():
    # the lead: answers = max(messages the EMOTION model read, work turns) — with that model down a day of eight
    # messages and one thumb read 1 of 3 answers, three times its share. catches: said_read left out of the count
    day = _day(0, said=(8, 0, 0), thumbs_up=1, corrections=1)
    assert C._answers(day) == 8 and C._answers(day, "approved") == 8 and C._answers(day, "faulted") == 8
    sig = C.day_signals(day)
    assert (sig["approved"], sig["faulted"]) == (0.125, 0.125)
    assert C._answers(_day(0, thumbs_up=1)) == C.DIRECT_MIN_ANSWERS == 3     # nothing counted: as before
    assert C._answers(_day(0, said=(8, 0, 0), msgs_rated=11, clean=9)) == 11
    assert C._answers(_day(0, said=(8, 0, 0), msgs_rated=5, clean=6, trouble=6)) == 12
    # counts that are not a tone count add nothing
    assert C._answers(dict(_day(0, thumbs_up=1), said_read=8)) == 3
    assert C._answers(dict(_day(0, thumbs_up=1), said_read=8, said_version=0)) == 3
    assert C._day_weight(_day(0, said=(3, 0, 0)), "approved") == 0.5


def test_directness_keeps_its_rule():
    # decided (journal §4XN): no honest internal signal was found to add; its two numbers, bars and floors stand
    assert (C.SHIFT_IN, C.SHIFT_OUT, C.SHIFT_MIN_DAYS, C.SHIFT_MIN_PULLS, C.BASE_MIN) == (1.5, 2.0, 3, 2, 5)
    assert C.SPREAD_FLOOR == {"faulted": 0.1, "approved": 0.2} and C.STANDING == ("warmth", "humour")
    usual = [_day(i, said=(8, 1, 0), clean=5) for i in range(21)]
    up = usual + [_day(21 + i, said=(8, 1, 0), clean=5, thumbs_up=4) for i in range(4)]
    at, moves = _walk(up, "directness")
    assert moves and moves[0][1:] == (0, 1)
    down = usual + [_day(21 + i, said=(8, 1, 0), clean=5, corrections=3) for i in range(5)]
    at, moves = _walk(down, "directness")
    assert moves and moves[0][1:] == (0, -1)
    assert _walk(usual + [_day(21 + i, said=(8, 1, 0), clean=5) for i in range(20)], "directness") == (0, [])


# ── every count goes through one capping reader (F3) ────────────────────────

def test_the_one_reader_of_a_count():
    assert C.COUNT_MAX == 10 ** 6
    for v, want in ((5, 5), (0, 0), (-3, 0), (10 ** 400, 10 ** 6), (-10 ** 400, 0), (10 ** 6 + 1, 10 ** 6),
                    (3.9, 3), ("7", 7), ("x", 0), (None, 0), (True, 0), (False, 0), ([], 0), ({}, 0),
                    (float("nan"), 0), (float("inf"), 0), (float("-inf"), 0), (1e300, 10 ** 6)):
        assert C._count({"k": v}, "k") == want, v
    assert C._count({}, "k") == 0 and C._count(None, "k") == 0 and C._count("x", "k") == 0
    assert C._whole({"k": 3}, "k") and not C._whole({"k": True}, "k") and not C._whole({"k": 3.0}, "k")
    assert not C._whole(None, "k") and C._sub(None, "own") == {} and C._sub({"own": []}, "own") == {}


#: stamps at the edge of the calendar (review round 1, m3): they parse, and cannot be moved to another time zone
EDGE_STAMPS = ["0001-01-01T00:00:00+05:00", "9999-12-31T23:59:59-05:00", "0001-01-01T00:00:00Z",
               "9999-12-31T23:59:59Z"]
JUNK = [10 ** 400, -10 ** 400, 1e308, -1e308, float("inf"), float("-inf"), float("nan"), "x", "12", "", None, True,
        -5, 3.7, [], [1, 2], {}, {"a": 1}, 2 ** 63, *EDGE_STAMPS, "0001-01-01", "9999-12-31"]


def _full_record(i, shape):
    """A record with every key a real one has: ``shape`` "said" (rule 4's) or "talk" (a covered intent day from
    before the tone counts)."""
    rec = {"date": _date(i), "events": 14, "held": 0, "by_kind": {"turn": 8, "sentiment": 6}, "thumbs_up": 1,
           "thumbs_down": 0, "corrections": 0, "praise": 1, "tone_up": 2, "tone_down": 1, "msgs_rated": 8,
           "msgs_warm": 2, "msgs_cold": 1, "msgs_thanks": 1, "owner_moods": [], "manners": [],
           "own": {"clean_turns": 6 + i % 2, "trouble": i % 3}, "arc": [], "peak": {}, "biggest": {},
           "shades": {"proud": 1, "relieved": 1}, "intent_rated": 8, "intent": {"question": 5}, "urgent": 1,
           "talk_readable": 8, "talk_read": 8, "talk_emotions": 8, "talk_warm": 1 + i % 3, "talk_thanks": 1,
           "talk_cold": i % 2, "talk_banter": 0, "talk_warm_words": 1, "talk_thanks_words": 1,
           "talk_banter_words": 0, "talk_version": D.TALK_COUNT_VERSION, "written_at": "2027-04-01T03:00:00Z"}
    if shape == "said":
        rec.update(said_read=8, said_upbeat=1 + i % 3, said_unhappy=i % 2, said_version=V)
    return rec


def _fields(rec):
    return [(k,) for k in rec if k != "date"] + [(k, s) for k in ("own", "shades", "intent", "by_kind")
                                                  for s in rec[k]] + [("own", "new"), ("shades", "new")]


@pytest.mark.parametrize("shape", ["said", "talk"])
def test_no_damaged_field_of_a_day_record_stops_the_daily_rule(tmp_path, monkeypatch, shape, by_standing):
    # F3, by enumeration: EVERY field of a real-shaped record × every kind of junk. World it fails in: a
    # talk_readable of 10**400 on a covered intent day raised OverflowError out of the rule — no dial moved and
    # the day was asked again for as long as the record was in the file
    monkeypatch.setenv("GHOST_INTENT", "1")
    monkeypatch.setenv("GHOST_INTENT_CHARACTER", "1")
    assert C._intent_on()
    good = [_full_record(i, shape) for i in range(30)]
    at = 26
    clean_shifts = C.day_shifts(good)
    assert len(clean_shifts) >= 15 and C.signal_scales(good[at])["warmth"].startswith(
        "tone/" if shape == "said" else "intent/")
    now = _now_after(good)
    unread = good[:at] + [{"date": good[at]["date"]}] + good[at + 1:]
    clean_moves = C.propose(good, _state(), [], good[-1]["date"])
    unread_moves = C.propose(unread, _state(), [], good[-1]["date"])
    start = [{"at": good[0]["date"] + "T10:00:00Z", "kind": C.KIND_START, "dials": dict(C.START), "why": "start"}]
    ends = [C.replay_path(start, x, good[-1]["date"])[1]["dials"] for x in (good, unread)]
    n = 0
    for field, junk in itertools.product(_fields(good[at]), JUNK):
        days = copy.deepcopy(good)
        if len(field) == 1:
            days[at][field[0]] = junk
        else:
            days[at][field[0]][field[1]] = junk
        # the pure rule does not raise, and (review round 1, m2) what it proposes is what the clean days propose
        # or what they propose with that one day unread — a damaged number is never believed …
        shifts = C.day_shifts(days)
        assert C.propose(days, _state(), [], days[-1]["date"]) in (clean_moves, unread_moves), (field, junk)
        assert C.pull_line(days, days[-1]["date"]) and C.pull_line(days, days[at]["date"])
        # … the days BEFORE the damaged one read exactly as they did, and the days after it are still read
        for d in good[:at]:
            assert shifts.get(d["date"]) == clean_shifts.get(d["date"]), (field, junk)
        assert set(shifts) - {good[at]["date"]} == set(clean_shifts) - {good[at]["date"]}, (field, junk)
        # … and through the replay of the path, for the fields the dials read and the record's own stamp
        if field[0] in ("own", "written_at") or field[0] in C.WARMTH_COUNTS + C.JUDGED_COUNTS:
            assert C.replay_path(start, days, good[-1]["date"])[1]["dials"] in ends, (field, junk)
        n += 1
    assert n >= 40 * len(JUNK)
    # … and through the daily rule itself, on the field that raised and three more: the day is closed
    for k, (field, junk) in enumerate(((("talk_readable",), 10 ** 400), (("said_read",), 10 ** 400),
                                       (("own", "clean_turns"), float("nan")), (("msgs_rated",), -10 ** 400))):
        home = _home(tmp_path / str(k))
        days = copy.deepcopy(good)
        if len(field) == 1:
            days[at][field[0]] = junk
        else:
            days[at][field[0]][field[1]] = junk
        assert C.daily(home, days, now=now) == []
        assert C.load(home)["daily_through"] == good[-1]["date"], field


def test_a_record_that_is_not_a_record_is_a_day_without_a_reading(tmp_path, by_standing):
    good = [_full_record(i, "said") for i in range(30)]
    for junk in (None, "x", 7, [], {"date": _date(40)}, {"date": None}, {"date": 20270301},
                 {"date": _date(31), "own": "x", "shades": 3, "said_read": [], "said_version": {}}):
        days = good[:25] + [junk] + good[25:]
        home = _home(tmp_path / str(len(str(junk))) / type(junk).__name__)
        assert C.daily(home, days, now=_now_after(good, hours=24 * 20)) == []
        assert C.load(home)["daily_through"] >= good[-1]["date"]


# ── the replay computes without the lock (F2) ───────────────────────────────

def _old_character(home, days, *, rule=3, moves=(), dials=None):
    root = home / C.SELFHOOD_REL
    root.mkdir(parents=True, exist_ok=True)
    start = {"at": days[0]["date"] + "T10:00:00Z", "kind": C.KIND_START, "dials": dict(C.START),
             "why": "the starting character"}
    (root / C.LOG_FILENAME).write_text("".join(json.dumps(r) + "\n" for r in [start, *moves]))
    (root / C.CHARACTER_FILENAME).write_text(json.dumps(
        {"version": 1, "dials": dials or dict(C.START), "pins": [], "daily_through": days[-1]["date"],
         "changed": {}, "rule": rule}))
    return root


def test_the_character_can_be_read_while_its_path_is_worked_out_again(tmp_path, monkeypatch):
    # World it fails in: the whole replay ran under the lock every reply's state block reads the dials through
    # (measured 58 s at 600 days). Here another thread takes that lock WHILE the path is being worked out
    home = _home(tmp_path)
    days = _steady(3, 40)
    _old_character(home, days)
    real, seen = C.replay_path, []

    def watched(rows, days_, through, kept=None):
        got = []
        t = threading.Thread(target=lambda: got.append(C._LOCK.acquire(timeout=2) and (C._LOCK.release() or True)))
        t.start()
        t.join(5)
        seen.append(got == [True])
        t2 = threading.Thread(target=lambda: got.append(C.dials(home)))
        t2.start()
        t2.join(5)
        seen.append(not t2.is_alive() and got[-1] == dict(C.START))
        return real(rows, days_, through, kept=kept)
    monkeypatch.setattr(C, "replay_path", watched)
    said = C.replay(home, days, now=_now_after(days))
    assert said.startswith("the rule that moves the dials changed (now rule 6)")
    assert seen == [True, True]


def test_an_owners_command_given_while_the_path_is_worked_out_is_not_lost(tmp_path, monkeypatch):
    # the price of computing outside the lock: what was read may be stale when it is written. catches: the
    # replayed log written over a row the owner's command added meanwhile (the command undone, silently)
    home = _home(tmp_path)
    days = _steady(3, 40)
    root = _old_character(home, days)
    real, calls = C.replay_path, []
    now = _now_after(days)

    def meanwhile(rows, days_, through, kept=None):
        calls.append(len(rows))
        if len(calls) == 1:
            C.set_dial(home, "directness", 2, why="Elena asked for it straight", now=now)
        return real(rows, days_, through, kept=kept)
    monkeypatch.setattr(C, "replay_path", meanwhile)
    said = C.replay(home, days, now=now + datetime.timedelta(minutes=1))
    assert calls == [1, 2] and "now rule 6" in said                          # worked out again, from the new rows
    rows = C.log_rows(home)
    assert [r["kind"] for r in rows] == [C.KIND_START, C.KIND_OWNER, C.KIND_REPLAY]
    state = C.load(home)
    assert state["dials"]["directness"] == 2 and state["rule"] == 6
    assert len(list(root.glob("character.log.before-rule6.*.jsonl"))) == 1
    kept = [json.loads(x) for x in next(root.glob("character.log.before-rule6.*.jsonl")).read_text().splitlines()]
    assert [r["kind"] for r in kept] == [C.KIND_START, C.KIND_OWNER]


def test_a_character_that_keeps_changing_is_left_alone_until_the_next_window(tmp_path, monkeypatch):
    home = _home(tmp_path)
    days = _steady(3, 40)
    root = _old_character(home, days)
    real, calls = C.replay_path, []
    now = _now_after(days)

    def always(rows, days_, through, kept=None):
        calls.append(len(rows))
        C.set_dial(home, "humour", (len(calls) % 2) * 2, now=now)
        return real(rows, days_, through, kept=kept)
    monkeypatch.setattr(C, "replay_path", always)
    with pytest.raises(RuntimeError):
        C.replay(home, days, now=now)
    assert len(calls) == C.REPLAY_TRIES == 3
    assert not list(root.glob("character.log.before-rule6.*")) and C.load(home)["rule"] == 3
    assert [r["kind"] for r in C.log_rows(home)] == [C.KIND_START] + [C.KIND_OWNER] * 3
    # the daily rule books it, does not raise, and does not run on a path of two rules
    through = C.load(home)["daily_through"]
    more = days + [_day(len(days), said=(8, 1, 0), clean=5)]
    assert C.daily(home, more, now=_now_after(more)) == []
    assert C.load(home)["daily_through"] == through and len(calls) == 6
    # the next window, with nobody typing: done
    monkeypatch.setattr(C, "replay_path", real)
    assert C.daily(home, more, now=_now_after(more)) == []
    assert C.load(home)["rule"] == 6 and C.load(home)["daily_through"] == more[-1]["date"]
    assert C.log_rows(home)[-1]["kind"] == C.KIND_REPLAY


def test_the_replays_work_grows_with_the_days_not_with_their_square(tmp_path, monkeypatch, by_standing):
    # World it fails in: every close of the replay read every day before it again (14 s at 300 days, 58 s at 600)
    real = C.day_signals
    count = [0]

    def counted(rec, **kw):
        count[0] += 1
        return real(rec, **kw)
    monkeypatch.setattr(C, "day_signals", counted)
    cost = {}
    for n in (200, 300, 400):
        home = _home(tmp_path / str(n))
        days = _steady(5, n)
        for i, d in enumerate(days):
            d["written_at"] = _date(i + 1) + "T03:00:00Z"
        _old_character(home, days)
        count[0] = 0
        assert C.replay(home, days, now=_now_after(days))
        cost[n] = count[0]
    # review round 1: a close reads the last STAND_SPAN records for the two standing dials and five weeks for
    # directness, however long the file
    assert cost[400] - cost[300] <= 1.1 * (cost[300] - cost[200]), cost        # (by the square: 1.4 times)
    assert cost[400] <= 400 * (2 * 3 * C.STAND_SPAN + 6 * (C.EVIDENCE_DAYS + C.BASE_DAYS)), cost


def test_the_rule_reads_the_same_from_the_last_records_as_from_the_whole_file(by_standing):
    # what makes it linear must not change a result: nothing older than STAND_SPAN records is read
    assert C.STAND_SPAN == 150
    moved = set()
    for seed in range(4):
        days = _steady(40 + seed, 190) + [_day(190 + i, said=(8, 4, 0), clean=3, trouble=2) for i in range(9)]
        tail = days[-C.STAND_SPAN:]
        for since in ("", days[-6]["date"], days[-12]["date"]):
            state = _state(warmth=-1, humour=1, pins=["directness"], changed={"warmth": since, "humour": since})
            whole = C.propose(days, state, [], days[-1]["date"])
            assert whole == C.propose(tail, state, [], days[-1]["date"])
            moved |= {m["dial"] for m in whole}
    assert moved == {"warmth", "humour"}                 # (the comparison is of runs in which something moves)


# ── rule 4: the live path is worked out again ───────────────────────────────

def test_a_path_made_under_rule_three_is_worked_out_again_under_the_current_rule(tmp_path):
    # catches: the version not bumped — the moves rule 3's drift made (humour worn down on steady days) stay
    assert C.RULE_VERSION == 6
    home = _home(tmp_path)
    days = _steady(11, 60)
    for i, d in enumerate(days):
        d["written_at"] = _date(i + 1) + "T03:00:00Z"
    drift = [{"at": _date(31) + "T03:00:00Z", "kind": C.KIND_MOVE, "rule": 3, "dial": "humour", "from": 1,
              "to": 0, "why": "5 days read worse than its usual (1.6 of a day's spread)", "days_up": [],
              "days_down": []},
             {"at": _date(50) + "T03:00:00Z", "kind": C.KIND_MOVE, "rule": 3, "dial": "humour", "from": 0,
              "to": -1, "why": "6 days read worse than its usual (2.1 of a day's spread)", "days_up": [],
              "days_down": []}]
    root = _old_character(home, days, moves=drift, dials={"warmth": -1, "humour": -1, "directness": 0})
    assert C.needs_replay(C.load(home), C.log_rows(home))
    now = _now_after(days)
    assert C.daily(home, days, now=now) == []
    state = C.load(home)
    assert state["rule"] == 6 and state["dials"] == dict(C.START) and state["changed"] == {}
    rows = C.log_rows(home)
    assert [r["kind"] for r in rows] == [C.KIND_START, C.KIND_REPLAY]
    assert rows[-1]["from"] == {"warmth": -1, "humour": -1, "directness": 0} and rows[-1]["dials"] == dict(C.START)
    assert (rows[-1]["moves_before"], rows[-1]["moves_after"], rows[-1]["rule"]) == (2, 0, 6)
    kept = list(root.glob("character.log.before-rule6.*.jsonl"))
    assert len(kept) == 1 and kept[0].read_text().count('"rule": 3') == 2
    # a second run finds nothing to do: no second archive, no file touched
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    assert C.replay(home, days, now=now + datetime.timedelta(hours=1)) == ""
    assert C.daily(home, days, now=now + datetime.timedelta(hours=2)) == []
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    # a move rule 6 made is rule 6's: no replay — one of rule 5 (warmth by its days' standing) is replayed
    row6 = {"at": _date(61) + "T03:00:00Z", "kind": C.KIND_MOVE, "rule": 6, "dial": "humour", "from": 1, "to": 2}
    assert not C.needs_replay(C.load(home), rows + [row6])
    assert C.needs_replay(C.load(home), rows + [dict(row6, rule=5)])
    assert C.needs_replay(dict(C.load(home), rule=5), rows)


def test_the_replayed_path_makes_the_moves_the_current_rule_makes(tmp_path, by_standing):
    # a real change in the days: the replay finds it, dated at the day it was written, and the next daily run
    # (the same days) makes nothing more of it
    home = _home(tmp_path)
    days = [_day(i, said=s, clean=4, trouble=1) for i, s in enumerate(_SAID_HISTORY)] + [
        _day(24 + i, said=(8, 4, 0), clean=4, trouble=1) for i in range(10)]
    for i, d in enumerate(days):
        d["written_at"] = _date(i + 1) + "T03:00:00Z"
    _old_character(home, days)
    now = _now_after(days)
    said = C.replay(home, days, now=now)
    assert said.endswith("replaced by 1: warmth -1 → +0")
    moves = [r for r in C.log_rows(home) if r["kind"] == C.KIND_MOVE]
    assert [(m["dial"], m["from"], m["to"], m["rule"]) for m in moves] == [("warmth", -1, 0, 6)]
    day = moves[0]["days_up"][-1]
    assert C.load(home)["changed"] == {"warmth": day} and C.load(home)["dials"]["warmth"] == 0
    assert moves[0]["why"].endswith("in " + C.TONE_SIGNAL_WORDS["warmth"])
    assert C.daily(home, days + [_day(34, said=(8, 4, 0), clean=4, trouble=1)],
                   now=now + datetime.timedelta(days=1)) == []


# ── a move whose log row cannot be written is not made ──────────────────────

def test_a_move_that_could_not_be_logged_is_made_on_the_next_day_and_can_be_taken_back(tmp_path, monkeypatch):
    # the lead: the dials were written first and the row failed — a move the story did not show and ``veto``
    # (which looks for the row) could not find
    home = _home(tmp_path)
    usual = [_day(i, clean=5, trouble=5) for i in range(21)]
    days = usual + [_day(21 + i, clean=9, trouble=1) for i in range(8)]
    C.ensure(home, now=datetime.datetime(2027, 3, 1, 9, tzinfo=UTC))
    C.set_pin(home, "warmth", True)
    C.set_pin(home, "directness", True)
    real = C._log

    def full(home_, row):
        if row.get("kind") == C.KIND_MOVE:
            raise OSError("disk full")
        return real(home_, row)
    monkeypatch.setattr(C, "_log", full)
    assert C.daily(home, days, now=_now_after(days)) == []
    state = C.load(home)
    assert state["dials"]["humour"] == 1 and "humour" not in state["changed"]
    assert state["daily_through"] == days[-1]["date"]                        # the day itself is closed
    assert not [r for r in C.log_rows(home) if r["kind"] == C.KIND_MOVE]
    assert C.veto(home)[1] == "there is no automatic move to take back"
    monkeypatch.setattr(C, "_log", real)
    more = days + [_day(29, clean=9, trouble=1)]
    said = C.daily(home, more, now=_now_after(more))
    assert [s.split(":")[0] for s in said] == ["humour +1 → +2"]
    assert C.load(home)["dials"]["humour"] == 2 and C.load(home)["changed"]["humour"] == more[-1]["date"]
    state, words = C.veto(home, now=_now_after(more, hours=5))
    assert state["dials"]["humour"] == 1 and "humour" in words


# ── the tastes line is heard when every dial is at 0 (F4) ───────────────────

def test_what_it_has_come_to_enjoy_is_heard_with_every_dial_at_zero(tmp_path):
    liked = T.LINE.format(what="drawing pictures")
    zero = {"warmth": 0, "humour": 0, "directness": 0}
    assert C.section_text(zero) == "" and C.section_text(zero, "") == ""
    assert C.section_text(zero, liked) == f"{C.HEADER}\n{liked}\n\n"
    # with a trait heard: as before, the line under the rule
    text = C.section_text(dict(C.START), liked)
    assert text.startswith(f"{C.HEADER}\n«") and text.endswith(f"{C.RULE}\n{liked}\n\n")
    assert C.section_text(dict(C.START)).endswith(f"{C.RULE}\n\n")


def test_the_state_block_carries_the_tastes_line_of_a_character_at_zero(tmp_path, monkeypatch):
    # through the real section: the stored character at 0 everywhere, a taste on file
    home = _home(tmp_path)
    C.ensure(home)
    for dial in C.DIALS:
        C.set_dial(home, dial, 0)
    assert C.section(home) == ("", "")
    monkeypatch.setattr(T, "liked_line", lambda _home: T.LINE.format(what="writing code"))
    (home / C.SELFHOOD_REL / "tastes.json").write_text("{}")                 # the memo's key: the file changed
    text, stamp = C.section(home)
    assert text == f"{C.HEADER}\n{T.LINE.format(what='writing code')}\n\n" and stamp == C.stamp(C.dials(home))


# ── what the owner is told ──────────────────────────────────────────────────

def test_the_view_and_the_log_line_describe_the_standing_rule(tmp_path, monkeypatch):
    v = C.view(_home(tmp_path))
    assert ("Humour moves when the days since it last moved (two weeks at most) sit clearly away from my own "
            "usual, taken together: it reads how my own work goes") in v
    assert "the same bar holds for a step up and a step down" in v
    usual = [_day(i, said=(8, 1, 0), clean=4, trouble=1) for i in range(12)]
    days = usual + [_day(12, said=(8, 4, 0), clean=3, trouble=0)]
    line = C.pull_line(days, days[-1]["date"])
    assert line == (f"{days[-1]['date']} vs usual: warmth: no reading yet (13 days with messages, 104 messages; "
                    "needs 30 and 250) · humour higher "
                    "(1.00 vs 0.80), pulls up (a thin day: counts 0.6) · directness: corrected or thumbed down "
                    "about usual (0% of answers vs 0%); thumbed up about usual (0% of answers vs 0%)")
    assert "humour 0.80, not enough days yet to compare (needs 10)" in C.pull_line(days[:9], days[8]["date"])
    # (the standing rule's line for a day's warmth number, as rules 4 and 5 showed it)
    monkeypatch.setattr(C, "LEVEL", ())
    assert C.pull_line(days, days[-1]["date"]).startswith(
        f"{days[-1]['date']} vs usual: warmth higher (0.50 vs 0.12), pulls up · humour higher")
    assert "warmth 0.12, not enough days yet to compare (needs 10)" in C.pull_line(days[:9], days[8]["date"])
    monkeypatch.setattr(C, "LEVEL", ("warmth",))
    # STAND_CLEAR: a day pulls clearly when it stands above (or below) half of its usual days, net
    assert C.STAND_CLEAR == 0.5
    half = [_day(i, clean=5, trouble=5) for i in range(6)] + [_day(6 + i, clean=9, trouble=1) for i in range(6)]
    assert C.day_pulls(half + [_day(12, clean=9, trouble=1)]).get(_date(12)) == {"humour": 1}     # 6 of 12: 0.5
    assert C.day_pulls(half[1:] + [_day(12, clean=9, trouble=1), _day(13, clean=9, trouble=1)]).get(_date(13)) is None


# ── pins the mutation battery asked for ─────────────────────────────────────

def test_a_thin_day_of_evidence_counts_for_what_it_is(by_standing):
    # catches: the evidence read in full whatever the day's size — three turns carrying a whole day
    usual = [_day(i, clean=5, trouble=5) for i in range(21)]
    thin = usual + [_day(21 + i, clean=3, trouble=0) for i in range(6)]
    stand, _ = C._window_standings(thin, "humour", usual[-1]["date"])
    assert list(stand.values()) == [pytest.approx(0.6)] * 6                  # 3 turns of WORK_FULL_TURNS
    state = _state(pins=["warmth", "directness"], changed={"humour": usual[-1]["date"]})
    assert C.propose(thin, state, [], thin[-1]["date"]) == []                # 6 × 0.6 / √6 = 1.47
    full = usual + [_day(21 + i, clean=5, trouble=0) for i in range(6)]
    assert [m["shift"] for m in C.propose(full, state, [], full[-1]["date"])] == [2.45]
    # the same for a thin day of messages: three read, all upbeat, against days of eight
    said = [_day(i, said=(8, 1, 0)) for i in range(21)] + [_day(21 + i, said=(3, 3, 0)) for i in range(6)]
    stand, _ = C._window_standings(said, "warmth", said[20]["date"])
    assert list(stand.values()) == [pytest.approx(0.5)] * 6


def test_a_day_whose_numbers_cannot_be_read_is_skipped_and_the_others_are_read(monkeypatch, by_standing):
    # the readers of a record do not raise on anything a JSON file can hold (the enumeration above); this is the
    # belt under it — a reader that DOES raise on one record costs that day, not the rule
    usual = [_day(i, said=(8, 1, 0), clean=5, trouble=5) for i in range(21)]
    days = usual + [_day(21 + i, said=(8, 4, 0), clean=9, trouble=1) for i in range(5)]
    bad = days[23]["date"]
    real = C.day_signals

    def raising(rec, **kw):
        if rec.get("date") == bad:
            raise ValueError("a record nobody can read")
        return real(rec, **kw)
    monkeypatch.setattr(C, "day_signals", raising)
    for dial in C.STANDING:
        stand, _ = C._window_standings(days, dial, usual[-1]["date"])
        assert stand == {d["date"]: 1.0 for d in days[21:] if d["date"] != bad}
    shifts = C.day_shifts(days)
    assert bad not in shifts and set(shifts) >= {d["date"] for d in days[21:] if d["date"] != bad}
    moves = C.propose(days, _state(changed={"warmth": usual[-1]["date"], "humour": usual[-1]["date"]}), [],
                      days[-1]["date"])
    assert sorted((m["dial"], m["days_read"], m["shift"]) for m in moves) == [("humour", 4, 2.0), ("warmth", 4, 2.0)]
    assert C.pull_line(days, days[-1]["date"]).startswith(days[-1]["date"] + " vs usual: warmth higher")


def test_a_moves_clear_days_are_the_ones_standing_half_way_or_more(by_standing):
    # catches: every day that leans listed as clear; a day standing at exactly a half left out
    for flip in (False, True):
        sh = (lambda c: (10 - c, c)) if flip else (lambda c: (c, 10 - c))     # (clean, trouble) of a 10-turn day
        usual = ([_day(i, clean=sh(5)[0], trouble=sh(5)[1]) for i in range(10)]
                 + [_day(10 + i, clean=sh(7)[0], trouble=sh(7)[1]) for i in range(6)]
                 + [_day(16 + i, clean=sh(9)[0], trouble=sh(9)[1]) for i in range(4)])
        # against those twenty: a 0.9 day beats 16 and ties 4 (0.8); a 0.8 day beats 10 and ties 10 (0.5 exactly);
        # a 0.7 day beats 10, ties 6 and loses to 4 (0.3)
        ev = [9] * 7 + [8, 7]
        days = usual + [_day(20 + i, clean=sh(c)[0], trouble=sh(c)[1]) for i, c in enumerate(ev)]
        stand, _ = C._window_standings(days, "humour", usual[-1]["date"])
        sign = -1 if flip else 1
        assert [round(sign * v, 3) for v in stand.values()] == [0.8] * 7 + [0.5, 0.3]
        state = _state(pins=["warmth", "directness"], changed={"humour": usual[-1]["date"]})
        (mv,) = C.propose(days, state, [], days[-1]["date"])
        assert mv["shift"] == sign * 2.13 and mv["to"] == sign                # (5.6 + 0.5 + 0.3) / 3
        clear = [d["date"] for d in days[20:28]]                              # the 0.3 day is not among them
        assert (mv["days_down"], mv["days_up"]) == ((clear, []) if flip else ([], clear))
        assert ("8 clearly worse, 0 the other way" if flip else "8 clearly better, 0 the other way") in mv["why"]


def test_a_setting_made_and_taken_back_meanwhile_is_still_in_the_log(tmp_path, monkeypatch):
    # catches: the second look comparing only the character FILE — a dial set and set back on the day it had
    # already changed leaves the file as it was and two rows more in the log, which the replayed log then lost
    home = _home(tmp_path)
    days = _steady(3, 40)
    _old_character(home, days)
    now = _now_after(days)
    C.set_dial(home, "directness", 1, now=now)                               # the day directness last changed
    before = C.load(home)
    real, calls = C.replay_path, []

    def meanwhile(rows, days_, through, kept=None):
        calls.append(len(rows))
        if len(calls) == 1:
            C.set_dial(home, "directness", 2, now=now + datetime.timedelta(minutes=1))
            C.set_dial(home, "directness", 1, now=now + datetime.timedelta(minutes=2))
            assert C.load(home) == before                                    # the file reads as it did
        return real(rows, days_, through, kept=kept)
    monkeypatch.setattr(C, "replay_path", meanwhile)
    assert "now rule 6" in C.replay(home, days, now=now + datetime.timedelta(minutes=3))
    assert calls == [2, 4]
    assert [(r["kind"], r.get("to")) for r in C.log_rows(home)] == [
        (C.KIND_START, None), (C.KIND_OWNER, 1), (C.KIND_OWNER, 2), (C.KIND_OWNER, 1), (C.KIND_REPLAY, None)]


def test_a_day_closed_meanwhile_is_not_opened_again(tmp_path, monkeypatch):
    # catches: the second look comparing only the LOG — a daily run in another idle window that moved nothing
    # writes the file alone (``daily_through``), and the replay then wrote its stale copy of the file over it
    home = _home(tmp_path)
    days = _steady(3, 40)
    _old_character(home, days[:-1])
    assert C.load(home)["daily_through"] == days[-2]["date"]
    real, calls = C.replay_path, []

    def meanwhile(rows, days_, through, kept=None):
        calls.append(through)
        if len(calls) == 1:
            C._write(home, dict(C.load(home), daily_through=days[-1]["date"]))
        return real(rows, days_, through, kept=kept)
    monkeypatch.setattr(C, "replay_path", meanwhile)
    assert "now rule 6" in C.replay(home, days, now=_now_after(days))
    assert calls == [days[-2]["date"], days[-1]["date"]]
    assert C.load(home)["daily_through"] == days[-1]["date"] and C.load(home)["rule"] == 6


# ── review round 1 (MAJOR 1): one lasting difference is answered once ───────

def _stretch(usual, changed, back, dial):
    """24 usual days, 30 changed ones, 60 usual ones again — for humour (clean, trouble) or warmth (said)."""
    key = (lambda i, v: _day(i, clean=v[0], trouble=v[1])) if dial == "humour" else (lambda i, v: _day(i, said=v))
    return ([key(i, usual) for i in range(24)] + [key(24 + i, changed) for i in range(30)]
            + [key(54 + i, back) for i in range(60)])


@pytest.mark.parametrize("dial,usual,changed,way", [
    ("humour", (4, 1), (5, 0), 1), ("humour", (4, 1), (3, 2), -1),
    ("warmth", (8, 1, 0), (8, 4, 0), 1), ("warmth", (8, 2, 0), (8, 0, 1), -1)])
def test_a_stretch_and_the_way_back_end_where_they_started(dial, usual, changed, way, by_standing):
    # World it fails in (rule 4 as first shipped): after the step back the evidence started again and the usual
    # did not — the ordinary days were set against the stretch a SECOND time: humour +1 → +2 → +1 → 0 on thirty
    # trouble-free days and back, warmth −1 → 0 → −1 → −2 on thirty warmer ones
    days = _stretch(usual, changed, usual, dial)
    for start in (-1, 0, 1):
        at, moves = _walk(days, dial, start=start, since=days[23]["date"])
        assert [(a, b) for _i, a, b in moves] == [(start, start + way), (start + way, start)], (start, moves)
        assert at == start and 24 <= moves[0][0] < 54 <= moves[1][0], moves
    # … and a change that STAYS is one step, however long it lasts (the days after the step are set against the
    # days the step was read from)
    stays = _stretch(usual, changed, changed, dial)
    at, moves = _walk(stays, dial, start=0, since=stays[23]["date"])
    assert [(a, b) for _i, a, b in moves] == [(0, way)] and at == way, moves


def test_the_usual_after_a_step_begins_where_the_step_was_read_from(by_standing):
    def move(dial, first, **kw):
        return {"at": "2027-04-01T03:00:00Z", "kind": C.KIND_MOVE, "rule": C.RULE_VERSION, "dial": dial,
                "from": 0, "to": 1, "evidence_from": first, **kw}
    start = {"at": "2027-03-01T10:00:00Z", "kind": C.KIND_START, "dials": dict(C.START)}
    rows = [start, move("humour", "2027-03-10"), move("warmth", "2027-03-20"),
            {"at": "2027-04-02T10:00:00Z", "kind": C.KIND_OWNER, "dial": "humour", "from": 1, "to": 2},
            {"at": "2027-04-03T10:00:00Z", "kind": C.KIND_PIN, "dial": "humour"}]
    assert C._usual_from([], "humour") == "" and C._usual_from(None, "humour") == ""
    # the dial's OWN last step; the owner's setting and pin after it say where the dial is, not what the days were
    assert [C._usual_from(rows, d) for d in C.DIALS] == ["2027-03-20", "2027-03-10", ""]
    assert C._usual_from(rows + [move("humour", "2027-03-25")], "humour") == "2027-03-25"
    assert C._usual_from(rows + [move("humour", "2027-03-25")], "warmth") == "2027-03-20"
    # a start or a reset after it: nothing was answered since
    assert C._usual_from(rows + [dict(start, at="2027-04-05T10:00:00Z")], "humour") == ""
    # a step of a row without the day (an older rule's), or with something that is no date: no cut, nothing raised
    for junk in (None, 5, "zzz", "9999-99-99", "2027-3-1", [], {}):
        assert C._usual_from(rows + [move("humour", junk)], "humour") == "", junk
    bare = {k: v for k, v in move("humour", "x").items() if k != "evidence_from"}
    assert C._usual_from(rows + [bare], "humour") == ""
    assert C._usual_from([None, "x", 5, []] + rows, "humour") == "2027-03-10"
    # what it does to the usual: 16 bad days, 10 middling ones, then 14 middling ones of evidence
    days = ([_day(i, clean=0, trouble=10) for i in range(16)] + [_day(16 + i, clean=5, trouble=5) for i in range(24)])
    since = days[25]["date"]
    whole, _ = C._window_standings(days, "humour", since)
    assert list(whole) == [d["date"] for d in days[26:]] and list(whole.values()) == [pytest.approx(16 / 26)] * 14
    cut, _ = C._window_standings(days, "humour", since, usual_from=days[16]["date"])
    assert list(cut) == list(whole) and set(cut.values()) == {0.0}          # the evidence is not cut, the usual is
    # the day itself is a usual day; ten are needed
    assert len(C._window_standings(days, "humour", since, usual_from=days[16]["date"])[0]) == 14
    assert C._window_standings(days, "humour", since, usual_from=days[17]["date"]) == ({}, [])
    # … and through the rule: the step from bad to middling days is made once. Without the cut the same middling
    # days, set against the bad ones again, ask for a second step
    state = _state(pins=["warmth", "directness"], changed={"humour": since})
    assert [(m["from"], m["to"]) for m in C.propose(days, state, [], days[-1]["date"])] == [(0, 1)]
    assert C.propose(days, state, [move("humour", days[16]["date"])], days[-1]["date"]) == []
    assert [(m["from"], m["to"]) for m in C.propose(days, state, [move("warmth", days[16]["date"])],
                                                    days[-1]["date"])] == [(0, 1)]
    # a move says which day it was read from first
    (mv,) = C.propose(days, state, [], days[-1]["date"])
    assert mv["evidence_from"] == days[26]["date"]


def test_a_better_stretch_too_mild_for_a_step_does_not_cost_one_afterwards(by_standing):
    # MAJOR 1 (b). World it fails in: the usual was the 21 RECORDS before the evidence — three weeks after a
    # trouble-free fortnight that fortnight WAS the usual, and ordinary days read worse than it (humour ended a
    # step lower in 11 of 40 runs on the real history; the control: 1 of 60). On fixed seeds: 16 runs of 70 steady
    # days, 14 or 21 trouble-free ones, 70 steady ones
    lower = higher = down_after = 0
    for seed in range(16):
        days = _steady(700 + seed, 161)
        length = 14 if seed % 2 else 21
        for d in days[70:70 + length]:
            own = d["own"]
            d["own"] = {"clean_turns": own["clean_turns"] + own["trouble"], "trouble": 0}
        at, moves = _walk(days, "humour", start=1)
        lower += at < 1
        higher += at > 1
        down_after += sum(1 for i, a, b in moves if b < a and i >= 70 + length and not any(
            y > x for j, x, y in moves if j < i))
    assert lower <= 1 and down_after <= 1, (lower, higher, down_after)


def test_the_shipped_rule_runs_end_to_end_live_veto_pin_and_replay(tmp_path):
    # no seam replaced anywhere: the real standings, the real bar, the real log — the daily run, the veto, a pin
    # and the replay of the same path (the older suites state a day's standing and a lower bar)
    home = _home(tmp_path)
    days = _stretch((4, 1), (5, 0), (4, 1), "humour")
    for i, d in enumerate(days):
        d["written_at"] = _date(i + 1) + "T03:00:00Z"
    C.ensure(home, now=datetime.datetime(2027, 3, 1, 9, tzinfo=UTC))

    def close(i):
        return C.daily(home, days[:i + 1], now=datetime.datetime.fromisoformat(days[i]["written_at"][:-1] + "+00:00"))
    said = [x for i in range(100) for x in close(i)]
    moves = [r for r in C.log_rows(home) if r["kind"] == C.KIND_MOVE]
    assert [(m["dial"], m["from"], m["to"], m["rule"]) for m in moves] == [("humour", 1, 2, 6), ("humour", 2, 1, 6)]
    assert len(said) == 2 and said[0].startswith("humour +1 → +2: ") and "a step needs 2.0" in said[0]
    # each row says the first day it was read from: the fourteenth day back, the days before the change among them
    at = [next(i for i, d in enumerate(days) if d["date"] == m["days_up" if m["to"] > m["from"] else "days_down"][-1])
          for m in moves]
    assert [m["evidence_from"] for m in moves] == [days[at[0] - 13]["date"], days[at[1] - 13]["date"]]
    assert 24 <= at[0] < 54 <= at[1]
    assert C.load(home)["dials"] == dict(C.START) and C.load(home)["rule"] == 6
    live = [{k: m[k] for k in ("dial", "from", "to", "evidence_from", "days_up", "days_down", "shift")}
            for m in moves]
    # the veto takes the way back back, and the ordinary days that follow do not make it again …
    state, text = C.veto(home, now=datetime.datetime(2027, 6, 9, 12, tzinfo=UTC))
    assert state["dials"]["humour"] == 2 and "taken back" in text
    assert [x for i in range(100, 114) for x in close(i)] == []
    # … a pinned dial does not move on days that would move it (the same worse days move it once it is let go)
    worse = days + [_day(114 + i, clean=2, trouble=3) for i in range(12)]
    for i, d in enumerate(worse):
        d["written_at"] = _date(i + 1) + "T03:00:00Z"
    C.set_pin(home, "humour", True, now=datetime.datetime(2027, 6, 23, 12, tzinfo=UTC))
    assert C.daily(home, worse, now=datetime.datetime(2027, 7, 6, 3, tzinfo=UTC)) == []
    assert C.load(home)["dials"]["humour"] == 2 and C.load(home)["pins"] == ["humour"]
    # the same path, marked as an older rule's, is worked out again to the same moves on the same days
    other = _home(tmp_path / "replayed")
    root = other / C.SELFHOOD_REL
    old = [dict(r, rule=4) if r["kind"] == C.KIND_MOVE else r for r in C.log_rows(home)]
    (root / C.LOG_FILENAME).write_text("".join(json.dumps(r) + "\n" for r in old))
    (root / C.CHARACTER_FILENAME).write_text(json.dumps(dict(C.load(home), rule=4, version=1)))
    assert "replaced by 2" in C.replay(other, worse, now=datetime.datetime(2027, 7, 6, 4, tzinfo=UTC))
    again = [r for r in C.log_rows(other) if r["kind"] == C.KIND_MOVE]
    assert [{k: m[k] for k in live[0]} for m in again] == live and all(m["rule"] == 6 for m in again)
    assert [r["kind"] for r in C.log_rows(other) if r["kind"] != C.KIND_MOVE] == [
        C.KIND_START, C.KIND_VETO, C.KIND_PIN, C.KIND_REPLAY]
    assert C.load(other)["dials"] == C.load(home)["dials"] and C.load(other)["pins"] == ["humour"]


# ── review round 1 (MAJOR 2): the windows count days WITH a reading ─────────

def _sparse(days, active=(1, 3, 5)):
    """The owner writes on these days of every seven; on the others the agent runs and records an empty day."""
    return [d if i % 7 in active else _day(i) for i, d in enumerate(days)]


def test_an_owner_of_three_days_a_week_moves_a_dial_on_a_lasting_change(by_standing):
    # World it fails in: the windows counted RECORDS — 9 of any 21 carried a number, under STAND_MIN_DAYS, and no
    # dial of that owner ever moved (100 days of a strong change, nothing)
    full = ([_day(i, said=(8, 1, 0), clean=4, trouble=1) for i in range(84)]
            + [_day(84 + i, said=(8, 5, 0), clean=2, trouble=3) for i in range(70)])
    days = _sparse(full)
    absent = [d for i, d in enumerate(full) if i % 7 in (1, 3, 5)]            # the agent off on the other days
    for dial, start, way in (("warmth", -1, 1), ("humour", 1, -1)):
        at, moves = _walk(days, dial, start=start)
        assert [(a, b) for _i, a, b in moves] == [(start, start + way)], (dial, moves)
        # on the eighth changed day WITH a reading, as for an owner of every day (8 × 1.0 / √14 = 2.14)
        assert sum(1 for i in range(84, moves[0][0] + 1) if i % 7 in (1, 3, 5)) == 8
        at2, moves2 = _walk(absent, dial, start=start)
        assert [absent[i]["date"] for i, _a, _b in moves2] == [days[moves[0][0]]["date"]] and at2 == at
    # … and the same owner on steady days moves nothing more than an owner of every day does
    moved = 0
    for seed in range(6):
        steady = _sparse(_steady(300 + seed, 210))
        for dial, start in (("warmth", -1), ("humour", 1)):
            at, moves = _walk(steady, dial, start=start)
            assert abs(at - start) <= 1, (seed, dial, moves)
            moved += len(moves)
    assert moved <= 2


@pytest.mark.parametrize("gap", [21, 28, 60])
def test_a_lasting_change_after_weeks_away_is_seen(gap, by_standing):
    # World it fails in: after 21 empty records (the owner away, or the sentiment service down) the usual was
    # empty, and by the time it had ten days again they were the CHANGED days: nothing moved, ever
    usual = [_day(i, said=(8, 1, 0), clean=4, trouble=1) for i in range(30)]
    away = [_day(30 + i) for i in range(gap)]
    changed = [_day(30 + gap + i, said=(8, 5, 0), clean=2, trouble=3) for i in range(30)]
    same = [_day(30 + gap + i, said=(8, 1, 0), clean=4, trouble=1) for i in range(30)]
    for dial, start, way in (("warmth", -1, 1), ("humour", 1, -1)):
        at, moves = _walk(usual + away + changed, dial, start=start)
        # the eighth day back: 8 × 1.0 / √14 = 2.14 — exactly as with no gap at all
        assert [(i, a, b) for i, a, b in moves] == [(30 + gap + 7, start, start + way)], (dial, moves)
        assert _walk(usual + away + same, dial, start=start) == (start, [])
    # the service down while the work goes on: warmth has no reading, humour is read as on any day
    down = [_day(30 + i, said=(0, 0, 0), clean=4, trouble=1) for i in range(gap)]
    at, moves = _walk(usual + down + changed, "warmth", start=-1)
    assert [(i, a, b) for i, a, b in moves] == [(30 + gap + 7, -1, 0)]


def test_days_with_a_reading_are_looked_for_in_the_last_records_only(by_standing):
    # the age bound: a reading older than STAND_SPAN records is nobody's usual (and the work does not grow)
    assert C.STAND_SPAN == 150 and C.EVIDENCE_DAYS == 14 and C.STAND_MIN_DAYS == 10
    usual = [_day(i, clean=5, trouble=5) for i in range(10)]
    better = lambda i0: [_day(i0 + i, clean=8, trouble=2) for i in range(4)]             # noqa: E731
    since = usual[-1]["date"]
    inside = usual + [_day(10 + i) for i in range(136)] + better(146)                  # 150 records: all ten
    assert set(C._window_standings(inside, "humour", since)[0].values()) == {1.0}
    outside = usual + [_day(10 + i) for i in range(137)] + better(147)                 # 151: nine of them
    assert C._window_standings(outside, "humour", since) == ({}, [])
    # the evidence is the last 14 days WITH a reading, however many empty records lie among them
    spread = usual + [x for i in range(16) for x in (_day(10 + 2 * i, clean=8, trouble=2), _day(11 + 2 * i))]
    stand, _ = C._window_standings(spread, "humour", "")
    assert list(stand) == [spread[10 + 2 * i]["date"] for i in range(2, 16)]
    # … set against the days before the FIRST of them: the ten usual days and the two better ones before it
    assert list(stand.values()) == [pytest.approx(10 / 12)] * 14


# ── review round 1 (MINOR 3): the counts of a version are counted again once ─

def test_days_counted_under_an_older_version_are_counted_again_once(tmp_path, monkeypatch):
    # World it fails in: only records WITHOUT the counts were filled — the days counted under version 1 kept
    # numbers of other rules under the name of another scale, and warmth had no usual until ten new days
    assert D.SAID_COUNT_VERSION == 2
    home = _home(tmp_path)
    d = [WHEN + datetime.timedelta(days=i) for i in range(-1, 5)]
    path = home / D.SELFHOOD_REL / D.DAYS_FILENAME
    v1 = dict(said_read=2, said_upbeat=0, said_unhappy=1, said_version=1)
    recs = [dict(_old_rec(d[0]), **v1),                       # the journal's first day: cannot be counted again
            dict(_old_rec(d[1]), **v1), dict(_old_rec(d[2]), **v1),
            dict(_old_rec(d[3]), said_read=3, said_upbeat=3, said_unhappy=0, said_version="x"),
            dict(_old_rec(d[4]), said_read=5, said_upbeat=5, said_unhappy=0, said_version=V),
            _old_rec(d[5])]
    original = "".join(json.dumps(r) + "\n" for r in recs)
    path.write_text(original)
    _journal(home, _srow(_at(0, d[0]), "neutral", text="morning"),
             _srow(_at(0, d[1]), "negative", text="delete the failed jobs on Kos", held="below 0.85"),
             _srow(_at(1, d[1]), "neutral", text="where is the ferry"),
             _srow(_at(0, d[2]), "negative", text="that is wrong again", held="below 0.85"),
             _srow(_at(0, d[3]), "positive", text="lovely"), _srow(_at(0, d[5]), "positive", text="lovely"))
    synced = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    now = datetime.datetime(2027, 3, 20, 3, tzinfo=UTC)
    with D._LOCK:
        assert D.fill_said(home, tz=UTC, now=now) == [x.isoformat() for x in (d[1], d[2], d[3], d[5])]
    got = {r["date"]: r for r in D.load_days(home)}
    said = lambda x: tuple(got[x.isoformat()].get(k) for k in ("said_read", "said_upbeat", "said_unhappy",   # noqa: E731
                                                              "said_version"))
    assert said(d[0]) == (2, 0, 1, 1) and "said_filled_at" not in got[d[0].isoformat()]
    assert said(d[1]) == (1, 0, 0, 2)                         # the task's wording is no longer an unhappy message
    assert said(d[2]) == (1, 0, 1, 2) and said(d[3]) == (1, 1, 0, 2) and said(d[5]) == (1, 1, 0, 2)
    assert said(d[4]) == (5, 5, 0, 2) and "said_filled_at" not in got[d[4].isoformat()]    # counted live: as it is
    assert got[d[1].isoformat()]["said_filled_at"] == "2027-03-20T03:00:00Z"
    # the records as they were are kept beside the file, once, and both files reached the disk
    kept = path.with_name(D.DAYS_FILENAME + ".before-said2")
    assert kept.read_text() == original and len(synced) == 2
    assert sorted(p.name for p in path.parent.iterdir() if p.name.startswith(D.DAYS_FILENAME)) == [
        D.DAYS_FILENAME, D.DAYS_FILENAME + ".before-said2"]
    # once: a second call changes no file
    files = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in path.parent.iterdir()}
    with D._LOCK:
        assert D.fill_said(home, tz=UTC, now=now + datetime.timedelta(days=1)) == []
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in path.parent.iterdir()} == files
    # a later fill (one more old record) keeps the FIRST copy
    with path.open("a") as fh:
        fh.write(json.dumps(dict(_old_rec(d[5] + datetime.timedelta(days=1)), **v1)) + "\n")
    _journal(home, _srow(_at(0, d[5] + datetime.timedelta(days=1)), "positive", text="lovely"))
    with D._LOCK:
        assert len(D.fill_said(home, tz=UTC, now=now + datetime.timedelta(days=2))) == 1
    assert kept.read_text() == original
    # warmth reads the days counted again on the current scale, the one that could not be on its own
    assert C.signal_scales(got[d[1].isoformat()])["warmth"] == "tone/2"
    assert C.signal_scales(got[d[0].isoformat()])["warmth"] == "tone/1"


# ── review round 1 (m1): a replay that fails half way is redone whole ───────

@pytest.mark.parametrize("where", ["the old log's copy", "the new log", "the rename", "the character"])
def test_a_replay_that_fails_half_way_is_redone_whole(tmp_path, monkeypatch, where):
    # World it fails in: the character file — dials and the rule's version — was written FIRST. With a log that
    # holds no move of the old rule (the live one) a failure after it left replayed dials, no row saying why, a
    # version that says "done", and nothing ever redid it
    home = _home(tmp_path)
    days = _steady(11, 60)
    for i, d in enumerate(days):
        d["written_at"] = _date(i + 1) + "T03:00:00Z"
    was = {"warmth": 1, "humour": -1, "directness": 0}
    root = _old_character(home, days, dials=was)
    now = _now_after(days)
    real_rows, real_replace, real_write = C._write_rows, os.replace, C._write

    def rows_(path, rows):
        if (where, ".before-rule" in path.name) in (("the old log's copy", True), ("the new log", False)):
            raise OSError("disk full")
        return real_rows(path, rows)

    def replace_(a, b):
        if where == "the rename" and str(a).endswith(".replay.tmp"):
            raise OSError("no rename")
        return real_replace(a, b)

    def write_(home_, state):
        if where == "the character":
            raise OSError("disk full")
        return real_write(home_, state)
    with monkeypatch.context() as m:
        m.setattr(C, "_write_rows", rows_)
        m.setattr(os, "replace", replace_)
        m.setattr(C, "_write", write_)
        with pytest.raises(OSError):
            C.replay(home, days, now=now)
        # … and through the daily rule: booked, nothing raised, no day closed on a half-done replay
        assert C.daily(home, days + [_day(60, said=(8, 1, 0), clean=5)], now=now) == []
    state = C.load(home)
    assert state["rule"] == 3 and state["dials"] == was and state["daily_through"] == days[-1]["date"]
    assert C.needs_replay(state, C.log_rows(home))
    # the next idle window does it whole: the dials, the row that says why, the version — and exactly one of each
    assert C.daily(home, days, now=now + datetime.timedelta(hours=1)) == []
    state, rows = C.load(home), C.log_rows(home)
    assert state["rule"] == C.RULE_VERSION and state["dials"] == dict(C.START)
    assert [r["kind"] for r in rows] == [C.KIND_START, C.KIND_REPLAY]
    assert rows[-1]["from"] == was and rows[-1]["dials"] == dict(C.START)
    assert not C.needs_replay(state, rows) and not list(root.glob("*.tmp"))
    assert "worked out again" in C.story(home)


# ── review round 1 (m2): a damaged count is not a number to believe ─────────

DAMAGED = [10 ** 400, 2 ** 63, 10 ** 6 + 1, -1, -10 ** 400, 3.0, 7.5, float("nan"), float("inf"), "8", "x", "", None,
           True, False, [], [3], {}]
#: which of the day's numbers each count is part of
FEEDS = {"said_version": ("warmth", "faulted", "approved"), "said_read": ("warmth", "faulted", "approved"),
         "said_upbeat": ("warmth",), "said_unhappy": ("warmth",), "msgs_rated": ("warmth", "faulted", "approved"),
         "msgs_warm": ("warmth",), "msgs_cold": ("warmth",), "msgs_thanks": ("warmth",), "praise": ("warmth",),
         "tone_up": ("warmth",), "tone_down": ("warmth",), "talk_read": ("warmth",), "talk_emotions": ("warmth",),
         "talk_warm": ("warmth",), "talk_cold": ("warmth",), "talk_thanks": ("warmth",),
         "talk_warm_words": ("warmth",), "talk_thanks_words": ("warmth",),
         "thumbs_up": ("faulted", "approved"), "thumbs_down": ("faulted", "approved"),
         "corrections": ("faulted", "approved")}


@pytest.mark.parametrize("shape", ["said", "talk"])
def test_a_damaged_count_is_a_day_without_a_reading_for_its_dial(monkeypatch, shape, by_standing):
    # World it fails in: ``_count`` read junk as 0 and a huge value as the cap, and the number made of it was
    # believed — said_read 2**63 or said_upbeat None was a cold day at full weight
    monkeypatch.setenv("GHOST_INTENT", "1")
    monkeypatch.setenv("GHOST_INTENT_CHARACTER", "1")
    rec = _full_record(3, shape)
    clean = C.day_signals(rec)
    assert all(v is not None for v in clean.values()) and set(clean) == set(C.SERIES)
    assert set(FEEDS) == set(C.WARMTH_COUNTS) | set(C.JUDGED_COUNTS) and C.WORK_COUNTS == ("clean_turns", "trouble")
    for key, numbers in FEEDS.items():
        for junk in DAMAGED:
            got = C.day_signals(dict(rec, **{key: junk}))
            assert got == {n: (None if n in numbers else clean[n]) for n in clean}, (key, junk)
    for key in C.WORK_COUNTS:
        for junk in DAMAGED:
            got = C.day_signals(dict(rec, own=dict(rec["own"], **{key: junk})))
            assert got == dict(clean, humour=None, faulted=None, approved=None), (key, junk)
    for junk in ("x", 3, None, [], True):                                    # the work itself is not a dict
        assert C.day_signals(dict(rec, own=junk)) == dict(clean, humour=None, faulted=None, approved=None), junk
    # what IS a count: 0 and the cap; and a count the record does not have is none (the older records)
    assert C._sound({"k": 0, "j": 10 ** 6}, ("k", "j", "absent")) and not C._sound({"k": 10 ** 6 + 1}, ("k",))
    assert not C._sound(None, ("k",)) and not C._sound("x", ("k",)) and C._sound({}, ("k",))
    assert C.day_signals({k: v for k, v in rec.items() if k != "tone_up"})["warmth"] == clean["warmth"]
    assert C.day_signals({"date": _date(0)}) == {"warmth": None, "humour": None, "faulted": None, "approved": None}


@pytest.mark.parametrize("damage", [{"said_unhappy": 2 ** 63}, {"said_read": 2 ** 63}, {"said_upbeat": None},
                                    {"said_upbeat": "x"}, {"said_unhappy": 9}, {"said_read": 10 ** 400}])
def test_one_damaged_record_moves_no_dial(tmp_path, damage, by_standing):
    # near the bar, as the real history was: three colder days, then an ordinary one whose count is damaged. It
    # was read as a whole day of unhappy messages (or of no upbeat one) at full weight, and that was the step
    usual = [_day(i, said=(8, 1, 0), clean=5) for i in range(24)]
    days = usual + [_day(24 + i, said=(8, 0, 2), clean=5) for i in range(3)] + [_day(27, said=(8, 1, 0), clean=5)]
    state = _state(warmth=0, pins=["humour", "directness"], changed={"warmth": usual[-1]["date"]})
    assert C.propose(days, state, [], days[-1]["date"]) == []                # −3 / √4 = −1.5
    bad = days[:27] + [dict(days[27], **damage)]
    unread = days[:27] + [{"date": days[27]["date"]}]
    assert C.day_signals(bad[27])["warmth"] is None
    assert C.propose(bad, state, [], days[-1]["date"]) == C.propose(unread, state, [], days[-1]["date"]) == []
    # … and through the replay of the path
    start = [{"at": days[0]["date"] + "T10:00:00Z", "kind": C.KIND_START, "dials": dict(C.START), "why": "start"}]
    assert (C.replay_path(start, bad, days[-1]["date"])[1] == C.replay_path(start, unread, days[-1]["date"])[1]
            == C.replay_path(start, days, days[-1]["date"])[1])
    # (the days are read at all: a fourth colder day in its place is the step)
    cold = days[:27] + [_day(27, said=(8, 0, 2), clean=5)]
    assert [(m["from"], m["to"]) for m in C.propose(cold, state, [], days[-1]["date"])] == [(0, -1)]


# ── review round 1 (m3): a stamp at the edge of the calendar stops nothing ──

def test_a_stamp_at_the_edge_of_the_calendar_is_no_moment():
    for v in EDGE_STAMPS + ["1970-12-31T23:59:59Z", "9999-01-01T00:00:00Z", "x", "", None, 5, [], "2027-13-45T00:00:00Z"]:
        assert C._moment(v) is None and C._stamp_of(v) == "" and C._row_day({"at": v}) == "", v
        assert D._moment(v) is None, v
    assert C._stamp_of("2027-03-05T03:00:00+02:00") == "2027-03-05T01:00:00Z"
    assert C._stamp_of("1971-01-01T00:00:00Z") == "1971-01-01T00:00:00Z"
    assert C._stamp_of("9998-12-31T23:59:59Z") == "9998-12-31T23:59:59Z"
    assert C._row_day({"at": "2027-03-05T12:00:00Z"}) == "2027-03-05"
    assert D._moment("2027-03-05T03:00:00+02:00") == datetime.datetime(2027, 3, 5, 1, tzinfo=UTC)
    assert D._moment("1971-01-01T00:00:00Z").year == 1971 and D._moment("9998-12-31T23:59:59Z").year == 9998


@pytest.mark.parametrize("stamp", EDGE_STAMPS)
def test_a_stamp_at_the_edge_of_the_calendar_never_stops_the_replay_or_the_days(tmp_path, stamp):
    # World it fails in: OverflowError out of ``replay`` in every idle window — the rule's version never changed
    # and the daily rule never reached a new day
    days = _steady(11, 40)
    for i, d in enumerate(days):
        d["written_at"] = _date(i + 1) + "T03:00:00Z"
    now = _now_after(days)
    for k, where in enumerate(("written_at", "log row")):
        home = _home(tmp_path / str(k))
        mine = copy.deepcopy(days)
        extra = []
        if where == "written_at":
            mine[20]["written_at"] = stamp
        else:
            extra = [{"at": stamp, "kind": C.KIND_PIN, "dial": "warmth"},
                     {"at": stamp, "kind": C.KIND_OWNER, "dial": "humour", "from": 1, "to": -2}]
        _old_character(home, days, moves=extra)
        assert C.daily(home, mine, now=now) == []
        state = C.load(home)
        assert state["rule"] == C.RULE_VERSION and state["dials"] == dict(C.START) and state["pins"] == [], where
        assert [r["kind"] for r in C.log_rows(home)] == [C.KIND_START, C.KIND_REPLAY]
    # a day dated the last day of the calendar has no end to be read at: it is not a day of the path
    start = [{"at": days[0]["date"] + "T10:00:00Z", "kind": C.KIND_START, "dials": dict(C.START), "why": "start"}]
    last = [{"date": "9999-12-31", "own": {"clean_turns": 5, "trouble": 0}}, {"date": "0001-01-01"}]
    assert C.replay_path(start, days + last, "9999-12-31") == C.replay_path(start, days, "9999-12-31")
    # a stamp without a zone is UTC
    assert C._stamp_of("2027-03-05T03:00:00") == "2027-03-05T03:00:00Z" and C._moment("2027-03-05T03:00:00").tzinfo
    # the day records: one journal row stamped there cost the whole day its counts
    home = _home(tmp_path / "journal")
    rows = [_srow(_at(0), "positive", text="that looks lovely"), _srow(_at(1), "negative", text="not again")]
    _journal(home, rows[0], _srow(stamp, "negative", text="not again"), rows[1])
    assert D.owner_said(home, WHEN, tz=UTC) == {"said_read": 2, "said_upbeat": 1, "said_unhappy": 1,
                                                "said_version": V}
    (home / D.SELFHOOD_REL / "mood.events.jsonl").write_text(
        json.dumps({"at": stamp, "kind": "turn", "cause": "a clean turn"}) + "\n")
    assert D.close_days(home, now=datetime.datetime(2027, 3, 11, 12, tzinfo=UTC)) is not None


# ══ rule 6: warmth is a LEVEL on a personal scale (§4XN, operator 2026-12-12) ══
#
# World every test below fails in (rule 5, and the hold that followed it): warmth stepped on its days' standing
# against a usual that moved with it — three to five colder days took it to −2 and it stayed in 18 to 29 of 40
# runs, nothing brought it back from ±2 — and then it was held and made no move at all.

def _wd(i, read=8, up=2, **kw):
    """A day with messages (``up`` in ``read`` warm), closed at 03:00 the next morning; humour's days all alike.
    Each is counted TWICE over (16 messages for "8", 4 warm for "2"): the shares are the simple fractions the
    tests name, and a month of them (480) holds the 250 messages a reading needs."""
    return _day(i, said=(2 * read, 2 * up, 0), clean=4, trouble=1, written_at=_date(i + 1) + "T03:00:00Z", **kw)


def _wdays(*spans):
    """Days in a row from (how many, read, warm) spans — or (how many, None) for days without the counts."""
    out = []
    for n, *said in spans:
        for _ in range(n):
            i = len(out)
            out.append(_wd(i, *said) if said[0] is not None else
                       _day(i, clean=4, trouble=1, written_at=_date(i + 1) + "T03:00:00Z"))
    return out


def _put(home, days):
    (home / C.SELFHOOD_REL).mkdir(parents=True, exist_ok=True)
    (home / C.SELFHOOD_REL / D.DAYS_FILENAME).write_text("".join(json.dumps(d) + "\n" for d in days))


def _closes(home, days, start=0, stop=None):
    """The real idle window, one close a day: the records so far are in the file, then ``daily``. The moves
    made, as (day index, "warmth -1 → -2")."""
    out = []
    for i in range(start, len(days) if stop is None else stop):
        _put(home, days[:i + 1])
        now = datetime.datetime.fromisoformat(days[i]["written_at"][:-1] + "+00:00")
        out += [(i, x.split(":")[0]) for x in C.daily(home, days[:i + 1], now=now)]
    return out


def _afternoon(i):
    """The afternoon after day ``i`` was closed (the owner's commands in these tests)."""
    return datetime.datetime.combine(DAY0 + datetime.timedelta(days=i + 1), datetime.time(15), UTC)


def _scale(centre=0.25, home=-1, at=None, **kw):
    return {"centre": centre, "home": home, "at": at or _date(29), "from": _date(0), "days": 30, "msgs": 480, **kw}


def test_the_level_rules_numbers():
    assert C.LEVEL == ("warmth",) and C.RULE_HELD == () and C.RULE_VERSION == 6
    assert (C.WARM_WINDOW_DAYS, C.WARM_SPAN, C.WARM_MIN_MSGS) == (30, 210, 250)
    assert not hasattr(C, "WARM_MIN_DAYS")                               # a reading is a FULL window or none
    assert (C.WARM_UP, C.WARM_DOWN, C.WARM_MARGIN) == ((0.10, 0.25), (0.10, 0.20), 0.03)
    assert C.WARM_COUNTS == ("said_version", "said_read", "said_upbeat")


def test_a_stored_scale_that_is_sound_is_used_as_it_stands(tmp_path):
    # a VALID stored scale is the truth: the day close does not work another one out from the records (it does
    # that only for a scale it cannot trust). Here the file holds a centre the records would not give
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (16, 8, 0))
    assert _closes(home, days, stop=45) == []
    path = home / C.SELFHOOD_REL / C.CHARACTER_FILENAME
    raw = json.loads(path.read_text())
    assert raw["warm_scale"] == _scale()
    raw["warm_scale"] = _scale(centre=0.5, home=0)
    raw["dials"]["warmth"] = 0
    path.write_text(json.dumps(raw))
    C._MEMO.clear()
    assert _closes(home, days, start=45) == [(45, "warmth +0 → -1")]      # 12% on a scale centred on 50%: two below
    assert C.load(home)["warm_scale"] == _scale(centre=0.5, home=0)
    assert "where my scale is centred (50%, with warmth at 0), so warmth belongs at -2" in C.log_rows(home)[-1]["why"]


def test_a_day_carries_the_counts_when_they_are_whole_current_and_possible():
    ok = _day(0, said=(8, 2, 0))
    assert C._warm_day(ok) == (8, 2)
    assert C._warm_day(_day(0, said=(8, 0, 0))) == (8, 0) and C._warm_day(_day(0, said=(8, 8, 3))) == (8, 8)
    assert C._warm_day(_day(0)) is None                                   # recorded before the counts
    assert C._warm_day(_day(0, said=(0, 0, 0))) is None                   # the service read nothing: not a cold day
    assert C._warm_day(_day(0, said=(8, 9, 0))) is None                   # more warm than read: damaged
    assert C._warm_day(dict(ok, said_version=V - 1)) is None              # counted under an older version
    assert C._warm_day(dict(ok, said_version=V + 1)) is None
    assert C._warm_day({k: v for k, v in ok.items() if k != "said_upbeat"}) is None
    for junk in (None, "8", 8.0, True, -1, 10 ** 6 + 1, [8], float("nan")):
        for key in C.WARM_COUNTS:
            assert C._warm_day(dict(ok, **{key: junk})) is None, (key, junk)
        # … and how many sounded unhappy is not read at all: junk there changes nothing
        assert C._warm_day(dict(ok, said_unhappy=junk)) == (8, 2), junk
    for not_a_record in (None, [], "x", 3):
        assert C._warm_day(not_a_record) is None


def test_the_reading_is_pooled_over_messages_not_a_mean_of_days():
    # fifteen long days with a tenth warm and fifteen short ones, every message warm: 120 of 660 messages — a
    # mean of the days' shares would say 55% (the thin days counting as much as the long ones)
    days = _wdays((15, 20, 2), (15, 2, 2))
    got = C.warm_reading(days)
    assert got == {"days": 30, "msgs": 660, "warm": 120, "from": _date(0), "to": _date(29),
                   "share": pytest.approx(120 / 660)}
    assert C.warm_pool(days) == {k: v for k, v in got.items() if k != "share"}
    # the last thirty days that carry the counts: a 31st falls out, days without the counts are passed over
    days = _wdays((1, 8, 8), (10, 8, 2), (7, None), (20, 8, 2))
    assert C.warm_reading(days)["warm"] == 120 and C.warm_reading(days)["from"] == _date(1)
    assert C.warm_reading(days[:-1])["warm"] == 132 and C.warm_reading(days[:-1])["from"] == _date(0)
    assert C.warm_pool([]) == {"days": 0, "msgs": 0, "warm": 0, "from": "", "to": ""}


def test_there_is_a_reading_only_from_a_full_window_of_250_messages():
    # World it fails in (rule 6 as first written): a reading from 14 days and 100 messages on — a pool that a
    # silence could shrink to its last burst, and a share of 120 messages that scatters by 4 points
    assert C.warm_reading(_wdays((29, 20, 5))) is None                    # 1160 messages, 29 days
    assert C.warm_pool(_wdays((29, 20, 5)))["days"] == 29                 # (the pool is there to be shown)
    assert C.warm_reading(_wdays((30, 4, 1))) is None                     # 30 days, 240 messages
    month = [_day(i, said=(8, 2, 0)) for i in range(29)]                  # 232 messages
    assert C.warm_reading(month + [_day(29, said=(17, 2, 0))]) is None    # 249
    got = C.warm_reading(month + [_day(29, said=(18, 2, 0))])
    assert (got["msgs"], got["days"], got["warm"]) == (250, 30, 60)       # a reading


def test_days_are_looked_for_in_the_last_210_records():
    days = _wdays((30, 8, 2), (180, None))
    assert len(days) == 210 and C.warm_reading(days)["from"] == _date(0)  # the month is still in sight
    later = _wdays((30, 8, 2), (181, None))
    assert C.warm_pool(later)["days"] == 29 and C.warm_pool(later)["from"] == _date(1)
    assert C.warm_reading(later) is None                                  # … and then it is nobody's month
    # an owner who writes one day a week has thirty days in thirty weeks (at 90 records: never a scale)
    weekly = _wdays(*[x for _ in range(30) for x in ((6, None), (1, 20, 5))])
    assert C.warm_reading(weekly)["days"] == 30 and C.warm_reading(weekly[7:]) is None


@pytest.mark.parametrize("burst, gap", [((6, 8, 6), 70), ((6, 8, 6), 200), ((8, 8, 0), 70), ((8, 8, 0), 200),
                                        ((5, 8, 8), 185)])
def test_silence_moves_nothing(tmp_path, burst, gap):
    # review round 1 on rule 6, MAJOR. World it fails in: the silent records filled the 90-record span and
    # pushed the oldest counted days out — the pool shrank to the burst before the silence, and warmth stepped
    # on a day without one message (up on silent day 70 after six warm days, to −2 on day 75 after eight cold
    # ones), staying there until two weeks after the owner came back
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), burst, (gap, None), (40, 8, 2))
    back = 30 + burst[0] + gap
    assert _closes(home, days, stop=back) == []
    assert C.load(home)["warm_scale"] == _scale() and C.load(home)["dials"]["warmth"] == -1
    # while the month is in sight it is the SAME month on every silent day; after 180 silent records there is
    # no reading (and nothing moves without one)
    last = C.warm_reading(days[:30 + burst[0]])
    for silent in range(1, min(gap, 180) + 1, 13):
        assert C.warm_reading(days[:30 + burst[0] + silent]) == last, silent
    assert (C.warm_reading(days[:back]) is None) == (gap >= 185)
    # … and the owner's return moves nothing either
    assert _closes(home, days, start=back) == [] and C.load(home)["warm_scale"] == _scale()


@pytest.mark.parametrize("share,start,want", [
    # a scale centred on 30%: one step up from 40%, two from 55%; one down from 20%, two from 10% — each edge
    # crossed only when the reading is PAST it by 3 points
    (0.43, 0, 1), (0.4299, 0, 0), (0.58, 0, 2), (0.5799, 0, 1), (0.17, 0, -1), (0.1701, 0, 0),
    (0.07, 0, -2), (0.0701, 0, -1), (0.30, 0, 0), (1.0, 0, 2), (0.0, 0, -2),
    # … and left the same way: from one step up the dial comes home below 37%, not at 39.9%
    (0.3701, 1, 1), (0.37, 1, 0), (0.41, 1, 1), (0.58, 1, 2), (0.5201, 2, 2), (0.52, 2, 1), (0.37, 2, 0),
    (0.2299, -1, -1), (0.23, -1, 0), (0.19, -1, -1), (0.07, -1, -2), (0.1299, -2, -2), (0.13, -2, -1),
    (0.23, -2, 0), (0.43, -2, 1), (0.17, 2, -1),
    # where the dial stands further out than a level puts it (it cannot: the offset is read within ±2)
    (0.30, 5, 0), (0.30, -5, 0), (0.60, 7, 2),
])
def test_where_the_reading_puts_the_dial_on_its_scale(share, start, want):
    assert C._warm_offset(share, 0.30, start) == want
    # the same on a scale centred anywhere the edges can all be reached: the bands hang on the centre
    for centre in (0.25, 0.40, 0.55, 0.62):
        assert C._warm_offset(round(share + centre - 0.30, 6), centre, start) == want, centre


@pytest.mark.parametrize("centre", [0.0, 0.05, 0.24, 0.5, 0.76, 0.95, 1.0])
def test_the_edges_on_any_centre_out_at_13_and_28_above_13_and_23_below_back_at_7_22_and_17(centre):
    # the numbers the owner's view names, on scales from one end to the other (shares outside 0–1 are no share)
    def off(delta, start):
        return C._warm_offset(round(centre + delta, 6), centre, start)
    for delta, start, want in [(0.13, 0, 1), (0.1299, 0, 0), (0.28, 0, 2), (0.2799, 0, 1), (-0.13, 0, -1),
                               (-0.1299, 0, 0), (-0.23, 0, -2), (-0.2299, 0, -1),
                               (0.07, 1, 0), (0.0701, 1, 1), (0.22, 2, 1), (0.2201, 2, 2),
                               (-0.07, -1, 0), (-0.0701, -1, -1), (-0.17, -2, -1), (-0.1701, -2, -2)]:
        if 0.0 <= centre + delta <= 1.0:
            assert off(delta, start) == want, (delta, start)


def test_an_edge_no_share_can_reach_is_never_crossed():
    # centred on 21% the second step down would need a share under 1% − 3: there is none, and warmth stops at
    # one step; centred on 80% the second step up would need 105%
    assert C._warm_offset(0.0, 0.21, 0) == -1 and C._warm_offset(1.0, 0.80, 0) == 1
    assert C._warm_offset(0.0, 0.23, 0) == -2 and C._warm_offset(1.0, 0.72, 0) == 2
    assert C._warm_offset(0.0, 0.12, 0) == 0 and C._warm_offset(1.0, 0.88, 0) == 0


def test_a_stored_scale_is_read_only_when_it_is_one():
    good = _scale(quiet=-1)
    assert C._scale(good) == good and C._scale(dict(good, quiet=1))["quiet"] == 1
    assert C._scale(_scale()) == _scale() and "quiet" not in C._scale(dict(good, quiet=0))
    for q in (2, True, "x", None, 1.0, -1.0, -2):
        assert "quiet" not in C._scale(dict(good, quiet=q)), q
    assert C._scale(dict(good, centre=0)) ["centre"] == 0.0 and C._scale(dict(good, centre=1))["centre"] == 1.0
    for bad in (None, [], "x", 3, {}, dict(good, centre=-0.01), dict(good, centre=1.01), dict(good, centre="0.3"),
                dict(good, centre=True), dict(good, centre=None), dict(good, centre=float("nan")),
                dict(good, centre=float("inf")), dict(good, centre=10 ** 400), dict(good, home=3),
                dict(good, home=-3), dict(good, home=1.0), dict(good, home=True), dict(good, home="1"),
                dict(good, home=None), dict(good, at=""), dict(good, at="2027-13-01"), dict(good, at=None),
                dict(good, at=20270301), {k: v for k, v in good.items() if k != "at"},
                {k: v for k, v in good.items() if k != "home"}, {k: v for k, v in good.items() if k != "centre"}):
        assert C._scale(bad) is None, bad
    for home in (-2, 2):
        assert C._scale(dict(good, home=home))["home"] == home
    # what only says where the centre came from is read as far as it can be, and never stops the scale
    loose = C._scale(dict(good, days="x", msgs=None, **{"from": "zzz"}))
    assert (loose["days"], loose["msgs"], loose["from"], loose["centre"]) == (0, 0, "", 0.25)
    # a scale dated after today was written under a clock that was wrong: no scale
    assert C._scale(good, _date(29)) == good and C._scale(good, _date(28)) is None and C._scale(good, "") == good


def test_the_one_anchoring_centres_the_scale_on_the_reading():
    reading = C.warm_reading(_wdays((30, 8, 3)))
    assert C._anchor(reading, 1, _date(40)) == {"centre": 0.375, "home": 1, "at": _date(40),
                                                "from": _date(0), "days": 30, "msgs": 480}
    assert C._anchor(dict(reading, share=1 / 3), 0, _date(40))["centre"] == 0.3333
    assert C._anchor(reading, 9, _date(40))["home"] == 2


def _read(warm, of=240):
    return {"share": warm / of, "days": 30, "msgs": of, "warm": warm, "from": _date(11), "to": _date(40)}


def test_the_owners_position_is_home_on_the_scale_as_it_is_centred():
    # World it fails in (the design until review): a setting centred the scale on the reading of its day
    put = _scale(home=1, at=_date(40))
    assert C._set_scale(_scale(), _read(60), 1, _date(40)) == put        # the reading where the centre is
    assert C._set_scale(_scale(quiet=1), _read(60), 1, _date(40)) == put  # an older quiet is over with it
    assert C._set_scale(_scale(quiet=-1), None, 1, _date(40)) == put     # no reading: home moves, nothing more
    assert C._set_scale(None, _read(60), 1, _date(40)) is None and C._set_scale(None, None, 1, "d") is None
    assert C._set_scale(_scale(), _read(60), 9, "d")["home"] == 2 and C._set_scale(_scale(), None, -9, "d")["home"] == -2
    # the reading outside the home band, as the close that lets a quiet go reads it (the edge less the margin:
    # under 18% or over 32% on a centre of 25%): no step toward that side while it lasts
    assert C._set_scale(_scale(), _read(43), 0, _date(40)) == _scale(home=0, at=_date(40), quiet=-1)
    assert "quiet" not in C._set_scale(_scale(), _read(44), 0, _date(40))
    assert C._set_scale(_scale(), _read(77), 0, _date(40)) == _scale(home=0, at=_date(40), quiet=1)
    assert "quiet" not in C._set_scale(_scale(), _read(76), 0, _date(40))
    assert C._set_scale(_scale(quiet=1), _read(2), -2, _date(40))["quiet"] == -1
    # … and the next close does not let go of it on the same reading
    for warm, days in ((43, _wdays((21, 8, 2), (1, 8, 1), (8, 8, 0))), (77, _wdays((21, 8, 2), (1, 8, 3), (8, 8, 4)))):
        got = C._set_scale(_scale(), _read(warm), 0, _date(40))
        assert C.warm_reading(days)["warm"] == 2 * warm
        assert C._close_scale(days, {"dials": {"warmth": 0}, "warm_scale": got}, "d") == got


def test_a_move_taken_back_quiets_its_way_and_does_not_raise_the_baseline():
    # review round 1 on rule 6. World it fails in: every veto made the restored value HOME — with home −1 the
    # dial went to 0 and to +1, the owner took the last step back, and 0 was home for good
    for reading in (None, _read(60), _read(200), _read(4)):               # (whatever the reading: home stays)
        assert C._veto_scale(_scale(), 1, 0, _date(50), reading) == _scale(quiet=1)        # no step up
        assert C._veto_scale(_scale(), -2, -1, _date(50), reading) == _scale(quiet=-1)     # a step away from home
        assert C._veto_scale(_scale(home=0), 2, 1, _date(50), reading) == _scale(home=0, quiet=1)
        assert C._veto_scale(_scale(quiet=1), -2, -1, _date(50), reading)["quiet"] == -1
        assert C._veto_scale(None, 0, 1, _date(50), reading) is None


@pytest.mark.parametrize("home, old, back", [(-1, -1, -2), (0, 1, 2), (0, 0, 1), (-1, 0, 1), (1, 0, -1), (1, 1, 2),
                                             (2, 2, 1), (2, 1, 0), (-2, -1, 0), (0, -1, -2), (0, 0, -1)])
def test_the_way_home_taken_back_is_the_owner_setting_that_value(home, old, back):
    # review round 2 on rule 6 (MAJOR). The dial's way home taken back is EXACTLY the owner setting the value it
    # goes back to — one code path, whatever the reading. World it fails in: the veto had a rule of its own,
    # "home there, quiet toward the vetoed side", which took the reading to be in the home band. From two steps
    # out it is not: +1 → 0 at 46% on a scale centred on 25%, taken back, made +1 home with the DRIER side
    # quiet — and the next close stepped warmth to +2
    was = _scale(home=home, quiet=-1)
    for warm in (0, 20, 43, 44, 60, 76, 77, 110, 111, 150, 240):
        reading = _read(warm)
        got = C._veto_scale(was, old, back, _date(50), reading)
        assert got == C._set_scale(was, reading, back, _date(50)), warm
        assert got["home"] == back and got["centre"] == 0.25 and got["at"] == _date(50)
        assert got.get("quiet", 0) == (1 if warm >= 77 else -1 if warm <= 43 else 0), warm
    assert C._veto_scale(was, old, back, _date(50), None) == C._set_scale(was, None, back, _date(50))
    assert C._veto_scale(_scale(home=0), 1, 7, "d", None)["home"] == 2


def test_one_step_toward_where_the_reading_puts_warmth_and_the_words_say_it():
    days = _wdays((10, 8, 2), (20, 8, 0))                                 # 20 of 240 warm: 8%
    state = _state(warmth=-1, pins=["humour", "directness"])
    assert C.propose(days, state, [], days[-1]["date"]) == []             # no scale: nothing to read it on
    (mv,) = C.propose(days, dict(state, warm_scale=_scale()), [], days[-1]["date"])
    assert mv == {"dial": "warmth", "from": -1, "to": -2,
                  "why": ("of the 480 messages of my last 30 days with messages, 8% sounded warm — clearly less "
                          "than where my scale is centred (25%, with warmth at -1), so warmth belongs at -2: one "
                          "step down"),
                  "reading": 0.0833, "centre": 0.25, "home": -1, "target": -2, "days_read": 30, "msgs": 480}
    # far above: two steps belong, ONE is made
    up = _wdays((30, 8, 6))
    (mv,) = C.propose(up, dict(state, warm_scale=_scale()), [], up[-1]["date"])
    assert (mv["from"], mv["to"], mv["target"]) == (-1, 0, 1) and mv["why"].endswith(
        "75% sounded warm — clearly more than where my scale is centred (25%, with warmth at -1), so warmth "
        "belongs at +1: one step up")
    # back near the centre from a step out: the way home is a move like any other, and says so
    home_days = _wdays((30, 8, 2))
    (mv,) = C.propose(home_days, dict(_state(warmth=0, pins=["humour", "directness"]), warm_scale=_scale()), [],
                      home_days[-1]["date"])
    assert (mv["from"], mv["to"], mv["target"]) == (0, -1, -1) and (
        "25% sounded warm — about where my scale is centred (25%, with warmth at -1), so warmth belongs at -1: "
        "one step down") in mv["why"]
    # the words follow where the READING stands, not where the dial can go (review round 1: with home at +2 a
    # reading of 75% was "about where my scale is centred (25%…)"), and no position is called "+0"
    (mv,) = C.propose(up, dict(_state(warmth=1, pins=["humour", "directness"]), warm_scale=_scale(home=2)), [],
                      up[-1]["date"])
    assert (mv["from"], mv["to"], mv["target"]) == (1, 2, 2) and mv["why"].endswith(
        "75% sounded warm — clearly more than where my scale is centred (25%, with warmth at +2), so warmth "
        "belongs at +2, the end of the dial: one step up")
    (mv,) = C.propose(days, dict(_state(warmth=-1, pins=["humour", "directness"]), warm_scale=_scale(home=-2)), [],
                      days[-1]["date"])
    assert (mv["to"], mv["target"]) == (-2, -2) and mv["why"].endswith(
        "8% sounded warm — clearly less than where my scale is centred (25%, with warmth at -2), so warmth "
        "belongs at -2, the end of the dial: one step down")
    (mv,) = C.propose(home_days, dict(_state(warmth=1, pins=["humour", "directness"]), warm_scale=_scale(home=0)),
                      [], home_days[-1]["date"])
    assert mv["why"].endswith("about where my scale is centred (25%, with warmth at 0), so warmth belongs at 0: "
                              "one step down")
    # at the end of the dial there is no further step; where it belongs already, none; no reading, none
    assert C.propose(days, dict(_state(warmth=-2, pins=["humour", "directness"]), warm_scale=_scale()), [],
                     days[-1]["date"]) == []
    assert C.propose(up, dict(_state(warmth=2, pins=["humour", "directness"]), warm_scale=_scale(home=1)), [],
                     up[-1]["date"]) == []
    assert C.propose(home_days, dict(state, warm_scale=_scale()), [], home_days[-1]["date"]) == []
    assert C.propose(days[:13], dict(state, warm_scale=_scale(centre=0.9)), [], days[12]["date"]) == []
    # a pinned warmth does not move; a scale that cannot be read is no scale
    assert C.propose(days, dict(_state(warmth=-1, pins=["warmth", "humour", "directness"]), warm_scale=_scale()),
                     [], days[-1]["date"]) == []
    assert C.propose(days, dict(state, warm_scale=_scale(centre="x")), [], days[-1]["date"]) == []


def test_how_many_sounded_unhappy_moves_warmth_no_more():
    # half the "unhappy" count was a bare negative label (21 of 26 messages in the real records): it is still
    # counted in the day record, and warmth does not read it
    plain = _wdays((10, 8, 2), (20, 8, 1))
    sour = [dict(d, said_unhappy=6) for d in plain]
    broken = [dict(d, said_unhappy=2 ** 63) for d in plain]
    state = dict(_state(warmth=-1, pins=["humour", "directness"]), warm_scale=_scale())
    for days in (plain, sour, broken):
        assert C.propose(days, state, [], days[-1]["date"]) == []         # 40 of 240: 17%, inside the band
    cold = _wdays((10, 8, 2), (20, 8, 0))
    assert (C.propose([dict(d, said_unhappy=8) for d in cold], state, [], cold[-1]["date"])
            == C.propose(cold, state, [], cold[-1]["date"]) != [])


def test_the_scale_is_anchored_once_on_the_first_full_month(tmp_path):
    home = _home(tmp_path)
    days = _wdays((40, 8, 2))
    assert _closes(home, days, stop=29) == [] and C.load(home)["warm_scale"] is None
    assert _closes(home, days, start=29, stop=30) == []
    want = {"centre": 0.25, "home": -1, "at": _date(29), "from": _date(0), "days": 30, "msgs": 480}
    assert C.load(home)["warm_scale"] == want
    assert json.loads((home / C.SELFHOOD_REL / C.CHARACTER_FILENAME).read_text())["warm_scale"] == want
    assert _closes(home, days, start=30) == [] and C.load(home)["warm_scale"] == want   # once: it does not follow
    # before there is a scale nothing moves, whatever the days say; and home is where the dial stands THEN
    other = _home(tmp_path / "b")
    warm = _wdays((29, 8, 8), (11, 8, 0))
    C.set_dial(other, "warmth", 1, now=datetime.datetime.combine(DAY0, datetime.time(9), UTC))
    assert C.load(other)["warm_scale"] is None                           # set with no reading: no scale yet
    assert _closes(other, warm, stop=30) == []
    got = C.load(other)["warm_scale"]
    assert (got["home"], got["centre"], got["at"]) == (1, round(232 / 240, 4), _date(29))
    assert _closes(other, warm, start=30)[0] == (33, "warmth +1 → +0")


def test_a_colder_month_steps_warmth_down_and_ordinary_days_bring_it_home(tmp_path):
    # THE acceptance of the rule. 30 ordinary days (2 of 8 warm), 20 days with nothing warm, 60 ordinary days.
    # The reading falls 2 messages of 240 a day: past the edge (25% − 10 − 3 = 12%) on the 16th cold day. On
    # the way back the month still holds cold days: 18% (the edge + 3) is reached on the 22nd ordinary day.
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (20, 8, 0), (60, 8, 2))
    assert _closes(home, days) == [(45, "warmth -1 → -2"), (71, "warmth -2 → -1")]
    assert C.load(home)["dials"] == dict(C.START) and C.load(home)["warm_scale"]["home"] == -1
    rows = [r for r in C.log_rows(home) if r["kind"] == C.KIND_MOVE]
    assert [(r["reading"], r["centre"], r["home"], r["target"], r["rule"]) for r in rows] == [
        (round(28 / 240, 4), 0.25, -1, -2, 6), (round(44 / 240, 4), 0.25, -1, -1, 6)]
    assert "evidence_from" not in rows[0] and "days_up" not in rows[0]    # no memory but the scale


def test_a_warmer_month_steps_warmth_up_twice_and_ordinary_days_bring_it_home(tmp_path):
    # 5 of 8 warm: +3 messages of 240 a day. One step from 38% (the 11th day), the second from 53% (the 23rd);
    # home again through 47% (the 13th ordinary day) and 32% (the 25th)
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (30, 8, 5), (60, 8, 2))
    assert _closes(home, days) == [(40, "warmth -1 → +0"), (52, "warmth +0 → +1"), (72, "warmth +1 → +0"),
                                   (84, "warmth +0 → -1")]
    assert C.load(home)["dials"] == dict(C.START)


@pytest.mark.parametrize("burst", [(1, 8, 0), (5, 8, 0), (15, 8, 0), (1, 8, 8), (5, 8, 8), (3, 40, 0)])
def test_a_few_days_of_anything_move_nothing(tmp_path, burst):
    # the rule it replaces: three to five colder days stepped warmth to −2. Five days with nothing warm take the
    # month from 25% to 21%; five days of ALL warm to 37.5% — half a point short
    home = _home(tmp_path)
    assert _closes(home, _wdays((30, 8, 2), burst, (45, 8, 2))) == []
    assert C.load(home)["dials"]["warmth"] == -1


def test_the_first_days_past_an_edge_do_move(tmp_path):
    # (the control of the test above: one more day each way is a step)
    assert _closes(_home(tmp_path / "a"), _wdays((30, 8, 2), (16, 8, 0)))[-1] == (45, "warmth -1 → -2")
    assert _closes(_home(tmp_path / "b"), _wdays((30, 8, 2), (6, 8, 8)))[-1] == (35, "warmth -1 → +0")


def test_warmth_moves_one_step_a_day_and_comes_home_from_the_end_of_the_dial(tmp_path):
    # where the rule it replaces left warmth for good: at −2 (or +2) under ordinary days
    for start, want in ((2, [(30, "warmth +2 → +1"), (31, "warmth +1 → +0"), (32, "warmth +0 → -1")]),
                        (-2, [(30, "warmth -2 → -1")])):
        home = _home(tmp_path / str(start))
        days = _wdays((40, 8, 2))
        _closes(home, days, stop=30)
        path = home / C.SELFHOOD_REL / C.CHARACTER_FILENAME
        raw = json.loads(path.read_text())
        raw["dials"]["warmth"] = start                                   # (as if steps had taken it there)
        path.write_text(json.dumps(raw))
        C._MEMO.clear()
        assert _closes(home, days, start=30) == want and C.load(home)["dials"]["warmth"] == -1


def test_a_pinned_warmth_holds_and_goes_where_it_belongs_once_let_go(tmp_path):
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (30, 8, 0))
    C.set_pin(home, "warmth", True, now=datetime.datetime.combine(DAY0, datetime.time(9), UTC))
    assert _closes(home, days, stop=55) == [] and C.load(home)["dials"]["warmth"] == -1
    assert C.load(home)["warm_scale"]["centre"] == 0.25                  # the scale is made all the same
    assert C.set_pin(home, "warmth", False, now=_afternoon(54))[1] == "warmth is free to move again"
    assert _closes(home, days, start=55, stop=56) == [(55, "warmth -1 → -2")]
    assert C.set_pin(home, "humour", True, now=_afternoon(55))[1] == "humour is pinned at +1"
    assert C.set_pin(home, "humour", False, now=_afternoon(55))[1] == (
        "humour is free to move again — the count toward its next move starts from today")


def test_a_step_the_owner_takes_back_is_not_made_again_and_nothing_steps_the_other_way(tmp_path):
    # the reviewer's case. World it fails in (the design as first written: the veto centres the scale on the
    # reading of its day — 12%, a reading that had just crossed an edge): the ordinary days that return read
    # 25%, thirteen points above that centre, and warmth stepped UP to 0, past where the owner had put it
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (20, 8, 0), (60, 8, 2), (20, 8, 0))
    assert _closes(home, days, stop=46) == [(45, "warmth -1 → -2")]
    _put(home, days[:46])
    state, said = C.veto(home, now=_afternoon(45))
    assert said.startswith("warmth -2 → -1") and state["dials"]["warmth"] == -1
    assert C.load(home)["warm_scale"] == _scale(quiet=-1)                # home and centre as they were
    # the cold days go on: not asked for again; the ordinary days return: nothing moves, either way
    assert _closes(home, days, start=46, stop=110) == []
    assert C.load(home)["warm_scale"] == _scale()                        # … and the quiet is over with the reading back
    # a second colder month is a new one: it steps
    assert _closes(home, days, start=110) == [(125, "warmth -1 → -2")]


def _close_until(home, days, start, want):
    """Close day by day from ``start`` until the move ``want`` is made: its day index (no other move before it)."""
    for i in range(start, len(days)):
        got = _closes(home, days, start=i, stop=i + 1)
        if got:
            assert [m[1] for m in got] == [want], got
            return i
    raise AssertionError(f"{want} was never made")


def _veto_by_command(home, days, i):
    _put(home, days[:i + 1])
    return C.command("character veto", home, now=_afternoon(i)).split("\n")[0]


def _same_when_worked_out_again(tmp_path, home, days, name="replayed"):
    other = tmp_path / name
    _as_an_older_rules(home, other, days)
    assert "now rule 6" in C.replay(other, days, now=_afternoon(len(days)))
    lived, again = C.load(home), C.load(other)
    assert again["warm_scale"] == lived["warm_scale"] and again["dials"] == lived["dials"]
    assert again["changed"] == lived["changed"]
    key = lambda r: (r["kind"], r.get("dial"), r.get("from"), r.get("to"), r.get("of_to"))  # noqa: E731
    assert ([key(r) for r in C.log_rows(other) if r.get("dial") == "warmth"]
            == [key(r) for r in C.log_rows(home) if r.get("dial") == "warmth"])


WAY_HOME = {
    # after the month that centres the scale (25%, home −1): the stretch that takes warmth two steps out, the
    # level it then settles at (one step out: the way home is made on the way there), the steps, the quiet side
    "up": dict(out=(25, 8, 7), level=(8, 3), further=(8, 8), steps=["warmth -1 → +0", "warmth +0 → +1"],
               home_step="warmth +1 → +0", back=1, quiet=1, beyond="warmth +1 → +2", side="warmer",
               waits="between 18% and 32%"),
    "down": dict(out=(40, 8, 0), level=(8, 1), further=(8, 0), steps=["warmth +1 → +0", "warmth +0 → -1"],
                 home_step="warmth -1 → +0", back=-1, quiet=-1, beyond="warmth -1 → -2", side="drier",
                 waits="between 18% and 32%"),
}


LEVEL_DAYS = 80


def _two_out_and_the_way_home_taken_back(tmp_path, way, after):
    """Lived to the veto of the way home from two steps out; ``after`` = the spans of days that follow it."""
    w = WAY_HOME[way]
    home = _home(tmp_path / "live")
    days = _wdays((30, 8, 2), w["out"], (LEVEL_DAYS, *w["level"]), *after)
    assert _closes(home, days, stop=30) == []
    if way == "down":                                    # the owner's home is +1: two steps down are −1
        _put(home, days[:30])
        assert C.command("character warmth +1", home, now=_afternoon(29)).startswith("✓ warmth -1 → +1")
    n = 30 + w["out"][0]
    assert [m[1] for m in _closes(home, days, start=30, stop=n)] == w["steps"]
    i = _close_until(home, days, n, w["home_step"])
    reading = C.warm_reading(days[:i + 1])["share"]
    assert abs(reading - 0.25) > 0.07                    # the reading is NOT in the home band: one step out
    if way == "down":                                    # (a setting that moved the dial reads as one)
        assert f"{_date(30)}: warmth -1 → +1, set by the owner" in C.story(home)
    # the veto reads the days there are at that moment — not a record written after it (a day record of
    # ordinary days dated later, as a restored file may hold, would read 25% here and mark nothing quiet)
    _put(home, days[:i + 1] + [_wd(k, 8, 2) for k in range(i + 400, i + 430)])
    said = C.command("character veto", home, now=_afternoon(i)).split("\n")[0]
    assert said.startswith(f"✓ {w['home_step'].split(' ')[0]} {w['home_step'][-2:]} → {w['back']:+d}"), said
    assert C.load(home)["warm_scale"] == _scale(home=w["back"], at=_date(i + 1), quiet=w["quiet"])
    return home, days, i


@pytest.mark.parametrize("way", ["up", "down"])
def test_the_way_home_from_two_steps_out_taken_back_holds_while_the_level_stays(tmp_path, way, capsys):
    # the reviewer's reproduction and its mirror, through the real day close and the owner's command. World it
    # fails in (review round 2): the next close stepped warmth PAST the restored value — to +2 at a level of
    # 40%, to −2 at 10% — and it stayed there
    w = WAY_HOME[way]
    home, days, i = _two_out_and_the_way_home_taken_back(tmp_path, way, [(60, 8, 2), (45, *w["further"])])
    # the owner's view in that state says what is true: no step that way, and what it waits for
    view = C.view(home)
    print(view)
    assert (f"with home at warmth {w['back']:+d} (set on {_date(i + 1)})" in view and
            f"For now warmth makes no step {w['side']}: you set it, or took back a step it made, while your "
            f"messages read that way, and it waits until the share is back {w['waits']}.") in view
    # (i) the level stays, 40 closes and more: nothing moves, the quiet holds
    held = 30 + w["out"][0] + LEVEL_DAYS
    assert _closes(home, days, start=i + 1, stop=held) == [] and held - i > 40
    assert C.load(home)["dials"]["warmth"] == w["back"] and C.load(home)["warm_scale"]["quiet"] == w["quiet"]
    # (ii) the ordinary days return: the dial is at the restored value and stays — that is its home
    assert _closes(home, days, start=held, stop=held + 60) == []
    assert C.load(home)["warm_scale"] == _scale(home=w["back"], at=_date(i + 1))       # the quiet is over
    # … and a NEW stretch is answered, from there
    assert _closes(home, days, start=held + 60)[0][1] == w["beyond"]
    _same_when_worked_out_again(tmp_path, home, days)


@pytest.mark.parametrize("way", ["up", "down"])
def test_the_way_home_from_two_steps_out_taken_back_is_not_passed_when_the_level_goes_further_out(tmp_path, way):
    # (iii) the level turns and goes further out right after the veto: no move past the restored value while
    # the quiet holds (it holds: the reading never came back)
    w = WAY_HOME[way]
    home, days, i = _two_out_and_the_way_home_taken_back(tmp_path, way, [])
    days = days[:i + 1] + [(_wd(k, *w["further"])) for k in range(i + 1, i + 46)]
    assert _closes(home, days, start=i + 1) == []
    assert C.load(home)["dials"]["warmth"] == w["back"] and C.load(home)["warm_scale"]["quiet"] == w["quiet"]
    _same_when_worked_out_again(tmp_path, home, days)


@pytest.mark.parametrize("way", ["down", "up"])
def test_the_way_home_from_one_step_out_taken_back_is_home_there(tmp_path, way):
    # one step out the reading IS in the home band when the way home is made: the setting marks no quiet side,
    # warmth stays at the restored value while the ordinary days go on, and a later stretch is answered from it
    spell, back_step, back, further, beyond = (((20, 8, 0), "warmth -2 → -1", -2, (40, 8, 6), "warmth -2 → -1")
                                               if way == "down" else
                                               ((14, 8, 6), "warmth +0 → -1", 0, (40, 8, 0), "warmth +0 → -1"))
    home = _home(tmp_path / "live")
    days = _wdays((30, 8, 2), spell, (70, 8, 2), further)
    n = 30 + spell[0]
    assert len(_closes(home, days, stop=n)) == 1
    i = _close_until(home, days, n, back_step)
    assert abs(C.warm_reading(days[:i + 1])["share"] - 0.25) <= 0.07
    assert _veto_by_command(home, days, i).startswith("✓ warmth")
    assert C.load(home)["warm_scale"] == _scale(home=back, at=_date(i + 1))
    assert "For now" not in C.view(home)
    assert _closes(home, days, start=i + 1, stop=n + 70) == [] and C.load(home)["dials"]["warmth"] == back
    later = _closes(home, days, start=n + 70)
    assert later and later[0][1] == beyond                               # (the stretch the other way: one step)
    _same_when_worked_out_again(tmp_path, home, days)


def test_a_veto_after_a_veto_and_a_setting_after_a_veto(tmp_path):
    # two out, the way home taken back (home +1, the warmer side quiet). A second veto then finds the step that
    # had brought warmth to +1 — which is home now: taking it back takes the dial OFF home, to where the owner
    # wants it instead — the same setting again (home 0; the reading, 46%, lies above its band: quiet). Had home
    # stayed +1, the dial would have walked back up to it when the ordinary days returned: the step just vetoed.
    # In the other run the owner sets 0 instead: the same scale
    home, days, i = _two_out_and_the_way_home_taken_back(tmp_path / "vv", "up", [(60, 8, 2)])
    _put(home, days[:i + 1])
    said = C.command("character veto", home, now=_afternoon(i) + datetime.timedelta(hours=1)).split("\n")[0]
    assert said.startswith("✓ warmth +1 → +0")
    assert C.load(home)["warm_scale"] == _scale(home=0, at=_date(i + 1), quiet=1)
    # nothing moves in the closes after it, nor when the ordinary days are back: 0 is home
    assert _closes(home, days, start=i + 1) == [] and C.load(home)["dials"]["warmth"] == 0
    assert C.load(home)["warm_scale"] == _scale(home=0, at=_date(i + 1))
    _same_when_worked_out_again(tmp_path / "vv", home, days)
    home, days, i = _two_out_and_the_way_home_taken_back(tmp_path / "vs", "up", [(60, 8, 2)])
    _put(home, days[:i + 1])
    assert C.command("character warmth 0", home, now=_afternoon(i) + datetime.timedelta(hours=1)).startswith("✓ warmth +1 → +0")
    assert C.load(home)["warm_scale"] == _scale(home=0, at=_date(i + 1), quiet=1)
    assert _closes(home, days, start=i + 1) == [] and C.load(home)["warm_scale"] == _scale(home=0, at=_date(i + 1))
    _same_when_worked_out_again(tmp_path / "vs", home, days)


def test_a_way_home_veto_in_a_replay_reads_the_reading_of_its_moment():
    # the replay hands ``_veto_scale`` the reading as of the veto's stamp, as the live veto does
    # (final review, NIT: the records END back in the home band — a replay that read the veto on the reading at
    # the end of the records would carry no quiet from the veto and step +1 → +2 at the closes right after it)
    days = _wdays((30, 8, 2), (25, 8, 7), (12, 8, 3), (60, 8, 2))
    at = lambda i, h: _date(i) + f"T{h:02d}:00:00Z"  # noqa: E731
    start = {"at": at(0, 10), "kind": C.KIND_START, "dials": dict(C.START)}
    out, end = C.replay_path([start], days, days[-1]["date"])
    step = next(r for r in out if r["kind"] == C.KIND_MOVE and (r["from"], r["to"]) == (1, 0))
    day = datetime.date.fromisoformat(step["through"]) - DAY0
    veto = {"at": at(day.days + 1, 15), "kind": C.KIND_VETO, "dial": "warmth", "from": 0, "to": 1,
            "of": step["at"], "of_to": 0, "why": "the owner took the last automatic move back"}
    out, end = C.replay_path([start, veto], days, days[-1]["date"])
    assert end["dials"]["warmth"] == 1 and end["warm_scale"] == _scale(home=1, at=_date(day.days + 1))
    assert [(r["from"], r["to"]) for r in out if r["kind"] == C.KIND_MOVE] == [(-1, 0), (0, 1), (1, 0)]


def test_a_quiet_way_stays_quiet_while_the_reading_stays_out_and_the_other_way_is_open():
    cold = _wdays((10, 8, 2), (20, 8, 0))
    state = dict(_state(warmth=-1, pins=["humour", "directness"]), warm_scale=_scale(quiet=-1))
    assert C.propose(cold, state, [], cold[-1]["date"]) == []
    assert C._close_scale(cold, state, cold[-1]["date"]) == _scale(quiet=-1)          # 8%: still out
    warm = _wdays((30, 8, 6))
    (mv,) = C.propose(warm, state, [], warm[-1]["date"])                 # the other way is not the owner's no
    assert (mv["from"], mv["to"]) == (-1, 0)
    assert C._close_scale(warm, state, warm[-1]["date"]) == _scale()
    # back means back past the edge by the margin, read from one step out: 18% (44 of 240), not 17.9%
    assert "quiet" not in C._close_scale(_wdays((8, 8, 0), (22, 8, 2)), state, "d")
    assert C._close_scale(_wdays((9, 8, 0), (21, 8, 2)), state, "d")["quiet"] == -1
    up = dict(state, warm_scale=_scale(quiet=1))
    assert C._close_scale(_wdays((14, 8, 8), (16, 8, 2)), up, "d")["quiet"] == 1      # 60%: still out
    assert "quiet" not in C._close_scale(_wdays((30, 8, 2)), up, "d")
    assert C._close_scale(cold[:10], up, "d")["quiet"] == 1                           # no reading: nothing is let go
    assert C.propose(_wdays((30, 8, 6)), dict(up, dials={"warmth": -1, "humour": 0, "directness": 0}), [],
                     _date(29)) == []


def test_a_setting_in_a_cold_spell_is_home_and_the_centre_stays(tmp_path):
    # the reviewer's finding on the design as approved. World it fails in: the setting centred the scale on the
    # reading of its day (17%); the ordinary days that came back read 8 points above that centre — and in the
    # simulation on the real days warmth stepped up to +1 in 32 of 40 runs
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (10, 8, 0), (120, 8, 2))
    assert _closes(home, days, stop=40) == []
    _put(home, days[:40])
    C.set_dial(home, "warmth", 0, now=_afternoon(39))                    # ten cold days in: 40 of 240
    assert C.load(home)["warm_scale"] == _scale(home=0, at=_date(40), quiet=-1)
    assert _closes(home, days, start=40) == [] and C.load(home)["dials"]["warmth"] == 0
    want = _scale(home=0, at=_date(40))
    assert C.load(home)["warm_scale"] == want                            # the centre as it was first read
    # another dial's setting leaves the scale alone; "already there" — at home — too, and writes no row
    C.set_dial(home, "humour", 2, now=_afternoon(159))
    rows = len(C.log_rows(home))
    assert C.set_dial(home, "warmth", 0, now=_afternoon(159))[1] == "warmth is already at +0"
    assert C.load(home)["warm_scale"] == want and len(C.log_rows(home)) == rows + 0


def test_naming_the_value_warmth_already_has_away_from_home_makes_it_home(tmp_path):
    # review round 1 on rule 6. World it fails in: warmth had stepped to −2 in a cold month, the owner typed
    # "character warmth -2" — "warmth is already at -2", nothing kept — and the dial walked back to −1 when the
    # ordinary days returned (a replay, which reads the owner's rows, had no row to read either)
    home = _home(tmp_path / "live")
    days = _wdays((30, 8, 2), (20, 8, 0), (60, 8, 2))
    assert _closes(home, days, stop=47) == [(45, "warmth -1 → -2")]
    _put(home, days[:47])
    state, said = C.set_dial(home, "warmth", -2, why="Elena said so", now=_afternoon(46))
    assert said == "warmth is already at -2; that is its home now (it was -1)"
    assert state["dials"]["warmth"] == -2 and state["changed"]["warmth"] == _date(47)
    assert C.load(home)["warm_scale"] == _scale(home=-2, at=_date(47), quiet=-1)
    assert C.log_rows(home)[-1] == {"at": _afternoon(46).strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": C.KIND_OWNER,
                                    "dial": "warmth", "from": -2, "to": -2, "why": "Elena said so"}
    # the command says it as a change, with the view (it said "Nothing changed.")
    other_home = _home(tmp_path / "command")
    _closes(other_home, days, stop=47)
    _put(other_home, days[:47])
    said = C.command("character warmth -2", other_home, now=_afternoon(46))
    assert said.startswith("✓ warmth is already at -2; that is its home now (it was -1)\n\nCharacter: «")
    assert "Nothing changed" not in said and "with home at warmth -2" in said
    assert C.command("character warmth -2", other_home, now=_afternoon(46)) == "Warmth is already at -2. Nothing changed."
    # the ordinary days return: it stays (it went −2 → −1 on day 81)
    assert _closes(home, days, start=47) == [] and C.load(home)["dials"]["warmth"] == -2
    assert C.load(home)["warm_scale"] == _scale(home=-2, at=_date(47))
    # the step it had made can no longer be taken back (the owner has set the dial since); a second time it
    # IS at home: nothing written
    assert "no automatic move still stands" in C.veto(home, now=_afternoon(106))[1]
    rows = len(C.log_rows(home))
    assert C.set_dial(home, "warmth", -2, now=_afternoon(106))[1] == "warmth is already at -2"
    assert len(C.log_rows(home)) == rows
    # … and the path worked out again is the one lived, the owner's row in it
    # (another dial set meanwhile: its setting is no setting of warmth's home, live or worked out again)
    C.set_dial(home, "humour", 2, now=_afternoon(106))
    assert C.load(home)["warm_scale"] == _scale(home=-2, at=_date(47))
    other = tmp_path / "replayed"
    _as_an_older_rules(home, other, days)
    assert "now rule 6" in C.replay(other, days, now=_afternoon(len(days)))
    assert C.load(other)["warm_scale"] == C.load(home)["warm_scale"] and C.load(other)["dials"] == C.load(home)["dials"]
    assert C.load(other)["changed"] == C.load(home)["changed"] and C.load(home)["changed"]["warmth"] == _date(47)
    assert [(r["kind"], r.get("from"), r.get("to")) for r in C.log_rows(other) if r.get("dial") == "warmth"] == [
        (C.KIND_MOVE, -1, -2), (C.KIND_OWNER, -2, -2)]
    # a dial that has no home says "already", as it did
    assert C.set_dial(home, "humour", 2, now=_afternoon(106))[1] == "humour is already at +2"
    # the history says what the same-value setting did (it read "warmth -2 → -2, set by the owner")
    assert f"{_date(47)}: warmth -2 made its home by the owner" in C.story(home)
    assert "-2 → -2" not in C.story(home) and f"{_date(107)}: humour +1 → +2, set by the owner" in C.story(home)
    # a scale that had to be worked out again for an "already at" answer is kept (it costs seconds on a long
    # history, and was paid again at every such answer while the stored one was missing)
    path = home / C.SELFHOOD_REL / C.CHARACTER_FILENAME
    _put(home, days)
    raw = json.loads(path.read_text())
    good = raw.pop("warm_scale")
    path.write_text(json.dumps(raw))
    C._MEMO.clear()
    assert C.set_dial(home, "warmth", -2, now=_afternoon(106))[1] == "warmth is already at -2"
    assert json.loads(path.read_text())["warm_scale"] == good == _scale(home=-2, at=_date(47))
    before, written = path.read_bytes(), path.stat().st_mtime_ns
    assert C.set_dial(home, "warmth", -2, now=_afternoon(106))[1] == "warmth is already at -2"
    assert path.stat().st_mtime_ns == written                            # a sound scale: the file is not written
    assert path.read_bytes() == before and len(C.log_rows(home)) == rows + 1         # (the humour row; no other)


def test_a_step_taken_back_does_not_raise_the_baseline(tmp_path):
    # review round 1 on rule 6 (fixrev-g S2). World it fails in: home −1; a warm month took warmth to 0 and to
    # +1; the owner took the last step back — and 0 was HOME: when the ordinary days returned warmth stayed at
    # 0 for good, one step above where the owner had it
    home = _home(tmp_path / "live")
    days = _wdays((30, 8, 2), (40, 8, 6), (70, 8, 2))
    moves = _closes(home, days, stop=60)
    assert [m[1] for m in moves] == ["warmth -1 → +0", "warmth +0 → +1"]
    _put(home, days[:60])
    state, said = C.veto(home, now=_afternoon(59))
    assert said.startswith("warmth +1 → +0") and state["dials"]["warmth"] == 0
    assert C.load(home)["warm_scale"] == _scale(quiet=1)                 # home where it was, no step up
    # the warm days go on: the step is not made again; the ordinary days return: warmth walks HOME
    assert _closes(home, days, start=60, stop=70) == []
    back = _closes(home, days, start=70)
    assert [m[1] for m in back] == ["warmth +0 → -1"] and C.load(home)["dials"]["warmth"] == -1
    assert C.load(home)["warm_scale"] == _scale()
    other = tmp_path / "replayed"
    _as_an_older_rules(home, other, days)
    C.replay(other, days, now=_afternoon(len(days)))
    assert C.load(other)["warm_scale"] == _scale() and C.load(other)["dials"] == C.load(home)["dials"]
    assert [(r["kind"], r["from"], r["to"]) for r in C.log_rows(other) if r.get("dial") == "warmth"] == [
        (r["kind"], r["from"], r["to"]) for r in C.log_rows(home) if r.get("dial") == "warmth"]


@pytest.mark.parametrize("every, first", [(4, 116), (6, 174), (7, 203)])
def test_an_owner_who_writes_one_day_in_four_to_seven_gets_a_scale_and_no_move(tmp_path, every, first):
    # review round 1 (finding: 20 messages every fourth day never got a scale — 30 such days never fit in 90
    # records). The window is looked for among 210: one day a week still gives thirty
    days = [(_day(i, said=(20, 5, 0), clean=4, trouble=1, written_at=_date(i + 1) + "T03:00:00Z") if i % every == 0
             else _day(i, clean=4, trouble=1, written_at=_date(i + 1) + "T03:00:00Z")) for i in range(first + 60)]
    home = _home(tmp_path)
    assert _closes(home, days, stop=first) == [] and C.load(home)["warm_scale"] is None
    assert _closes(home, days, start=first) == []
    assert C.load(home)["warm_scale"] == {"centre": 0.25, "home": -1, "at": _date(first), "from": _date(0),
                                          "days": 30, "msgs": 600}
    # … and a lasting change is still seen: the sixteenth cold day of thirty
    cold = days + [(_day(i, said=(20, 0, 0), clean=4, trouble=1, written_at=_date(i + 1) + "T03:00:00Z")
                    if i % every == 0 else _day(i, clean=4, trouble=1, written_at=_date(i + 1) + "T03:00:00Z"))
                   for i in range(first + 60, first + 60 + 20 * every)]
    (mv,) = _closes(home, cold, start=first + 60)
    assert mv[1] == "warmth -1 → -2"
    assert sum(1 for i in range(first + 60, mv[0] + 1) if i % every == 0) == 16


def test_one_day_in_eight_is_too_few_for_a_reading():
    days = [(_day(i, said=(20, 5, 0)) if i % 8 == 0 else _day(i)) for i in range(400)]
    assert all(C.warm_reading(days[:n]) is None for n in range(200, 400, 7))
    assert C.warm_pool(days)["days"] == 26


@pytest.mark.parametrize("key, junk", [("said_read", 2 ** 63), ("said_upbeat", "x"), ("said_version", None),
                                       ("said_read", -1), ("said_upbeat", 10 ** 6 + 1)])
@pytest.mark.parametrize("at", [5, 29, 44])
def test_a_damaged_count_is_lived_as_a_day_without_messages_from_the_anchoring_on(tmp_path, key, junk, at):
    # the whole path, the anchoring month included, against the same days where that record has no counts
    days = _wdays((30, 8, 2), (25, 8, 0), (40, 8, 2))
    unread = [d if i != at else _day(i, clean=4, trouble=1, written_at=d["written_at"]) for i, d in enumerate(days)]
    bad = [d if i != at else dict(d, **{key: junk}) for i, d in enumerate(days)]
    clean_home, bad_home = _home(tmp_path / "clean"), _home(tmp_path / "bad")
    want = _closes(clean_home, unread)
    assert len(want) == 2 and _closes(bad_home, bad) == want
    assert C.load(bad_home)["warm_scale"] == C.load(clean_home)["warm_scale"]
    assert C.load(bad_home)["warm_scale"]["at"] == _date(30 if at < 30 else 29)


def test_the_view_says_when_a_side_is_quiet_and_why(tmp_path):
    # review round 1: the dial did not move in a cold month and the view gave no reason
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (20, 8, 0), (10, 8, 8))
    _closes(home, days, stop=40)
    _put(home, days[:40])
    C.set_dial(home, "warmth", 0, now=_afternoon(39))
    assert ("For now warmth makes no step drier: you set it, or took back a step it made, while your messages "
            "read that way, and it waits until the share is back between 18% and 32%.") in C.view(home)
    C._MEMO.clear()
    raw = json.loads((home / C.SELFHOOD_REL / C.CHARACTER_FILENAME).read_text())
    raw["warm_scale"]["quiet"] = 1
    (home / C.SELFHOOD_REL / C.CHARACTER_FILENAME).write_text(json.dumps(raw))
    C._MEMO.clear()
    assert ("For now warmth makes no step warmer: you set it, or took back a step it made, while your messages "
            "read that way, and it waits until the share is back between 18% and 32%.") in C.view(home)
    for text in (C.line(home), C.section(home)[0]):
        assert "For now" not in text and "%" not in text
    # the band it waits for is a share: never under 0% or over 100%
    for centre, want in ((0.05, "between 0% and 12%"), (0.97, "between 90% and 100%")):
        raw["warm_scale"]["centre"] = centre
        (home / C.SELFHOOD_REL / C.CHARACTER_FILENAME).write_text(json.dumps(raw))
        C._MEMO.clear()
        assert f"it waits until the share is back {want}." in C.view(home), centre


def test_the_scale_numbers_appear_where_the_owner_reads_and_nowhere_a_model_or_a_member_does(tmp_path):
    # where they can appear: the owner's view (the "character" command) and the why of a move, which the log
    # keeps and the mirror's reply shows — both the owner's. Not in the character section a model reads, not in
    # the one-line status, not in the description of the dials
    from ghost_agent.selfhood import loop as L
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (20, 8, 0))
    assert _closes(home, days) == [(45, "warmth -1 → -2")]
    _put(home, days)
    state = C.load(home)
    for text in (C.line(home), C.section(home)[0], C.section(home)[1], C.section_text(state["dials"]),
                 C.section_text(state["dials"], "dry jokes"), C.describe(state["dials"]), C.sentence(state["dials"]),
                 C.stamp(state["dials"]), C.RULE):
        assert "%" not in text and "centred" not in text and "scale" not in text and "480" not in text, text
    for text in (C.view(home), C.command("character", home), L.banner(home), C.story(home)):
        assert "where my scale is centred (25%, with warmth at -1)" in text, text[:200]
    assert "My scale is centred on 25%" in C.view(home) and "My scale is centred" not in L.banner(home)
    # the mirror's own account of the loop: warmth is not read against "the last three weeks" (review round 1)
    assert ("is read each day against my own past (my work and how my answers are judged against my usual days; "
            "how you talk to me as the share of warm messages over my last month, on a scale of my own)"
            ) in L.banner(home)


def test_the_reset_says_what_it_does_to_each_dial(tmp_path):
    # review round 1: "the days before today no longer count toward a move" is not true for warmth, which goes
    # on reading its last month
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (10, 8, 0))
    _closes(home, days)
    _put(home, days)
    C.set_dial(home, "humour", 2, now=_afternoon(39))
    said = C.reset(home, now=_afternoon(39))[1]
    assert said.endswith("for humour and directness the days before today no longer count toward a move (warmth "
                         "goes on reading its last month of messages, from its starting position)")


def test_a_spell_the_owner_set_warmth_in_is_not_answered_and_the_next_one_is(tmp_path):
    # set on the tenth cold day; the spell lasts 45 more. Nothing steps down while it lasts (the owner chose in
    # it), nothing steps up when the ordinary days return, the quiet is over when the month reads 18% again
    # (the 22nd ordinary day) — and a new cold month is answered from the owner's position, two steps and back
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (55, 8, 0), (40, 8, 2), (30, 8, 0), (40, 8, 2))
    _closes(home, days, stop=40)
    _put(home, days[:40])
    C.set_dial(home, "warmth", 0, now=_afternoon(39))
    assert _closes(home, days, start=40, stop=106) == []
    assert C.load(home)["warm_scale"] == _scale(home=0, at=_date(40), quiet=-1)
    assert _closes(home, days, start=106, stop=107) == [] and "quiet" not in C.load(home)["warm_scale"]
    assert _closes(home, days, start=107) == [(140, "warmth +0 → -1"), (152, "warmth -1 → -2"),
                                              (164, "warmth -2 → -1"), (176, "warmth -1 → +0")]


@pytest.mark.parametrize("value, month, want", [
    (0, 0, [(55, "warmth +0 → -1"), (67, "warmth -1 → -2"), (79, "warmth -2 → -1"), (91, "warmth -1 → +0")]),
    (2, 0, [(55, "warmth +2 → +1"), (67, "warmth +1 → +0"), (79, "warmth +0 → +1"), (91, "warmth +1 → +2")]),
    (2, 6, []),                                                          # nothing above the end of the dial
    (-2, 0, []),
    (-2, 6, [(47, "warmth -2 → -1"), (56, "warmth -1 → +0"), (86, "warmth +0 → -1"), (95, "warmth -1 → -2")])])
def test_a_setting_on_ordinary_days_is_home_for_what_follows(tmp_path, value, month, want):
    # set on an ordinary day, then a month with nothing warm (or 6 of 8 warm), then ordinary days: the steps are
    # counted from the owner's value, never past the end of the dial, and they come back to it
    home = _home(tmp_path)
    days = _wdays((40, 8, 2), (30, 8, month), (40, 8, 2))
    _closes(home, days, stop=35)
    _put(home, days[:35])
    C.set_dial(home, "warmth", value, now=_afternoon(34))
    assert C.load(home)["warm_scale"] == _scale(home=value, at=_date(35))
    assert _closes(home, days, start=35) == want and C.load(home)["dials"]["warmth"] == value


def test_a_setting_before_there_is_a_scale_makes_none(tmp_path):
    # the centre is taken once, from the first full month — not from the fortnight the owner happened to set in
    home = _home(tmp_path)
    days = _wdays((40, 8, 2))
    _closes(home, days, stop=15)
    _put(home, days[:15])
    C.set_dial(home, "warmth", 1, now=_afternoon(14))
    assert C.load(home)["warm_scale"] is None
    assert _closes(home, days, start=15) == []
    assert C.load(home)["warm_scale"] == _scale(home=1)                  # anchored where the dial then stood


def test_a_setting_never_fails_on_day_records_that_cannot_be_read(tmp_path, monkeypatch, caplog):
    home = _home(tmp_path)
    days = _wdays((35, 8, 2))
    _closes(home, days)
    monkeypatch.setattr(D, "load_days", lambda *a, **k: (_ for _ in ()).throw(OSError("no disk")))
    with caplog.at_level(logging.WARNING):
        state, said = C.set_dial(home, "warmth", 1, now=_afternoon(34))
    assert said == "warmth -1 → +1" and state["warm_scale"] == _scale(home=1, at=_date(35))
    assert "day records could not be read (OSError)" in caplog.text
    assert "Now: " not in C.view(home) and "There is no reading now" in C.view(home)


def test_a_reset_makes_the_starting_warmth_home_on_the_scale_as_it_is_centred(tmp_path):
    # World it fails in: the reset centred the scale on the cold month it was given in (8%)
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (20, 8, 0))
    assert _closes(home, days) == [(45, "warmth -1 → -2")]
    state, said = C.reset(home, now=_afternoon(49))
    assert said.startswith(C.RESET_DONE) and state["dials"] == dict(C.START)
    assert C.load(home)["warm_scale"] == _scale(at=_date(50), quiet=-1)


def test_a_reset_in_a_warm_month_is_not_stepped_off_and_the_next_warm_month_is_answered(tmp_path):
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (30, 8, 5), (40, 8, 2), (30, 8, 5), (30, 8, 2))
    assert _closes(home, days, stop=42) == [(40, "warmth -1 → +0")]
    _put(home, days[:42])
    C.reset(home, now=_afternoon(41))
    assert C.load(home)["warm_scale"] == _scale(at=_date(42), quiet=1) and C.load(home)["dials"]["warmth"] == -1
    assert _closes(home, days, start=42, stop=84) == [] and C.load(home)["warm_scale"]["quiet"] == 1
    assert _closes(home, days, start=84, stop=85) == [] and "quiet" not in C.load(home)["warm_scale"]
    assert _closes(home, days, start=85) == [(110, "warmth -1 → +0"), (122, "warmth +0 → +1"),
                                             (142, "warmth +1 → +0"), (154, "warmth +0 → -1")]


def test_a_reset_before_there_is_a_scale_makes_none(tmp_path):
    home = _home(tmp_path)
    days = _wdays((20, 8, 2))
    _closes(home, days)
    C.set_dial(home, "humour", 0, now=_afternoon(19))
    C.reset(home, now=_afternoon(19))
    assert C.load(home)["warm_scale"] is None


def _as_an_older_rules(home, other, days, rule=5):
    """The same character in ``other``, its path marked as made under an older rule."""
    root = other / C.SELFHOOD_REL
    root.mkdir(parents=True, exist_ok=True)
    rows = [dict(r, rule=rule) if r["kind"] == C.KIND_MOVE else r for r in C.log_rows(home)]
    (root / C.LOG_FILENAME).write_text("".join(json.dumps(r) + "\n" for r in rows))
    raw = json.loads((home / C.SELFHOOD_REL / C.CHARACTER_FILENAME).read_text())
    raw["rule"] = rule
    (root / C.CHARACTER_FILENAME).write_text(json.dumps(raw))
    _put(other, days)
    return root


def test_the_replay_makes_the_same_path_and_the_same_scale_as_the_days_lived(tmp_path):
    # a path with everything in it: a step, the step taken back, a setting in a cold spell (home, and quiet until
    # the ordinary days are back), a pin through a warm month and its release (two steps, a day apart), the way
    # home, a reset on the day before a cold month would have stepped (quiet to the end) — lived day by day,
    # then worked out again from the records and the owner's rows
    home = _home(tmp_path / "live")
    days = _wdays((30, 8, 2), (20, 8, 0), (25, 8, 2), (30, 8, 6), (30, 8, 2), (25, 8, 0), (20, 8, 2))
    moves = _closes(home, days, stop=46)
    _put(home, days[:46])
    C.veto(home, now=_afternoon(45))
    moves += _closes(home, days, start=46, stop=60)
    C.set_dial(home, "warmth", 0, why="Elena said so", now=_afternoon(59))
    moves += _closes(home, days, start=60, stop=80)
    C.set_pin(home, "warmth", True, now=_afternoon(79))
    moves += _closes(home, days, start=80, stop=95)
    C.set_pin(home, "warmth", False, now=_afternoon(94))
    moves += _closes(home, days, start=95, stop=150)
    C.reset(home, now=_afternoon(149))
    moves += _closes(home, days, start=150)
    assert [m for m in moves if m[1].startswith("warmth")] == [
        (45, "warmth -1 → -2"), (95, "warmth +0 → +1"), (96, "warmth +1 → +2"), (121, "warmth +2 → +1"),
        (130, "warmth +1 → +0")]
    live = C.load(home)
    assert live["warm_scale"] == _scale(at=_date(150), quiet=-1)
    other = tmp_path / "replayed"
    _as_an_older_rules(home, other, days)
    assert "now rule 6" in C.replay(other, days, now=_afternoon(len(days)))
    again = C.load(other)
    assert again["dials"] == live["dials"] and again["warm_scale"] == live["warm_scale"] and again["rule"] == 6
    assert again["pins"] == live["pins"] and again["changed"] == live["changed"]
    keys = ("kind", "dial", "from", "to", "why", "reading", "centre", "home", "target", "of_to")
    path = lambda h: [{k: r.get(k) for k in keys} for r in C.log_rows(h) if r["kind"] != C.KIND_REPLAY]  # noqa: E731
    assert path(other) == path(home)
    # a second and a third run change no file
    before = {p.name: p.read_bytes() for p in (other / C.SELFHOOD_REL).iterdir()}
    assert C.replay(other, days, now=_afternoon(len(days) + 1)) == ""
    assert C.daily(other, days, now=_afternoon(len(days) + 2)) == []
    assert {p.name: p.read_bytes() for p in (other / C.SELFHOOD_REL).iterdir()} == before


def test_a_path_of_rule_five_is_worked_out_again_with_its_scale(tmp_path):
    # the deploy: rule 5's character has no scale; the replay anchors one on the first full month, where the
    # dial then stood, and makes the moves the level asks for — here none on ordinary days, one on a cold month
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (20, 8, 0))
    old = [{"at": _date(34) + "T03:00:00Z", "kind": C.KIND_MOVE, "rule": 5, "dial": "warmth", "from": -1, "to": -2,
            "why": "5 days read worse", "evidence_from": _date(20)}]
    root = _old_character(home, days, rule=5, moves=old, dials={"warmth": -2, "humour": 1, "directness": 0})
    assert C.daily(home, days, now=_afternoon(49)) == []
    state = C.load(home)
    assert state["warm_scale"] == _scale() and state["dials"]["warmth"] == -2 and state["rule"] == 6
    rows = C.log_rows(home)
    assert [(r["kind"], r.get("through")) for r in rows] == [(C.KIND_START, None), (C.KIND_MOVE, _date(45)),
                                                             (C.KIND_REPLAY, None)]
    assert rows[1]["reading"] == round(28 / 240, 4) and len(list(root.glob("character.log.before-rule6.*"))) == 1


GONE = {"centre": 0.4, "home": 1, "at": "2026-02-10", "from": "2026-01-02", "days": 30, "msgs": 300, "quiet": 1}


def _lived_long_ago(days):
    """A log whose warmth path was lived on a scale the records no longer give (``GONE``): the owner's setting,
    a step of the rule and the owner taking it back — and a humour move of an older rule, taken back too."""
    at = lambda i, h: _date(i) + f"T{h:02d}:00:00Z"  # noqa: E731
    return [{"at": "2026-01-01T10:00:00Z", "kind": C.KIND_START, "dials": dict(C.START)},
            {"at": "2026-02-10T15:00:00Z", "kind": C.KIND_OWNER, "dial": "warmth", "from": -1, "to": 1,
             "why": "Elena said so"},
            {"at": at(11, 3), "kind": C.KIND_MOVE, "rule": 5, "dial": "warmth", "from": 1, "to": 2,
             "why": "of the 300 messages …", "reading": 0.55, "centre": 0.4, "home": 1, "target": 2},
            {"at": at(11, 15), "kind": C.KIND_VETO, "dial": "warmth", "from": 2, "to": 1, "of": at(11, 3),
             "of_to": 2, "why": "the owner took the last automatic move back"},
            {"at": at(12, 3), "kind": C.KIND_MOVE, "rule": 5, "dial": "humour", "from": 1, "to": 2,
             "why": "9 days read better"},
            {"at": at(12, 15), "kind": C.KIND_VETO, "dial": "humour", "from": 2, "to": 1, "of": at(12, 3),
             "of_to": 2, "why": "the owner took the last automatic move back"}]


def test_warmth_is_left_as_lived_when_the_records_no_longer_give_its_scale():
    # review round 1 on rule 6 (MAJOR). The day records are trimmed over the years: a scale centred on days no
    # longer in the file cannot be worked out again. World it fails in: the replay started from the kept scale
    # WITHOUT its quiet and walked the 40 days left — 25% against a centre of 40% — making moves that were
    # never lived (here: down from the owner's +1), and dropped the owner's rows its own path "already matched"
    days = _wdays((40, 8, 2), (30, 8, 0))                                # (a cold month a walk of its own would answer)
    rows = _lived_long_ago(days)
    out, end = C.replay_path(rows, days, days[-1]["date"], kept=GONE)
    assert end["warm_scale"] == GONE and end["dials"] == {"warmth": 1, "humour": 1, "directness": 0}
    warmth = [r for r in out if r.get("dial") == "warmth"]
    assert [(r["kind"], r["from"], r["to"]) for r in warmth] == [
        (C.KIND_OWNER, -1, 1), (C.KIND_MOVE, 1, 2), (C.KIND_VETO, 2, 1)]
    assert warmth[1] == dict(rows[2], rule=C.RULE_VERSION, kept=5, through=_date(10))    # the day that close read
    assert warmth[2] == rows[3] and warmth[0] == rows[1]
    # the other dials ARE worked out again: the current rule makes no humour move here, so the veto of the old
    # one finds the dial where it puts it and is dropped — it is not kept "as lived"
    assert not [r for r in out if r.get("dial") == "humour"]
    assert not C.needs_replay({"rule": C.RULE_VERSION}, out)             # … and the kept move asks for no second replay
    # worked out again under a LATER rule, the kept move still names the rule that MADE it (5), not the one
    # that last kept it
    older = [dict(r, rule=C.RULE_VERSION - 1, kept=3) if r["kind"] == C.KIND_MOVE else r for r in out]
    twice = [r for r in C.replay_path(older, days, days[-1]["date"], kept=GONE)[0] if r["kind"] == C.KIND_MOVE]
    assert [(r["rule"], r["kept"]) for r in twice] == [(C.RULE_VERSION, 3)]
    junk = [dict(r, kept="x") if r["kind"] == C.KIND_MOVE else r for r in older]
    (kept,) = [r for r in C.replay_path(junk, days, days[-1]["date"], kept=GONE)[0] if r["kind"] == C.KIND_MOVE]
    assert kept["kept"] == C.RULE_VERSION - 1
    assert end["changed"]["warmth"] == _date(11)
    # no day record at all, or a log with no row to start from: the kept scale stands
    assert C.replay_path(rows, [], "", kept=GONE)[1]["warm_scale"] == GONE
    assert C.replay_path([], days, days[-1]["date"], kept=GONE) == (
        [], {"dials": dict(C.START), "pins": [], "changed": {}, "warm_scale": GONE})


def test_a_scale_the_records_still_give_or_no_valid_one_is_worked_out_from_them():
    days = _wdays((40, 8, 2))
    rows = [{"at": days[0]["date"] + "T10:00:00Z", "kind": C.KIND_START, "dials": dict(C.START, warmth=0)}]
    through = days[-1]["date"]
    # the stored scale is the one the records give (centre and first day): the path is worked out again
    same = _scale(home=0, quiet=1)
    assert C.replay_path(rows, days, through, kept=same)[1]["warm_scale"] == _scale(home=0)
    # no stored scale, or one that cannot be trusted: the records' own answer — the first full window they hold
    for kept in (None, {}, dict(GONE, centre="x"), dict(GONE, home=7), "x"):
        assert C.replay_path(rows, days, through, kept=kept)[1]["warm_scale"] == _scale(home=0), kept
    # another centre, or the same centre read from other days: the stored one is the truth, warmth as lived
    for kept in (dict(same, centre=0.3), dict(same, **{"from": _date(3)}), dict(same, **{"from": ""})):
        out, end = C.replay_path(rows, days, through, kept=kept)
        assert end["warm_scale"] == kept and end["dials"]["warmth"] == 0, kept
    # a character file that was removed took its scale with it (a second start row that is no reset): the
    # scale is the one anchored after it, on the month in sight then
    twice = rows + [{"at": _date(34) + "T10:00:00Z", "kind": C.KIND_START, "dials": dict(C.START)}]
    end = C.replay_path(twice, days, through)[1]
    assert end["warm_scale"] == dict(_scale(at=_date(34)), **{"from": _date(5)}) and end["dials"]["warmth"] == -1


def test_a_setting_the_new_path_already_matches_is_home_and_a_matched_veto_is_nothing():
    # an older rule had moved warmth to 0 on day 35; the current one makes no such move over the same days.
    # The owner's SETTING back to −1 then finds the dial there already: it is still where the owner wants
    # warmth — home, dated that day, its row kept (from where the new path has the dial). The owner's VETO of
    # that move finds no move: it is dropped, and says nothing about home
    days = _wdays((60, 8, 2))
    at = lambda i, h: _date(i) + f"T{h:02d}:00:00Z"  # noqa: E731
    start = {"at": at(0, 10), "kind": C.KIND_START, "dials": dict(C.START)}
    old = {"at": at(36, 3), "kind": C.KIND_MOVE, "rule": 5, "dial": "warmth", "from": -1, "to": 0, "why": "x"}
    setting = {"at": at(38, 15), "kind": C.KIND_OWNER, "dial": "warmth", "from": 0, "to": -1, "why": "Elena said so"}
    out, end = C.replay_path([start, old, setting], days, days[-1]["date"])
    assert end["warm_scale"] == _scale(at=_date(38)) and end["dials"]["warmth"] == -1
    assert end["changed"]["warmth"] == _date(38)
    assert [r for r in out if r.get("dial") == "warmth"] == [dict(setting, **{"from": -1})]
    veto = {"at": at(38, 15), "kind": C.KIND_VETO, "dial": "warmth", "from": 0, "to": -1, "of": at(36, 3),
            "of_to": 0, "why": "the owner took the last automatic move back"}
    out, end = C.replay_path([start, old, veto], days, days[-1]["date"])
    assert end["warm_scale"] == _scale() and end["dials"]["warmth"] == -1 and "warmth" not in end["changed"]
    assert not [r for r in out if r.get("dial") == "warmth"]


def test_a_real_replay_leaves_warmth_as_lived_on_a_scale_whose_days_are_gone(tmp_path):
    home = _home(tmp_path)
    days = _wdays((40, 8, 2))
    root = _old_character(home, days, rule=5, moves=_lived_long_ago(days)[1:],
                          dials={"warmth": 1, "humour": 1, "directness": 0})
    raw = json.loads((root / C.CHARACTER_FILENAME).read_text())
    (root / C.CHARACTER_FILENAME).write_text(json.dumps(dict(raw, warm_scale=GONE)))
    _put(home, days)
    assert "now rule 6" in C.replay(home, days, now=_afternoon(40))
    state = C.load(home)
    assert state["warm_scale"] == GONE and state["dials"] == {"warmth": 1, "humour": 1, "directness": 0}
    kinds = [(r["kind"], r.get("dial")) for r in C.log_rows(home)]
    assert kinds == [(C.KIND_START, None), (C.KIND_OWNER, "warmth"), (C.KIND_MOVE, "warmth"),
                     (C.KIND_VETO, "warmth"), (C.KIND_REPLAY, None)]
    # a second run changes nothing, and the daily rule goes on from the stored scale: the owner's quiet holds
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    assert C.replay(home, days, now=_afternoon(41)) == ""
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    # … and the owner can still take nothing back twice: the veto's move is taken
    assert "no automatic move" in C.veto(home, now=_afternoon(41))[1]


def test_a_replay_after_the_anchoring_days_lost_their_counts_keeps_the_centre(tmp_path):
    # review round 1 (fixrev-h t10). World it fails in: the month the scale was centred on no longer carried
    # the counts (counted under another version, the journal gone) — the replay centred a new scale on the
    # first month that still did: 62.5% became 25%, and the path was made again on it
    home = _home(tmp_path / "live")
    days = _wdays((30, 8, 5), (40, 8, 2))
    moves = _closes(home, days)
    live = C.load(home)
    assert live["warm_scale"]["centre"] == 0.625 and moves and live["dials"]["warmth"] == -2
    other = tmp_path / "replayed"
    stripped = [d if i >= 30 else {k: v for k, v in d.items() if not k.startswith("said_")}
                for i, d in enumerate(days)]
    _as_an_older_rules(home, other, stripped)
    assert "now rule 6" in C.replay(other, stripped, now=_afternoon(len(days)))
    again = C.load(other)
    assert again["warm_scale"] == live["warm_scale"] and again["dials"] == live["dials"]
    keys = ("kind", "dial", "from", "to", "why", "reading", "centre")
    path = lambda h: [{k: r.get(k) for k in keys} for r in C.log_rows(h) if r["kind"] != C.KIND_REPLAY]  # noqa: E731
    assert path(other) == path(home)


def test_a_scale_dated_in_the_future_is_worked_out_again_by_the_replay(tmp_path):
    home = _home(tmp_path)
    days = _wdays((40, 8, 2))
    root = _old_character(home, days, rule=5)
    raw = json.loads((root / C.CHARACTER_FILENAME).read_text())
    (root / C.CHARACTER_FILENAME).write_text(json.dumps(dict(raw, warm_scale=dict(GONE, at="2031-01-01"))))
    C.replay(home, days, now=_afternoon(40))
    assert C.load(home)["warm_scale"] == _scale() and C.load(home)["dials"]["warmth"] == -1


SCALE_JUNK = [None, True, False, 0, 1, -1, 3, 0.5, -0.5, 1.5, 10 ** 400, float("nan"), float("inf"), "x", "",
              "0.25", [], [1], {}, {"a": 1}, "2031-01-01", "2027-03-30", "0001-01-01", "9999-12-31"]


def _clean_run(tmp_path, days, cut_at):
    """The clean path to compare with, and the files as they were before the close of day ``cut_at``."""
    home = _home(tmp_path / "clean")
    _closes(home, days, stop=cut_at)
    files = {p.name: p.read_bytes() for p in (home / C.SELFHOOD_REL).iterdir()}
    return home, files, _closes(home, days, start=cut_at)


def _damaged(tmp_path, name, files, change):
    home = _home(tmp_path / name)
    for f, data in files.items():
        (home / C.SELFHOOD_REL / f).write_bytes(data)
    bad = json.loads(files[C.CHARACTER_FILENAME])
    change(bad)
    (home / C.SELFHOOD_REL / C.CHARACTER_FILENAME).write_text(json.dumps(bad))
    C._MEMO.clear()
    return home, bad


def test_a_damaged_scale_is_worked_out_again_and_the_path_is_the_clean_one(tmp_path):
    # review round 1 on rule 6 (MAJOR on damage). World it fails in: a scale that could not be read was
    # anchored anew on the reading of THAT day (a cold month here: 12% where the clean centre is 25%) — the
    # step down the clean run makes was not made, the way back became a step UP past home, the band edges were
    # shifted for good, and a replay did not reproduce any of it. Now the scale is worked out from the records
    # and the log, as the replay does it: every field against every kind of junk a JSON file can hold, each
    # followed for 60 days and compared with the clean run
    days = _wdays((30, 8, 2), (30, 8, 0), (45, 8, 2))
    clean_home, files, clean_moves = _clean_run(tmp_path, days, 45)
    assert clean_moves == [(45, "warmth -1 → -2"), (81, "warmth -2 → -1")]
    clean = C.load(clean_home)
    assert clean["warm_scale"] == _scale()
    cases = [("whole", j) for j in SCALE_JUNK] + [(k, j) for k in ("centre", "home", "at", "from", "days", "msgs", "quiet")
                                                  for j in SCALE_JUNK] + [("gone", None)]
    seen = {"worked out": 0, "as stored": 0}
    for n, (key, junk) in enumerate(cases):
        def change(bad, key=key, junk=junk):
            if key == "whole":
                bad["warm_scale"] = junk
            elif key == "gone":
                del bad["warm_scale"]
            else:
                bad["warm_scale"][key] = junk
        home, bad = _damaged(tmp_path, str(n), files, change)
        assert "Warmth follows" in C.view(home)                          # the owner's view never raises on it
        held = C._scale(bad.get("warm_scale"), _date(46))                # (its own table is above)
        if held is None or (held["centre"], held["home"], held.get("quiet")) == (0.25, -1, None):
            # no scale the rule can trust — or junk in a field it does not move on: the clean path, to the end
            long = n % 7 == 0 or key in ("whole", "gone")
            got = _closes(home, days, start=45, stop=None if long else 47)
            assert got == (clean_moves if long else clean_moves[:1]), (key, junk, got)
            state = C.load(home)
            if held is None:
                assert state["warm_scale"] == (clean["warm_scale"] if long else _scale()), (key, junk)
                seen["worked out"] += 1
            if long:
                assert state["dials"] == clean["dials"], (key, junk)
        else:
            # a scale the file can honestly hold (a centre of 0.5, a home of 0): the move is the one THAT scale
            # asks for, no other — a valid stored scale is the truth
            rows, before = C.log_rows(home), C.load(home)
            want = C.propose(days[:46], dict(before, warm_scale=held), rows, _date(45))
            got = _closes(home, days, start=45, stop=46)
            assert got == [(45, f"warmth {m['from']:+d} → {m['to']:+d}") for m in want], (key, junk, got)
            seen["as stored"] += 1
    assert seen["worked out"] >= 3 * len(SCALE_JUNK) and seen["as stored"] >= 5, seen


def test_a_damaged_scale_worked_out_again_is_the_one_a_replay_makes(tmp_path):
    # … with the owner's rows in it: a setting in the cold month (home 0, quiet), then the scale is lost
    days = _wdays((30, 8, 2), (30, 8, 0), (45, 8, 2))
    clean_home = _home(tmp_path / "clean")
    _closes(clean_home, days, stop=42)
    C.set_dial(clean_home, "warmth", 0, why="Elena said so", now=_afternoon(41))
    assert C.load(clean_home)["warm_scale"] == _scale(home=0, at=_date(42), quiet=-1)
    _closes(clean_home, days, start=42, stop=50)
    files = {p.name: p.read_bytes() for p in (clean_home / C.SELFHOOD_REL).iterdir()}
    clean_moves = _closes(clean_home, days, start=50)
    clean = C.load(clean_home)
    for n, junk in enumerate(("x", {"centre": 0.9, "home": 1, "at": "2031-01-01"}, None)):
        home, _bad = _damaged(tmp_path, str(n), files, lambda bad, junk=junk: bad.__setitem__("warm_scale", junk))
        assert _closes(home, days, start=50) == clean_moves == []
        state = C.load(home)
        assert state["warm_scale"] == clean["warm_scale"] == _scale(home=0, at=_date(42)) and state["dials"] == clean["dials"]
        other = tmp_path / f"replayed{n}"
        _as_an_older_rules(home, other, days)
        C.replay(other, days, now=_afternoon(len(days)))
        assert C.load(other)["warm_scale"] == state["warm_scale"] and C.load(other)["dials"] == state["dials"]


def test_the_owners_commands_do_not_launder_a_scale_that_cannot_be_trusted(tmp_path):
    # review round 1 (fixrev-g t9). World it fails in: ``set_dial`` took a scale dated in the future (centre
    # 0.9) as it was, stamped it today, and from then on it was the scale; a veto and a reset the same
    days = _wdays((30, 8, 2), (30, 8, 0))
    clean_home, files, _moves = _clean_run(tmp_path, days, 46)
    future = {"centre": 0.9, "home": 1, "at": "2031-01-01", "from": "2030-12-01", "days": 30, "msgs": 300}
    acts = {"set": lambda h: C.set_dial(h, "warmth", 0, now=_afternoon(45)),
            "same": lambda h: C.set_dial(h, "warmth", -2, now=_afternoon(45)),
            "veto": lambda h: C.veto(h, now=_afternoon(45)),
            "reset": lambda h: C.reset(h, now=_afternoon(45))}
    for name, act in acts.items():
        want_home = _home(tmp_path / ("want-" + name))
        for f, data in files.items():
            (want_home / C.SELFHOOD_REL / f).write_bytes(data)
        C._MEMO.clear()
        _put(want_home, days[:46])
        act(want_home)
        want = C.load(want_home)["warm_scale"]
        assert want["centre"] == 0.25 and want["quiet"] == -1, name
        for n, junk in enumerate((future, "x")):
            home, _bad = _damaged(tmp_path, f"{name}{n}", files, lambda bad, junk=junk: bad.__setitem__("warm_scale", junk))
            _put(home, days[:46])
            act(home)
            assert C.load(home)["warm_scale"] == want, (name, junk)


@pytest.mark.parametrize("key", ["said_read", "said_upbeat", "said_version"])
def test_a_damaged_count_is_a_day_without_messages_for_the_reading(key):
    # compared by RESULT with the same days where that record simply has no counts: a damaged count believed
    # (2**63 messages read, a text where the warm count belongs) was one whole cold month by itself
    days = _wdays((10, 8, 2), (20, 8, 0))
    state = dict(_state(warmth=-1, pins=["humour", "directness"]), warm_scale=_scale())
    for at in (5, 29):
        unread = [d if i != at else _day(i, clean=4, trouble=1) for i, d in enumerate(days)]
        want = C.propose(unread, state, [], days[-1]["date"])
        for junk in DAMAGED:
            got = C.propose([d if i != at else dict(d, **{key: junk}) for i, d in enumerate(days)], state, [],
                            days[-1]["date"])
            assert got == want, (key, junk, at)
    assert C.warm_pool([d if i != 5 else dict(d, said_read=2 ** 63) for i, d in enumerate(days)])["days"] == 29


def test_an_owner_of_three_days_a_week_is_read_over_the_days_there_are(tmp_path):
    # thirty days with messages take ten weeks here; a lasting change is seen on its sixteenth such day, and
    # the same owner going on as before moves nothing
    def sparse(*spans):
        full = _wdays(*spans)
        return [d if i % 7 in (1, 3, 5) else _day(i, clean=4, trouble=1, written_at=d["written_at"])
                for i, d in enumerate(full)]
    steady = sparse((160, 8, 2))
    assert _closes(_home(tmp_path / "steady"), steady) == []
    changed = sparse((77, 8, 2), (60, 8, 0))
    moves = _closes(_home(tmp_path / "changed"), changed)
    assert [m[1] for m in moves] == ["warmth -1 → -2"]
    assert sum(1 for i in range(77, moves[0][0] + 1) if i % 7 in (1, 3, 5)) == 16


@pytest.mark.parametrize("gap", [(21, None), (28, None), (21, 0, 0)])
def test_a_change_after_weeks_away_or_a_sentiment_outage_is_seen_and_the_gap_is_no_cold_spell(tmp_path, gap):
    # weeks with no record of messages — the owner away, or the sentiment service down (messages recorded,
    # none read) — are passed over: they are not cold days, and the month before them is still the reading
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), gap, (20, 8, 0))
    n = 30 + gap[0]
    assert _closes(home, days, stop=n) == [] and C.warm_reading(days[:n])["share"] == 0.25
    assert _closes(home, days, start=n) == [(n + 15, "warmth -1 → -2")]
    steady = _wdays((30, 8, 2), gap, (40, 8, 2))
    assert _closes(_home(tmp_path / "steady"), steady) == []


def test_a_steady_owner_does_not_move_warmth(tmp_path):
    # ten runs of 150 days drawn from one pool (the full run, 600 × 150 on the real days, is in the reference)
    for seed in range(10):
        days = _steady(seed, 150)
        for i, d in enumerate(days):
            d["written_at"] = _date(i + 1) + "T03:00:00Z"
            d["own"] = {"clean_turns": 4, "trouble": 1}
            d["said_read"], d["said_upbeat"] = 3 * d["said_read"], 3 * d["said_upbeat"]   # (a reading needs 250)
        home = _home(tmp_path / str(seed))
        assert _closes(home, days) == [], seed
        assert C.load(home)["warm_scale"]["at"] == _date(next(
            i for i in range(150) if C.warm_reading(days[:i + 1]) is not None))


def test_the_owner_is_told_how_warmth_moves_with_the_reading_and_the_centre(tmp_path):
    home = _home(tmp_path)
    assert ("There is no reading now: it takes 30 days with messages among my last 210 days and 250 messages on "
            "them, and I have 0 and 0 — until then warmth stays where it is. My scale is not set yet: it is centred once, the first time 30 days "
            "with messages can be read, where warmth then stands.") in C.view(home)
    days = _wdays((30, 8, 2), (10, 8, 0))
    _closes(home, days)
    v = C.view(home)
    # the edges as they are (review round 1: "within 10 points" was neither the way out nor the way back)
    assert ("Warmth follows how warm your messages to me sound over my last 30 days with messages, on a scale of "
            "my own. It leaves its home position, one step a day, when the share of warm messages is 13 points "
            "above the scale's centre or 13 below it (a second step at 28 above, or 23 below), and comes back "
            "when the share is within 7 points again (within 22 above or 17 below for the second step).") in v
    assert ("Now: of the 480 messages of my last 30 days with messages, 17% sounded warm. My scale is centred on "
            f"25%, with home at warmth -1 (set on {_date(29)}); when you set warmth yourself, that becomes its "
            "home. The centre was taken once, from the first thirty days I could read, and does not move.") in v
    assert "Humour moves when the days since it last moved" in v and "For now" not in v
    # none of it where a model reads its character, and none in the line members may see
    for text in (C.line(home), C.section(home)[0], C.section_text(C.load(home)["dials"]), C.describe(C.load(home)["dials"])):
        assert "%" not in text and "centred" not in text and "scale" not in text, text
    # the command's reply is the owner's view
    assert "My scale is centred on 25%" in C.command("character", home)


def test_the_log_line_shows_the_months_level_for_warmth():
    days = _wdays((30, 8, 2), (10, 8, 0))
    assert C.pull_line(days, days[-1]["date"]).startswith(
        f"{days[-1]['date']} vs usual: warmth: 17% of 480 messages over 30 days sounded warm · humour about usual")
    assert C.pull_line(days, days[12]["date"]).startswith(
        f"{days[12]['date']} vs usual: warmth: no reading yet (13 days with messages, 208 messages; needs 30 and "
        "250) · humour ")
    assert "no reading yet (29 days with messages, 464 messages; needs 30 and 250)" in C.pull_line(days, days[28]["date"])
    assert "warmth: 25% of 480 messages over 30 days sounded warm" in C.pull_line(days, days[29]["date"])


# ── a dial can be held (operator, 2026-12-12) ───────────────────────────────
#
# Warmth was held for a day between rule 5 and rule 6. Nothing is held now; the switch is kept, and tested with a
# hold put in by hand.

def test_nothing_is_held_in_the_shipped_rule():
    # read from the source, so that a fixture lifting a hold could not hide one
    import ast
    tree = ast.parse(open(C.__file__, encoding="utf-8").read())
    got = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
           and any(getattr(t, "id", "") == "RULE_HELD" for t in n.targets)]
    assert got == [()] and C.RULE_HELD == ()


def test_the_daily_rule_makes_no_move_for_a_held_dial(monkeypatch):
    # the same days that move both dials move nothing for the one that is held
    days = [_day(i, said=(16, 4, 0), clean=5, trouble=0) for i in range(30)] + [
        _day(30 + i, said=(16, 0, 0), clean=1, trouble=4) for i in range(20)]
    state = dict(_state(warmth=0, humour=0, pins=["directness"]), warm_scale=_scale(home=0))
    free = C.propose(days, state, [], days[-1]["date"])
    assert sorted(m["dial"] for m in free) == ["humour", "warmth"]
    monkeypatch.setattr(C, "RULE_HELD", ("warmth",))
    assert [m["dial"] for m in C.propose(days, state, [], days[-1]["date"])] == ["humour"]
    monkeypatch.setattr(C, "RULE_HELD", ("humour",))
    assert [m["dial"] for m in C.propose(days, state, [], days[-1]["date"])] == ["warmth"]


def test_a_held_dial_is_not_moved_by_the_real_daily(tmp_path, monkeypatch):
    days = _wdays((30, 8, 2), (20, 8, 0))
    assert _closes(_home(tmp_path / "free"), days) == [(45, "warmth -1 → -2")]       # the control
    monkeypatch.setattr(C, "RULE_HELD", ("warmth",))
    home = _home(tmp_path / "held")
    assert _closes(home, days) == [] and C.load(home)["dials"]["warmth"] == -1
    assert C.load(home)["warm_scale"] == _scale()                                    # its scale is kept all the same


def test_the_owner_still_sets_a_held_dial_and_the_view_says_it_is_held(tmp_path, monkeypatch):
    assert "does not move by itself: it stays" not in C.view(tmp_path)               # nothing held: not said
    monkeypatch.setattr(C, "RULE_HELD", ("warmth",))
    assert "For now warmth does not move by itself: it stays where it is unless you set it." in C.view(tmp_path)
    C.set_dial(tmp_path, "warmth", 1)
    assert C.load(tmp_path)["dials"]["warmth"] == 1


# ── three survivors of the rule 6 battery (WF2, WV10, WY10) ──

def test_the_state_hands_on_the_scale_as_the_rule_reads_it_or_none(tmp_path):
    # World it fails in: ``load`` handed on whatever the file held under ``warm_scale`` — the state then said
    # there was a scale (a string, a centre of 7) where every reader of the rule found none
    home = _home(tmp_path)
    assert _closes(home, _wdays((30, 8, 2))) == [] and C.load(home)["warm_scale"] == _scale()
    path = home / C.SELFHOOD_REL / C.CHARACTER_FILENAME
    raw = json.loads(path.read_text())
    for junk in ({"centre": 7, "home": -1, "at": _date(29)}, "0.25", [0.25, -1], {"centre": 0.25, "home": 9,
                                                                                 "at": _date(29)}):
        path.write_text(json.dumps(dict(raw, warm_scale=junk)))
        C._MEMO.clear()
        assert C.load(home)["warm_scale"] is None, junk


def test_taking_back_another_dials_move_leaves_warmths_scale_alone(tmp_path):
    # World it fails in: every veto went through the scale — humour's step taken back made +1 warmth's home and
    # closed its way up
    home = _home(tmp_path)
    assert _closes(home, _wdays((30, 8, 2))) == []
    root = home / C.SELFHOOD_REL
    raw = json.loads((root / C.CHARACTER_FILENAME).read_text())
    raw["dials"]["humour"] = 2                                           # a step of the daily rule, with its row
    (root / C.CHARACTER_FILENAME).write_text(json.dumps(raw))
    with (root / C.LOG_FILENAME).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": _date(30) + "T03:00:00Z", "kind": C.KIND_MOVE, "rule": C.RULE_VERSION,
                            "dial": "humour", "from": 1, "to": 2, "why": "8 days read better"}) + "\n")
    C._MEMO.clear()
    state, said = C.veto(home, now=_afternoon(30))
    assert said.startswith("humour +2 → +1") and state["dials"] == dict(C.START)
    assert C.load(home)["warm_scale"] == _scale()


def test_a_step_taken_back_is_taken_back_the_same_way_when_the_path_is_worked_out_again(tmp_path):
    # World it fails in: the replay treated the owner's veto as a setting and centred the scale on the reading
    # of that day (12%): the replayed character had another centre than the lived one and no quiet direction —
    # after a rule change the ordinary days would have stepped warmth up past where the owner had put it
    home = _home(tmp_path / "live")
    days = _wdays((30, 8, 2), (20, 8, 0), (10, 8, 2))
    assert _closes(home, days, stop=46) == [(45, "warmth -1 → -2")]
    _put(home, days[:46])
    C.veto(home, now=_afternoon(45))
    assert _closes(home, days, start=46) == []
    live = C.load(home)
    assert live["warm_scale"] == _scale(quiet=-1) and live["dials"]["warmth"] == -1
    other = tmp_path / "replayed"
    _as_an_older_rules(home, other, days)
    assert "now rule 6" in C.replay(other, days, now=_afternoon(len(days)))
    again = C.load(other)
    assert again["warm_scale"] == live["warm_scale"] and again["dials"] == live["dials"]
    assert [r["kind"] for r in C.log_rows(other) if r.get("dial") == "warmth"] == [C.KIND_MOVE, C.KIND_VETO]


def test_a_setting_the_replayed_path_already_matches_is_still_the_owners_home(tmp_path):
    # World it fails in: the replay dropped an owner's setting the new path "already matched" — and with it the
    # owner's word. Here an older rule had stepped warmth down early in a cold spell and the owner put it back
    # on the 13th cold day; rule 6 never made that step, so the setting changes no dial: it is still where the
    # owner wants warmth during this spell, and the 16th cold day does not step it down
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (20, 8, 0))
    rows = [{"at": _date(35) + "T03:00:00Z", "kind": C.KIND_MOVE, "rule": 5, "dial": "warmth", "from": -1, "to": -2,
             "why": "5 days read worse", "evidence_from": _date(20)},
            {"at": _afternoon(42).isoformat().replace("+00:00", "Z"), "kind": C.KIND_OWNER, "dial": "warmth",
             "from": -2, "to": -1, "why": "Elena said so"},
            # … and the same for humour, which has no scale: warmth's is not touched by it
            {"at": _date(37) + "T03:00:00Z", "kind": C.KIND_MOVE, "rule": 5, "dial": "humour", "from": 1, "to": 2,
             "why": "9 days read better"},
            {"at": _afternoon(44).isoformat().replace("+00:00", "Z"), "kind": C.KIND_OWNER, "dial": "humour",
             "from": 2, "to": 1, "why": "Elena said so"}]
    _old_character(home, days, rule=5, moves=rows)
    _put(home, days)
    assert C.daily(home, days, now=_afternoon(49)) == []
    state = C.load(home)
    assert state["dials"] == dict(C.START) and state["rule"] == 6
    assert state["warm_scale"] == _scale(at=_date(43), quiet=-1)
    assert not [r for r in C.log_rows(home) if r["kind"] == C.KIND_MOVE]


def test_a_setting_reads_the_days_up_to_its_own_day(tmp_path):
    # (records dated after the command — a clock that was behind, a file put back — are not the reading it was
    # given on: here they are a cold spell, and the setting was made on an ordinary day)
    home = _home(tmp_path)
    days = _wdays((30, 8, 2), (20, 8, 0))
    assert _closes(home, days, stop=30) == []
    _put(home, days)
    C.set_dial(home, "warmth", 0, now=_afternoon(29))
    assert C.load(home)["warm_scale"] == _scale(home=0, at=_date(30))


def test_a_step_taken_back_late_quiets_its_way_whatever_the_reading_and_the_replay_agrees(tmp_path):
    # a veto says no to a MOVE: its direction is quiet even when the reading is back in the home band by then
    # (a pinned dial kept the step standing) — an owner's setting on the same day would quiet nothing
    home = _home(tmp_path / "live")
    days = _wdays((30, 8, 2), (20, 8, 0), (26, 8, 2))
    assert _closes(home, days, stop=46) == [(45, "warmth -1 → -2")]
    C.set_pin(home, "warmth", True, now=_afternoon(45))
    assert _closes(home, days, start=46) == []
    assert C.warm_reading(days)["warm"] == 104                           # 22%: where home is
    state, said = C.veto(home, now=_afternoon(75))
    assert said.startswith("warmth -2 → -1"), said
    live = C.load(home)
    assert live["warm_scale"] == _scale(quiet=-1)
    other = tmp_path / "replayed"
    _as_an_older_rules(home, other, days)
    assert "now rule 6" in C.replay(other, days, now=_afternoon(76))
    assert C.load(other)["warm_scale"] == live["warm_scale"] and C.load(other)["dials"] == live["dials"]


def test_a_setting_toward_home_from_two_steps_out_is_replayed_as_a_setting(tmp_path):
    # home −1, a warm stretch has taken warmth to +1, the owner sets 0: home 0, the warmer side quiet (54%).
    # Read as a move taken back it would be "a step away from home": home still −1, and the dial would walk
    # down to it when the ordinary days return
    home = _home(tmp_path / "live")
    days = _wdays((30, 8, 2), (25, 8, 7), (70, 8, 2))
    assert [m[1] for m in _closes(home, days, stop=55)] == ["warmth -1 → +0", "warmth +0 → +1"]
    _put(home, days[:55])
    assert C.command("character warmth 0", home, now=_afternoon(54)).startswith("✓ warmth +1 → +0")
    assert C.load(home)["warm_scale"] == _scale(home=0, at=_date(55), quiet=1)
    assert _closes(home, days, start=55) == [] and C.load(home)["warm_scale"] == _scale(home=0, at=_date(55))
    _same_when_worked_out_again(tmp_path, home, days)


def test_a_setting_on_an_ordinary_day_is_replayed_as_a_setting(tmp_path):
    # (not as a move taken back: nothing is quiet after it)
    home = _home(tmp_path / "live")
    days = _wdays((35, 8, 2))
    assert _closes(home, days) == []
    C.set_dial(home, "warmth", 1, now=_afternoon(34))
    live = C.load(home)
    assert live["warm_scale"] == _scale(home=1, at=_date(35))
    other = tmp_path / "replayed"
    _as_an_older_rules(home, other, days)
    assert "now rule 6" in C.replay(other, days, now=_afternoon(35))
    assert C.load(other)["warm_scale"] == live["warm_scale"] and C.load(other)["dials"] == live["dials"]


def test_a_replayed_setting_is_read_on_the_days_there_were_then(tmp_path):
    # World it fails in: the replay read the owner's setting on every record there is NOW — here the ordinary
    # days that came after the cold spell it was made in — so the replayed setting was not quiet, and the spell
    # the lived path left alone stepped warmth off the owner's value on the replayed one
    home = _home(tmp_path / "live")
    days = _wdays((30, 8, 2), (20, 8, 0), (40, 8, 2))
    assert _closes(home, days, stop=40) == []
    C.set_dial(home, "warmth", 0, now=_afternoon(39))
    assert _closes(home, days, start=40) == []
    live = C.load(home)
    assert live["dials"]["warmth"] == 0 and live["warm_scale"] == _scale(home=0, at=_date(40))
    other = tmp_path / "replayed"
    _as_an_older_rules(home, other, days)
    assert "now rule 6" in C.replay(other, days, now=_afternoon(len(days)))
    assert C.load(other)["dials"] == live["dials"] and C.load(other)["warm_scale"] == live["warm_scale"]
    assert not [r for r in C.log_rows(other) if r["kind"] == C.KIND_MOVE]
