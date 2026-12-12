"""§4XN (review 2026-12-12): the character's dials on real days.

Measured on the owner's 21 days on the live scales and 3,000 days resampled from them: warmth and directness never
moved and humour only went down. Rule 4:

* warmth and humour read where the days since the dial's last change STAND among the three weeks before them
  (``character._window_standings``) — one bar both ways, nothing that favours a direction;
* warmth reads how the owner's messages SOUNDED (``days.owner_said``: the ``said_*`` counts of a day record);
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


def test_the_usual_days_are_the_ones_before_the_evidence_not_before_each_day():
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


def test_the_evidence_is_only_the_days_after_the_dials_last_change():
    days = [_day(i, clean=5, trouble=5) for i in range(21)] + [_day(21 + i, clean=8, trouble=2) for i in range(6)]
    # changed on the third better day: three days of evidence, set against the 24 before THEM (three better ones
    # among those: ties)
    stand, _ = C._window_standings(days, "humour", days[23]["date"])
    assert list(stand) == [d["date"] for d in days[24:]]
    assert list(stand.values()) == [pytest.approx(21 / 24)] * 3
    assert C._window_standings(days, "humour", days[-1]["date"]) == ({}, [])


def test_a_standing_needs_ten_usual_days_on_the_same_scale():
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

def test_a_step_needs_the_bar_and_the_bar_is_the_same_up_and_down_from_every_position():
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


def test_a_tone_move_is_worded_from_the_tone_and_lists_its_clear_days():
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


def test_a_steady_owner_wears_no_dial_down_and_none_up():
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


def test_a_position_the_owner_set_is_not_worn_back_by_ordinary_days():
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


def test_warmth_moves_on_a_clearly_warmer_or_colder_fortnight_at_eight_messages_a_day():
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
def test_no_damaged_field_of_a_day_record_stops_the_daily_rule(tmp_path, monkeypatch, shape):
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


def test_a_record_that_is_not_a_record_is_a_day_without_a_reading(tmp_path):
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

    def watched(rows, days_, through):
        got = []
        t = threading.Thread(target=lambda: got.append(C._LOCK.acquire(timeout=2) and (C._LOCK.release() or True)))
        t.start()
        t.join(5)
        seen.append(got == [True])
        t2 = threading.Thread(target=lambda: got.append(C.dials(home)))
        t2.start()
        t2.join(5)
        seen.append(not t2.is_alive() and got[-1] == dict(C.START))
        return real(rows, days_, through)
    monkeypatch.setattr(C, "replay_path", watched)
    said = C.replay(home, days, now=_now_after(days))
    assert said.startswith("the rule that moves the dials changed (now rule 5)")
    assert seen == [True, True]


def test_an_owners_command_given_while_the_path_is_worked_out_is_not_lost(tmp_path, monkeypatch):
    # the price of computing outside the lock: what was read may be stale when it is written. catches: the
    # replayed log written over a row the owner's command added meanwhile (the command undone, silently)
    home = _home(tmp_path)
    days = _steady(3, 40)
    root = _old_character(home, days)
    real, calls = C.replay_path, []
    now = _now_after(days)

    def meanwhile(rows, days_, through):
        calls.append(len(rows))
        if len(calls) == 1:
            C.set_dial(home, "directness", 2, why="Elena asked for it straight", now=now)
        return real(rows, days_, through)
    monkeypatch.setattr(C, "replay_path", meanwhile)
    said = C.replay(home, days, now=now + datetime.timedelta(minutes=1))
    assert calls == [1, 2] and "now rule 5" in said                          # worked out again, from the new rows
    rows = C.log_rows(home)
    assert [r["kind"] for r in rows] == [C.KIND_START, C.KIND_OWNER, C.KIND_REPLAY]
    state = C.load(home)
    assert state["dials"]["directness"] == 2 and state["rule"] == 5
    assert len(list(root.glob("character.log.before-rule5.*.jsonl"))) == 1
    kept = [json.loads(x) for x in next(root.glob("character.log.before-rule5.*.jsonl")).read_text().splitlines()]
    assert [r["kind"] for r in kept] == [C.KIND_START, C.KIND_OWNER]


def test_a_character_that_keeps_changing_is_left_alone_until_the_next_window(tmp_path, monkeypatch):
    home = _home(tmp_path)
    days = _steady(3, 40)
    root = _old_character(home, days)
    real, calls = C.replay_path, []
    now = _now_after(days)

    def always(rows, days_, through):
        calls.append(len(rows))
        C.set_dial(home, "humour", (len(calls) % 2) * 2, now=now)
        return real(rows, days_, through)
    monkeypatch.setattr(C, "replay_path", always)
    with pytest.raises(RuntimeError):
        C.replay(home, days, now=now)
    assert len(calls) == C.REPLAY_TRIES == 3
    assert not list(root.glob("character.log.before-rule5.*")) and C.load(home)["rule"] == 3
    assert [r["kind"] for r in C.log_rows(home)] == [C.KIND_START] + [C.KIND_OWNER] * 3
    # the daily rule books it, does not raise, and does not run on a path of two rules
    through = C.load(home)["daily_through"]
    more = days + [_day(len(days), said=(8, 1, 0), clean=5)]
    assert C.daily(home, more, now=_now_after(more)) == []
    assert C.load(home)["daily_through"] == through and len(calls) == 6
    # the next window, with nobody typing: done
    monkeypatch.setattr(C, "replay_path", real)
    assert C.daily(home, more, now=_now_after(more)) == []
    assert C.load(home)["rule"] == 5 and C.load(home)["daily_through"] == more[-1]["date"]
    assert C.log_rows(home)[-1]["kind"] == C.KIND_REPLAY


def test_the_replays_work_grows_with_the_days_not_with_their_square(tmp_path, monkeypatch):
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


def test_the_rule_reads_the_same_from_the_last_records_as_from_the_whole_file():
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
    assert C.RULE_VERSION == 5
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
    assert state["rule"] == 5 and state["dials"] == dict(C.START) and state["changed"] == {}
    rows = C.log_rows(home)
    assert [r["kind"] for r in rows] == [C.KIND_START, C.KIND_REPLAY]
    assert rows[-1]["from"] == {"warmth": -1, "humour": -1, "directness": 0} and rows[-1]["dials"] == dict(C.START)
    assert (rows[-1]["moves_before"], rows[-1]["moves_after"], rows[-1]["rule"]) == (2, 0, 5)
    kept = list(root.glob("character.log.before-rule5.*.jsonl"))
    assert len(kept) == 1 and kept[0].read_text().count('"rule": 3') == 2
    # a second run finds nothing to do: no second archive, no file touched
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    assert C.replay(home, days, now=now + datetime.timedelta(hours=1)) == ""
    assert C.daily(home, days, now=now + datetime.timedelta(hours=2)) == []
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    # a move rule 5 made is rule 5's: no replay — one of rule 4 (the standing as first shipped) is replayed
    row5 = {"at": _date(61) + "T03:00:00Z", "kind": C.KIND_MOVE, "rule": 5, "dial": "humour", "from": 1, "to": 2}
    assert not C.needs_replay(C.load(home), rows + [row5])
    assert C.needs_replay(C.load(home), rows + [dict(row5, rule=4)])
    assert C.needs_replay(dict(C.load(home), rule=4), rows)


def test_the_replayed_path_makes_the_moves_the_current_rule_makes(tmp_path):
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
    assert [(m["dial"], m["from"], m["to"], m["rule"]) for m in moves] == [("warmth", -1, 0, 5)]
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

def test_the_view_and_the_log_line_describe_rule_four(tmp_path):
    v = C.view(_home(tmp_path))
    assert "Warmth from how your messages to me sound and humour from how my own work goes" in v
    assert "the same bar holds for a step up and a step down" in v
    usual = [_day(i, said=(8, 1, 0), clean=4, trouble=1) for i in range(12)]
    days = usual + [_day(12, said=(8, 4, 0), clean=3, trouble=0)]
    line = C.pull_line(days, days[-1]["date"])
    assert line == (f"{days[-1]['date']} vs usual: warmth higher (0.50 vs 0.12), pulls up · humour higher "
                    "(1.00 vs 0.80), pulls up (a thin day: counts 0.6) · directness: corrected or thumbed down "
                    "about usual (0% of answers vs 0%); thumbed up about usual (0% of answers vs 0%)")
    assert "warmth 0.12, not enough days yet to compare (needs 10)" in C.pull_line(days[:9], days[8]["date"])
    # STAND_CLEAR: a day pulls clearly when it stands above (or below) half of its usual days, net
    assert C.STAND_CLEAR == 0.5
    half = [_day(i, clean=5, trouble=5) for i in range(6)] + [_day(6 + i, clean=9, trouble=1) for i in range(6)]
    assert C.day_pulls(half + [_day(12, clean=9, trouble=1)]).get(_date(12)) == {"humour": 1}     # 6 of 12: 0.5
    assert C.day_pulls(half[1:] + [_day(12, clean=9, trouble=1), _day(13, clean=9, trouble=1)]).get(_date(13)) is None


# ── pins the mutation battery asked for ─────────────────────────────────────

def test_a_thin_day_of_evidence_counts_for_what_it_is():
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


def test_a_day_whose_numbers_cannot_be_read_is_skipped_and_the_others_are_read(monkeypatch):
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


def test_a_moves_clear_days_are_the_ones_standing_half_way_or_more():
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

    def meanwhile(rows, days_, through):
        calls.append(len(rows))
        if len(calls) == 1:
            C.set_dial(home, "directness", 2, now=now + datetime.timedelta(minutes=1))
            C.set_dial(home, "directness", 1, now=now + datetime.timedelta(minutes=2))
            assert C.load(home) == before                                    # the file reads as it did
        return real(rows, days_, through)
    monkeypatch.setattr(C, "replay_path", meanwhile)
    assert "now rule 5" in C.replay(home, days, now=now + datetime.timedelta(minutes=3))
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

    def meanwhile(rows, days_, through):
        calls.append(through)
        if len(calls) == 1:
            C._write(home, dict(C.load(home), daily_through=days[-1]["date"]))
        return real(rows, days_, through)
    monkeypatch.setattr(C, "replay_path", meanwhile)
    assert "now rule 5" in C.replay(home, days, now=_now_after(days))
    assert calls == [days[-2]["date"], days[-1]["date"]]
    assert C.load(home)["daily_through"] == days[-1]["date"] and C.load(home)["rule"] == 5


# ── review round 1 (MAJOR 1): one lasting difference is answered once ───────

def _stretch(usual, changed, back, dial):
    """24 usual days, 30 changed ones, 60 usual ones again — for humour (clean, trouble) or warmth (said)."""
    key = (lambda i, v: _day(i, clean=v[0], trouble=v[1])) if dial == "humour" else (lambda i, v: _day(i, said=v))
    return ([key(i, usual) for i in range(24)] + [key(24 + i, changed) for i in range(30)]
            + [key(54 + i, back) for i in range(60)])


@pytest.mark.parametrize("dial,usual,changed,way", [
    ("humour", (4, 1), (5, 0), 1), ("humour", (4, 1), (3, 2), -1),
    ("warmth", (8, 1, 0), (8, 4, 0), 1), ("warmth", (8, 2, 0), (8, 0, 1), -1)])
def test_a_stretch_and_the_way_back_end_where_they_started(dial, usual, changed, way):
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


def test_the_usual_after_a_step_begins_where_the_step_was_read_from():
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


def test_a_better_stretch_too_mild_for_a_step_does_not_cost_one_afterwards():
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
    assert [(m["dial"], m["from"], m["to"], m["rule"]) for m in moves] == [("humour", 1, 2, 5), ("humour", 2, 1, 5)]
    assert len(said) == 2 and said[0].startswith("humour +1 → +2: ") and "a step needs 2.0" in said[0]
    # each row says the first day it was read from: the fourteenth day back, the days before the change among them
    at = [next(i for i, d in enumerate(days) if d["date"] == m["days_up" if m["to"] > m["from"] else "days_down"][-1])
          for m in moves]
    assert [m["evidence_from"] for m in moves] == [days[at[0] - 13]["date"], days[at[1] - 13]["date"]]
    assert 24 <= at[0] < 54 <= at[1]
    assert C.load(home)["dials"] == dict(C.START) and C.load(home)["rule"] == 5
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
    assert [{k: m[k] for k in live[0]} for m in again] == live and all(m["rule"] == 5 for m in again)
    assert [r["kind"] for r in C.log_rows(other) if r["kind"] != C.KIND_MOVE] == [
        C.KIND_START, C.KIND_VETO, C.KIND_PIN, C.KIND_REPLAY]
    assert C.load(other)["dials"] == C.load(home)["dials"] and C.load(other)["pins"] == ["humour"]


# ── review round 1 (MAJOR 2): the windows count days WITH a reading ─────────

def _sparse(days, active=(1, 3, 5)):
    """The owner writes on these days of every seven; on the others the agent runs and records an empty day."""
    return [d if i % 7 in active else _day(i) for i, d in enumerate(days)]


def test_an_owner_of_three_days_a_week_moves_a_dial_on_a_lasting_change():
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
def test_a_lasting_change_after_weeks_away_is_seen(gap):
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


def test_days_with_a_reading_are_looked_for_in_the_last_records_only():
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
def test_a_damaged_count_is_a_day_without_a_reading_for_its_dial(monkeypatch, shape):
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
def test_one_damaged_record_moves_no_dial(tmp_path, damage):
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


# ── warmth is held (operator, 2026-12-12) ───────────────────────────────────

SHIPPED_HELD = ("warmth",)


def test_the_shipped_hold_is_warmth():
    # the conftest lifts the hold for every test, so the shipped value is read from the source
    import ast
    import ghost_agent.selfhood.character as CH
    tree = ast.parse(open(CH.__file__, encoding="utf-8").read())
    got = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
           and any(getattr(t, "id", "") == "RULE_HELD" for t in n.targets)]
    assert got == [SHIPPED_HELD]


def test_the_daily_rule_makes_no_move_for_a_held_dial(monkeypatch):
    """Warmth's standing rule did not pass its second review (a few colder days stepped it to −2 and it stayed).
    The operator's decision: it makes no automatic move, as under rule 3. The same days that move it when the
    hold is lifted move nothing while it stands; humour is not held."""
    import ghost_agent.selfhood.character as CH
    base = [{"date": f"2026-09-{d:02d}", "said_version": D.SAID_COUNT_VERSION, "said_read": 8, "said_upbeat": 2,
             "said_unhappy": 0, "own": {"clean_turns": 5, "trouble": 0}} for d in range(1, 31)]
    cold = [{"date": f"2026-10-{d:02d}", "said_version": D.SAID_COUNT_VERSION, "said_read": 8, "said_upbeat": 0,
             "said_unhappy": 4, "own": {"clean_turns": 1, "trouble": 4}} for d in range(1, 15)]
    state = {"dials": {"warmth": 0, "humour": 0, "directness": 0}, "pins": [], "changed": {}}
    free = CH._propose(base + cold, state, [], "2026-10-14")
    assert sorted(m["dial"] for m in free) == ["humour", "warmth"]      # the days DO read colder and rougher
    monkeypatch.setattr(CH, "RULE_HELD", SHIPPED_HELD)
    held = CH._propose(base + cold, state, [], "2026-10-14")
    assert [m["dial"] for m in held] == ["humour"]                       # humour's rule runs; warmth's does not


def test_a_held_dial_is_not_moved_by_the_real_daily(tmp_path, monkeypatch):
    import ghost_agent.selfhood.character as CH
    days = ([{"date": f"2026-09-{d:02d}", "said_version": D.SAID_COUNT_VERSION, "said_read": 8, "said_upbeat": 2,
              "said_unhappy": 0, "own": {"clean_turns": 4, "trouble": 1}} for d in range(1, 31)]
            + [{"date": f"2026-10-{d:02d}", "said_version": D.SAID_COUNT_VERSION, "said_read": 8, "said_upbeat": 0,
                "said_unhappy": 4, "own": {"clean_turns": 4, "trouble": 1}} for d in range(1, 29)])

    def run(home):
        for n in range(31, len(days) + 1):
            CH.daily(home, days[:n])
        return CH.load(home)["dials"]["warmth"], [r for r in CH.log_rows(home) if r.get("dial") == "warmth"]

    start = CH.load(tmp_path / "free")["dials"]["warmth"]
    moved, rows = run(tmp_path / "free")                                 # the control: these days DO move it
    assert moved < start and rows
    monkeypatch.setattr(CH, "RULE_HELD", SHIPPED_HELD)
    kept, rows = run(tmp_path / "held")
    assert kept == start and rows == []


def test_the_owner_still_sets_a_held_dial_and_the_view_says_it_is_held(tmp_path, monkeypatch):
    import ghost_agent.selfhood.character as CH
    assert "does not move by itself (its rule" not in CH.view(tmp_path)         # hold lifted: not said
    monkeypatch.setattr(CH, "RULE_HELD", SHIPPED_HELD)
    assert "For now warmth does not move by itself" in CH.view(tmp_path)
    CH.set_dial(tmp_path, "warmth", 1)
    assert CH.load(tmp_path)["dials"]["warmth"] == 1
