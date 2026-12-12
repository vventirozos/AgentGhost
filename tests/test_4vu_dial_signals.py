"""§4VU (operator 2026-11-30, after a review of the character's first weeks: "build both as described").

Measured on the live day records, 2026-11-11 to 11-30: the dials had made no automatic move in 19 days, and two of
the three could not.

* HUMOUR read, on a day whose messages were read for intent, the share of them that were joking around. The
  owner joked in none of the 80 messages of the eight days it covered: every day read 0 against a usual of 0, which is never a shift — the dial could
  not move up or down. It reads how its own work went again, on every day.
* DIRECTNESS read only the days with a thumb or a correction — none in twelve days — and, once corrections were
  heard again (§4VT), a corrected day read −2 with nothing able to read above the usual. It now reads every day
  that had answers, as TWO shares of them, each against its own usual: the answers corrected or thumbed down
  ("faulted": more of them moves the dial toward diplomatic) and the answers thumbed up ("approved": more of
  them moves it toward blunt). One net number was tried first and failed three review rounds the same way: less
  of one kind of judgment read as more of the other (operator 2026-12-01: "go with 1" — two separate counts).

The rule's version is 3, so the live path is worked out again under it at the next idle window.
"""
from __future__ import annotations

import datetime
import json

import pytest

from ghost_agent.selfhood import character as C
from ghost_agent.selfhood import days as D
from ghost_agent.selfhood import loop as LOOP

UTC = datetime.timezone.utc
#: the spread floors of directness's two numbers, as simulated (written out: a changed floor must fail here)
FAULT_FLOOR, UP_FLOOR = 0.1, 0.2
#: steps away from 0 the fixed-seed steady owner makes in 12 × 90 days (``test_a_steady_owner_with_random_days…``)
STEADY_STEPS = 2
START_DAY = datetime.date(2027, 1, 1)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("GHOST_CHARACTER", raising=False)
    monkeypatch.delenv("GHOST_INTENT", raising=False)
    C._MEMO.clear()
    yield
    C._MEMO.clear()


def _day(i, *, msgs=6, corrections=0, up=0, down=0, clean=None, trouble=0, **kw):
    """One day record: ``msgs`` owner messages read, the turns that did something, what was judged."""
    rec = {"date": (START_DAY + datetime.timedelta(days=i)).isoformat(), "msgs_rated": msgs, "msgs_warm": 0,
           "msgs_cold": 0, "msgs_thanks": 0, "thumbs_up": up, "thumbs_down": down, "corrections": corrections,
           "praise": 0, "tone_up": 0, "tone_down": 0,
           "own": {"clean_turns": msgs if clean is None else clean, "trouble": trouble}, "shades": {}}
    rec.update(kw)
    return rec


def _intent_day(i, *, read=6, banter=0, **kw):
    """A day every message of which was read for intent (covered: the intent scale applies to warmth)."""
    return _day(i, msgs=read, intent_rated=read, talk_readable=read, talk_read=read, talk_emotions=read,
                talk_warm=0, talk_thanks=0, talk_cold=0, talk_banter=banter, talk_warm_words=0,
                talk_thanks_words=0, talk_banter_words=banter, talk_version=D.TALK_COUNT_VERSION, **kw)


def _walk(days, *, dial="directness", start=0, rows=None):
    """The daily rule run day after day over ``days`` for one dial (the others pinned), its moves logged as the
    live rule logs them: (the dial at the end, [(day index, from, to), …]). ``rows``: the log before the first
    day (none: the dial is where the start put it)."""
    others = [d for d in C.DIALS if d != dial]
    at, changed, moves, rows = start, {}, [], list(rows or [])
    for i in range(len(days)):
        state = {"dials": {**{d: 0 for d in others}, dial: at}, "pins": list(others), "changed": dict(changed)}
        for mv in C.propose(days[:i + 1], state, rows, days[i]["date"]):
            assert mv["dial"] == dial
            at = mv["to"]
            changed[dial] = days[i]["date"]
            moves.append((i, mv["from"], mv["to"]))
            rows.append({"at": days[i]["date"] + "T03:00:00Z", "kind": C.KIND_MOVE, "rule": C.RULE_VERSION, **mv})
    return at, moves


def _state(directness=0, changed=None):
    return {"dials": {"warmth": 0, "humour": 0, "directness": directness}, "pins": ["warmth", "humour"],
            "changed": dict(changed or {})}


#: a log in which the daily rule itself put directness where it is (``_rule_made``: the owner left it at 0)
RULE_MOVED = [{"at": "2026-12-20T03:00:00Z", "kind": C.KIND_MOVE, "rule": C.RULE_VERSION, "dial": "directness",
               "from": 0, "to": -1}]


def _owner(to):
    """… and one in which the owner set it to ``to``."""
    return [{"at": "2026-12-20T09:00:00Z", "kind": C.KIND_OWNER, "dial": "directness", "from": 0, "to": to}]


OWNER_SET = _owner(-1)


# ── humour: its own work, on every day ──────────────────────────────────────

@pytest.mark.parametrize("intent", [True, False])
def test_humour_reads_its_own_work_whether_or_not_the_day_was_read_for_intent(intent):
    # catches: the joking share still read on an intent day; the work read only with the switch off
    day = _intent_day(0, read=10, banter=0, clean=7, trouble=1, shades={"proud": 1})
    work = 7 / 8                         # §4XN: the share of the turns that went through clean (no pride, no doubling)
    assert C.day_signals(day, intent=intent)["humour"] == pytest.approx(work)
    assert C.signal_scales(day, intent=intent)["humour"] == ""
    # … and the count of joking messages changes nothing about it
    joking = _intent_day(0, read=10, banter=9, clean=7, trouble=1, shades={"proud": 1})
    assert C.day_signals(joking, intent=intent)["humour"] == pytest.approx(work)


def test_a_day_of_trouble_pulls_humour_down_on_an_intent_day(monkeypatch):
    # the live case: 2026-11-28 (4 clean turns, 3 in trouble, 12 messages, none joking) read "humour 0.0 vs 0.0"
    # catches: an owner who never jokes freezing the dial — that day must read below the usual
    monkeypatch.setenv("GHOST_INTENT", "1")
    usual = [_intent_day(i, read=8, clean=6, trouble=0) for i in range(C.BASE_DAYS)]
    bad = _intent_day(C.BASE_DAYS, read=12, clean=4, trouble=3)
    days = usual + [bad]
    assert C.day_pulls(days)[bad["date"]]["humour"] == -1
    shift = C.day_shifts(days)[bad["date"]]["humour"]
    # §4XN: 4 of 7 turns clean against 21 usual days that were all clean — worse than every one of them, and a
    # 7-turn day counts in full: it stands at −1
    assert shift == pytest.approx(-1.0)
    line = C.pull_line(days, bad["date"])
    assert "humour lower (0.57 vs 1.00), pulls down" in line


def test_humour_moves_on_days_read_for_intent(monkeypatch):
    # catches: a humour dial that can only move on days without an intent reading
    monkeypatch.setenv("GHOST_INTENT", "1")
    days = ([_intent_day(i, read=10, clean=10, trouble=0) for i in range(C.BASE_DAYS)]
            + [_intent_day(C.BASE_DAYS + i, read=10, clean=4, trouble=6) for i in range(8)])
    at, moves = _walk(days, dial="humour", start=1)
    # §4XN: the last fortnight against the days before it — eight bad days of fourteen read 8 / √14 = 2.14
    assert at == 0 and moves == [(C.BASE_DAYS + 7, 1, 0)]
    # and its move says what it read: the work, never the joking
    state = {"dials": {"warmth": 0, "humour": 1, "directness": 0}, "pins": ["warmth", "directness"], "changed": {}}
    (mv,) = C.propose(days, state, [], days[-1]["date"])
    assert mv["why"].endswith("in " + C.SIGNAL_WORDS["humour"]) and "joke" not in mv["why"]


def test_nothing_names_a_joking_scale_any_more():
    # catches: half a removal — a scale name, floor or word left for a signal no dial reads
    assert not hasattr(C, "SCALE_BANTER")
    assert set(C.INTENT_SIGNAL_WORDS) == {"warmth"}
    # §4XN: … and no spread floor or one-message bound for a dial that reads a standing
    assert set(C.SPREAD_FLOOR) == {"faulted", "approved"} and not hasattr(C, "INTENT_ONE_MESSAGE")
    # a scale name of the old rule (a stored row, another process) is read as the work's
    assert C.signal_words("humour", ["banter/2/emotions", ""]) == C.SIGNAL_WORDS["humour"]


def test_the_views_say_humour_listens_to_its_own_work(tmp_path, monkeypatch):
    for intent in ("", "1"):
        if intent:
            monkeypatch.setenv("GHOST_INTENT", intent)
        v, b = C.view(tmp_path), LOOP.banner(tmp_path)
        assert "Humour moves when" in v and "it reads how my own work goes" in v and "joke with" not in v
        assert "toward diplomatic when more of a day's answers than usual are corrected or thumbed down" in v
        assert "toward blunt when more are thumbed up" in v
        assert "how you talk to me, how my own work goes, how my answers are judged" in b and "joke with" not in b


# ── directness: two shares of the day's answers ─────────────────────────────

def _two(rec, **kw):
    sig = C.day_signals(rec, **kw)
    return sig["faulted"], sig["approved"]


def test_an_unjudged_day_with_answers_reads_zero_not_nothing():
    # catches: the old "no signal" (the dial had no reading for twelve days), and a thin day given a number
    assert _two(_day(0, msgs=6)) == (0.0, 0.0)
    assert _two(_day(0, msgs=C.DIRECT_MIN_ANSWERS)) == (0.0, 0.0)
    # review r5: a day of one or two answers is a day too (counted for less, ``_day_weight``)
    assert _two(_day(0, msgs=2, clean=2)) == (0.0, 0.0) and _two(_day(0, msgs=0, clean=1)) == (0.0, 0.0)
    assert C._day_weight(_day(0, msgs=2, clean=1), "faulted") == pytest.approx(2 / 6)
    assert C._day_weight(_day(0, msgs=0, clean=1), "approved") == pytest.approx(1 / 6)
    assert _two(_day(0, msgs=0, clean=0)) == (None, None)                                # no answer at all
    # the one net number is gone: nothing reads a "directness" score
    assert set(C.day_signals(_day(0))) == set(C.SERIES) == {"warmth", "humour", "faulted", "approved"}
    assert [n for n, d in C.SERIES.items() if d == "directness"] == ["faulted", "approved"]
    assert C.DIRECT_WAYS == {"faulted": -1, "approved": 1}


def test_what_was_judged_is_two_shares_of_the_days_answers():
    # catches: the old share of the JUDGED answers (one correction read −2 whatever the day); a thumbs down not
    # counted with the corrections; a thumbs up taken off the faults (the net number)
    assert _two(_day(0, msgs=12, corrections=1)) == (pytest.approx(1 / 12), 0.0)
    assert _two(_day(0, msgs=12, down=1)) == (pytest.approx(1 / 12), 0.0)
    assert _two(_day(0, msgs=12, up=3)) == (0.0, pytest.approx(3 / 12))
    assert _two(_day(0, msgs=10, up=2, down=1, corrections=1)) == (pytest.approx(2 / 10), pytest.approx(2 / 10))


def test_a_judged_thin_day_still_counts_as_the_fewest_answers_a_day_can_have():
    # catches: a correction on a two-message day lost; a share over 1 when more was judged than counted
    # a share is taken over at least three answers; the number whose kind was NOT judged reads the day as it
    # is: its one or two answers without that kind (review r4, MAJOR: read by the other kind's judgments)
    assert _two(_day(0, msgs=2, corrections=1)) == (pytest.approx(1 / C.DIRECT_MIN_ANSWERS), 0.0)
    assert _two(_day(0, msgs=0, clean=0, corrections=1)) == (pytest.approx(1 / 3), None)   # no answer counted
    assert _two(_day(0, msgs=2, up=1)) == (0.0, pytest.approx(1 / 3))
    assert _two(_day(0, msgs=1, clean=1, up=1)) == (0.0, pytest.approx(1 / 3))
    assert _two(_day(0, msgs=0, clean=0, up=6)) == (None, 1.0)               # six thumbs, six answers
    assert _two(_day(0, msgs=2, up=1, down=1)) == (pytest.approx(1 / 3), pytest.approx(1 / 3))
    two = _day(0, msgs=2, clean=2, up=1)
    assert (C._answers(two, "faulted"), C._answers(two, "approved")) == (2, 3)
    assert C._day_weight(two, "faulted") == pytest.approx(2 / 6) and C._day_weight(two, "approved") == pytest.approx(3 / 6)
    # each number over the counted answers and its OWN kind: thumbs do not enlarge what the faults are a share of
    assert _two(_day(0, msgs=4, up=6)) == (0.0, 1.0)
    assert _two(_day(0, msgs=4, down=3, corrections=3)) == (1.0, 0.0)
    assert _two(_day(0, msgs=4, down=3, corrections=3, up=2)) == (1.0, pytest.approx(2 / 4))
    assert _two(_day(0, msgs=4, up=8, corrections=1)) == (pytest.approx(1 / 4), 1.0)
    assert (C._answers(_day(0, msgs=4, up=8, corrections=1), "faulted"), C._answers(_day(0, msgs=4, up=8), "approved"),
            C._answers(_day(0, msgs=4, up=8, corrections=1))) == (4, 8, 9)
    # the weight is each number's own too
    thin = _day(0, msgs=2, up=6, corrections=1)
    assert C._day_weight(thin, "faulted") == pytest.approx(3 / 6) and C._day_weight(thin, "approved") == 1.0


def test_thumbs_that_stop_on_short_days_are_not_read_as_more_faults():
    # review r4 (MAJOR): one or two answers a day. While the owner gave thumbs, the thumbed days were read and
    # were the zero-fault days of the usual; once the thumbs stopped only the corrected days were still read, and
    # the same corrections as before read as more than usual: 0 → −1 in 9 of 60 runs, none in the control.
    # catches: what a short day says about faults depending on whether a thumb was given on it
    def days(thumbs_until):
        return [_day(i, msgs=2, clean=2, corrections=1 if i % 4 == 1 else 0,
                     up=1 if (i % 4 != 1 and i < thumbs_until) else 0) for i in range(100)]
    with_thumbs, stopped = days(100), days(50)
    assert _walk(with_thumbs) == (0, []) and _walk(stopped) == (0, [])
    # the faults read exactly the same in both: the same days, the same numbers, the same shifts
    for i in range(100):
        a, b = C.day_signals(with_thumbs[i])["faulted"], C.day_signals(stopped[i])["faulted"]
        assert a == b == (1 / 3 if i % 4 == 1 else 0.0), i
    sa, sb = C.day_shifts(with_thumbs), C.day_shifts(stopped)
    assert all(sa[d["date"]].get("faulted") == sb[d["date"]].get("faulted") for d in stopped[C.BASE_MIN:])
    assert any(sa[d["date"]]["approved"] != sb[d["date"]]["approved"] for d in stopped[50:])


def test_an_owner_of_short_days_is_heard():
    # review r5: read only when its kind was judged, a short day's usual was made of judged days alone, and a
    # correction EVERY day for three weeks on two answers a day moved nothing. catches: short days not read
    quiet = [_day(i, msgs=2, clean=2) for i in range(40)]
    at, moves = _walk(quiet + [_day(40 + i, msgs=2, clean=2, corrections=1) for i in range(20)])
    assert at <= -1 and moves[0][1:] == (0, -1) and moves[0][0] <= 46
    at, moves = _walk([_day(i, msgs=0, clean=1) for i in range(40)] + [_day(40 + i, msgs=0, clean=1, up=1) for i in range(20)])
    assert at >= 1 and moves[0][1:] == (0, 1)
    assert _walk(quiet + [_day(40 + i, msgs=2, clean=2, corrections=1 if i == 3 else 0) for i in range(20)]) == (0, [])


def test_the_answers_are_the_larger_of_the_messages_read_and_the_turns():
    # catches: the turns ignored on a day that has a message count (a partly read day), the messages ignored on
    # a day of few tool turns, trouble turns not counted as answers
    assert C._answers(_day(0, msgs=8, clean=2)) == 8
    assert C._answers(_day(0, msgs=0, clean=5, trouble=1)) == 6
    assert C._answers(_day(0, msgs=1, clean=9, trouble=1)) == 10          # one message read of a ten-turn day
    assert _two(_day(0, msgs=1, clean=9, trouble=1, corrections=1))[0] == pytest.approx(1 / 10)
    assert _two(_day(0, msgs=0, clean=5, trouble=1, corrections=1))[0] == pytest.approx(1 / 6)
    # one scale, with the intent switch on or off (directness has no intent scale), and the same two numbers
    for rec in (_day(0, msgs=8, up=1, down=1), _day(0, msgs=0, clean=6, corrections=1), _intent_day(0, up=2)):
        assert C.signal_scales(rec, intent=True)["directness"] == C.signal_scales(rec, intent=False)["directness"] == "share"
        assert _two(rec, intent=True) == _two(rec, intent=False)
    # a damaged record reads as no answers, never raises
    assert C._answers({"own": "x", "msgs_rated": True, "thumbs_up": "many"}) == 0
    assert _two({"own": 3, "msgs_rated": None}) == (None, None)


def test_a_correction_is_heard_on_a_day_the_emotion_model_read_nothing():
    # review r1: read as a scale of its own, such a day had no norm among the message days and three corrections
    # in eight turns were "not enough days yet to compare". catches: two scales for the two counts
    norm = [_day(i, msgs=8) for i in range(30)]
    outage = _day(30, msgs=0, clean=8, corrections=3)
    days = norm + [outage]
    assert C.day_shifts(days)[outage["date"]]["faulted"] == C.SHIFT_CLAMP           # 0.375 / 0.1, clamped
    assert C.day_shifts(days)[outage["date"]]["approved"] == 0.0
    assert C.day_pulls(days)[outage["date"]] == {"faulted": 1}
    assert ("directness: corrected or thumbed down higher (38% of answers vs 0%), pulls down; thumbed up about "
            "usual (0% of answers vs 0%)") in C.pull_line(days, outage["date"])


def test_a_thin_day_counts_in_proportion_to_its_answers():
    # catches: one correction reading twice as hard on a three-answer day as on a six-answer one
    full = C.DIRECT_FULL_ANSWERS
    assert C._day_weight(_day(0, msgs=3), "directness") == pytest.approx(3 / full)
    assert C._day_weight(_day(0, msgs=full), "directness") == 1.0
    assert C._day_weight(_day(0, msgs=4 * full), "directness") == 1.0
    assert C._day_weight(_day(0, msgs=1, corrections=1), "directness") == pytest.approx(C.DIRECT_MIN_ANSWERS / full)
    norm = [_day(i, msgs=full) for i in range(C.BASE_DAYS)]
    # the simulated floors: a fault on a floor half as wide as a thumbs up (it counted twice in the net number)
    assert (C.DIRECT_MIN_ANSWERS, full, C.SPREAD_FLOOR["faulted"], C.SPREAD_FLOOR["approved"]) == (3, 6, FAULT_FLOOR, UP_FLOOR)
    assert "directness" not in C.SPREAD_FLOOR
    for n in (3, 4, 5, 6):
        bad, good = _day(C.BASE_DAYS, msgs=n, corrections=1), _day(C.BASE_DAYS, msgs=n, up=1)
        # 1/n of a share, counted n/6: a sixth whatever the day's size
        assert C.day_shifts(norm + [bad])[bad["date"]]["faulted"] == pytest.approx((1 / full) / FAULT_FLOOR)
        assert C.day_shifts(norm + [good])[good["date"]]["approved"] == pytest.approx((1 / full) / UP_FLOOR)
    big = _day(C.BASE_DAYS, msgs=12, corrections=1, up=1)
    assert C.day_shifts(norm + [big])[big["date"]]["faulted"] == pytest.approx((1 / 12) / FAULT_FLOOR)
    assert C.day_shifts(norm + [big])[big["date"]]["approved"] == pytest.approx((1 / 12) / UP_FLOOR)


def test_an_ordinary_day_is_evidence_and_reads_about_usual():
    # the live case: no thumb and no correction since 11-17 — "directness no signal today" for twelve days
    days = [_day(i, msgs=5 + i % 4) for i in range(C.BASE_DAYS + 1)]
    last = days[-1]["date"]
    assert (C.day_shifts(days)[last]["faulted"], C.day_shifts(days)[last]["approved"]) == (0.0, 0.0)
    assert ("directness: corrected or thumbed down about usual (0% of answers vs 0%); thumbed up about usual "
            "(0% of answers vs 0%)" in C.pull_line(days, last))
    assert not {"faulted", "approved"} & set(C.day_pulls(days).get(last, {}))


def test_the_days_line_says_what_each_number_did_and_never_that_less_pulls():
    # review r3: "pulls down" was said of days that could not earn a step. catches: a number BELOW its usual
    # shown as pulling the dial — it only lets a dial come back; shares shown to one decimal (1 of 16 is "0.1")
    norm = [_day(i, msgs=8, up=2, corrections=1) for i in range(C.BASE_DAYS)]
    quiet = _day(C.BASE_DAYS, msgs=8)
    line = C.pull_line(norm + [quiet], quiet["date"])
    assert ("directness: corrected or thumbed down lower (0% of answers vs 12%); thumbed up lower (0% of answers "
            "vs 25%)") in line
    assert "pulls" not in line.split("directness:")[1] and "thin day" not in line.split("directness:")[1]
    liked = _day(C.BASE_DAYS, msgs=4, up=3, corrections=1)
    line = C.pull_line(norm + [liked], liked["date"])
    assert ("directness: corrected or thumbed down higher (25% of answers vs 12%), pulls down; thumbed up higher "
            "(75% of answers vs 25%), pulls up (a thin day: counts 0.7)") in line
    one = _day(C.BASE_DAYS, msgs=16, corrections=1)
    assert "corrected or thumbed down lower (6% of answers vs 12%)" in C.pull_line(norm + [one], one["date"])
    # no norm yet: said, with no thin-day note (there is no shift for it to explain); and no answers at all
    few = [_day(i, msgs=4, up=2) for i in range(3)]
    line = C.pull_line(few, few[-1]["date"])
    assert line.endswith("directness: corrected or thumbed down 0% of answers, not enough days yet to compare "
                         "(needs 5); thumbed up 50% of answers, not enough days yet to compare (needs 5)")
    assert "directness no signal today" in C.pull_line(few + [_day(3, msgs=0, clean=0)], _day(3)["date"])
    # a day with thumbs and no answer counted is read for the thumbs only, and shows that one
    norm = [_day(i, msgs=8) for i in range(C.BASE_DAYS)]
    thin = _day(C.BASE_DAYS, msgs=0, clean=0, up=1)
    line = C.pull_line(norm + [thin], thin["date"])
    assert line.endswith("directness: thumbed up higher (33% of answers vs 0%), pulls up (a thin day: counts 0.5)")
    # the thin-day note is said when ANY number shown counted for less (review r5: two answers, one correction
    # and six thumbs up — the faults counted for half and nothing said so)
    mixed = _day(C.BASE_DAYS, msgs=2, clean=2, up=6, corrections=1)
    line = C.pull_line(norm + [mixed], mixed["date"])
    assert line.endswith("thumbed up higher (100% of answers vs 0%), pulls up (a thin day: counts 0.5)")
    # … and the shift itself is weighed by that number's own answers (1/3 over the floor, counted 3/6)
    z = C.day_shifts(norm + [mixed])[mixed["date"]]
    assert z["faulted"] == pytest.approx((1 / 3) / FAULT_FLOOR * 0.5) and z["approved"] == C.SHIFT_CLAMP


# ── more of a kind moves it; a steady owner does not ────────────────────────

def test_a_steady_owner_never_moves_the_dial():
    # catches: a dial that walks on nothing new — never judged, and judged now and then at a steady rate
    quiet = [_day(i, msgs=4 + i % 5) for i in range(90)]
    assert _walk(quiet) == (0, [])
    now_and_then = [_day(i, msgs=6, corrections=1 if i % 9 == 4 else 0) for i in range(90)]
    assert _walk(now_and_then) == (0, [])
    every_third = [_day(i, msgs=6, corrections=1 if i % 3 == 0 else 0) for i in range(120)]
    assert _walk(every_third) == (0, [])
    every_other = [_day(i, msgs=8, corrections=1 if i % 2 else 0, up=2 if i % 3 else 0) for i in range(120)]
    assert _walk(every_other) == (0, [])
    habit = [_day(i, msgs=8, up=3 + (i * 7) % 3, down=1 if i % 4 == 0 else 0) for i in range(90)]
    assert _walk(habit) == (0, [])


def test_one_corrected_day_never_moves_it_and_a_run_of_them_does():
    base = [_day(i, msgs=6) for i in range(C.BASE_DAYS)]
    one = base + [_day(C.BASE_DAYS, msgs=6, corrections=3)] + [_day(C.BASE_DAYS + 1 + i, msgs=6) for i in range(10)]
    assert _walk(one) == (0, [])
    # two corrected days, each at the clamp, among the window's fourteen: 2 × 2.5 / √14 = 1.34 — under SHIFT_OUT
    # (a step away from 0 is earned)
    two = base + [_day(C.BASE_DAYS + i, msgs=6, corrections=2) for i in range(2)]
    assert _walk(two) == (0, [])
    # four: one step, on the third corrected day (3 × 2.5 / √14 = 2.004) — never before
    at, moves = _walk(base + [_day(C.BASE_DAYS + i, msgs=6, corrections=2) for i in range(4)])
    assert at == -1 and moves == [(C.BASE_DAYS + 2, 0, -1)]
    # a thumbs down is a fault as a correction is
    at, moves = _walk(base + [_day(C.BASE_DAYS + i, msgs=6, down=2) for i in range(4)])
    assert at == -1 and moves == [(C.BASE_DAYS + 2, 0, -1)]


def test_thumbs_up_pull_it_up():
    base = [_day(i, msgs=6) for i in range(C.BASE_DAYS)]
    liked = [_day(C.BASE_DAYS + i, msgs=6, up=4) for i in range(4)]
    at, moves = _walk(base + liked)
    assert at == 1 and moves == [(C.BASE_DAYS + 2, 0, 1)]              # 0.67 / 0.2, at the clamp: the third day
    # three of six a day is 2.5, 2.4, 2.3 … of a spread (each day raises the usual): the fourth day
    assert _walk(base + [_day(C.BASE_DAYS + i, msgs=6, up=3) for i in range(4)])[1] == [(C.BASE_DAYS + 3, 0, 1)]


def test_a_moves_reason_says_which_kind_of_judgment_and_how_much():
    days = [_day(i, msgs=6) for i in range(C.BASE_DAYS)] + [_day(C.BASE_DAYS + i, msgs=6, corrections=2)
                                                           for i in range(4)]
    (mv,) = C.propose(days, _state(), [], days[-1]["date"])
    assert (mv["dial"], mv["from"], mv["to"]) == ("directness", 0, -1)
    assert mv["why"] == ("14 days read: more of its answers corrected or thumbed down than its usual (2.7 of a "
                         "day's spread; 4 days clearly more, 0 clearly fewer), in " + C.SIGNAL_WORDS["directness"])
    assert mv["days_down"] == [d["date"] for d in days[-4:]] and mv["days_up"] == []
    assert mv["shift"] == pytest.approx(-2.66) and mv["days_read"] == 14
    up = [_day(i, msgs=6) for i in range(C.BASE_DAYS)] + [_day(C.BASE_DAYS + i, msgs=6, up=4) for i in range(3)]
    (mv,) = C.propose(up, _state(), [], up[-1]["date"])
    assert "more of its answers thumbed up than its usual (2.0 of a day's spread; 3 days clearly more" in mv["why"]
    assert mv["days_up"] == [d["date"] for d in up[-3:]] and mv["days_down"] == [] and mv["shift"] == pytest.approx(2.0, abs=0.006)


def test_a_step_needs_two_days_clearly_above_the_usual(monkeypatch):
    # catches: the two-clear-days bar dropped. One day at the clamp and twelve a little over the usual:
    # (2.5 + 12 × 0.4) / √13 = 2.02, past SHIFT_OUT — and still one clear day only
    days = [{"date": (START_DAY + datetime.timedelta(days=i)).isoformat()} for i in range(13)]
    for name, to in (("faulted", -1), ("approved", 1)):
        shifts = {d["date"]: {name: 0.4} for d in days}
        shifts[days[6]["date"]] = {name: 2.5}
        monkeypatch.setattr(C, "day_shifts", lambda _d, _s=shifts, **_k: _s)
        monkeypatch.setattr(C, "day_pulls", lambda _d, **_k: {days[6]["date"]: {name: 1}})
        assert C.propose(days, _state(), [], days[-1]["date"]) == []
        monkeypatch.setattr(C, "day_pulls", lambda _d, **_k: {days[6]["date"]: {name: 1}, days[7]["date"]: {name: 1}})
        (mv,) = C.propose(days, _state(), [], days[-1]["date"])
        assert (mv["from"], mv["to"]) == (0, to)
        # … and days clearly BELOW the usual are not clear days for it
        monkeypatch.setattr(C, "day_pulls", lambda _d, **_k: {days[6]["date"]: {name: 1}, days[7]["date"]: {name: -1}})
        assert C.propose(days, _state(), [], days[-1]["date"]) == []


def test_a_step_needs_three_days_read_and_stops_at_the_limit(monkeypatch):
    days = [{"date": (START_DAY + datetime.timedelta(days=i)).isoformat()} for i in range(3)]
    full = {d["date"]: {"faulted": 2.5} for d in days}
    pulls = {d["date"]: {"faulted": 1} for d in days}
    monkeypatch.setattr(C, "day_pulls", lambda _d, **_k: pulls)
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: {k: v for k, v in list(full.items())[:2]})
    assert C.propose(days, _state(), [], days[-1]["date"]) == []                       # two days read
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: full)
    assert [(m["from"], m["to"]) for m in C.propose(days, _state(), [], days[-1]["date"])] == [(0, -1)]
    assert [(m["from"], m["to"]) for m in C.propose(days, _state(-1), [], days[-1]["date"])] == [(-1, -2)]
    assert C.propose(days, _state(-2), [], days[-1]["date"]) == []                     # the limit
    # a number that is not one is no reading
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: {**full, days[0]["date"]: {"faulted": float("nan")}})
    assert C.propose(days, _state(), [], days[-1]["date"]) == []
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: {**full, days[0]["date"]: {"faulted": "x"}})
    assert C.propose(days, _state(), [], days[-1]["date"]) == []
    # a pinned dial does not move
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: full)
    assert C.propose(days, {**_state(), "pins": ["warmth", "humour", "directness"]}, [], days[-1]["date"]) == []


def test_toward_zero_needs_less_than_away_from_it(monkeypatch):
    # catches: one bar for both; the lower bar applied by the dial's sign and not by the step's direction
    days = [{"date": (START_DAY + datetime.timedelta(days=i)).isoformat()} for i in range(4)]
    for name, way in C.DIRECT_WAYS.items():
        # 4 × 0.9 / √4 = 1.8: past SHIFT_IN (1.5), short of SHIFT_OUT (2.0)
        monkeypatch.setattr(C, "day_shifts", lambda _d, _n=name, **_k: {d["date"]: {_n: 0.9} for d in days})
        monkeypatch.setattr(C, "day_pulls", lambda _d, _n=name, **_k: {d["date"]: {_n: 1} for d in days})
        assert C.propose(days, _state(0), [], days[-1]["date"]) == []
        assert C.propose(days, _state(way), [], days[-1]["date"]) == []               # further out: the higher bar
        (mv,) = C.propose(days, _state(-way), [], days[-1]["date"])                    # back toward 0: the lower
        assert (mv["from"], mv["to"]) == (-way, 0)


def test_more_of_both_kinds_at_once_moves_nothing():
    # an owner who starts judging more, both ways: each number is counted less what the other rose by.
    # catches: one of them winning by order, or by a hair
    base = [_day(i, msgs=6) for i in range(C.BASE_DAYS)]
    both = base + [_day(C.BASE_DAYS + i, msgs=6, up=4, corrections=2) for i in range(5)]
    for start in (0, 1, -1):
        assert _walk(both, start=start, rows=_owner(start)) == (start, [])
    # each alone does move it (the same days, one kind taken out)
    assert _walk(base + [_day(C.BASE_DAYS + i, msgs=6, up=4) for i in range(5)])[0] == 1
    assert _walk(base + [_day(C.BASE_DAYS + i, msgs=6, corrections=2) for i in range(5)])[0] <= -1


def test_a_rise_in_the_other_kind_is_taken_off_and_a_fall_in_it_adds_nothing(monkeypatch):
    days = [{"date": (START_DAY + datetime.timedelta(days=i)).isoformat()} for i in range(4)]
    for name, way in C.DIRECT_WAYS.items():
        other = "approved" if name == "faulted" else "faulted"
        monkeypatch.setattr(C, "day_pulls", lambda _d, _n=name, **_k: {d["date"]: {_n: 1} for d in days})

        def shifts(mine, theirs, _n=name, _o=other):
            return lambda _d, **_k: {d["date"]: {_n: mine, _o: theirs} for d in days}
        monkeypatch.setattr(C, "day_shifts", shifts(1.2, 0.0))                       # 2.4: past SHIFT_OUT
        (mv,) = C.propose(days, _state(), [], days[-1]["date"])
        assert mv["to"] == way and mv["shift"] == pytest.approx(way * 2.4)
        monkeypatch.setattr(C, "day_shifts", shifts(1.2, 0.3))                       # 2.4 − 0.6 = 1.8: short of it
        assert C.propose(days, _state(), [], days[-1]["date"]) == []
        (mv,) = C.propose(days, _state(-way), [], days[-1]["date"])                  # … and past SHIFT_IN
        assert mv["to"] == 0 and mv["shift"] == pytest.approx(way * 1.8) and "(1.8 of a day's spread" in mv["why"]
        monkeypatch.setattr(C, "day_shifts", shifts(0.9, -2.5))                      # 1.8, the other far BELOW usual
        assert C.propose(days, _state(), [], days[-1]["date"]) == []
        monkeypatch.setattr(C, "day_shifts", shifts(1.2, -2.5))                      # … which takes nothing off either
        assert C.propose(days, _state(), [], days[-1]["date"])[0]["shift"] == pytest.approx(way * 2.4)


# ── less of one kind is never more of the other (reviews r1, r2, r3: MAJOR each) ──

def test_thumbs_that_stop_never_make_it_diplomatic():
    # r1: two thumbs in eight answers a day, then none — 0 → −1 on the seventh quiet day, with no way back
    days = [_day(i, msgs=8, up=2) for i in range(C.BASE_DAYS)] + [_day(C.BASE_DAYS + i, msgs=8) for i in range(30)]
    assert _walk(days) == (0, [])
    assert _walk(days, start=-1, rows=OWNER_SET) == (-1, [])
    # the quiet days DO read under the thumbed norm …
    first = days[C.BASE_DAYS]["date"]
    assert C.day_shifts(days)[first]["approved"] == pytest.approx(-0.25 / UP_FLOOR) and C.day_shifts(days)[first]["faulted"] == 0.0
    # … which is what lets a dial the thumbs had moved to +1 come back to 0, and stop there
    at, moves = _walk(days, start=1)
    assert at == 0 and moves == [(C.BASE_DAYS + 4, 1, 0)]              # 5 × about −1.1 / √14 passes SHIFT_IN


def test_fewer_thumbs_up_never_make_it_diplomatic():
    # r2: four thumbs up in eight answers for a month, then one in eight every day — never a complaint — and the
    # dial went 0 → −1 → −2 within a week
    days = [_day(i, msgs=8, up=4) for i in range(30)] + [_day(30 + i, msgs=8, up=1) for i in range(30)]
    assert _walk(days) == (0, [])
    at, moves = _walk(days, start=1)                     # what the thumbs had earned comes back to 0, and stops
    assert at == 0 and [m[1:] for m in moves] == [(1, 0)]
    at, moves = _walk(days, start=2)
    assert at == 0 and [m[1:] for m in moves] == [(2, 1), (1, 0)]


def test_fewer_thumbs_up_beside_steady_thumbs_down_never_make_it_diplomatic():
    # r3, the case the net number could not pass: four up and one down in eight answers for a month, then one up
    # and one down — not one complaint more than before — and the dial went 0 → −1 → −2. catches: any reading in
    # which approval is taken off the faults
    days = ([_day(i, msgs=8, up=4, down=1) for i in range(30)]
            + [_day(30 + i, msgs=8, up=1, down=1) for i in range(40)])
    assert _walk(days) == (0, [])
    assert _walk(days, start=-1, rows=OWNER_SET) == (-1, [])           # nor does it hold or deepen a diplomatic dial
    # with the thumbs down mixed among corrections too
    days = ([_day(i, msgs=8, up=4, down=i % 2, corrections=(i + 1) % 2) for i in range(30)]
            + [_day(30 + i, msgs=8, up=0, down=i % 2, corrections=(i + 1) % 2) for i in range(40)])
    assert _walk(days) == (0, [])


def test_fewer_corrections_never_make_it_blunt():
    # r2, the mirror: two corrections in six answers for a month, then one in six every day — still corrected
    # daily — and the dial went 0 → +1 → +2
    days = [_day(i, msgs=6, corrections=2) for i in range(30)] + [_day(30 + i, msgs=6, corrections=1) for i in range(30)]
    assert _walk(days) == (0, [])
    at, moves = _walk(days, start=-1)
    assert at == 0 and [m[1:] for m in moves] == [(-1, 0)]
    # r3, beside steady thumbs up: corrections thin out, the thumbs stay — nothing above 0
    days = ([_day(i, msgs=8, up=2, corrections=3) for i in range(30)]
            + [_day(30 + i, msgs=8, up=2, corrections=0) for i in range(40)])
    assert _walk(days) == (0, [])
    assert _walk(days, start=1, rows=_owner(1)) == (1, [])


def test_clean_days_after_corrections_bring_it_back_to_zero_and_not_past_it():
    # catches: the one-way dial (corrections its only signal, nothing that could bring it back), and "corrected
    # less than it used to be" carrying it on to blunt (r1)
    base = [_day(i, msgs=6) for i in range(C.BASE_DAYS)]
    bad = [_day(C.BASE_DAYS + i, msgs=6, corrections=2) for i in range(12)]
    clean = [_day(C.BASE_DAYS + 12 + i, msgs=6) for i in range(60)]
    at, moves = _walk(base + bad + clean)
    assert min(m[2] for m in moves) <= -1 and at == 0, moves
    assert all(m[2] <= 0 for m in moves), moves
    assert all(m[2] < m[1] for m in moves if m[0] < C.BASE_DAYS + 12), moves          # down during the stretch
    assert all(m[2] > m[1] for m in moves if m[0] >= C.BASE_DAYS + 12), moves         # … and only back after it
    # without the clean days it stays where the stretch left it
    assert _walk(base + bad)[0] < 0


# ── back to 0 when what moved it is gone (review r3, MAJOR) ──────────────────

def _quiet_after(n, **kw):
    """A norm of quiet days, the dial's last change on the last of them, then ``n`` more quiet days."""
    days = [_day(i, msgs=8) for i in range(C.BASE_DAYS)] + [_day(C.BASE_DAYS + i, msgs=8, **kw) for i in range(n)]
    return days, {"directness": days[C.BASE_DAYS - 1]["date"]}


def test_three_weeks_without_a_fault_bring_a_diplomatic_dial_one_step_back():
    # r3: after 5 % of answers corrected, "fewer than usual" is too small to read — the dial came back to 0 in 79
    # of 242 simulated runs. catches: no way back at a low rate
    assert C.DIRECT_FADE_DAYS == 21
    days, changed = _quiet_after(C.DIRECT_FADE_DAYS)
    assert C.propose(days[:-1], _state(-1, changed), RULE_MOVED, days[-2]["date"]) == []      # twenty days: not yet
    (mv,) = C.propose(days, _state(-1, changed), RULE_MOVED, days[-1]["date"])
    assert (mv["from"], mv["to"], mv["shift"], mv["days_read"]) == (-1, 0, 0.0, 21)
    assert mv["why"].startswith("none of its answers was corrected or thumbed down in the last 21 days with answers "
                                "— what moved it there is gone")
    (mv,) = C.propose(days, _state(-2, changed), RULE_MOVED, days[-1]["date"])
    assert (mv["from"], mv["to"]) == (-2, -1)                                                 # one step at a time
    # at 0 there is nothing to bring back, and a blunt dial is not held by faults
    assert C.propose(days, _state(0, changed), RULE_MOVED, days[-1]["date"]) == []
    up_rows = [{**RULE_MOVED[0], "to": 1}]
    (mv,) = C.propose(days, _state(1, changed), up_rows, days[-1]["date"])
    assert (mv["from"], mv["to"]) == (1, 0) and "none of its answers was thumbed up in the last 21 days" in mv["why"]


@pytest.mark.parametrize("kind", ["corrections", "down"])
def test_one_fault_in_the_three_weeks_keeps_it(kind):
    for at in (0, 10, C.DIRECT_FADE_DAYS - 1):
        days, changed = _quiet_after(C.DIRECT_FADE_DAYS)
        days[C.BASE_DAYS + at][{"corrections": "corrections", "down": "thumbs_down"}[kind]] = 1
        assert C.propose(days, _state(-1, changed), RULE_MOVED, days[-1]["date"]) == [], at
    # a thumbs up is not a fault: it does not keep a diplomatic dial (and a fault does not keep a blunt one)
    days, changed = _quiet_after(C.DIRECT_FADE_DAYS)
    days[C.BASE_DAYS + 20]["thumbs_up"] = 1
    assert [(m["from"], m["to"]) for m in C.propose(days, _state(-1, changed), RULE_MOVED, days[-1]["date"])] == [(-1, 0)]
    days, changed = _quiet_after(C.DIRECT_FADE_DAYS)
    days[C.BASE_DAYS + 20]["corrections"] = 1
    up_rows = [{**RULE_MOVED[0], "to": 1}]
    assert [(m["from"], m["to"]) for m in C.propose(days, _state(1, changed), up_rows, days[-1]["date"])] == [(1, 0)]
    days[C.BASE_DAYS + 3]["thumbs_up"] = 1
    assert C.propose(days, _state(1, changed), up_rows, days[-1]["date"]) == []


def test_the_three_weeks_are_days_with_answers_after_the_dials_last_change():
    # catches: days nobody asked anything counted as quiet ones; days before the change counted
    days, changed = _quiet_after(C.DIRECT_FADE_DAYS)
    days[C.BASE_DAYS + 5] = _day(C.BASE_DAYS + 5, msgs=0, clean=0)                      # a day without answers
    assert C.propose(days, _state(-1, changed), RULE_MOVED, days[-1]["date"]) == []
    days.append(_day(C.BASE_DAYS + C.DIRECT_FADE_DAYS, msgs=8))
    assert len(C.propose(days, _state(-1, changed), RULE_MOVED, days[-1]["date"])) == 1
    # the clock starts at the change: one day later, one day short
    days, changed = _quiet_after(C.DIRECT_FADE_DAYS)
    later = {"directness": days[C.BASE_DAYS]["date"]}
    assert C.propose(days, _state(-1, later), RULE_MOVED, days[-1]["date"]) == []
    # … read from the log when the state carries no stamp
    rows = [{**RULE_MOVED[0], "at": days[C.BASE_DAYS - 1]["date"] + "T03:00:00Z"}]
    assert len(C.propose(days, _state(-1), rows, days[-1]["date"])) == 1
    rows = [{**RULE_MOVED[0], "at": days[C.BASE_DAYS]["date"] + "T03:00:00Z"}]
    assert C.propose(days, _state(-1), rows, days[-1]["date"]) == []


def test_silence_never_wears_away_a_position_the_owner_set():
    # the owner gives no thumbs for weeks at a time (live: none since 11-17): a dial they set to blunt must not
    # slide back on that. catches: the fade applied to any position
    days, changed = _quiet_after(60)
    last = days[-1]["date"]

    def start(d):
        return {"at": "2026-12-01T10:00:00Z", "kind": C.KIND_START, "dials": {**C.START, "directness": d}}

    def veto(to):
        return {"at": "2026-12-21T09:00:00Z", "kind": C.KIND_VETO, "dial": "directness", "from": to - 1, "to": to}
    for at in (-2, -1, 1, 2):
        for rows in (_owner(at), RULE_MOVED + _owner(at), [veto(at)], RULE_MOVED + [veto(at)], [start(at)],
                     RULE_MOVED + [start(at)], _owner(-at) + _owner(at)):
            assert not C._rule_made(rows, "directness", at)
            assert C.propose(days, _state(at, changed), rows, last) == [], (rows, at)
    # review r4 (MAJOR): the owner set −1, the rule carried it to −2. Silence takes back the rule's step — and
    # stops at the owner's −1 (it went on to 0). catches: "the last row is a move" taken for "the rule made it"
    for sign in (1, -1):
        rows = _owner(sign) + [{**RULE_MOVED[0], "from": sign, "to": 2 * sign}]
        assert C._standing(rows, "directness")[0] == sign
        assert [(m["from"], m["to"]) for m in C.propose(days, _state(2 * sign, changed), rows, last)] == [(2 * sign, sign)]
        assert C.propose(days, _state(sign, changed), rows + [{**RULE_MOVED[0], "from": 2 * sign, "to": sign}], last) == []
        # the owner's +2, taken to +1 by faults: no thumbs up ever moved it — silence does not take it to 0
        rows = _owner(2 * sign) + [{**RULE_MOVED[0], "from": 2 * sign, "to": sign}]
        assert C.propose(days, _state(sign, changed), rows, last) == []
        # … but a step the rule then makes out again from there IS the rule's (review r5: an owner's word of
        # months ago, which the rule had since moved the dial inside of, still passed for the owner's)
        rows = rows + [{**RULE_MOVED[0], "from": sign, "to": 2 * sign}]
        assert C._standing(rows, "directness")[0] == sign
        assert [(m["from"], m["to"]) for m in C.propose(days, _state(2 * sign, changed), rows, last)] == [(2 * sign, sign)]
        # the owner's −1; the rule carried it to 0, and later out to −1 again: that −1 is the rule's
        rows = _owner(sign) + [{**RULE_MOVED[0], "from": sign, "to": 0}, {**RULE_MOVED[0], "from": 0, "to": sign}]
        assert C._standing(rows, "directness")[0] == 0
        assert len(C.propose(days, _state(sign, changed), rows, last)) == 1
        # the owner's setting on the OTHER side holds nothing on this one
        rows = _owner(-sign) + [{**RULE_MOVED[0], "from": -sign, "to": 0}, {**RULE_MOVED[0], "from": 0, "to": sign}]
        assert len(C.propose(days, _state(sign, changed), rows, last)) == 1
        rows = _owner(-sign) + [{**RULE_MOVED[0], "from": -sign, "to": sign}]            # (a damaged row: two steps)
        assert C._standing(rows, "directness")[0] == 0
    # a position the rule made is worn away whatever else is in the log around it
    other = {"at": "2026-12-22T09:00:00Z", "kind": C.KIND_OWNER, "dial": "humour", "from": 0, "to": 1}
    pin = {"at": "2026-12-22T09:00:00Z", "kind": C.KIND_UNPIN, "dial": "directness"}
    replay = {"at": "2026-12-23T09:00:00Z", "kind": C.KIND_REPLAY, "rule": C.RULE_VERSION}
    for rows in ([], RULE_MOVED, _owner(0) + RULE_MOVED, [start(0)] + RULE_MOVED, _owner(-1) + _owner(0) + RULE_MOVED,
                 RULE_MOVED + [other, pin, replay, "junk"]):
        assert C._rule_made(rows, "directness", -1)
        assert len(C.propose(days, _state(-1, changed), rows, last)) == 1, rows
    # where the owner's word stands: the last word of theirs on THAT dial; the start's when there is none
    def left(rows, dial="directness"):
        return C._standing(rows, dial)[0]
    assert left(None) == C.START["directness"] == 0 and left([], "humour") == C.START["humour"] == 1
    assert left(_owner(-2) + _owner(1)) == 1
    assert left(_owner(-2) + [other]) == -2 and left(_owner(-2) + [other], "humour") == 1
    assert left([start(2)] + RULE_MOVED) == 0 and left([start(-2)] + RULE_MOVED) == -1      # the rule moved inside it
    assert left(_owner(1) + [start(-1)]) == -1
    assert left([{"kind": C.KIND_START}]) == 0                                              # a start row without dials
    assert left(_owner(-2) + [{**RULE_MOVED[0], "dial": "humour", "from": 1, "to": 0}]) == -2  # another dial's move
    assert not C._rule_made([], "directness", 0)


# ── … and back when it is no more frequent than before the step (review r5, MAJOR) ──

def test_a_step_out_keeps_the_usual_it_was_measured_against():
    # catches: no usual in the row; the usual of a day inside the stretch that made the step
    base = [_day(i, msgs=4, corrections=1 if i % 7 == 3 else 0) for i in range(60)]
    burst = [_day(60 + i, msgs=4, corrections=2) for i in range(5)]
    days = base + burst
    state = _state()
    mv = next(m[0] for m in (C.propose(days[:i + 1], state, [], days[i]["date"]) for i in range(60, 65)) if m)
    assert (mv["from"], mv["to"]) == (0, -1)
    # the first day the step read: fourteen recorded days back from the day it was made; its usual is the three
    # corrected days of the twenty-one before it, a quarter of the answers each
    made = days.index(next(d for d in days if d["date"] == mv["days_down"][-1]))
    first = days[made - C.EVIDENCE_DAYS + 1]["date"]
    assert mv["usual"] == pytest.approx(C.day_usuals(days)[first]["faulted"], abs=1e-6) == pytest.approx(3 * 0.25 / 21, abs=1e-6)
    assert C._standing([{"kind": C.KIND_MOVE, "dial": "directness", **mv}], "directness") == (0, {-1: mv["usual"]})
    # a step toward 0 carries none
    up = [_day(i, msgs=6) for i in range(C.BASE_DAYS)] + [_day(C.BASE_DAYS + i, msgs=6, up=4) for i in range(3)]
    (back,) = C.propose(up, _state(-1), _owner(-1), up[-1]["date"])
    assert back["to"] == 0 and "usual" not in back
    (out,) = C.propose(up, _state(0), [], up[-1]["date"])
    assert out["to"] == 1 and out["usual"] == 0.0


def test_one_bad_week_on_top_of_a_steady_low_rate_comes_back():
    # the reviewer's case: four answers a day, one corrected every seventh day; five days with two corrected
    # each; then the same once a week for 300 days. The dial went to −1 and was still there on day 365: never
    # three weeks with not one correction, and "fewer than usual" only while the bad week was still in the usual.
    # catches: the way back asking for NO judgment of the kind
    def week(i):
        return 1 if i % 7 == 3 else 0
    days = ([_day(i, msgs=4, corrections=week(i)) for i in range(60)]
            + [_day(60 + i, msgs=4, corrections=2) for i in range(5)]
            + [_day(65 + i, msgs=4, corrections=week(65 + i)) for i in range(120)])
    at, moves = _walk(days)
    assert at == 0 and [m[1:] for m in moves] == [(0, -1), (-1, 0)]
    assert moves[1][0] - moves[0][0] <= C.DIRECT_FADE_DAYS + 7
    # … and it stays while the corrections stay MORE frequent than before the step: once a week became every
    # other day, for good
    more = ([_day(i, msgs=4, corrections=week(i)) for i in range(60)]
            + [_day(60 + i, msgs=4, corrections=2) for i in range(5)]
            + [_day(65 + i, msgs=4, corrections=i % 2) for i in range(120)])
    at, moves = _walk(more)
    assert at < 0 and all(m[2] < 0 for m in moves), moves


def test_the_way_back_compares_three_weeks_with_the_usual_before_the_step():
    days, changed = _quiet_after(C.DIRECT_FADE_DAYS)
    last = days[-1]["date"]

    def rows(usual, to=-1):
        return [{**RULE_MOVED[0], "to": to, "usual": usual}]
    # two corrections in the 21 days × 8 answers: a mean share of 2 × (1/8) / 21 = 1.19 %
    days[C.BASE_DAYS + 4]["corrections"] = 1
    days[C.BASE_DAYS + 15]["thumbs_down"] = 1
    now = 2 * (1 / 8) / 21
    assert C.propose(days, _state(-1, changed), RULE_MOVED, last) == []                    # no usual on record: none allowed
    assert C.propose(days, _state(-1, changed), rows(now - 0.001), last) == []            # more than before: held
    for usual in (now, now + 0.001, 0.5):
        (mv,) = C.propose(days, _state(-1, changed), rows(usual), last)
        assert (mv["from"], mv["to"], mv["shift"], mv["days_read"]) == (-1, 0, 0.0, 21)
    (mv,) = C.propose(days, _state(-1, changed), rows(0.02), last)
    assert mv["why"] == ("over the last 21 days with answers 1% of its answers were corrected or thumbed down, no "
                         "more than before it moved there (2%) — what moved it there is gone")
    # the usual is the one of the step that made THIS position, and the owner's word wipes it
    two = [{**RULE_MOVED[0], "to": -1, "usual": 0.0}, {**RULE_MOVED[0], "from": -1, "to": -2, "usual": 0.5}]
    assert [(m["from"], m["to"]) for m in C.propose(days, _state(-2, changed), two, last)] == [(-2, -1)]
    assert C.propose(days, _state(-1, changed), two + [{**RULE_MOVED[0], "from": -2, "to": -1}], last) == []
    assert C.propose(days, _state(-1, changed), rows(0.5) + _owner(-1), last) == []
    assert C._standing(rows(0.5) + _owner(0) + RULE_MOVED, "directness") == (0, {-1: 0.0})
    # a usual that is not a share is none; thumbs up are compared with THEIR usual
    for junk in ("x", float("nan"), -1, 7, None, True):
        assert C._standing(rows(junk), "directness")[1] == {-1: 0.0}
    assert C._standing(rows(10 ** 400), "directness")[1] == {-1: 0.0}          # r6: this stopped the daily rule
    for d in days:
        d["corrections"] = d["thumbs_down"] = 0
    days[C.BASE_DAYS + 4]["thumbs_up"] = 1
    assert C.propose(days, _state(1, changed), rows(0.0, to=1), last) == []
    assert len(C.propose(days, _state(1, changed), rows(0.01, to=1), last)) == 1
    assert len(C.propose(days, _state(-1, changed), rows(0.0), last)) == 1                # a thumbs up is no fault


def test_a_step_that_compared_with_a_usual_says_so_and_the_quiet_one_does_not(monkeypatch):
    # catches: the reason of the quiet way back ending "in how its answers were judged (… against its own usual)"
    # though nothing was compared; the falling one losing it; a fall's days read taken from its clear days
    days, changed = _quiet_after(C.DIRECT_FADE_DAYS)
    (mv,) = C.propose(days, _state(-1, changed), RULE_MOVED, days[-1]["date"])
    assert mv["why"].endswith("what moved it there is gone") and C.SIGNAL_WORDS["directness"] not in mv["why"]
    four = [{"date": (START_DAY + datetime.timedelta(days=i)).isoformat()} for i in range(4)]
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: {d["date"]: {"faulted": -0.8} for d in four})
    monkeypatch.setattr(C, "day_pulls", lambda _d, **_k: {d["date"]: {"faulted": -1} for d in four[:2]})
    (mv,) = C.propose(four, _state(-1), [], four[-1]["date"])
    assert mv["why"].endswith("what holds it there is fading, in " + C.SIGNAL_WORDS["directness"])
    assert mv["days_read"] == 4 and mv["why"].startswith("4 days read: fewer") and "2 days clearly fewer" in mv["why"]


def test_the_bars_are_reached_at_the_number_itself(monkeypatch):
    # catches: "at 1.5 / at 2.0" turned into "past" them
    four = [{"date": (START_DAY + datetime.timedelta(days=i)).isoformat()} for i in range(4)]
    dates = [d["date"] for d in four]
    monkeypatch.setattr(C, "day_pulls", lambda _d, **_k: {x: {"faulted": 1} for x in dates})
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: {x: {"faulted": 1.0} for x in dates})          # exactly 2.0
    assert [(m["from"], m["to"]) for m in C.propose(four, _state(0), [], dates[-1])] == [(0, -1)]
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: {x: {"faulted": 0.75} for x in dates})         # exactly 1.5
    assert [(m["from"], m["to"]) for m in C.propose(four, _state(1), [], dates[-1])] == [(1, 0)]
    monkeypatch.setattr(C, "day_pulls", lambda _d, **_k: {x: {"faulted": -1} for x in dates})
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: {x: {"faulted": -0.75} for x in dates})        # exactly −1.5
    assert [(m["from"], m["to"]) for m in C.propose(four, _state(-1), [], dates[-1])] == [(-1, 0)]


def test_the_view_tells_the_owner_how_it_comes_back_and_what_holds_a_set_dial(tmp_path):
    # review r5 (MAJOR): the view said a dial the owner set "moves on the same evidence unless you pin it" —
    # the quiet way back does not touch it, and an owner told otherwise pins a dial that needs no pin
    v = C.view(tmp_path)
    assert "or when three weeks pass with no more of it than before the step" in v
    assert ("A dial you set yourself still moves when the days read clearly different from usual, unless you pin "
            "it; directness comes back from where you set it only on more of the opposite judgment.") in v


def test_the_silent_way_back_counts_every_day_with_an_answer():
    # review r4: an owner of short days (two answers, nothing judged) had no "days with answers" at all, and a
    # position the rule made never came back. catches: only days of three answers counted
    base = [_day(i, msgs=8) for i in range(C.BASE_DAYS)]
    changed = {"directness": base[-1]["date"]}
    for kw in ({"msgs": 2, "clean": 0}, {"msgs": 0, "clean": 1}, {"msgs": 0, "clean": 0, "trouble": 1},
               {"msgs": 0, "clean": 0, "up": 1}):
        days = base + [_day(C.BASE_DAYS + i, **kw) for i in range(C.DIRECT_FADE_DAYS)]
        assert C.propose(days[:-1], _state(-1, changed), RULE_MOVED, days[-2]["date"]) == [], kw
        assert [(m["from"], m["to"]) for m in C.propose(days, _state(-1, changed), RULE_MOVED, days[-1]["date"])] == [(-1, 0)], kw
    assert not C._answered({"own": "x"}) and not C._answered(_day(0, msgs=0, clean=0)) and not C._answered("x")


def test_the_silent_way_back_runs_through_the_daily_rule_and_through_a_replay(tmp_path):
    # review r4 (MAJOR, a gap): every test of it called ``propose`` with rows built by hand; the daily rule and
    # the replay could both hand it an empty log and nothing failed. catches: the log not passed on
    base = [_day(i, msgs=6) for i in range(C.BASE_DAYS)]
    bad = [_day(C.BASE_DAYS + i, msgs=6, corrections=2) for i in range(3)]
    quiet = [_day(C.BASE_DAYS + 3 + i, msgs=6) for i in range(60)]
    days = base + bad + quiet
    t0 = datetime.datetime(2027, 1, 2, 10, tzinfo=UTC)
    C.set_dial(tmp_path, "directness", 0, now=t0)                       # (the start is 0 already: no row)
    for i in range(len(days)):
        C.daily(tmp_path, days[:i + 1], now=t0 + datetime.timedelta(days=i))
    # the rule took it to −1 on the third corrected day, and the three quiet weeks after brought it back: the
    # quiet days are never CLEARLY under the usual those three days left, so it is not "fewer than usual"
    moves = [r for r in C.log_rows(tmp_path) if r["kind"] == C.KIND_MOVE and r["dial"] == "directness"]
    assert [(m["from"], m["to"], m["by"]) for m in moves] == [(0, -1, "faulted"), (-1, 0, "faulted")]
    assert (moves[0]["through"], moves[1]["through"]) == (days[C.BASE_DAYS + 2]["date"], days[C.BASE_DAYS + 2 + 21]["date"])
    assert "what moved it there is gone" in moves[1]["why"] and moves[1]["days_read"] == C.DIRECT_FADE_DAYS
    assert C.load(tmp_path)["dials"]["directness"] == 0
    step = (datetime.date.fromisoformat(moves[1]["at"][:10]) - datetime.date.fromisoformat(moves[0]["at"][:10])).days
    assert step == C.DIRECT_FADE_DAYS
    # the same days with the owner's word on the dial after the rule's move: the dial is where the OWNER left it,
    # and it stays — which only the log can say
    home2 = tmp_path / "second"
    home2.mkdir()
    for i in range(len(days)):
        now = t0 + datetime.timedelta(days=i)
        C.daily(home2, days[:i + 1], now=now)
        if i == C.BASE_DAYS + 10:
            assert C.load(home2)["dials"]["directness"] == -1
            C.set_dial(home2, "directness", -2, now=now)
            C.set_dial(home2, "directness", -1, now=now)
    assert C.load(home2)["dials"]["directness"] == -1
    assert [r["kind"] for r in C.log_rows(home2) if r.get("dial") == "directness"] == [C.KIND_MOVE, C.KIND_OWNER, C.KIND_OWNER]
    # … and the replay of that log reads it too: the same path, no silent step
    out, end = C.replay_path(C.log_rows(home2), days, days[-1]["date"])
    assert end["dials"]["directness"] == -1
    assert [(r["from"], r["to"]) for r in out if r.get("kind") == C.KIND_MOVE and r.get("dial") == "directness"] == [(0, -1)]


@pytest.mark.parametrize("kind,held", [("corrections", -1), ("up", 1)])
def test_a_low_rate_that_stops_comes_back_to_zero(kind, held):
    # the whole path, as the daily rule walks it: one answer in ten judged every seventh day holds the dial where
    # the rule had put it — nothing rises, nothing falls clearly — for as long as it goes on; when it stops, the
    # dial is back at 0 three weeks of answered days after the last one
    rows = [{**RULE_MOVED[0], "to": held}]
    low = [_day(i, msgs=10, **{kind: 1 if i % 7 == 3 else 0}) for i in range(63)]
    assert _walk(low, start=held, rows=rows) == (held, [])
    silent = [_day(63 + i, msgs=10) for i in range(40)]
    last = 59                                                            # the last i % 7 == 3 under 63
    assert _walk(low + silent, start=held, rows=rows) == (0, [(last + C.DIRECT_FADE_DAYS, held, 0)])
    assert _walk(low + silent, start=held, rows=_owner(held)) == (held, [])  # the owner's own setting: held
    # the OTHER kind at that rate does not hold it
    other = "up" if kind == "corrections" else "corrections"
    low = [_day(i, msgs=10, **{other: 1 if i % 7 == 3 else 0}) for i in range(63)]
    assert _walk(low, start=held, rows=rows) == (0, [(C.DIRECT_FADE_DAYS - 1, held, 0)])


def test_the_way_back_by_falling_reads_its_own_number_only(monkeypatch):
    # review r4, three unpinned lines. catches: days clearly ABOVE the usual counted as its clear days; the other
    # number's rise taken off the fall; the reason's counts taken from the other number
    days = [{"date": (START_DAY + datetime.timedelta(days=i)).isoformat()} for i in range(4)]
    dates = [d["date"] for d in days]
    for name, held in (("faulted", -1), ("approved", 1)):
        other = "approved" if name == "faulted" else "faulted"
        monkeypatch.setattr(C, "day_shifts", lambda _d, _n=name, _o=other, **_k: {x: {_n: -0.8, _o: 0.4} for x in dates})
        # one day clearly below and three clearly above: not two clear days of the fall
        monkeypatch.setattr(C, "day_pulls", lambda _d, _n=name, **_k: {dates[0]: {_n: -1}, **{x: {_n: 1} for x in dates[1:]}})
        assert C.propose(days, _state(held), [], dates[-1]) == []
        # two clearly below, one clearly above; the other number a little over its usual on three days
        monkeypatch.setattr(C, "day_pulls", lambda _d, _n=name, _o=other, **_k: {
            dates[0]: {_n: -1, _o: 1}, dates[1]: {_n: -1, _o: 1}, dates[2]: {_n: 1, _o: 1}})
        # review r6 (MAJOR): where the OWNER set the dial, its own kind falling does not take it back either
        assert C.propose(days, _state(held), _owner(held), dates[-1]) == []
        (mv,) = C.propose(days, _state(held), [], dates[-1])               # −1.6: the other's +0.8 takes nothing off
        assert (mv["from"], mv["to"]) == (held, 0) and "(1.6 of a day's spread; 2 days clearly fewer, 1 clearly more)" in mv["why"]
        # a move's story days: the days approval, or faults, were clearly ABOVE the usual — never the days below
        want_up, want_down = (dates[:3], dates[2:3]) if name == "faulted" else (dates[2:3], dates[:3])
        assert (mv["days_up"], mv["days_down"]) == (want_up, want_down)
    # … and in a step by MORE of a kind, the counts are that kind's
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: {x: {"faulted": 1.2, "approved": -0.1} for x in dates})
    monkeypatch.setattr(C, "day_pulls", lambda _d, **_k: {dates[0]: {"faulted": 1, "approved": -1}, dates[1]: {"faulted": 1, "approved": -1},
                                                          dates[2]: {"faulted": -1, "approved": -1}, dates[3]: {"approved": 1}})
    (mv,) = C.propose(days, _state(), [], dates[-1])
    assert "2 days clearly more, 1 clearly fewer)" in mv["why"] and mv["days_down"] == dates[:2] and mv["days_up"] == dates[3:]


def test_a_shift_counts_at_most_the_clamp_whoever_hands_it_over(monkeypatch):
    # catches: the clamp left to ``day_shifts`` alone (a stored or stubbed shift of 9 would carry a step by itself)
    days = [{"date": (START_DAY + datetime.timedelta(days=i)).isoformat()} for i in range(14)]
    dates = [d["date"] for d in days]
    shifts = {x: {"faulted": 0.0} for x in dates}
    shifts[dates[3]] = {"faulted": 9.0}
    shifts[dates[4]] = {"faulted": 0.6}
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: shifts)
    monkeypatch.setattr(C, "day_pulls", lambda _d, **_k: {dates[3]: {"faulted": 1}, dates[4]: {"faulted": 1}})
    assert C.propose(days, _state(), [], dates[-1]) == []               # (2.5 + 0.6) / √14 = 0.83; unclamped 2.57


def test_a_count_that_is_not_a_number_never_stops_the_rule():
    # review r4 (older than this change): a turn count of infinity raised in ``day_signals``, and the daily rule
    # then did nothing for as long as that record was in the file
    bad = _day(5, msgs=6)
    bad["own"] = {"clean_turns": float("inf"), "trouble": float("nan")}
    bad["shades"] = {"proud": float("inf")}
    bad["praise"] = float("inf")
    sig = C.day_signals(bad)
    # §4XN review round 1 (m2): … and it is not read as 0 turns either: the day says nothing about the work or
    # about how the answers were judged (it read "no fault among six answers")
    assert sig["humour"] is None and sig["faulted"] is None and sig["approved"] is None and sig["warmth"] is None
    assert C._day_weight(bad, "humour") in (0.0, 1.0)
    days = [_day(i, msgs=6) for i in range(30)]
    days[5] = bad
    assert C.propose(days, _state(), [], days[-1]["date"]) == [] and C.pull_line(days, days[-1]["date"])


def test_its_own_kind_falling_below_the_usual_brings_it_back(monkeypatch):
    # catches: the way back by "fewer than usual" lost, applied to the other kind, or reaching past 0
    days = [{"date": (START_DAY + datetime.timedelta(days=i)).isoformat()} for i in range(4)]
    for name, held in (("faulted", -1), ("approved", 1)):
        other = "approved" if name == "faulted" else "faulted"
        monkeypatch.setattr(C, "day_shifts", lambda _d, _n=name, **_k: {d["date"]: {_n: -0.8} for d in days})
        monkeypatch.setattr(C, "day_pulls", lambda _d, _n=name, **_k: {d["date"]: {_n: -1} for d in days})
        (mv,) = C.propose(days, _state(held), [], days[-1]["date"])                    # 4 × 0.8 / 2 = 1.6 ≥ SHIFT_IN
        assert (mv["from"], mv["to"]) == (held, 0) and mv["shift"] == pytest.approx(-held * 1.6)
        words = C.DIRECT_WORDS[name]
        assert mv["why"].startswith(f"4 days read: fewer of its answers {words} than its usual (1.6 of a day's "
                                    "spread; 4 days clearly fewer, 0 clearly more) — what holds it there is fading")
        assert C.propose(days, _state(0), [], days[-1]["date"]) == []                  # at 0: nothing to bring back
        assert C.propose(days, _state(-held), [], days[-1]["date"]) == []              # the OTHER kind holds that one
        # two clear days of it, and the lower bar
        monkeypatch.setattr(C, "day_pulls", lambda _d, _n=name, **_k: {days[0]["date"]: {_n: -1}})
        assert C.propose(days, _state(held), [], days[-1]["date"]) == []
        monkeypatch.setattr(C, "day_pulls", lambda _d, _n=name, **_k: {d["date"]: {_n: -1} for d in days})
        monkeypatch.setattr(C, "day_shifts", lambda _d, _n=name, **_k: {d["date"]: {_n: -0.7} for d in days})
        assert C.propose(days, _state(held), [], days[-1]["date"]) == []               # 1.4: short of SHIFT_IN
        # the other kind falling says nothing about this dial
        monkeypatch.setattr(C, "day_shifts", lambda _d, _n=other, **_k: {d["date"]: {_n: -2.0} for d in days})
        monkeypatch.setattr(C, "day_pulls", lambda _d, _n=other, **_k: {d["date"]: {_n: -1} for d in days})
        assert C.propose(days, _state(held), [], days[-1]["date"]) == []


def test_the_other_dials_move_as_they_did():
    # catches: directness's rule applied to a dial with one number
    good = ([_day(i, clean=5, trouble=5) for i in range(C.BASE_DAYS)]
            + [_day(C.BASE_DAYS + i, clean=10, trouble=0) for i in range(8)])
    at, moves = _walk(good, dial="humour", start=0)
    assert at == 1 and moves == [(C.BASE_DAYS + 7, 0, 1)]
    state = {"dials": {"warmth": 0, "humour": 0, "directness": 0}, "pins": ["warmth", "directness"], "changed": {}}
    assert C.propose(good[:-1], state, [], good[-2]["date"]) == []                    # seven of fourteen: 1.87
    (mv,) = C.propose(good, state, [], good[-1]["date"])
    assert mv["why"] == ("14 days read better than the usual days before them (their standing among those days adds "
                         "up to 2.1, a step needs 2.0; 8 clearly better, 0 the other way), in "
                         + C.SIGNAL_WORDS["humour"])
    # and three weeks of the same never bring a humour dial back by themselves
    flat = [_day(i, clean=6) for i in range(70)]
    assert _walk(flat, dial="humour", start=1, rows=[{**RULE_MOVED[0], "dial": "humour", "to": 1}]) == (1, [])


def test_a_steady_owner_with_random_days_rarely_moves_it():
    # a steady owner (5 % faulted, 20 % thumbed up — between the reference's patterns), pinned on fixed seeds
    # (the full simulation: 100 runs × 150 days a pattern, docs/reference/selfhood/selfhood.html#directness-share). catches: a floor or a bar changed so that
    # ordinary scatter walks the dial
    import random
    steps = 0
    for seed in range(12):
        rnd = random.Random(seed)
        days = []
        for i in range(90):
            m = rnd.randint(3, 12)
            days.append(_day(i, msgs=m, corrections=sum(rnd.random() < 0.05 for _ in range(m)),
                             up=sum(rnd.random() < 0.20 for _ in range(m))))
        steps += sum(1 for _i, a, b in _walk(days)[1] if abs(b) > abs(a))
    assert steps <= STEADY_STEPS, steps


# ── the rule's version: the live path is worked out again ───────────────────

def _write_character(home, *, rule, dials, rows, through):
    root = home / C.SELFHOOD_REL
    root.mkdir(parents=True, exist_ok=True)
    (root / C.CHARACTER_FILENAME).write_text(json.dumps(
        {"version": 1, "dials": dials, "pins": [], "daily_through": through, "changed": {}, "rule": rule}))
    (root / C.LOG_FILENAME).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def test_a_character_of_rule_two_is_replayed_under_the_current_rule(tmp_path):
    # catches: a rule change that leaves the live path as the old rule made it (the version not bumped)
    assert C.RULE_VERSION == 6
    start = {"at": "2027-01-01T10:00:00Z", "kind": C.KIND_START, "dials": dict(C.START), "why": "the starting character"}
    old_move = {"at": "2027-01-20T03:00:00Z", "kind": C.KIND_MOVE, "rule": 2, "dial": "humour", "from": 1, "to": 2,
                "why": "4 days read better than its usual, in how often the owner joked with it",
                "days_up": [], "days_down": []}
    days = [_day(i, msgs=6) for i in range(25)]
    root = _write_character(tmp_path, rule=2, dials={"warmth": -1, "humour": 2, "directness": 0},
                            rows=[start, old_move], through=days[-1]["date"])
    assert C.needs_replay(C.load(tmp_path), C.log_rows(tmp_path))
    said = C.replay(tmp_path, days, now=datetime.datetime(2027, 2, 1, 10, tzinfo=UTC))
    assert said.startswith("the rule that moves the dials changed (now rule 6)")
    state = C.load(tmp_path)
    # 25 ordinary days move nothing under rule 4: the joking move is gone, the dials are the start's
    assert state["rule"] == 6 and state["dials"] == dict(C.START)
    rows = C.log_rows(tmp_path)
    assert [r["kind"] for r in rows] == [C.KIND_START, C.KIND_REPLAY]
    assert "joked" not in (root / C.LOG_FILENAME).read_text()
    kept = list(root.glob("character.log.before-rule6.*.jsonl"))
    assert len(kept) == 1 and "joked" in kept[0].read_text()
    assert not C.needs_replay(C.load(tmp_path), C.log_rows(tmp_path))


def test_the_daily_rule_replays_a_rule_two_character_before_it_runs(tmp_path):
    start = {"at": "2027-01-01T10:00:00Z", "kind": C.KIND_START, "dials": dict(C.START), "why": "the starting character"}
    days = [_day(i, msgs=6) for i in range(10)]
    _write_character(tmp_path, rule=2, dials=dict(C.START), rows=[start], through=days[-2]["date"])
    assert C.daily(tmp_path, days, now=datetime.datetime(2027, 1, 11, 10, tzinfo=UTC)) == []
    state = C.load(tmp_path)
    assert state["rule"] == 6 and state["daily_through"] == days[-1]["date"] and state["dials"] == dict(C.START)
    assert C.log_rows(tmp_path)[-1]["kind"] == C.KIND_REPLAY


# ── the day record still counts the joking (shown, read by no dial) ──────────

def test_the_day_line_still_shows_the_joking_count():
    assert "1 joking" in D.day_line(_intent_day(0, read=9, banter=1))




# ── the owner's word bounds every way back; each number has its own evidence (review r6, MAJOR ×2) ──

def _lived(home, days, on_day=None):
    """The real daily rule run day after day on a home; ``on_day(i, now)`` runs after day i's close. The moves
    of directness as the log has them."""
    t0 = datetime.datetime(2027, 1, 2, 10, tzinfo=UTC)
    for i in range(len(days)):
        now = t0 + datetime.timedelta(days=i)
        C.daily(home, days[:i + 1], now=now)
        if on_day:
            on_day(i, now)
    return [r for r in C.log_rows(home) if r.get("kind") == C.KIND_MOVE and r.get("dial") == "directness"]


@pytest.mark.parametrize("sign", [-1, 1])
def test_a_long_stretch_beyond_the_owners_setting_ends_at_the_setting(tmp_path, sign):
    # the reviewer's case: the owner sets −1; a correction a day for a fortnight carries it to −2; when they
    # stop it stepped back twice by "fewer than usual" — to −1 and on to 0, the owner's setting undone by MORE of
    # what they had asked for. (Mirror: set to blunt, a fortnight of heavy approval, and it ended less blunt than
    # set.) catches: the owner's word bounding the quiet way only
    kw = "corrections" if sign < 0 else "up"
    days = [_day(i, msgs=5, **{kw: (1 if 40 <= i <= 53 else 0)}) for i in range(120)]
    if sign > 0:
        days = [_day(i, msgs=5, up=(4 if 40 <= i <= 53 else 1)) for i in range(120)]

    def on_day(i, now):
        if i == 30:
            C.set_dial(tmp_path, "directness", sign, now=now)
    moves = _lived(tmp_path, days, on_day)
    assert [(m["from"], m["to"]) for m in moves] == [(sign, 2 * sign), (2 * sign, sign)], moves
    assert C.load(tmp_path)["dials"]["directness"] == sign
    # the same days with the dial where the RULE put it: the second step back is taken
    at, steps = _walk(days[31:], start=sign, rows=[{**RULE_MOVED[0], "to": sign}])
    assert at == 0 and [m[1:] for m in steps][:2] == [(sign, 2 * sign), (2 * sign, sign)]


def test_thumbs_that_stop_do_not_hand_the_faults_a_fresh_window(tmp_path):
    # the reviewer's case: four answers a day; three days in every twenty-one with a correction, throughout —
    # which moves nothing in 130 days; three thumbs a day from day 44 to 76. When the thumbs stopped the dial
    # came back +2 → +1 → 0, each step restarting the dial's ONE clock: the faults were then read over three or
    # four days, a cluster passed, and it went on to −1. catches: one evidence clock for both numbers
    def rec(i, thumbs):
        return _day(i, msgs=4, corrections=1 if i % 21 in (0, 1, 2) else 0, up=3 if thumbs(i) else 0)
    never = [rec(i, lambda i: False) for i in range(130)]
    stop = [rec(i, lambda i: 44 <= i <= 76) for i in range(130)]
    assert _lived(tmp_path / "a", never) == []
    moves = _lived(tmp_path / "b", stop)
    assert [(m["from"], m["to"], m["by"]) for m in moves] == [
        (0, 1, "approved"), (1, 2, "approved"), (2, 1, "approved"), (1, 0, "approved")], moves
    assert C.load(tmp_path / "b")["dials"]["directness"] == 0
    # every step kept where the faults' evidence starts: nowhere — they were never used
    assert all(m["clock"] == {"faulted": ""} for m in moves)
    # … and the replay of that log walks the same path with the same rows
    out, end = C.replay_path(C.log_rows(tmp_path / "b"), stop, stop[-1]["date"])
    again = [r for r in out if r.get("kind") == C.KIND_MOVE and r.get("dial") == "directness"]
    keys = ("from", "to", "by", "clock", "through", "usual", "why", "shift", "days_read")
    assert [[m.get(k) for k in keys] for m in again] == [[m.get(k) for k in keys] for m in moves]
    assert end["dials"]["directness"] == 0


def test_each_number_keeps_its_own_evidence_clock(monkeypatch):
    days = [{"date": (START_DAY + datetime.timedelta(days=i)).isoformat()} for i in range(20)]
    dates = [d["date"] for d in days]

    def move(i, by, kept, **kw):
        other = "approved" if by == "faulted" else "faulted"
        return {"at": dates[i] + "T23:00:00Z", "kind": C.KIND_MOVE, "dial": "directness", "by": by,
                "clock": {other: kept}, "through": dates[i], "from": 0, "to": 1, **kw}
    # a step read from the approval: the faults' evidence goes on from where it stood
    assert C._clocks([move(10, "approved", dates[2])], "directness", dates[10], dates[10]) == {
        "faulted": dates[2], "approved": dates[10]}
    assert C._clocks([move(10, "faulted", "")], "directness", dates[10], dates[10]) == {"faulted": dates[10], "approved": ""}
    # … unless the dial's last change is something else: the owner's word, an unpin, a reset, a move of the old kind
    owner = {"at": dates[12] + "T09:00:00Z", "kind": C.KIND_OWNER, "dial": "directness", "from": 1, "to": 0}
    unpin = {**owner, "kind": C.KIND_UNPIN}
    reset = {"at": dates[12] + "T09:00:00Z", "kind": C.KIND_START, "by": C.BY_RESET, "dials": dict(C.START)}
    both = {"faulted": dates[12], "approved": dates[12]}
    for last in (owner, unpin, reset):
        assert C._clocks([move(10, "approved", dates[2]), last], "directness", dates[12], dates[12]) == both
    plain = {k: v for k, v in move(12, "approved", dates[2]).items() if k not in ("by", "clock")}
    assert C._clocks([plain], "directness", dates[12], dates[12]) == both
    assert C._clocks([move(10, "approved", dates[2])], "directness", dates[12], dates[12]) == both    # not the change the stamp names
    assert C._clocks([move(10, "approved", dates[15])], "directness", dates[10], dates[10]) == {      # never later than the dial's
        "faulted": dates[10], "approved": dates[10]}
    assert C._clocks([move(10, "approved", "junk")], "directness", dates[10], dates[10])["faulted"] == ""
    other_dial = {**owner, "dial": "humour"}
    assert C._clocks([move(10, "approved", dates[2]), other_dial, "junk"], "directness", dates[10], dates[10])["faulted"] == dates[2]
    assert C._clocks(None, "directness", dates[3]) == {"faulted": dates[3], "approved": dates[3]}
    # in the rule: the dial changed on day 15 by a step read from the approval. Faults clearly up on days 5–8:
    # still evidence (their clock is day 2) — and they take the dial down
    monkeypatch.setattr(C, "day_shifts", lambda _d, **_k: {x: {"faulted": (2.5 if 5 <= i <= 8 else 0.0)} for i, x in enumerate(dates)})
    monkeypatch.setattr(C, "day_pulls", lambda _d, **_k: {dates[i]: {"faulted": 1} for i in (5, 6, 7, 8)})
    state = _state(1, {"directness": dates[15]})
    (mv,) = C.propose(days, state, [move(15, "approved", dates[2])], dates[-1])
    assert (mv["from"], mv["to"], mv["by"], mv["days_read"]) == (1, 0, "faulted", 14)
    assert mv["clock"] == {"approved": dates[15]} and mv["through"] == dates[-1]
    # read from the faults themselves, that step used them up: only the four days after it count, and say nothing
    assert C.propose(days, state, [move(15, "faulted", dates[2])], dates[-1]) == []
    assert C.propose(days, state, [], dates[-1]) == []


def test_the_usual_of_a_step_reaches_the_log_and_the_replay(tmp_path):
    # review r6 (MAJOR, a gap): the row's ``usual`` was only ever read from rows a test helper built. Dropped
    # where the daily rule or the replay writes the row, one bad week left the dial at diplomatic for good again
    def week(i):
        return 1 if i % 7 == 3 else 0
    days = ([_day(i, msgs=4, corrections=week(i)) for i in range(60)]
            + [_day(60 + i, msgs=4, corrections=2) for i in range(5)]
            + [_day(65 + i, msgs=4, corrections=week(65 + i)) for i in range(60)])
    moves = _lived(tmp_path, days)
    assert [(m["from"], m["to"]) for m in moves] == [(0, -1), (-1, 0)]
    assert moves[0]["usual"] == pytest.approx(3 * 0.25 / 21, abs=1e-6) and "usual" not in moves[1]
    assert "no more than before it moved there (4%)" in moves[1]["why"] and moves[1]["shift"] == 0.0
    assert str(moves[1]["shift"]) == "0.0"                                    # not "-0.0"
    out, end = C.replay_path(C.log_rows(tmp_path), days, days[-1]["date"])
    again = [r for r in out if r.get("kind") == C.KIND_MOVE and r.get("dial") == "directness"]
    assert [(m["from"], m["to"], m.get("usual"), m["through"]) for m in again] == [
        (m["from"], m["to"], m.get("usual"), m["through"]) for m in moves]
    assert end["dials"]["directness"] == 0


def test_what_the_log_says_about_a_position_in_its_corners():
    def mv(frm, to, **kw):
        return {**RULE_MOVED[0], "from": frm, "to": to, **kw}
    # only a step OUT keeps a usual: one on a step back toward 0 is not the usual of the position it lands on
    assert C._standing([mv(0, -1, usual=0.1), mv(-1, -2, usual=0.3), mv(-2, -1, usual=0.9)], "directness") == (0, {-1: 0.1, -2: 0.3})
    # the owner's word, a taken-back move, a start and a reset each wipe what the rule had kept before them
    start = {"at": "2026-12-25T10:00:00Z", "kind": C.KIND_START, "dials": {**C.START, "directness": -1}}
    for word in (_owner(-1)[0], {**_owner(-1)[0], "kind": C.KIND_VETO}, start, {**start, "by": C.BY_RESET}):
        assert C._standing([mv(0, -1, usual=0.5), word], "directness") == (-1, {})
    # the owner's word on the other side of 0 holds nothing on this side (a dial at +1 under an owner's −2, the
    # rows of its way there lost)
    assert C._rule_made(_owner(-2), "directness", 1) and C._rule_made(_owner(2), "directness", -1)
    assert not C._rule_made(_owner(-2), "directness", -1) and not C._rule_made(_owner(-2), "directness", -2)


def test_the_three_weeks_are_compared_over_the_days_that_have_a_number(monkeypatch):
    # an answered day can have no number for the faults (a thumbs up on a day with no answer counted): it is one
    # of the 21 days, and not a day of 0 % in the mean. catches: the mean taken over all 21
    days, changed = _quiet_after(C.DIRECT_FADE_DAYS)
    for i in range(10):
        days[C.BASE_DAYS + i] = _day(C.BASE_DAYS + i, msgs=0, clean=0, up=1)
    for i in (12, 16):
        days[C.BASE_DAYS + i]["corrections"] = 1
    now = 2 * (1 / 8) / 11                                              # eleven days have a number for the faults
    rows = [{**RULE_MOVED[0], "usual": now - 0.002}]
    assert C.propose(days, _state(-1, changed), rows, days[-1]["date"]) == []
    assert len(C.propose(days, _state(-1, changed), [{**RULE_MOVED[0], "usual": now + 0.002}], days[-1]["date"])) == 1


def test_a_count_no_day_can_have_says_nothing_and_stops_nothing():
    # review r6 (older than this change, and in the new numbers too): a count of 10**400 made a share that is
    # no number, and the daily rule did nothing while that record was in the file
    bad = _day(5, msgs=10 ** 400, corrections=10 ** 400, up=3)
    bad["own"] = {"clean_turns": 10 ** 400, "trouble": 10 ** 400}
    bad["shades"] = {"proud": 10 ** 400, "relieved": 2}
    sig = C.day_signals(bad)
    # §4XN review round 1 (m2): it was capped and BELIEVED (half the answers faulted, at full weight)
    assert sig == {"warmth": None, "humour": None, "faulted": None, "approved": None}
    assert C._day_weight(bad, "humour") == 1.0 and C._day_weight(bad, "faulted") == 1.0
    days = [_day(i, msgs=6) for i in range(30)]
    days[5] = bad
    assert C.propose(days, _state(), [], days[-1]["date"]) == [] and C.pull_line(days, bad["date"])


def test_the_words_the_owner_reads_are_these(tmp_path):
    # the words themselves (a test that compares a reason with the table it was built from pins nothing)
    assert C.SIGNAL_WORDS["humour"] == ("how its own work went (the share of its turns that went through clean, "
                                        "against the ones that ran into trouble)")
    assert C.SIGNAL_WORDS["directness"] == ("how its answers were judged (the share of a day's answers thumbed up, and "
                                            "the share corrected or thumbed down, each against its own usual)")
    v = C.view(tmp_path)
    assert f"when the days since it last moved (two weeks at most)" in v and C.EVIDENCE_DAYS == 14


def test_the_clocks_read_the_log_alone_when_the_state_carries_no_stamp():
    # review r7: with a stamp in the state, a row that is not the change it names is ignored whatever it is —
    # which hid what the rows themselves must say. A file from before the stamps (or a hand edit) has none.
    # catches: an owner's word, an unpin or a reset not ending what an earlier step kept; an older row deciding
    dates = [(START_DAY + datetime.timedelta(days=i)).isoformat() for i in range(20)]
    step = {"at": dates[10] + "T23:00:00Z", "kind": C.KIND_MOVE, "dial": "directness", "by": "approved",
            "clock": {"faulted": dates[2]}, "through": dates[10], "from": 0, "to": 1}
    assert C._clocks([step], "directness", dates[10]) == {"faulted": dates[2], "approved": dates[10]}
    owner = {"at": dates[12] + "T09:00:00Z", "kind": C.KIND_OWNER, "dial": "directness", "from": 1, "to": 0}
    both = {"faulted": dates[12], "approved": dates[12]}
    for last in (owner, {**owner, "kind": C.KIND_VETO}, {**owner, "kind": C.KIND_UNPIN},
                 {"at": dates[12] + "T09:00:00Z", "kind": C.KIND_START, "by": C.BY_RESET, "dials": dict(C.START)}):
        assert C._clocks([step, last], "directness", dates[12]) == both, last
    # a pin changes nothing about the evidence; a plain move of the rule's (no number named) restarts both
    assert C._clocks([step, {**owner, "kind": C.KIND_PIN}], "directness", dates[10])["faulted"] == dates[2]
    plain = {k: v for k, v in step.items() if k not in ("by", "clock")}
    assert C._clocks([step, {**plain, "at": dates[12] + "T23:00:00Z", "through": dates[12]}], "directness", dates[12]) == both
    # what the row names must be a number's name: anything else is a row that names none (r7: a list there
    # raised, and the daily rule stopped for every dial until the next change of directness)
    for junk in ([], {}, [1], {"a": 1}, 3, None, "warmth"):
        assert C._clocks([{**step, "by": junk}], "directness", dates[10]) == {"faulted": dates[10], "approved": dates[10]}
    days = [_day(i, msgs=6) for i in range(30)]
    state = _state(1, {"directness": days[10]["date"]})
    assert C.propose(days, state, [{**step, "by": [], "through": days[10]["date"]}], days[-1]["date"]) is not None


def test_a_quiet_step_down_has_a_shift_of_plain_zero():
    days, changed = _quiet_after(C.DIRECT_FADE_DAYS)
    (mv,) = C.propose(days, _state(1, changed), [{**RULE_MOVED[0], "to": 1}], days[-1]["date"])
    assert (mv["from"], mv["to"]) == (1, 0) and repr(mv["shift"]) == "0.0" and json.dumps(mv["shift"]) == "0.0"


def test_a_damaged_span_in_the_log_does_not_break_the_view(tmp_path):
    # older than this change: a row whose "from" is Infinity raised in the story, and the view with it
    root = tmp_path / C.SELFHOOD_REL
    root.mkdir(parents=True)
    (root / C.LOG_FILENAME).write_text('{"at": "2027-01-05T03:00:00Z", "kind": "move", "dial": "humour", "from": Infinity, "to": 1}\n')
    assert "humour ?, moved by itself" in C.view(tmp_path)
