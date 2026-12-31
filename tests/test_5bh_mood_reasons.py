"""§5BH: the reason Ghost gives for its mood, the notes a forget must reach, the memo /clear must drop, thanks sent
with a picture, and the four manners the owner asks for by name ("be warmer"). Every person here is invented."""
import time
import asyncio
import datetime as dt
import itertools
import json
import re
from types import SimpleNamespace

import pytest

from ghost_agent.core import agent as A
from ghost_agent.selfhood import mood as M
from ghost_agent.selfhood import shade as SH
from ghost_agent.selfhood.model import SelfModel
from ghost_agent.selfhood.schema import MOOD_RECENT_CAUSES, SelfState
from ghost_agent.selfhood.state import DECAY_CAUSE, OWNER_CAUSE, UNDO_CAUSE, SelfStateThread
from ghost_agent.tools import introspect as I
from ghost_agent.tools.forget_said import Matcher, forget_said
from ghost_agent.utils import provenance as P
from ghost_agent.utils.logging import request_id_context, slot_session_context

T0 = dt.datetime(2026, 3, 10, 9, 0, tzinfo=dt.timezone.utc)
FOUR = ("warm", "blunt", "funny", "dry")
FAILED, TOLD, CLEAN = "4 tool calls failed (of 5) in this turn", "4 tool calls failed (of 5)", "a turn of 5 tool calls went through without a failure"


def _at(**kw):
    return T0 + dt.timedelta(**kw)


def _sm(tmp_path):
    return SelfModel(root=tmp_path / "selfhood")


def _bad(sm, now, n=4):
    return sm.note_owner_turn(M.TurnSignals(tool_calls=5, failures=n), now=now)


def _good(sm, now, n=5):
    return sm.note_owner_turn(M.TurnSignals(tool_calls=n), now=now)


def _journal(sm):
    return [json.loads(x) for x in sm.state.mood_history_path.read_text().splitlines()]


# ── the reason ──────────────────────────────────────────────────────────────

def test_good_turns_that_ease_a_bad_mood_are_not_its_reason(tmp_path):
    """Fails where the cause is whatever changed the label last: good turns turned "irritable" into
    "restless — a turn of 5 tool calls went through without a failure"."""
    sm = _sm(tmp_path)
    for k in range(4):
        _bad(sm, _at(minutes=10 * k))
    for k in range(5):
        v = _good(sm, _at(minutes=40 + 5 * k))
    assert v.label == "restless" and v.cause == FAILED
    assert sm.mood(now=_at(hours=1, minutes=5)).cause == FAILED
    row = _journal(sm)[-1]
    assert row["label"] == "restless" and row["cause"] == f"{CLEAN}; still from: {TOLD}"


def test_a_weaker_mood_keeps_its_reason_read_or_written(tmp_path):
    """Fails where a level that came down reads "it wore off" — in a read, in the stored mood or in the journal."""
    sm = _sm(tmp_path)
    for k in range(4):
        _bad(sm, _at(minutes=k))
    top = sm.mood(now=_at(minutes=5))
    later = sm.mood(now=_at(hours=3))
    assert (later.label, top.label) == ("irritable", "irritable") and later.intensity < top.intensity
    assert later.cause == FAILED
    assert sm.state.settle(now=_at(hours=3)).cause == FAILED and sm.state.state.mood.cause == FAILED
    assert _journal(sm)[-1]["cause"] == f"it eased; still from: {TOLD}"
    gone = sm.state.settle(now=_at(hours=30))
    assert gone.neutral and gone.cause == "" and _journal(sm)[-1]["cause"] == DECAY_CAUSE


def test_the_hardest_push_is_named_not_the_newest(tmp_path):
    """Fails where the last of several bad events is named, or the one that happened to cross the threshold."""
    sm = _sm(tmp_path)
    sm.note_owner_turn(M.TurnSignals(tool_calls=1, failures=1), now=_at(minutes=1))
    _bad(sm, _at(minutes=10))
    v = sm.note_owner_turn(M.TurnSignals(tool_calls=1, failures=1), now=_at(minutes=20))
    assert v.label == "irritable" and v.cause == FAILED


def test_an_old_push_wears_off_with_the_mood(tmp_path):
    """Fails where pushes are compared by the size they had: a thumbs-down twelve hours ago against a fresh failure."""
    s = SelfStateThread(tmp_path)
    s.nudge(-0.9, 0.0, "long ago", M.KIND_THUMB_DOWN, now=T0)
    _b, v = s.nudge(-0.3, 0.0, "just now", M.KIND_THUMB_DOWN, now=_at(hours=12))
    assert v.label == "down" and v.cause == "just now"


def test_small_events_do_not_push_the_reason_out_of_memory(tmp_path):
    """Fails where the store keeps the last five events: five small good turns after a bad one, and the reason was
    gone. The newest event is always kept."""
    s = SelfStateThread(tmp_path)
    s.nudge(-0.6, 0.5, "the failure", M.KIND_TURN, now=T0)
    for k in range(MOOD_RECENT_CAUSES + 3):
        _b, v = s.nudge(0.01, 0.0, f"small {k}", M.KIND_TURN, now=_at(minutes=k + 1))
    assert v.cause == "the failure" and len(v.recent) == MOOD_RECENT_CAUSES
    assert v.recent[0]["cause"] == "the failure" and v.recent[-1]["cause"] == f"small {MOOD_RECENT_CAUSES + 2}"


def test_the_reason_survives_a_restart(tmp_path):
    """Fails where the pushes are not read back from state.json."""
    sm = _sm(tmp_path)
    for k in range(4):
        _bad(sm, _at(minutes=10 * k))
    sm.note_owner_reaction("thumb_down", reply_id="r1", now=_at(minutes=35))
    sm.state.set_owner_mood("calm", M.ANCHOR_DIRECTION["calm"], 2, now=_at(minutes=36))
    _good(sm, _at(minutes=37))
    again = _sm(tmp_path)
    assert again.state.state.mood.recent == sm.state.state.mood.recent
    held = again.state.state.mood.recent[-1]
    assert held["cause"] == OWNER_CAUSE and held["dp"] > 0 and held["from"] == again.mood(now=_at(minutes=38)).held_until


def test_a_state_file_without_pushes_never_says_wore_off_of_a_live_mood(tmp_path):
    """Fails where a file of the version before (no push on its events, "it wore off" as the cause of a live mood)
    is shown as it stands; a cause that is one is kept."""
    for cause, want in ((DECAY_CAUSE, ""), ("the owner gave a thumbs-down", "the owner gave a thumbs-down")):
        s = SelfStateThread(tmp_path)
        s._state = SelfState.from_dict({"mood": {
            "p": -0.5, "e": 0.0, "updated_at": "2026-03-10T09:00:00Z", "set_at": "2026-03-10T09:00:00Z",
            "label": "down", "intensity": 2, "cause": cause, "recent": [{"at": "x", "cause": "y", "kind": "turn"}]}})
        assert s.mood(now=_at(minutes=1)).cause == want
        assert I._why_lines(s.mood(now=_at(minutes=1))) == [f"Why: {want or 'nothing on record'}."]


def test_curious_is_the_research_even_after_a_harder_push(tmp_path):
    """Fails where the hardest pleasant push names a mood only a research turn can make."""
    s = SelfStateThread(tmp_path)
    s.nudge(0.5, 0.4, "finished 3 project tasks", M.KIND_TURN, now=T0)
    _b, v = s.nudge(0.15, 0.20, "read 4 sources in a research turn", M.KIND_TURN, novelty=True, now=_at(minutes=5))
    assert v.label == "curious" and v.cause == "read 4 sources in a research turn"


@pytest.mark.parametrize("first,then,label,want", [
    ("thumb_up", "thumb_down", "down", "the owner gave a thumbs-down"),
    ("thumb_down", "thumb_up", "content", "the owner gave a thumbs-up"),
])
def test_a_changed_thumb_is_one_push(tmp_path, first, then, label, want):
    """Fails where a thumb that was replaced still counts as a push of its own."""
    sm = _sm(tmp_path)
    sm.note_owner_reaction(first, reply_id="r1", now=T0)
    sm.note_owner_reaction(then, reply_id="r1", now=_at(minutes=1))
    v = sm.mood(now=_at(minutes=2))
    size = 0.25 if label == "content" else 0.30
    pushes = {r["cause"]: M.push_of(r, _at(minutes=1))[0] for r in v.recent}
    assert (v.label, v.cause) == (label, want)
    assert sorted(map(abs, pushes.values())) == [0.0, pytest.approx(size, abs=5e-3)]


def test_thanks_that_soften_a_verdict_do_not_become_its_reason(tmp_path):
    """Fails where the newest reaction to a reply takes over the whole verdict: a thumbs-down, then "thanks"."""
    sm = _sm(tmp_path)
    sm.owner_turn_ended(request_id="r1", now=T0)
    sm.owner_arrived(request_id="r2", now=T0)
    sm.note_owner_reaction("thumb_down", reply_id="r1", now=T0)
    v = sm.note_owner_reaction("praise", request_id="r2", now=_at(minutes=1))
    assert v.label == "down" and v.cause == "the owner gave a thumbs-down"


def test_a_thumb_taken_back_is_no_reason(tmp_path):
    """Fails where the thumb that was taken back, or the taking back, is named for the mood another event made."""
    sm = _sm(tmp_path)
    sm.note_owner_reaction("correction", reply_id="r0", now=T0)
    sm.note_owner_reaction("thumb_down", reply_id="r1", now=_at(minutes=1))
    sm.retract_owner_reaction(False, reply_id="r1", now=_at(minutes=2))
    v = sm.mood(now=_at(minutes=3))
    assert v.label == "down" and v.cause == "the owner corrected one of my replies"
    assert [r["cause"] for r in M.reasons("down", v.recent, _at(minutes=3))] == [v.cause]


def test_what_is_left_of_a_verdict_goes_to_what_still_stands():
    """Fails where a reply's unhappy tone, back after its thumbs-down was taken off, is booked on that thumb."""
    row = lambda k, kind, dp: {"at": f"2026-03-10T09:0{k}:00Z", "cause": kind, "kind": kind, "dp": dp, "de": 0.0,  # noqa: E731
                               "about": "r1"}
    rows = []
    for k, (kind, dp) in enumerate((("sentiment", -0.08), ("thumb_down", -0.22), ("thumb_off", 0.22))):
        rows = M.remember(rows, row(k, kind, dp), _at(minutes=k), 5)
    left = {r["kind"]: M.push_of(r, _at(minutes=2))[0] for r in rows}
    assert left == {"sentiment": pytest.approx(-0.08, abs=5e-3), "thumb_down": 0.0, "thumb_off": 0.0}


def test_the_owners_word_replaces_every_push_before_it(tmp_path):
    """Fails where an event from before "be cheerful" is a reason afterwards, or where the owner's word wears off
    while it is held (a small turn after the hold was then named for the mood the owner had set)."""
    sm = _sm(tmp_path)
    sm.state.nudge(0.9, 0.7, "a great morning", M.KIND_TURN, now=T0)
    _b, v = sm.state.set_owner_mood("cheerful", M.ANCHOR_DIRECTION["cheerful"], 2, now=_at(minutes=5))
    assert v.cause == OWNER_CAUSE and [r["cause"] for r in M.reasons("cheerful", v.recent, _at(minutes=6))] == [v.cause]
    end = M.parse_iso_utc(v.held_until)
    _b, v = sm.state.nudge(0.16, 0.1, "a good turn", M.KIND_TURN, now=end + dt.timedelta(minutes=30))
    assert v.label == "cheerful"
    assert M.reasons("cheerful", v.recent, end + dt.timedelta(minutes=31))[0]["cause"] == OWNER_CAUSE
    assert sm.mood(now=end + dt.timedelta(hours=3)).cause == OWNER_CAUSE       # one level lower: still his word


def test_a_mood_still_marked_as_the_owners_names_the_owners_word(tmp_path):
    """Fails where an event after the hold, harder than what is left of the owner's push but changing nothing you
    can see, is the reason of a mood that is still shown as "set by the owner"."""
    s = SelfStateThread(tmp_path)
    _b, v = s.set_owner_mood("cheerful", M.ANCHOR_DIRECTION["cheerful"], 1, now=T0)
    t, (dp, de) = M.parse_iso_utc(v.held_until) + dt.timedelta(hours=3), M.ANCHOR_DIRECTION["cheerful"]
    s.nudge(0.2 * dp, 0.2 * de, "a great turn", M.KIND_TURN, now=t)
    v = s.mood(now=t)
    assert M.reasons("cheerful", v.recent, t)[0]["cause"] == "a great turn"
    assert (v.label, v.intensity, v.source, v.cause) == ("cheerful", 1, M.SOURCE_OWNER, OWNER_CAUSE)


def test_after_neutral_and_after_undo_old_pushes_are_gone(tmp_path):
    """Fails where "be neutral" leaves the old failures as reasons for a mood that comes later."""
    sm = _sm(tmp_path)
    _bad(sm, T0)
    sm.state.reset_mood(now=_at(minutes=1))
    v = sm.state.nudge(-0.3, 0.0, "the owner gave a thumbs-down", M.KIND_THUMB_DOWN, now=_at(minutes=2))[1]
    assert [r["cause"] for r in M.reasons("down", v.recent, _at(minutes=3))] == ["the owner gave a thumbs-down"]
    sm.state.set_owner_mood("calm", M.ANCHOR_DIRECTION["calm"], 2, now=_at(minutes=4))
    _b, back = sm.state.undo_owner_mood(now=_at(minutes=5))
    assert back.label == "down" and back.cause == UNDO_CAUSE


def test_a_reset_too_small_to_see_still_ends_the_old_pushes(tmp_path):
    """Fails where a pair under the first level is zeroed and the events that cancelled out in it keep their push."""
    s = SelfStateThread(tmp_path)
    s.nudge(-0.5, 0.0, "a failure", M.KIND_TURN, now=T0)
    s.nudge(0.45, 0.0, "a finished task", M.KIND_TURN, now=_at(minutes=1))
    assert s.mood(now=_at(minutes=2)).neutral
    s.reset_mood(now=_at(minutes=2))
    _b, v = s.nudge(-0.3, 0.0, "a new failure", M.KIND_TURN, now=_at(minutes=3))
    assert v.cause == "a new failure"


def test_no_mood_in_a_random_year_names_a_reason_that_pushed_the_other_way(tmp_path):
    """Fails where any path (a step down, a changed label, a restart) lets an event be the reason for a mood it
    worked against; and where "it wore off" is said of a mood that is on."""
    import random
    rng, sm, now = random.Random(5), _sm(tmp_path), T0
    away = {"irritable": ("went through", "thanks", "thumbs-up", "finished"), "restless": ("went through", "thanks"),
            "down": ("went through without", "thanks", "thumbs-up", "finished"),
            "content": ("in this turn", "thumbs-down", "corrected"), "cheerful": ("in this turn", "thumbs-down")}
    seen = 0
    for k in range(700):
        now += dt.timedelta(minutes=rng.choice((3, 20, 90, 400)))
        x = rng.random()
        if x < 0.35:
            _bad(sm, now, rng.randint(1, 5))
        elif x < 0.7:
            _good(sm, now, rng.randint(1, 8))
        elif x < 0.95:
            sm.note_owner_reaction(rng.choice(("thumb_up", "thumb_down", "correction", "praise")),
                                   reply_id=f"r{k // 2}", now=now)
        else:
            sm = _sm(tmp_path)
        v = sm.mood(now=now + dt.timedelta(minutes=rng.choice((0, 60, 200))))
        assert v.cause != DECAY_CAUSE and bool(v.cause) == (not v.neutral)
        for word in away.get(v.label, ()):
            assert word not in v.cause, (v.label, v.cause)
        seen += not v.neutral
    assert seen > 300


# ── "Why" ───────────────────────────────────────────────────────────────────

def test_why_puts_the_failure_first_and_the_good_turns_apart(tmp_path):
    """Fails where "Why" is the last three events: three good turns stood there and the failures did not."""
    sm = _sm(tmp_path)
    now = dt.datetime.now(dt.timezone.utc)
    for k in range(2):
        _bad(sm, now - dt.timedelta(minutes=50 - k))
    for k in range(3):
        _good(sm, now - dt.timedelta(minutes=30 - k), n=2)
    lines = I._render_mood(sm).split("\n")
    why = next(x for x in lines if x.startswith("Why: "))
    also = next(x for x in lines if x.startswith("Also recent, not a reason for it: "))
    assert why.count(TOLD) == 2 and "in this turn" not in why and "went through" not in why
    assert also.count("a turn of 2 tool calls went through") == 3 and "failed" not in also


def test_a_public_reader_gets_neither_line(tmp_path, monkeypatch):
    """Fails where the new line forgets that other people read a channel."""
    sm = _sm(tmp_path)
    now = dt.datetime.now(dt.timezone.utc)
    _bad(sm, now - dt.timedelta(minutes=3))
    _good(sm, now - dt.timedelta(minutes=2))
    monkeypatch.setattr(I, "_reply_is_public", lambda: True)
    out = I._render_mood(sm)
    assert "Also recent" not in out and "failed (of" not in out and "went through" not in out


# ── when it happened ────────────────────────────────────────────────────────

def _eased(tmp_path):
    """Failures 6.5 hours ago; the level came down since, unseen until now."""
    sm, now = _sm(tmp_path), dt.datetime.now(dt.timezone.utc)
    for k in range(4):
        _bad(sm, now - dt.timedelta(hours=6.5, seconds=4 - k))
    return sm, now


def test_an_old_reason_is_told_with_its_own_time(tmp_path):
    """Fails where the date beside the cause is when the LEVEL last changed: failures of this morning read "failed in
    this turn (at this level since 76m ago)" and were told as news."""
    sm, now = _eased(tmp_path)
    sm.state.settle(now=now - dt.timedelta(minutes=1))
    v = sm.mood()
    assert v.label == "irritable" and M.parse_iso_utc(v.set_at) - M.parse_iso_utc(v.cause_at) > dt.timedelta(hours=1)
    for lines in (I.mood_view_lines(v, head="mood", manner_head="manner"),
                  I._mood_lines(sm.stats(), head="mood", manner_head="manner")):
        assert lines == [f"mood: irritable, {v.intensity} of 3 — {TOLD} (that was 6.5h ago)"]


@pytest.fixture
def afternoon(monkeypatch):
    """A local clock at 15:xx, whatever the hour: from 04:00 to 10:30 "6.5 hours ago" is the mood's day before, which
    today's story does not tell (§5BU: the test failed every morning)."""
    ahead = (15 - dt.datetime.now(dt.timezone.utc).hour + 11) % 24 - 11          # -11 … +12
    monkeypatch.setenv("TZ", f"X{-ahead:+d}")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_every_place_that_prints_a_cause_dates_it(tmp_path, afternoon):
    """Fails where "Why", the day's story, the step not yet written, or the face's tooltip says "in this turn" of
    something hours old, or leaves its time out."""
    from ghost_agent.api.routes import _health_mood
    sm, now = _eased(tmp_path)
    clock = I._local_stamp(sm.mood().cause_at)
    unwritten = I._render_mood(sm)
    assert f"— {TOLD} ({clock})" in unwritten.split("→ now ")[1].split("\n")[0]
    sm.state.settle(now=now)
    out = I._render_mood(sm)
    assert f"it eased; still from: {TOLD} ({clock})" in out and f"Why: {TOLD} ({clock})" in out
    assert "in this turn" not in out + unwritten
    assert _health_mood(SimpleNamespace(self_model=sm))["cause"] == f"{TOLD} (6.5h ago)"
    # the journals keep the event's own words: the day's record counts by them
    assert _journal(sm)[0]["cause"] == FAILED


def test_a_good_turn_that_changes_the_label_leaves_the_time_of_the_failure(tmp_path):
    """Fails where the row of an event that eased the mood dates what it still comes from by itself, or not at all."""
    sm = _sm(tmp_path)
    for k in range(4):
        _bad(sm, _at(minutes=10 * k))
    for k in range(5):
        _good(sm, _at(minutes=40 + 5 * k))
    row = sm.state.mood_history()[-1]
    assert "still from" in row["cause"] and T0 <= M.parse_iso_utc(row["why_at"]) <= _at(minutes=30)
    assert sm.state.mood_history()[0]["why_at"] == ""


def test_the_owners_word_is_dated_once_the_hold_is_over(tmp_path):
    """Fails where "the owner said so" of yesterday reads as if just said; while it is held, the hold is named."""
    sm = _sm(tmp_path)
    _b, v = sm.state.set_owner_mood("cheerful", M.ANCHOR_DIRECTION["cheerful"], 3)
    assert "ago" not in I.mood_view_lines(v, head="m", manner_head="n")[0]
    later = sm.mood(now=M.parse_iso_utc(v.held_until) + dt.timedelta(hours=3))
    assert later.cause == OWNER_CAUSE and later.cause_at == v.set_at != later.set_at
    old = SimpleNamespace(**{k: getattr(v, k) for k in ("label", "intensity", "neutral", "source", "cause", "set_at",
                                                        "manner")}, held_until="",
                          cause_at=(dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=9)).isoformat())
    assert I.mood_view_lines(old, head="m", manner_head="n")[0].endswith("(that was 9.0h ago)")
    old.held_until = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)).isoformat()
    line = I.mood_view_lines(old, head="m", manner_head="n")[0]
    assert "ago" not in line and "held until" in line


def test_others_get_no_time_either(tmp_path):
    """Fails where the new time of the cause goes to a member or a channel, who get no cause."""
    sm, _now = _eased(tmp_path)
    for who in ("others", "public"):
        v = sm.mood(audience=who)
        assert not v.neutral and v.cause == "" and v.cause_at == ""


# ── what is remembered, at its edges ────────────────────────────────────────

def test_of_two_equal_pushes_the_newer_is_named():
    """Fails where a tie goes to the older event."""
    row = {"at": "2026-03-10T09:00:00Z", "kind": "turn", "dp": -0.3, "de": 0.0}
    assert [r["cause"] for r in M.reasons("down", [{**row, "cause": "older"}, {**row, "cause": "newer"}], T0)] == \
        ["newer", "older"]


def test_reactions_to_one_reply_add_up_at_what_they_are_worth_now():
    """Fails where a thumbs-down of eight hours ago counts in full against the thanks of now."""
    rows = [{"at": "2026-03-10T09:00:00Z", "cause": "down", "kind": M.KIND_THUMB_DOWN, "dp": -0.3, "de": 0.0, "about": "r"}]
    new = {"at": "2026-03-10T17:00:00Z", "cause": "thanks", "kind": M.KIND_PRAISE, "dp": 0.1, "de": 0.0, "about": "r"}
    down, thanks = M.remember(rows, new, _at(hours=8), 5)
    assert down["dp"] == 0.0 and thanks["dp"] == pytest.approx(0.1 - 0.3 / 4, abs=1e-3)


def test_the_newest_event_is_remembered_even_when_it_moved_nothing():
    """Fails where the newest event is the first to be forgotten: "Also recent" would miss what just happened."""
    rows = [{"at": "2026-03-10T09:00:00Z", "cause": f"c{k}", "kind": "turn", "dp": -0.3, "de": 0.0} for k in range(5)]
    out = M.remember(rows, {"at": "2026-03-10T09:01:00Z", "cause": "new", "kind": "turn", "dp": 0.0, "de": 0.0}, T0, 5)
    assert len(out) == 5 and out[-1]["cause"] == "new"


def test_a_label_that_changes_when_it_is_read_again_gets_its_own_reason(tmp_path):
    """Fails where the settle asks for the reason of the label that was STORED. (Time alone never changes a label; a
    file whose label and numbers disagree does.)"""
    s = SelfStateThread(tmp_path)
    at = "2026-03-10T09:00:00Z"
    s._state = SelfState.from_dict({"mood": {
        "p": 0.6, "e": 0.0, "updated_at": at, "set_at": at, "label": "down", "intensity": 3, "cause": "a failure",
        "recent": [{"at": at, "cause": "a failure", "kind": "turn", "dp": -0.2, "de": 0.0},
                   {"at": at, "cause": "a thumbs-up", "kind": "thumb_up", "dp": 0.3, "de": 0.0}]}})
    v = s.settle(now=_at(minutes=1))
    assert v.label == "content" and v.cause == "a thumbs-up" and s.state.mood.cause == "a thumbs-up"


def test_a_changed_thumb_is_one_push_after_a_restart_too(tmp_path):
    """Fails where the reply an event is about is not read back: the old thumb pushed on beside the new one."""
    sm = _sm(tmp_path)
    sm.note_owner_reaction("thumb_down", reply_id="r1", now=T0)
    row = {"at": "2026-03-10T09:01:00Z", "cause": "x", "kind": M.KIND_THUMB_UP, "dp": 0.55, "de": 0.0, "about": "r1"}
    down, up = M.remember(_sm(tmp_path).state.state.mood.recent, row, _at(minutes=1), 5)
    assert down["dp"] == 0.0 and up["dp"] == pytest.approx(0.25, abs=5e-3)


def test_an_undo_to_a_held_mood_wears_off_from_the_end_of_that_hold(tmp_path):
    """Fails where the push of the undo starts to fade at once although the mood is held: a small turn after the hold
    was then named for it."""
    s = SelfStateThread(tmp_path)
    _b, first = s.set_owner_mood("cheerful", M.ANCHOR_DIRECTION["cheerful"], 2, now=T0)
    s.set_owner_mood("calm", M.ANCHOR_DIRECTION["calm"], 2, now=_at(minutes=5))
    _b, back = s.undo_owner_mood(now=_at(minutes=6))
    assert back.held_until == first.held_until and s.state.mood.recent[-1]["from"] == back.held_until
    assert M.push_of(s.state.mood.recent[-1], M.parse_iso_utc(back.held_until))[0] == pytest.approx(back.p, abs=5e-3)


# ── forget ──────────────────────────────────────────────────────────────────

NOTE = "Elena moved out and the owner is sad about Elena"


def _forget(sm, target, **kw):
    return asyncio.run(forget_said(Matcher(target), target, self_model=sm, **kw))


def _noted(tmp_path, *notes):
    sm = _sm(tmp_path)
    for k, note in enumerate(notes):
        sm.state.set_owner_mood("down", M.ANCHOR_DIRECTION["down"], 1 + k % 2, note=note, now=_at(minutes=k))
    return sm


def test_a_forget_takes_the_words_out_of_the_mood_journal(tmp_path):
    """Fails where forget never looks there: `introspect mood` went on showing the sentence."""
    sm = _noted(tmp_path, NOTE, "a long week at work")
    before = _journal(sm)
    out = _forget(sm, "Elena")
    assert any("Mood journal: removed 1 note(s)" in x for x in out)
    assert "Elena" not in "".join(p.read_text(errors="ignore") for p in sm.root.rglob("*") if p.is_file())
    after = _journal(sm)
    assert [r.get("note") for r in after] == [None, "a long week at work"]
    assert [{k: v for k, v in r.items() if k != "note"} for r in after] == \
        [{k: v for k, v in r.items() if k != "note"} for r in before]


def test_the_note_of_the_turn_a_forgotten_fact_came_from_goes_with_it(tmp_path):
    """Fails where only the words count: the note says "she is ill", the removed fact names Elena."""
    sm = _noted(tmp_path, "she is ill", "a long week at work")
    m = Matcher("", removed=[("Elena, the owner's sister, has the flu", _journal(sm)[0]["at"])])
    asyncio.run(forget_said(m, "", self_model=sm))
    assert [r.get("note") for r in _journal(sm)] == [None, "a long week at work"]


def test_a_common_word_and_many_notes_are_shown_first(tmp_path):
    """Fails where the notes go by looser rules than the diary: a common word, or more than five that name it."""
    sm = _noted(tmp_path, "it is the owner's birthday")
    out = _forget(sm, "birthday")
    assert any("1 note(s)" in x and "kept: it is a common word" in x and "items='said'" in x for x in out)
    assert _journal(sm)[0]["note"]
    many = _noted(tmp_path / "many", *([NOTE] * 6))
    assert any("6 note(s)" in x and "more than 5 name it" in x for x in _forget(many, "Elena"))
    assert sum(1 for r in _journal(many) if r.get("note")) == 6
    assert any("removed 6 note(s)" in x for x in _forget(many, "Elena", sure=True))
    assert not any(r.get("note") for r in _journal(many))


def test_an_old_row_and_a_damaged_line_are_reached_and_nothing_to_forget_writes_nothing(tmp_path):
    """Fails where a row of the first format (its words under "evidence") or a line with one bad byte keeps the
    words, or where the journal is rewritten for nothing."""
    sm = _noted(tmp_path, NOTE)
    with sm.state.mood_history_path.open("ab") as f:
        f.write(b'{"label": "focused", "evidence": "Elena called", "set_at": "2026-10-01T10:00:00Z"}\n')
        f.write(b'{"at": "2026-10-02T10:00:00Z", "p": 0.1, "note": "Elena \xe9"}\n{"note": "Elena, torn\n')
    raw = sm.state.mood_history_path.read_bytes()
    assert not any("Mood journal" in x for x in _forget(sm, "Kosmas"))
    assert sm.state.mood_history_path.read_bytes() == raw
    assert any("removed 3 note(s)" in x for x in _forget(sm, "Elena"))
    assert b"Elena" not in sm.state.mood_history_path.read_bytes() and len(_journal(sm)) == 3


def test_a_journal_that_cannot_be_rewritten_is_said(tmp_path, monkeypatch):
    """Fails where the forget reports nothing although the words are still there."""
    sm = _noted(tmp_path, NOTE)
    monkeypatch.setattr(sm.state, "forget_notes", lambda which, **k: (_ for _ in ()).throw(OSError("disk full")))
    assert any(x.startswith("⚠️ Mood journal: could not be cleaned (OSError)") for x in _forget(sm, "Elena"))


def test_a_name_with_a_capital_is_not_the_ordinary_word(tmp_path):
    """Fails where "forget Rose" also takes "prices rose again" out, or keeps it without a word."""
    sm = _noted(tmp_path, "it is Rose's birthday", "prices rose again")
    out = "\n".join(_forget(sm, "Rose"))
    assert [r.get("note") for r in _journal(sm)] == [None, "prices rose again"]
    assert "1 note(s) on why a mood was set have 'Rose' only in small letters" in out
    _forget(sm, "Rose", sure=True)                                   # the owner's second word takes both
    assert not any(r.get("note") for r in _journal(sm))
    low = _noted(tmp_path / "low", "Elena moved out")
    _forget(low, "elena")                                            # written small, it matches both
    assert not _journal(low)[0].get("note")


def test_what_went_is_quoted_but_never_a_hidden_value(tmp_path):
    """Fails where a note is gone for good and the owner is not told which, or where the quote gives a value the
    profile hides."""
    sm = _noted(tmp_path, NOTE, "Elena " + "x" * 200, *[f"Elena {k}" for k in range(2)])
    line = next(x for x in _forget(sm, "Elena") if "Mood journal: removed 4" in x)
    assert f'Tell the owner what went: "{NOTE}"; "Elena ' in line and "x" * 90 not in line and "…" in line
    from ghost_agent.selfhood.state import forget_mood_notes
    sm = _noted(tmp_path / "b", NOTE)
    out = forget_mood_notes(sm, Matcher("Elena"), "Elena", secret=lambda note: True)
    assert out == ["✅ Mood journal: removed 1 note(s) on why a mood was set; the mood itself stays."]
    many = _noted(tmp_path / "c", *[f"Elena {k}" for k in range(7)])
    assert any(x.rstrip(".").endswith("and 2 more") for x in _forget(many, "Elena", sure=True))


def test_a_note_with_only_a_part_of_the_name_is_named(tmp_path):
    """Fails where "forget Elena Rossi" leaves "Elena moved out" in the journal and says nothing."""
    sm = _noted(tmp_path, "Elena moved out", "Elena Rossi called")
    out = "\n".join(_forget(sm, "Elena Rossi"))
    assert [r.get("note") for r in _journal(sm)] == ["Elena moved out", None]
    assert "1 note(s) on why a mood was set name only a part of 'Elena Rossi' — kept: \"Elena moved out\"" in out


@pytest.mark.parametrize("name", ["Jo", "Will", "May"])
def test_a_name_that_cannot_be_searched_is_said(tmp_path, name):
    """Fails where a name too short or too common to look for is passed over without a word."""
    sm = _noted(tmp_path, f"{name} is ill")
    out = _forget(sm, name)
    assert len(out) == 1 and f"What was SAID about {name!r} was not searched" in out[0]
    assert not any("not searched" in x for x in _forget(sm, "Elena"))
    assert not Matcher("").unsearched                                # items picked by number: nothing was named


# ── /clear ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sid,heard_as", [("s-5bh", "s-5bh"), ("s-5bh", "session:s-5bh"), ("slack:C1:9.1", "slack:C1:9.1")])
def test_a_cleared_conversation_has_heard_no_mood(tmp_path, sid, heard_as):
    """Fails where /clear keeps the memo: the first reply was told "it already showed earlier in this
    conversation". Another conversation keeps its own."""
    from ghost_agent.api.routes import _forget_conversation
    ctx = SimpleNamespace(project_store=None, scratchpad=None)
    for conv in (heard_as, "s-other"):
        assert A._mood_remarked(conv, "down:2::0", "q1") is False
        assert A._mood_remarked(conv, "down:2::0", "q2") is True
    _forget_conversation(ctx, sid)
    assert A._mood_remarked(heard_as, "down:2::0", "q3") is False
    assert A._mood_remarked("s-other", "down:2::0", "q3") is True


def test_a_members_own_memo_of_the_conversation_goes_too():
    """Fails where only the owner's key is dropped: a member's is ``member:<id>:<conversation>``."""
    for conv in ("member:m7:s-5bh2", "member:m7:s-other2"):
        A._mood_remarked(conv, "down:2::0", "q1")
    A.forget_mood_heard("s-5bh2", "")
    assert A._mood_remarked("member:m7:s-5bh2", "down:2::0", "q2") is False
    assert A._mood_remarked("member:m7:s-other2", "down:2::0", "q2") is True


# ── thanks with a picture ───────────────────────────────────────────────────

@pytest.mark.parametrize("content,praised", [
    ([{"type": "text", "text": "thanks!"}, {"type": "image_url", "image_url": {"url": "data:"}}], True),
    ("thanks! (File just uploaded to the sandbox: chart.png)", True),
    ([{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": "data:"}}], False),
    ([{"type": "image_url", "image_url": {"url": "data:"}}], False),
])
def test_thanks_sent_with_a_picture_counts(tmp_path, monkeypatch, content, praised):
    """Fails where the praise check gets the raw parts of a message: it reads plain text only."""
    monkeypatch.delenv("GHOST_SENTIMENT_URL", raising=False)
    got = []
    w = SimpleNamespace(context=SimpleNamespace(self_model=_sm(tmp_path), tor_proxy=None),
                        _mood_owner_reaction=got.append)
    monkeypatch.setattr(A, "mood_moves_on_this_request", lambda ctx: True)
    tok = request_id_context.set("web-5bh-pic")
    try:
        A.GhostAgent._mood_read_owner_words(w, content)
    finally:
        request_id_context.reset(tok)
    assert got == ([M.KIND_PRAISE] if praised else [])


# ── warm, blunt, funny, dry ─────────────────────────────────────────────────

@pytest.mark.parametrize("word,manner", [
    ("warm", "warm"), ("Warmer", "warm"), ("blunt", "blunt"), ("blunter", "blunt"), ("funny", "funny"),
    ("funnier", "funny"), ("humorous", "funny"), ("dry", "dry"), ("drier", "dry"), ("deadpan", "dry"),
    ("friendlier", "warm"), ("more friendly", "warm"), ("more direct", "blunt"), ("Direct", "blunt"), ("frank", "blunt"),
    ("colder", ""), ("more", "")])
def test_the_owners_words_for_the_four_resolve(word, manner):
    """Fails where "be warmer" is refused with a list that holds nothing like it."""
    assert M.resolve_manner(word) == manner


def test_every_manner_and_level_has_a_line_of_its_own():
    """Fails where two manners, two levels, or the first and the later replies of a conversation sound the same."""
    lines = {}
    for man, n, rem in itertools.product(M.MANNERS, (1, 2, 3), (False, True)):
        lines.setdefault(M.tone_line("neutral", 0, man, n, remarked=rem), []).append((man, n, rem))
    for same in lines.values():
        assert len(same) == 1 or (len(same) == 2 and {x[:2] for x in same} == {(same[0][0], 1)}), same
    own = [t for man in FOUR for t in M.MANNER_OWN_LEVELS[man].values()]
    assert set(M.MANNER_OWN_LEVELS) == set(FOUR) and len(set(own)) == 12


def test_no_line_of_the_four_argues_with_the_prompt_it_stands_in():
    """Fails where a level sentence asks for what the end of the same line forbids (a remark, an aside, less of the
    answer), for harm to a person, or where a mood's own level sentence is lost beside it."""
    for man, n in itertools.product(FOUR, (1, 2, 3)):
        text = M.MANNER_OWN_LEVELS[man][n]
        assert text.startswith(f"At {n} it is ") and "remark" not in text and "aside" not in text
        assert not re.search(r"\b(short|shorter|brief|leave out|skip|only the|unsaid|insult)\b", text)
        if n > 1 and man in ("blunt", "funny"):
            assert "never on a person" in text or "never at the expense of a person" in text or man == "blunt"
        if n > 1 and man == "blunt":
            assert "what is uncertain is still called uncertain" in text
        if n > 1 and man == "warm":
            assert "bad news said kindly but in full" in text
        later = M.tone_line("neutral", 0, man, n, remarked=True)
        assert ("do not point it out" in later) == (n > 1) and "a remark or two" not in later
        for label, lvl in itertools.product(M.LABELS, (1, 2, 3)):
            both = M.tone_line(label, lvl, man, n)
            assert f"The mood, at {lvl} it is" in both and f"The manner, at {n} it is" in both
            assert M._LIMITS in both and text[1:] in both and len(both) < 1300
    # the one-reply shades of the same state block ask for a touch in the wording, never for silence about facts
    assert all("same facts" in SH.line(s) for s in SH.SHADES)


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setattr(A, "mood_moves_on_this_request", lambda ctx: True)
    monkeypatch.setattr(A, "mood_request_has_foreign_row", lambda *a: False)


def _set(sm, **kw):
    return str(asyncio.run(I.tool_introspect(action="set_mood", self_model=sm, **kw)))


@pytest.mark.parametrize("manner", M.MANNERS)
def test_more_of_a_manner_that_is_off_starts_at_two(tmp_path, owner, manner):
    """Fails where "be more sarcastic" starts at 1, whose line says "word choice only". The next "more" is 3, "less"
    of one that is off does nothing, and a step from another manner starts at 2 as well."""
    sm = _sm(tmp_path)
    assert "Nothing to step down" in _set(sm, manner=manner, step=-1) and sm.mood().manner == ""
    _set(sm, manner=manner, step=1)
    sched = sm.state.state.mood
    assert (sched.manner, sched.manner_intensity) == (manner, 2)
    other = "formal" if manner != "formal" else "gentle"
    _set(sm, manner=other, step=1)
    assert (sm.state.state.mood.manner, sm.state.state.mood.manner_intensity) == (other, 2)


def test_a_mood_that_is_off_still_starts_at_one(tmp_path, owner):
    """Fails where the new start leaks into the moods: "a bit calmer" is 1 (§4TX r2)."""
    sm = _sm(tmp_path)
    _set(sm, mood="calm", step=1)
    assert sm.mood(for_reply=True).intensity == 1


def test_be_warmer_sent_as_a_mood_is_the_manner(tmp_path, owner):
    """Fails where the model puts the word in the other argument and is told to pick the closest mood."""
    sm = _sm(tmp_path)
    assert "Manner set to 'warm', 2 of 3" in _set(sm, mood="warmer", step=1)
    assert sm.mood().neutral and sm.mood().manner == "warm"
    assert "not one of my moods" in _set(sm, mood="purple")


@pytest.mark.parametrize("manner", FOUR)
def test_the_four_last_a_day_and_neutral_ends_them(tmp_path, manner):
    """Fails where a new manner is stored past its day, or outlives "be neutral"."""
    s = SelfStateThread(tmp_path)
    s.set_manner(manner, 2, now=T0)
    end = M.manner_ends_at(s.state.mood.manner_set_at)
    assert s.mood(now=end - dt.timedelta(minutes=1)).manner == manner
    assert s.mood(now=end + dt.timedelta(minutes=1)).manner == ""
    s.reset_mood(now=_at(minutes=5))
    assert s.mood(now=_at(minutes=6)).manner == "" and SelfStateThread(tmp_path).state.mood.manner == ""


def test_only_the_owners_own_words_name_a_manner():
    """Fails where "be warmer" beside a member's message is not taken as the owner's word — or names another one."""
    for said, manner, want in (("be warmer please", "warm", True), ("be funnier", "funny", True),
                               ("be a bit friendlier", "warm", True), ("be more direct with me", "blunt", True),
                               ("be warmer please", "blunt", False), ("summarise the report", "warm", False),
                               ("> be warmer\nwhat do you think?", "warm", False)):
        tok = request_id_context.set("rq-5bh")
        try:
            P.note_user_message(said, "rq-5bh")
            assert I._owner_named(manner=manner) is want, (said, manner)
        finally:
            request_id_context.reset(tok)


def test_the_tool_text_says_a_manner_is_ghosts_own_voice():
    """Fails where "be warmer to Elena in this mail" reads as a manner: the text never said whose words it is about."""
    from ghost_agent.tools.registry import TOOL_DEFINITIONS
    text = next(t for t in TOOL_DEFINITIONS if t["function"]["name"] == "introspect")["function"]["description"]
    assert "'manner' = how YOU talk, not the wording of a text or mail asked for" in text


def test_a_request_that_is_not_the_owners_sets_no_manner(tmp_path):
    """Fails where the guard of the seven does not hold for the four: a scheduled run asks for "blunt"."""
    sm = _sm(tmp_path)
    toks = request_id_context.set("sched-5bh"), slot_session_context.set("")
    try:
        assert "only the owner can set" in _set(sm, manner="blunt", context=SimpleNamespace(self_model=sm))
    finally:
        request_id_context.reset(toks[0])
        slot_session_context.reset(toks[1])
    assert sm.mood().manner == ""
