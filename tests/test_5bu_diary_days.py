"""§5BU: the diary lines of `introspect` say which day they are from, and what an old "tomorrow" means now.

The request: the owner wrote in the evening that they would like to go out "tomorrow". Next morning the overview
quoted it with no date and the agent asked whether it had happened "yesterday"."""
import datetime as dt
import time
from types import SimpleNamespace

import pytest

from ghost_agent.selfhood.schema import Experience
from ghost_agent.selfhood.model import SelfModel
from ghost_agent.tools import introspect as I

UTC = dt.timezone.utc
SAID = "2026-12-30T18:14:50Z"                    # Wed 30 Dec 20:14 in Athens
PLAN = "how is the weather tomorrow, I want to take the boat out"


@pytest.fixture(autouse=True)
def athens(monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Athens")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def _at(day, hour, minute=0, month=12, year=2026):
    """A local (UTC+2) time."""
    return dt.datetime(year, month, day, hour, minute, tzinfo=dt.timezone(dt.timedelta(hours=2)))


@pytest.mark.parametrize("now, text", [
    (_at(30, 23, 59), "today 20:14"),
    (_at(31, 0, 1), "yesterday, Wed 30 Dec 20:14"),            # four hours later, another day
    (_at(31, 23, 0), "yesterday, Wed 30 Dec 20:14"),
    (_at(1, 9, month=1, year=2027), "Wed 30 Dec 2026 20:14"),
])
def test_the_day_is_the_local_calendar_day(now, text):
    assert I._exp_day(SAID, now) == text


@pytest.mark.parametrize("bad", ["", None, "not-a-date", 1755000000])
def test_an_unreadable_stamp_gives_nothing(bad):
    assert I._exp_day(bad) == "" and I._tomorrow_was(PLAN, bad) == ""


def test_the_plan_is_ahead_in_the_morning_open_later_and_over_the_next_day():
    morning = I._tomorrow_was(PLAN, SAID, _at(31, 4, 50))
    assert "is TODAY, Thu 31 Dec" in morning and "04:50" in morning and "ask whether it is still on" in morning
    for now in (_at(31, 4, 50), _at(31, 11, 59)):                          # the dentist at 8:30 may be over
        text = I._tomorrow_was(PLAN, SAID, now)
        assert "is TODAY, Thu 31 Dec" in text and "still ahead" in text and "has not happened" not in text
    noon = I._tomorrow_was(PLAN, SAID, _at(31, 12))
    assert "is TODAY, Thu 31 Dec" in noon and "may or may not" in noon and "still ahead" not in noon
    after = I._tomorrow_was(PLAN, SAID, _at(1, 9, month=1, year=2027))
    assert "was yesterday, Thu 31 Dec: that day is over" in after
    later = I._tomorrow_was(PLAN, SAID, _at(3, 9, month=1, year=2027))
    assert "was Thu 31 Dec: that day is over" in later and "yesterday" not in later


def test_no_note_where_the_word_is_clear_missing_or_doubtful():
    assert I._tomorrow_was(PLAN, SAID, _at(30, 23)) == ""                               # same day: it still holds
    assert I._tomorrow_was("the boat is ready", SAID, _at(31, 5)) == ""
    for other in ("the day after tomorrow I sail", "the day-after-tomorrow ferry", "rename tomorrow.py"):
        assert I._tomorrow_was(other, SAID, _at(31, 5)) == ""
    assert I._tomorrow_was(PLAN, "2026-12-29T23:30:00Z", _at(31, 5)) == ""              # said at 01:30


def _row(words, at, **kw):
    return Experience(summary=kw.pop("summary", f'I worked on "{words}".'), user_first_words=words,
                      timestamp=at.astimezone(UTC).replace(tzinfo=None).isoformat() + "Z", **kw)


def test_both_kinds_of_line_in_the_overview_carry_it(tmp_path):
    """World where it fails: only one of the two renderers got the day."""
    noon = dt.datetime.now().astimezone().replace(hour=12, minute=0, second=0, microsecond=0) - dt.timedelta(days=1)
    sm = SelfModel(root=tmp_path / "self")
    for i, words in enumerate([PLAN, "a", "b", "is it windy tomorrow?"]):
        sm.autobio.append(_row(words, noon + dt.timedelta(minutes=i)))
    out = I._overview_selfhood(sm, SimpleNamespace(profile_memory=None, memory_system=None), public=False)
    lines = out.split("\n")
    early = next(l for l in lines if PLAN in l)
    listed = next(l for l in lines if "windy" in l)
    assert early.startswith("    - yesterday, ") and "earlier in that conversation the owner said" in early
    assert "(yesterday, " in listed and "ago)" in listed
    for line in (early, listed):
        assert 'that "tomorrow" is TODAY' in line
    assert "TODAY" not in next(l for l in lines if '"a"' in l)


def test_a_word_cut_off_the_quote_still_counts(tmp_path):
    """The quote holds 80 characters of the message, the summary 120: the "tomorrow" was in the part cut off."""
    words = "I have been thinking a lot about the old wooden boat, and I want to take her out tomorrow"
    noon = dt.datetime.now().astimezone().replace(hour=12, minute=0) - dt.timedelta(days=1)
    sm = SelfModel(root=tmp_path / "self")
    sm.autobio.append(_row(words[:80], noon, summary=f'I worked on "{words}".'))
    for i in range(3):
        sm.autobio.append(_row(f"line {i}", noon + dt.timedelta(minutes=i + 1)))
    out = I._overview_selfhood(sm, SimpleNamespace(profile_memory=None, memory_system=None), public=False)
    assert 'that "tomorrow" is TODAY' in next(l for l in out.split("\n") if "wooden boat" in l)


def test_an_answer_that_says_tomorrow_is_dated_once():
    old = dt.datetime.now().astimezone().replace(hour=12) - dt.timedelta(days=3)
    only = I._format_experience(_row("weather for the boat", old, answer_gist="Tomorrow looks calm."))
    assert "that day is over" in only.split("\n")[1] and "that day is over" not in only.split("\n")[0]
    assert I._format_experience(_row(PLAN, old, answer_gist="Tomorrow looks calm.")).count("that day is over") == 1


def test_a_roll_up_of_many_days_gets_no_tomorrow():
    old = dt.datetime.now().astimezone().replace(hour=12) - dt.timedelta(days=3)
    exp = _row("", old, summary="[Consolidated] weather for tomorrow, and other things")
    assert "that day is over" not in I._format_experience(exp)
    assert "that day is over" in I._format_experience(_row(PLAN, old))
