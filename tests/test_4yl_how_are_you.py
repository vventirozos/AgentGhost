"""§4YL: "how are you today?" was answered "the last 24 hours were pretty quiet" to an owner who had been
talking for hours (req 017626e6). The overview counted only background jobs, listed earlier "how are you"
turns as what we did, gave the mood's cause no date, and had its own lines quoted back as sources."""
import datetime as dt
import json
from types import SimpleNamespace

import pytest

from ghost_agent.core import autonomous_activity as AA
from ghost_agent.core import progress as P
from ghost_agent.core import quote_bound as Q
from ghost_agent.core.receipt_marks import OVERVIEW_HEALTH_LINE, OVERVIEW_USE_LINE, OVERVIEW_USE_LINE_PUBLIC
from ghost_agent.selfhood.model import SelfModel
from ghost_agent.selfhood.schema import Experience
from ghost_agent.tools import introspect as I
from ghost_agent.tools.introspect import tool_introspect


def _iso(hours_ago):
    t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours_ago)
    return t.replace(tzinfo=None).isoformat() + "Z"


def _add(sm, words, hours_ago, tools=(), **kw):
    sm.autobio.append(Experience(summary=f'I worked on "{words}".', user_first_words=words,
                                 timestamp=_iso(hours_ago), tools_used=list(tools), **kw))


@pytest.fixture
def sm(tmp_path):
    return SelfModel(root=tmp_path / "self")


def _ctx(**kw):
    return SimpleNamespace(**{"memory_dir": None, "args": None, "activity_log": None, **kw})


def _owner(text):
    return [l for l in text.split("\n") if l.startswith("With the owner")]


# ── how much the owner and I talked ─────────────────────────────────────────

async def test_a_busy_day_is_said_first_and_in_words(sm):
    for i in range(12):
        _add(sm, f"question {i} about Kos", 12 - i)
    out = await tool_introspect(action="overview", self_model=sm, context=_ctx())
    assert _owner(out) == ["With the owner in private (last 24h): 12 requests from the owner before this one, the last 60m ago "
                           "— a busy day together, not a quiet one."]
    assert out.index(OVERVIEW_HEALTH_LINE) < out.index("With the owner") < out.index("How I am:") < out.index("Jobs I ran")


@pytest.mark.parametrize("n,busy", [(I._OVERVIEW_BUSY_N - 1, False), (I._OVERVIEW_BUSY_N, True)])
def test_busy_is_decided_by_the_number(sm, n, busy):
    for i in range(n):
        _add(sm, f"q{i}", 2)
    line = I._overview_owner(sm)
    assert f": {n} requests from" in line and ("a busy day" in line) is busy


def test_asking_how_i_am_all_day_is_counted_but_is_no_busy_day(sm):
    for i in range(I._OVERVIEW_BUSY_N + 5):
        _add(sm, f"how are you {i}", 2, tools=["introspect"])
    assert f"{I._OVERVIEW_BUSY_N + 5} requests" in I._overview_owner(sm) and "busy" not in I._overview_owner(sm)


@pytest.mark.parametrize("age,busy", [(11.5, True), (12.5, False)])
def test_a_busy_stretch_long_over_is_not_called_today(sm, age, busy):
    for i in range(15):
        _add(sm, f"q{i}", age)
    assert "15 requests" in I._overview_owner(sm) and ("a busy day" in I._overview_owner(sm)) is busy


def test_one_self_question_does_not_bring_a_stretch_back(sm):
    """Review: ten requests 23 hours ago and one "how are you" since."""
    for i in range(10):
        _add(sm, f"q{i}", 23)
    _add(sm, "how are you", 1, tools=["introspect"])
    assert "11 requests" in I._overview_owner(sm) and "busy" not in I._overview_owner(sm)


def test_one_request_none_and_old_ones(sm):
    assert I._overview_owner(sm) == "With the owner in private (last 24h): no request before this one (what was asked in a public channel is not counted)."
    _add(sm, "an old one", 30)
    assert "no request before" in I._overview_owner(sm)
    _add(sm, "plan the trip", 3)
    assert I._overview_owner(sm) == "With the owner in private (last 24h): 1 request from the owner before this one, the last 3.0h ago."


def test_rows_that_are_no_request_are_not_counted(sm):
    sm.autobio.mark_session_boot(prior_session_at="")
    sm.autobio._raw_append(Experience(summary="[Consolidated] 900 earlier autobiographical entries were compacted",
                                      timestamp=_iso(1)))
    sm.autobio._raw_append(Experience(summary="x", user_first_words="SYSTEM JUDGE REJECTION: again", timestamp=_iso(1)))
    sm.autobio._raw_append(Experience(summary="x", user_first_words="undated", timestamp="not a date"))
    assert "no request before" in I._overview_owner(sm)


def test_more_than_the_scan_says_at_least(sm, monkeypatch):
    monkeypatch.setattr(I, "_OVERVIEW_OWNER_SCAN", 4)
    for i in range(6):
        _add(sm, f"q{i}", 2)
    assert ": at least 4 requests" in I._overview_owner(sm)
    sm.autobio._raw_append(Experience(summary="x", user_first_words="SYSTEM JUDGE REJECTION: again", timestamp=_iso(1)))
    assert ": at least 3 requests" in I._overview_owner(sm)          # cut at the scan, then one row is no request


def test_no_diary_is_no_line_and_a_failed_read_is_named(sm, tmp_path, monkeypatch):
    assert I._overview_owner(None) == "" == I._overview_owner(SelfModel(root=tmp_path / "off", enabled=False))

    def _boom(**kw):
        raise OSError("gone")
    monkeypatch.setattr(sm.autobio, "recent", _boom)
    line = I._overview_owner(sm)
    assert "could not be read (OSError)" in line and "no request" not in line


def test_a_diary_file_that_cannot_be_opened_is_not_a_zero(sm):
    """Review: ``recent`` swallows the error and answers []."""
    _add(sm, "plan the trip", 3)
    path = sm.autobio.path
    path.unlink()
    path.mkdir()                                    # exists, cannot be read (also as root, unlike a mode)
    assert "could not be read (IsADirectoryError)" in I._overview_owner(sm)


def test_a_repeated_request_is_counted_as_before(sm):
    for i in range(60):
        _add(sm, "continue", 61 - i)
    assert f"(×{3 * I._COLLAPSE_OVERSCAN})" in I._overview_selfhood(sm)


async def test_where_others_read_neither_the_count_nor_the_log_is_shown(sm):
    for i in range(12):
        _add(sm, f"secret {i}", 1)
    out = await I._render_overview(sm, _ctx(), public=True)
    assert "With the owner" not in out and "secret" not in out and "requests from" not in out
    assert out.endswith(OVERVIEW_USE_LINE_PUBLIC)


# ── what we did lately ──────────────────────────────────────────────────────

async def test_my_earlier_self_reports_are_not_what_we_did(sm):
    _add(sm, "plan the Kos trip", 5, answer_gist="two ferries a day")
    _add(sm, "read the report and say how you are", 4, tools=["file_system", "introspect"])
    for i in range(3):
        _add(sm, f"how are you {i}", 3 - i, tools=["introspect"], answer_gist="it was pretty quiet")
    over = await tool_introspect(action="overview", self_model=sm, context=_ctx())
    assert "pretty quiet" not in over and "how are you 2" not in over
    assert "plan the Kos trip" in over and "two ferries" in over and "say how you are" in over
    recent = await tool_introspect(action="recent", self_model=sm, context=_ctx())
    assert "how are you 2" in recent            # the work log itself still has every request


@pytest.mark.parametrize("n", [3, 6, 200])
def test_many_self_questions_do_not_push_the_work_out(sm, n):
    """Review: the filter ran after a fetch of six rows, so six "how are you" left nothing to list."""
    for i in range(4):
        _add(sm, f"trip task {i}", 9)
    for i in range(n):
        _add(sm, f"how are you {i}", 1, tools=["introspect"])
    text = I._overview_selfhood(sm)
    assert [f'I worked on "trip task {i}"' in text for i in range(4)] == [False, True, True, True]
    assert 'the owner said: "trip task 0"' in text and "how are you" not in text      # §4YT: the talk they belong to


def _call(name="introspect", **args):
    return SimpleNamespace(name=name, arguments=args)


@pytest.mark.parametrize("calls,only", [
    ([], False), (None, False), ([_call()], True), ([_call(action="overview")], True),
    ([_call(action="mood"), _call(action="set_mood", mood="content")], True),
    ([_call(action="overview"), _call("web_search", query="x")], False),
    ([_call(action="code", query="memory")], False), ([_call(action=" Manual ")], False),
    ([_call(action="changes")], False), ([_call(action="recent")], False), ([_call(action="activity")], False), ([_call(action="recall", query="Kos")], False),
    ([SimpleNamespace(name="introspect", arguments="{bad")], True)])
def test_which_turns_are_only_about_me(calls, only):
    assert I.only_self_views(calls) is only


def test_the_mark_goes_before_the_tool_names(sm):
    for mark in (True, False, None):
        sm.capture_turn(trajectory_id="t", user_request=f"mark {mark}", tool_names=["introspect"], outcome="passed",
                        final_response="ok", about_me=mark)
    text = I._overview_selfhood(sm)
    assert "mark False" in text and "mark True" not in text and "mark None" not in text
    assert [e.about_me for e in sm.autobio.recent(3)] == [True, False, None]


def _record(tmp_path, sm, action):
    from ghost_agent.core.agent import GhostAgent
    from tests.test_4kt_strikes_and_recorder import _chat_context, _collector
    ctx = _chat_context(tmp_path)
    ctx.trajectory_collector, ctx.self_model = _collector(), sm
    call = {"id": "c0", "type": "function", "function": {"name": "introspect", "arguments": json.dumps({"action": action})}}
    GhostAgent(ctx)._record_turn_trajectory(
        messages=[{"role": "user", "content": "what about you"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                  {"role": "tool", "tool_call_id": "c0", "name": "introspect", "content": "ok"}],
        final_content="fine", req_id="web-4yl", model="m")


@pytest.mark.parametrize("action,listed", [("overview", False), ("code", True)])
def test_the_turn_recorder_writes_the_mark(tmp_path, sm, action, listed):
    """The real recorder, not a row written by the test."""
    _record(tmp_path, sm, action)
    assert [e.about_me for e in sm.autobio.recent(3)] == [not listed]
    assert ("what about you" in I._overview_selfhood(sm)) is listed and ": 1 request from" in I._overview_owner(sm)


async def test_one_malformed_row_does_not_cost_the_overview(sm):
    _add(sm, "plan the Kos trip", 2)
    sm.autobio._raw_append(Experience(summary="x", user_first_words="odd", tools_used=5, timestamp=_iso(1)))
    out = await tool_introspect(action="overview", self_model=sm, context=_ctx())
    assert "2 requests from" in out and "plan the Kos trip" in out and "mood: neutral" in out


def test_a_failing_mark_never_costs_the_diary_row(tmp_path, sm, monkeypatch):
    def _boom(calls):
        raise ValueError("odd call")
    monkeypatch.setattr(I, "only_self_views", _boom)
    _record(tmp_path, sm, "overview")
    assert [e.about_me for e in sm.autobio.recent(3)] == [None]


# ── my own jobs are named as such ───────────────────────────────────────────

def test_every_view_of_the_ledger_says_chats_are_not_in_it():
    rec = [AA.ActivityRecord(ts=1000.0, phase="dream", summary="tidied")]
    for render in (AA.render_activity_brief, AA.render_activity_report):
        for records in (rec, []):
            head = render(records, now=1010.0).split("\n")[0]
            assert head.startswith("Jobs I ran in the background (last 24h") and "conversations with the owner are not counted" in head
            assert ("none recorded" in head) is (not records)


async def test_a_ledger_that_cannot_be_read_is_named_as_my_jobs(monkeypatch):
    assert "Jobs I ran in the background (24h): the activity ledger is not attached" in I._overview_activity(_ctx())
    monkeypatch.setattr(I, "_read_activity_tail", lambda log: ([], False, True))
    assert "Jobs I ran in the background (24h): the ledger read FAILED" in I._overview_activity(_ctx(activity_log=object()))


# ── the mood's cause has a date ─────────────────────────────────────────────

def _view(hours, **kw):
    from ghost_agent.selfhood.state import MoodView
    return MoodView(**{**dict(label="cheerful", intensity=1, source="auto", set_at=_iso(hours),
                              cause="the owner came back after 11 hours", manner="", manner_intensity=0,
                              manner_steps=(), held_until=""), **kw})


def test_the_cause_says_when_it_happened():
    def line(v, **kw):
        return I.mood_view_lines(v, head="mood", manner_head="manner", **kw)[0]
    assert line(_view(2)) == "mood: cheerful, 1 of 3 — the owner came back after 11 hours (at this level since 2.0h ago)"
    assert line(_view(0)) == "mood: cheerful, 1 of 3 — the owner came back after 11 hours"
    assert line(_view(2, cause="")) == "mood: cheerful, 1 of 3"
    assert line(_view(2, set_at="")) == "mood: cheerful, 1 of 3 — the owner came back after 11 hours"
    assert "ago" not in line(_view(2), public=True)
    # ``set_at`` is kept when the owner sets the same mood again: it dates the mood, not the last word
    assert "ago" not in line(_view(3, source="owner", cause="the owner said so"))


# ── the closing rule ────────────────────────────────────────────────────────

async def test_the_rule_is_last_whole_and_outside_the_cap(sm, monkeypatch):
    monkeypatch.setattr(I, "_overview_workspace", lambda ctx: "W" * (2 * I._OVERVIEW_MAX_CHARS))
    out = await tool_introspect(action="overview", self_model=sm, context=_ctx())
    assert "overview truncated" in out and out.endswith("\n\n" + OVERVIEW_USE_LINE)


async def test_markers_are_lifted_only_where_the_quote_rule_is_on(sm):
    lift = "needs a [src: …] marker"
    assert lift not in await tool_introspect(action="overview", self_model=sm, context=_ctx())
    for mode in ("append", "inline"):
        tok = Q.quote_bound_context.set(mode)
        try:
            assert (await tool_introspect(action="overview", self_model=sm, context=_ctx())).endswith(lift + ".")
            assert (await I._render_overview(sm, _ctx(), public=True)).endswith(lift + ".")
            assert lift not in await tool_introspect(action="recent", self_model=sm, context=_ctx())
        finally:
            Q.quote_bound_context.reset(tok)


async def test_a_problem_is_to_be_said_and_nothing_is_to_be_made_up():
    """Review: "name a problem only if one is listed" allowed leaving one out; "what the two of you have been
    doing" asked for something on a first conversation, and for private work in a public channel."""
    assert "needs the user, say so in plain words even in a short answer" in OVERVIEW_USE_LINE
    assert "if something is listed above, on what the two of you" in OVERVIEW_USE_LINE
    assert "the two of you" not in OVERVIEW_USE_LINE_PUBLIC and "figures" not in OVERVIEW_USE_LINE_PUBLIC
    assert "Say nothing about what you and the owner did" in OVERVIEW_USE_LINE_PUBLIC


async def test_the_step_narrator_does_not_see_the_rule(sm):
    _add(sm, "plan the Kos trip", 5)
    out = await tool_introspect(action="overview", self_model=sm, context=_ctx())
    shown = P._without_model_notices(out)
    assert "How to use this overview" not in shown and "NOT checked" not in shown
    assert "plan the Kos trip" in shown and "With the owner" in shown
    assert "How to use" not in P._without_model_notices(await I._render_overview(sm, _ctx(), public=True))
    other = "README\nHow to use this overview: pick the region first.\nRegions: north"
    assert P._without_model_notices(other) == other               # another tool's text with the same head


async def test_the_long_sections_give_way_in_order(sm, monkeypatch):
    _add(sm, "plan the Kos trip", 5)
    monkeypatch.setattr(I, "_overview_activity", lambda ctx: "A" * 6000)
    out = await tool_introspect(action="overview", self_model=sm, context=_ctx())
    assert "(action='activity' for the rest)" in out and "plan the Kos trip" in out and "'summary' for the rest" not in out
    monkeypatch.setattr(I, "_overview_activity", lambda ctx: "")
    monkeypatch.setattr(I, "_overview_selfhood", lambda *a, **k: "S" * 6000)
    out = await tool_introspect(action="overview", self_model=sm, context=_ctx())
    assert "(action='summary' for the rest)" in out and _owner(out)[0].endswith("the last 5.0h ago.")


async def test_a_long_overview_keeps_the_owners_line(sm, monkeypatch):
    for i in range(12):
        _add(sm, f"q{i}", 1)

    async def _long(ctx):
        return "L" * 6000
    monkeypatch.setattr(I, "_overview_learning", _long)
    out = await tool_introspect(action="overview", self_model=sm, context=_ctx())
    assert "12 requests from" in out and "q11" in out and "Jobs I ran" in out
    assert I._OVERVIEW_MAX_CHARS >= 3720 + len(_owner(out)[0])         # the new line is not paid for by the others
    assert "action='learning' for the rest" in out and len(out) <= I._OVERVIEW_MAX_CHARS + len(OVERVIEW_USE_LINE) + 2
