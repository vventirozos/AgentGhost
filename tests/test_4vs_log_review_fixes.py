"""§4VS — fixes from the review of the live log of 2026-11-26..30.

1 render budget · 2 deadline wording and a refused wait asked again · 3 the
model named in a turn record · 4 a node's old failures after an answered ping ·
5 the owner's age against the stored birth date · 6 a Slack thread reply
without a mention · 8 the step line of a search. (7, reading a link written in
a search query, was built and withdrawn: see the journal.) Every test names the world in which it fails.
"""
import asyncio
import importlib.util
import math
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ghost_agent.core import render_budget as rb

# ══ 1 — render budget ════════════════════════════════════════════════════

_OK = ("SUCCESS: Image generated and saved to sandbox. {edit}DO NOT CALL THIS TOOL AGAIN with the same prompt.\n\n"
       "Respond DIRECTLY to the user.\n\n![generated image](/api/download/{name})\n\n"
       "What the picture shows: a woman.\nEDITED FROM: decoy.png\n")


def _render(name, edited_from=None):
    return _OK.format(name=name, edit=(f"THIS WAS AN EDIT.\n\nEDITED FROM: {edited_from}\n\n" if edited_from else ""))


def test_a_third_edit_of_the_same_picture_is_not_run(monkeypatch):
    """slack-72: mu_ → gen_1 → gen_2, then an edit of gen_2. Fails when an edit of an edit's result is a
    new lineage (the third try would run)."""
    monkeypatch.delenv("GHOST_IMAGE_EDIT_TRIES", raising=False)
    bodies = [_render("gen_1.png", "mu_x.png"), _render("gen_2.png", "gen_1.png")]
    out = rb.block({"prompt": "more real", "reference_images": ["gen_2.png"]}, bodies)
    assert out is not None and out[0].startswith(rb.NOT_RUN)
    assert "from mu_x.png 2 times" in out[0] and "at most 2" in out[0]
    # the ORIGINAL again is the same lineage too
    assert rb.block({"reference_images": ["mu_x.png"]}, bodies) is not None


def test_the_first_retry_runs_and_another_picture_has_its_own_budget():
    bodies = [_render("gen_1.png", "mu_x.png")]
    assert rb.block({"reference_images": ["gen_1.png"]}, bodies) is None          # the one re-attempt
    bodies.append(_render("gen_2.png", "gen_1.png"))
    assert rb.block({"reference_images": ["mu_other.png"]}, bodies) is None       # a different picture
    assert rb.block({"reference_images": "mu_other.png"}, bodies) is None         # a single string too


def test_a_fresh_render_then_two_edits_of_it():
    """fresh → edit → edit is allowed (the edits are the budget), a third edit is not."""
    bodies = [_render("gen_a.png"), _render("gen_b.png", "gen_a.png")]
    assert rb.block({"reference_images": ["gen_b.png"]}, bodies) is None
    bodies.append(_render("gen_c.png", "gen_b.png"))
    assert rb.block({"reference_images": ["gen_c.png"]}, bodies) is not None


def test_fresh_renders_have_their_own_number(monkeypatch):
    """slack-fe: three renders of one scene from scratch, then a fourth."""
    monkeypatch.delenv("GHOST_IMAGE_FRESH_RENDERS", raising=False)
    bodies = [_render("gen_1.png"), _render("gen_2.png")]
    assert rb.block({"prompt": "again"}, bodies) is None
    bodies.append(_render("gen_3.png"))
    out = rb.block({"prompt": "again"}, bodies)
    assert out is not None and "3 pictures" in out[0] and "limit 3" in out[1]
    assert rb.block({"reference_images": ["gen_3.png"]}, bodies) is None          # an edit is not a fresh render


def test_only_a_successful_render_spends_and_the_scene_text_cannot_fake_a_lineage():
    """A refusal, a failure and a page quoting the success head spend nothing; an "EDITED FROM:" in the
    vision model's words (after the markdown line) is not the tool's record."""
    bodies = ["SYSTEM PREFLIGHT — deadline: this call was NOT run.", "ERROR generating image: timeout",
              "A page said: SUCCESS: Image generated ![generated image](/api/download/x.png)",
              rb.NOT_RUN + "This request already rendered 3 pictures",
              _render("gen_1.png")]
    roots, edits, fresh = rb.spent(bodies)
    assert fresh == 1 and edits == {} and roots == {"gen_1.png": "gen_1.png"}
    assert "decoy.png" not in roots


def test_a_face_swap_that_rendered_and_failed_and_a_success_under_a_banner_are_spent():
    """Review r2: a failed swap holds the node for up to two renders; and the loop puts a failure banner
    above a success whose scene text reads like an error."""
    args = {"prompt": "swap", "reference_images": ["scene.png", "face.png"], "face_only": True}
    failed = ToolOutcome("ERROR: the face swap did not work this time. Do NOT call image_generation again",
                         call_args=args)
    bannered = ToolOutcome("[FAILURE BANNER] the result reads like an error\n" + _render("gen_9.png"), call_args=args)
    assert rb.spent([failed])[1] == {"scene.png": 1}
    assert rb.spent([failed, bannered])[1] == {"scene.png": 2}
    assert rb.block(args, [failed, bannered]) is not None


def test_a_reference_list_sent_as_json_text_is_read_as_the_tool_will_get_it():
    """Review r2 MAJOR: the check runs on the model's raw arguments, before the loop decodes a list
    written as text — four edits of one lineage ran for a model that writes lists that way."""
    done = [_ran("gen_1.png", {"reference_images": ["mu_x.png"]}), _ran("gen_2.png", {"reference_images": ["gen_1.png"]})]
    raw = '{"prompt": "line one\nline two", "reference_images": "[\\"gen_2.png\\"]"}'
    assert rb.first_reference(raw) == "gen_2.png" and rb.block(raw, done) is not None
    assert rb.block({"reference_images": '["gen_2.png"]'}, done) is not None
    assert rb.first_reference({"reference_images": "[broken"}) == "_broken"          # not a list: a (strange) name


def test_the_numbers_are_settings_and_zero_switches_one_off(monkeypatch):
    bodies = [_render("gen_1.png", "a.png"), _render("gen_2.png", "gen_1.png"), _render("gen_3.png", "gen_2.png")]
    monkeypatch.setenv("GHOST_IMAGE_EDIT_TRIES", "0")
    assert rb.block({"reference_images": ["gen_3.png"]}, bodies) is None
    monkeypatch.setenv("GHOST_IMAGE_EDIT_TRIES", "4")
    assert rb.block({"reference_images": ["gen_3.png"]}, bodies) is None
    monkeypatch.setenv("GHOST_IMAGE_EDIT_TRIES", "3")
    assert rb.block({"reference_images": ["gen_3.png"]}, bodies) is not None
    monkeypatch.setenv("GHOST_IMAGE_EDIT_TRIES", "junk")                           # unreadable = the default
    assert rb.edit_tries() == 2


def test_arguments_as_json_text_and_under_a_synonym_and_synthetic_rows_skipped():
    bodies = rb.bodies_of([{"content": _render("gen_1.png", "a.png")},
                           {"content": _render("gen_2.png", "gen_1.png"), "_synthetic": True},
                           {"content": _render("gen_3.png", "gen_1.png")}, "not a row"])
    assert len(bodies) == 2
    assert rb.block('{"prompt": "x", "input_image": "sub/gen_3.png"}', bodies) is not None
    assert rb.block("not json", bodies) is None and rb.first_reference({"reference_images": []}) == ""


def test_the_tool_and_the_budget_agree_on_the_reference_names():
    from ghost_agent.tools.image_gen import _REF_KEYS
    assert tuple(rb.REF_KEYS) == tuple(_REF_KEYS)


def test_the_budget_and_the_loop_read_the_same_markdown_line():
    from ghost_agent.core.agent import _GENERATED_IMAGE_LINE_RE
    assert rb._GENERATED_RE.pattern == _GENERATED_IMAGE_LINE_RE.pattern


# ══ 2 — the deadline ═════════════════════════════════════════════════════

def test_the_deadline_line_says_at_least():
    from ghost_agent.core.agent import client_deadline_line
    assert client_deadline_line(1800) == "30 min, at least 5 min kept for the reply"
    assert client_deadline_line(3600, math.inf).startswith("60 min, at least 5 min kept for the reply")


# ══ 3 — the model in a turn record ═══════════════════════════════════════

def test_the_served_model_is_the_file_the_server_named(monkeypatch):
    from ghost_agent.core import model_boot as mb
    monkeypatch.setitem(mb._state, "last", {"server_model": "Inkling-2-Mini-Unbound-v2.1-Q4_K_M.gguf",
                                             "profile": "inkling2"})
    assert mb.served_model_record() == {"server_model": "Inkling-2-Mini-Unbound-v2.1-Q4_K_M", "profile": "inkling2"}
    monkeypatch.setitem(mb._state, "last", {"profile": "generic"})      # no model named: the caller keeps its label
    assert mb.served_model_record() == {}
    monkeypatch.setitem(mb._state, "last", {})
    assert mb.served_model_record() == {}


# ══ 4 — a node that answered a ping since ════════════════════════════════

def test_old_failures_after_an_answered_ping_read_as_reachable():
    from ghost_agent.tools.introspect import _node_reading
    now = 1_000_000.0
    st = {"state": "closed", "failures": 2, "last_success_at": now - 32 * 3600,
          "last_failure_at": now - 16 * 3600, "last_ping_ok_at": now - 60}
    out = _node_reading(st, now)
    assert "answered pings since with no new failure" in out and "then 2 failed" not in out
    assert "answering (" not in out and out.endswith("last completed real call 32 h ago")
    assert "32 h ago" in out and "16 h ago" in out and "last ping 1 min ago" in out


def test_one_answered_ping_right_after_a_failure_changes_nothing():
    """A saturated node answers a ping in under a second while its real calls time out."""
    from ghost_agent.tools.introspect import PING_FRESH_S, PING_RECOVERY_S, _node_reading
    assert (PING_RECOVERY_S, PING_FRESH_S) == (600.0, 300.0)             # ten minutes of pings; the last one recent
    now = 1_000_000.0
    st = {"state": "closed", "failures": 2, "last_success_at": now - 7200, "last_failure_at": now - 10,
          "last_ping_ok_at": now - 3}
    assert _node_reading(st, now) == "last completed call 2 h ago, then 2 failed call(s)"
    st["last_failure_at"], st["last_ping_ok_at"] = now - PING_RECOVERY_S - 60, now - 61       # 1 s short
    assert "then 2 failed call(s)" in _node_reading(st, now)
    st["last_ping_ok_at"] = now - 60                                                          # exactly enough
    assert "answered pings since" in _node_reading(st, now)
    st["last_ping_ok_at"] = now - PING_RECOVERY_S                                             # …but it stopped answering
    st["last_failure_at"] = now - 3 * PING_RECOVERY_S
    assert "then 2 failed call(s)" in _node_reading(st, now)


def test_an_open_or_half_open_node_that_outlasted_its_failures_on_pings_reads_as_past():
    """Review r2 MAJOR: the breaker closes only on a real call, so a node nothing calls stayed
    "NOT answering" a day after a restart that cost three pings."""
    from ghost_agent.tools.introspect import _node_reading
    now = 1_000_000.0
    for state, old in (("open", "NOT answering"), ("half_open", "failed earlier")):
        st = {"state": state, "failures": 3, "open_since": now - 16 * 3600, "last_failure_at": now - 16 * 3600,
              "last_ping_ok_at": now - 10}
        out = _node_reading(st, now)
        assert out == ("3 call(s) failed 16 h ago; it has answered pings since with no new failure "
                       "(last ping under a minute ago); no completed real call yet")
        st["last_ping_ok_at"] = now - 16 * 3600 + 30                    # one ping right after the trip
        assert _node_reading(st, now).startswith(old)


def test_a_failed_ping_restarts_the_clock_end_to_end():
    """The breaker's own records, driven: failures, eleven minutes of answered pings, then a failure."""
    from ghost_agent.core import llm
    from ghost_agent.tools.introspect import _node_reading
    cb = llm.NodeCircuitBreaker()
    t = [1_000_000.0]
    real = llm.__dict__.get("time")
    import time as _time
    orig = _time.time
    _time.time = lambda: t[0]
    try:
        cb.record_failure("http://n"); cb.record_failure("http://n")
        t[0] += 660
        cb.record_ping_ok("http://n")
        assert "answered pings since" in _node_reading(cb.get_status()["http://n"], t[0])
        t[0] += 45
        cb.record_failure("http://n")
        t[0] += 45
        cb.record_ping_ok("http://n")
        assert "answered pings since" not in _node_reading(cb.get_status()["http://n"], t[0])
    finally:
        _time.time = orig


def test_a_ping_before_the_failures_or_an_open_node_changes_nothing():
    from ghost_agent.tools.introspect import _node_reading
    now = 1_000_000.0
    st = {"state": "closed", "failures": 2, "last_success_at": now - 7200,
          "last_failure_at": now - 60, "last_ping_ok_at": now - 600}
    assert _node_reading(st, now) == "last completed call 2 h ago, then 2 failed call(s)"
    st = {"state": "open", "failures": 3, "open_since": now - 30, "last_failure_at": now - 30,
          "last_ping_ok_at": now - 1}
    assert _node_reading(st, now).startswith("NOT answering")
    st = {"state": "closed", "failures": 0, "last_success_at": now - 60, "last_ping_ok_at": now - 1}
    assert _node_reading(st, now).startswith("answering (")


def test_an_answered_ping_is_recorded_without_vouching_for_the_node():
    from ghost_agent.core.llm import NodeCircuitBreaker as CircuitBreaker
    cb = CircuitBreaker()
    cb.record_failure("http://n")
    cb.record_failure("http://n")
    before = dict(cb.get_status()["http://n"])
    t0 = time.time()
    cb.record_ping_ok("http://n")
    cb.record_ping_ok("http://never-called")                            # no entry is made for a node with no traffic
    assert "http://never-called" not in cb.get_status()
    st = cb.get_status()["http://n"]
    assert st["last_ping_ok_at"] >= t0
    assert st["failures"] == before["failures"] == 2 and st["state"] == before["state"]
    assert "last_success_at" not in st


@pytest.mark.parametrize("label,real", [("keepalive", False), ("warmup", False), ("", True), ("stream", True)])
def test_only_a_heartbeat_takes_the_ping_branch(label, real):
    """`_on_node_success` driven directly: a real call resets the breaker, a heartbeat only stamps it."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from ghost_agent.core import llm
    cb = llm.NodeCircuitBreaker()
    cb.record_failure("http://n")
    client = SimpleNamespace(circuit_breaker=cb, throughput=MagicMock(), node_throughput=MagicMock())
    resp = MagicMock()
    resp.json.return_value = {"choices": [{"message": {"content": "ok"}}], "usage": {}}
    try:
        llm.LLMClient._on_node_success(client, {"url": "http://n", "model": "m"}, resp, "worker", label)
    except Exception:  # noqa: BLE001 — the throughput bookkeeping after the breaker lines is not under test
        pass
    st = cb.get_status()["http://n"]
    assert (st["failures"] == 0) is real and ("last_success_at" in st) is real
    assert ("last_ping_ok_at" in st) is (not real)


# ══ 5 — the owner's age ══════════════════════════════════════════════════

def _profile(tmp_path, birth="1985-03-14"):
    from ghost_agent.memory.profile import ProfileMemory
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = ProfileMemory(tmp_path)
    if birth:
        p.update("root", "birthdate", birth)
    return p


def _age_now(birth_year, month, day):
    import datetime
    t = datetime.date.today()
    return t.year - birth_year - ((t.month, t.day) < (month, day))


def test_an_age_that_contradicts_the_birth_date_is_not_written(tmp_path):
    p = _profile(tmp_path)
    real = _age_now(1985, 3, 14)
    out = p.update("root", "age", f"{real + 1} years old")
    assert out.startswith("Error: CONFLICT") and f"says {real + 1}" in out and f"age {real}" in out
    assert "age" not in p.load_raw()["root"]
    assert p.update("root", "age", str(real + 5)).startswith("Error: CONFLICT")
    assert "age:" not in p.get_context_string()


def test_an_age_that_agrees_is_not_stored_twice(tmp_path):
    p = _profile(tmp_path)
    real = _age_now(1985, 3, 14)
    out = p.update("root", "age", str(real))
    assert out.startswith("Unchanged:") and "age" not in p.load_raw()["root"]


def test_without_a_birth_date_or_a_readable_age_the_write_is_as_before(tmp_path):
    p = _profile(tmp_path, birth="")
    assert p.update("root", "age", "47").startswith("Synchronized")
    q = _profile(tmp_path / "q")
    assert q.update("root", "age", "between 40 and 50").startswith("Synchronized")     # two numbers: not judged
    assert q.update("relationships", "age", "12").startswith("Synchronized")           # another category


def test_an_approximate_birth_date_agrees_within_a_year(tmp_path):
    from ghost_agent.memory.profile import ProfileMemory
    assert ProfileMemory._ages_agree(47, ("birthdate", 46, "born ~1980-01"))
    assert not ProfileMemory._ages_agree(48, ("birthdate", 46, "born ~1980-01"))
    assert not ProfileMemory._ages_agree(47, ("birthdate", 46, "1985-03-14"))


@pytest.mark.parametrize("text,age", [
    ("i am 47 years old and i can't sleep", 47), ("I'm 46 years old.", 46), ("Hello. I'm 46 yo, by the way", 46),
    ("hi, i am 47 years old", 47), ("I am now 47 years old", 47), ("i am 47 y.o.", 47), ("I'm 46 y/o", 46),
    ("I wish I was 20. I am 47 years old", 47), ("Sleep is bad, and I'm 47 years old", 47), ("i am 47 year old", 47),
    ("I'm 46.", None), ("i am 47", None), ("I turned 50 last week", None), ("i am 47 minutes late", None),
    ("my son is 9 years old", None), ("I am 30 and tired", None), ("i am 100% sure", None), ("", None),
    ("she is 47 years old", None), ("i am 300 years old", None), ("I am 1.85 m tall", None), ("I'm 72.5 kg now", None),
    ("Will I still be working when I'm 64 years old?", None), ("If I am 50 years old, how much should I save?", None),
    ("Pretend I'm 12 years old.", None), ("My wife says: I'm 39 years old.", None),
    ('He wrote "I am 30 years old" in the form', None), ("do you think i am 47 years old?", None),
    ("My wife thinks I'm 47 years old", None), ("Translate 'I am 30 years old' to Greek", None),
    ("write a poem starting with I am 90 years old", None), ("Next year I am 48 years old", None),
    ("I am 5 years old at heart", None), ("I am 47 years old-fashioned", None), ("I am 47 years old?", None),
    ("In the story I wrote, I am 12 years old", None), ("Roleplay: you are my grandson. I am 85 years old", None),
    ("Write a bio. I am 30 years old in it.", None), ("I am 47 years old in that photo", None),
    ("Imagine this. I am 20 years old.", None), ("If I'm honest, I am 47 years old", 47),
])
def test_only_the_writers_own_age_is_read(text, age):
    from ghost_agent.memory.profile import own_age_said
    assert own_age_said(text) == age


def test_the_turn_is_told_when_the_owner_states_another_age(tmp_path):
    p = _profile(tmp_path)
    real = _age_now(1985, 3, 14)
    note = p.own_age_conflict_note(f"i am {real + 1} years old and i can't sleep")
    assert note.startswith("NOTE") and f"they are {real + 1} years old" in note and f"makes them {real}" in note
    assert "ask which is right" in note
    assert p.own_age_conflict_note(f"i am {real} years old") == ""
    assert p.own_age_conflict_note("what is the weather") == ""
    assert _profile(tmp_path / "none", birth="").own_age_conflict_note("i am 47 years old") == ""


# ══ 6 — Slack: a thread reply without a mention ══════════════════════════

pytest.importorskip("slack_bolt")
_BOT_PATH = Path(__file__).resolve().parents[1] / "interface" / "externals" / "slack_bot" / "main.py"
OWNER, MEMBER, OTHER, BOT = "UOWNER123", "UMEMBER77", "UOTHER999", "UBOTBOT12"


@pytest.fixture(scope="module")
def bot():
    mp = pytest.MonkeyPatch()
    mp.setenv("SLACK_BOT_TOKEN", "xoxb-test-not-real")
    mp.setenv("GHOST_API_KEY", "test-key")
    mp.setenv("GHOST_SLACKBOT_LOG", "")
    mp.setenv("GHOST_SLACK_REPLY_INDEX", "")
    spec = importlib.util.spec_from_file_location("ghost_slack_bot_4vs_test", _BOT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    mp.undo()


@pytest.fixture()
def slack(bot, monkeypatch, tmp_path):
    bot._SEEN_MESSAGES.clear()
    bot._ANSWERED_THREADS.clear()
    monkeypatch.setattr(bot, "OWNER_ID", OWNER)
    monkeypatch.setattr(bot, "BOT_USER_ID", BOT)
    monkeypatch.setattr(bot, "OPEN_CHANNEL", True)
    monkeypatch.setattr(bot, "BOT_TEAM_IDS", {"T1"})
    monkeypatch.setattr(bot, "MAINTENANCE_FILE", str(tmp_path / "sys" / "maint"))
    monkeypatch.setattr(bot, "_process_message", AsyncMock())
    monkeypatch.setattr(bot, "build_thread_context", AsyncMock(return_value=[{"role": "user", "content": "hi"}]))
    yield bot
    bot._ANSWERED_THREADS.clear()


def _mention(bot, user=MEMBER, ts="100.0", thread=None):
    ev = {"user": user, "text": f"<@{BOT}> here?", "channel": "C1", "ts": ts, "team": "T1"}
    if thread:
        ev["thread_ts"] = thread
    asyncio.run(bot.handle_mention(ev, AsyncMock()))


def _reply(bot, user=MEMBER, ts="101.0", thread="100.0", **extra):
    say = AsyncMock()
    ev = {"user": user, "text": "Replace the girl in this image", "channel": "C1", "channel_type": "channel",
          "ts": ts, "thread_ts": thread, "team": "T1", **extra}
    asyncio.run(bot.handle_direct_message(ev, say))
    return say


def test_an_unmentioned_reply_in_an_answered_thread_gets_one_hint(slack):
    """The live case: mention, answer, then the request with a picture and no mention."""
    _mention(slack)
    say = _reply(slack, subtype="file_share", files=[{"id": "F1"}])
    assert say.await_count == 1
    assert say.await_args.kwargs == {"text": slack.THREAD_HINT_TEXT, "thread_ts": "100.0"}
    assert slack._process_message.await_count == 1                      # the mention only: the reply is NOT sent on
    assert _reply(slack, ts="102.0").await_count == 0                   # once per thread and person


def test_no_hint_for_anyone_else_or_anywhere_else(slack):
    _mention(slack)
    assert _reply(slack, user=OTHER).await_count == 0                   # another person talking in the thread
    assert _reply(slack, thread="555.0").await_count == 0               # a thread the bot never answered
    assert _reply(slack, thread=None).await_count == 0                  # a top-level channel message
    assert _reply(slack, bot_id="B1").await_count == 0                  # a bot
    assert _reply(slack, subtype="message_changed").await_count == 0    # an edit
    assert _reply(slack, text=f"<@{BOT}> do it").await_count == 0       # a mention: the mention handler's
    assert _reply(slack, team="T2", user_team="T2").await_count == 0    # another workspace
    # none of those used the one hint up
    assert _reply(slack, ts="109.0").await_count == 1


def test_no_hint_under_maintenance_or_the_owner_lock(slack, monkeypatch):
    _mention(slack)
    monkeypatch.setattr(slack, "maintenance_text", lambda: "back soon")
    assert _reply(slack).await_count == 0
    monkeypatch.setattr(slack, "maintenance_text", lambda: None)
    monkeypatch.setattr(slack, "OPEN_CHANNEL", False)
    assert _reply(slack).await_count == 0
    monkeypatch.setattr(slack, "OPEN_CHANNEL", True)
    assert _reply(slack).await_count == 1


def test_a_mention_under_maintenance_does_not_arm_the_hint(slack, monkeypatch):
    monkeypatch.setattr(slack, "maintenance_text", lambda: "back soon")
    _mention(slack)
    monkeypatch.setattr(slack, "maintenance_text", lambda: None)
    assert _reply(slack).await_count == 0


def test_the_answered_threads_are_bounded(slack, monkeypatch):
    monkeypatch.setattr(slack, "_ANSWERED_THREADS_MAX", 3)
    for i in range(6):
        slack.note_answered_thread("C1", f"{i}.0", MEMBER)
    assert list(slack._ANSWERED_THREADS) == ["C1:3.0", "C1:4.0", "C1:5.0"]
    slack.note_answered_thread("D1", "9.0", MEMBER)                     # a DM is not a channel thread
    assert "D1:9.0" not in slack._ANSWERED_THREADS


# ══ 8 — the step line of a search ════════════════════════════════════════

_RESULTS = ("### 1. PostgreSQL: The World's Most Advanced Open Source Database\nPostgreSQL is released under an "
            "open source licence.\n[Source: https://postgresql.org]\n\n### 2. PostgreSQL 19 Released!\n"
            "Nov 19 2026.\n[Source: https://x.example.org]")


def test_the_narrator_sees_a_search_as_a_list_of_titles():
    """Fails when the first 200 characters (the first result's snippet) are what it is shown."""
    from ghost_agent.core.progress import shown_calls
    res = shown_calls([{"tool": "web_search", "args": {"query": "latest postgresql"}, "result": _RESULTS}])[0]["result"]
    assert res.startswith("2 search result(s) listed. Their titles: ")
    assert "PostgreSQL 19 Released!" in res and "open source licence" not in res


def test_the_digest_keeps_the_negative_check_alive():
    """Review r1 MAJOR: "…not the answer" in the digest let "found nothing relevant" through for every
    search. The digest carries no negative of its own; the tool's low-relevance note still does."""
    from ghost_agent.core.progress import _NEGATIVE_RE, reject_reason, shown_calls
    line = "I searched for the latest PostgreSQL version but found nothing relevant."
    res = shown_calls([{"tool": "web_search", "args": {"query": "q"}, "result": _RESULTS}])[0]["result"]
    assert not _NEGATIVE_RE.search(res)
    assert reject_reason(line, "", res, "") == "a negative it was not shown"
    low = "NOTE: none of these results matches the query well.\n\n" + _RESULTS
    res = shown_calls([{"tool": "web_search", "args": {"query": "q"}, "result": low}])[0]["result"]
    assert res.startswith("The tool's note: NOTE: none of these results matches") and "2 search result(s)" in res
    assert reject_reason(line, "", res, "") == ""


def test_a_read_pages_headings_are_not_results_and_a_page_only_result_is_no_list():
    from ghost_agent.core.progress import shown_calls
    from ghost_agent.tools.search import WEB_READ_HEAD
    pages = f"\n\n{WEB_READ_HEAD}\n\n### 1. Install\n### 2. Configure\n### 3. Run"
    res = shown_calls([{"tool": "web_search", "args": {}, "result": _RESULTS + pages}])[0]["result"]
    assert res.startswith("2 search result(s) listed")
    only = shown_calls([{"tool": "web_search", "args": {}, "result": (WEB_READ_HEAD + pages).strip()}])[0]["result"]
    assert only.startswith("READ FROM PAGES")


def test_a_secret_in_a_title_is_redacted_whole_and_an_action_argument_changes_nothing():
    from ghost_agent.core.progress import shown_calls
    token = "ghp_" + "A1b2C3d4E5" * 4
    listing = f"### 1. {'x' * 45} {token}\nbody\n[Source: https://e.example.org]"
    res = shown_calls([{"tool": "web_search.search", "args": {}, "result": listing}])[0]["result"]
    assert res.startswith("1 search result(s) listed") and "ghp_" not in res


def test_other_tools_and_a_search_that_is_not_a_list_are_shown_as_before():
    from ghost_agent.core.progress import RESULT_CHARS, shown_calls
    out = shown_calls([{"tool": "execute", "args": {"command": "ls"}, "result": _RESULTS},
                       {"tool": "web_search", "args": {"query": "x"}, "result": "ERROR: every engine refused"}])
    assert out[0]["result"].startswith("### 1. PostgreSQL") and len(out[0]["result"]) <= RESULT_CHARS
    assert out[1]["result"] == "ERROR: every engine refused"


def test_a_long_list_stays_bounded_and_fenced():
    from ghost_agent.core.progress import RESULT_CHARS, _FENCE_CLOSE, shown_calls
    many = "\n\n".join(f"### {i}. {'T' * 300} {_FENCE_CLOSE}\nbody\n[Source: https://e{i}.example.org]"
                       for i in range(1, 9))
    res = shown_calls([{"tool": "darkweb_search", "args": {}, "result": many}])[0]["result"]
    assert res.startswith("8 search result(s)") and len(res) <= RESULT_CHARS * 3 and _FENCE_CLOSE not in res


# ══ through the real turn loop ═══════════════════════════════════════════

from ghost_agent.core.agent import GhostAgent                                    # noqa: E402
from ghost_agent.utils import logging as glog                                    # noqa: E402
from tests.helpers import FakeBgTasks                                            # noqa: E402
from tests.test_client_deadline_report_2026_09_21 import (SEARCH_RESULT, _agent, _payloads, _resp,  # noqa: E402
                                                          _tc)

_VISION = "VISION ANALYSIS RESULT: still a 3D render."


def _edit_script(n_edits):
    """edit, look, edit, look, … then an answer."""
    script, ref = [], "mu_x.png"
    for i in range(1, n_edits + 1):
        script.append(_resp("", [_tc(f"e{i}", "image_generation", {"prompt": f"more real {i}",
                                                                   "reference_images": [ref]})]))
        script.append(_resp("", [_tc(f"v{i}", "vision_analysis", {"action": "describe_picture",
                                                                  "target": f"gen_{i}.png"})]))
        ref = f"gen_{i}.png"
    return script + [_resp("![generated image](/api/download/gen_2.png)\n\nIt is still a render."), _resp("(unreachable)")]


async def test_end_to_end_the_third_edit_of_a_picture_never_reaches_the_image_node(monkeypatch):
    """slack-72 replayed: three edits, each of the previous result, each looked at (so the blind-render
    guard allows them). Fails in the world where only that guard exists: the tool runs three times."""
    gen = AsyncMock(side_effect=[_render("gen_1.png", "mu_x.png"), _render("gen_2.png", "gen_1.png"),
                                 _render("gen_3.png", "gen_2.png")])
    agent, ctx = _agent(monkeypatch, _edit_script(3),
                        tools={"image_generation": gen, "vision_analysis": AsyncMock(return_value=_VISION)})
    out, _, _ = await agent.handle_chat({"messages": [{"role": "user", "content": "make it photorealistic"}]},
                                        FakeBgTasks())
    assert gen.await_count == 2
    text = "\n".join(str(m.get("content")) for p in _payloads(ctx) for m in p)
    assert rb.NOT_RUN in text and "already rendered from mu_x.png 2 times" in text
    assert "gen_2.png" in out


async def test_end_to_end_two_edits_run(monkeypatch):
    gen = AsyncMock(side_effect=[_render("gen_1.png", "mu_x.png"), _render("gen_2.png", "gen_1.png")])
    agent, ctx = _agent(monkeypatch, _edit_script(2),
                        tools={"image_generation": gen, "vision_analysis": AsyncMock(return_value=_VISION)})
    await agent.handle_chat({"messages": [{"role": "user", "content": "make it photorealistic"}]}, FakeBgTasks())
    assert gen.await_count == 2
    assert rb.NOT_RUN not in "\n".join(str(m.get("content")) for p in _payloads(ctx) for m in p)


_SLEEP = {"operation": "interact", "actions": [{"action": "sleep", "ms": 60000}, {"action": "screenshot"}]}


async def test_end_to_end_a_refused_wait_asked_again_ends_the_tool_calls(monkeypatch):
    """slack-3c: the refused render was re-issued 13 s later. The second refusal says FINAL and the next
    turn runs with tools off — the search it asks for never runs."""
    monkeypatch.setattr(glog, "request_remaining_s", lambda rid: 330.0)
    browser, search = AsyncMock(return_value="--- BROWSER RESULT ---\nSTATUS: OK"), AsyncMock(return_value=SEARCH_RESULT)
    agent, ctx = _agent(monkeypatch, [
        _resp("Waiting.", [_tc("c0", "browser", _SLEEP)]),
        _resp("Waiting again.", [_tc("c1", "browser", _SLEEP)]),
        _resp("Nothing was captured.", [_tc("c2", "web_search", {"query": "x"})]),
        _resp("Nothing was captured: the wait did not fit the time left."),
        _resp("(unreachable)"),
    ], tools={"browser": browser, "web_search": search})
    out, _, _ = await agent.handle_chat({"messages": [{"role": "user", "content": "render the scene"}]}, FakeBgTasks())
    text = "\n".join(str(m.get("content")) for p in _payloads(ctx) for m in p)
    assert browser.await_count == 0 and search.await_count == 0
    assert "second wait in a row refused for time" in text
    assert "Nothing was captured" in out


async def test_end_to_end_one_refused_wait_leaves_the_tools_on(monkeypatch):
    monkeypatch.setattr(glog, "request_remaining_s", lambda rid: 330.0)
    browser, search = AsyncMock(return_value="--- BROWSER RESULT ---\nSTATUS: OK"), AsyncMock(return_value=SEARCH_RESULT)
    agent, ctx = _agent(monkeypatch, [
        _resp("Waiting.", [_tc("c0", "browser", _SLEEP)]),
        _resp("Searching instead.", [_tc("c1", "web_search", {"query": "x"})]),
        _resp("Done from the search."),
        _resp("(unreachable)"),
    ], tools={"browser": browser, "web_search": search})
    await agent.handle_chat({"messages": [{"role": "user", "content": "render the scene"}]}, FakeBgTasks())
    text = "\n".join(str(m.get("content")) for p in _payloads(ctx) for m in p)
    assert search.await_count == 1 and "second wait in a row refused for time" not in text


async def test_end_to_end_two_waits_refused_in_one_batch_are_not_a_repeat(monkeypatch):
    """The model has not read the first refusal when it issued the second call of the same batch."""
    monkeypatch.setattr(glog, "request_remaining_s", lambda rid: 330.0)
    browser, search = AsyncMock(return_value="--- BROWSER RESULT ---\nSTATUS: OK"), AsyncMock(return_value=SEARCH_RESULT)
    agent, ctx = _agent(monkeypatch, [
        _resp("Waiting.", [_tc("c0", "browser", _SLEEP), _tc("c1", "browser", {**_SLEEP, "url": "http://b"})]),
        _resp("Searching instead.", [_tc("c2", "web_search", {"query": "x"})]),
        _resp("Done from the search."),
        _resp("(unreachable)"),
    ], tools={"browser": browser, "web_search": search})
    await agent.handle_chat({"messages": [{"role": "user", "content": "render the scene"}]}, FakeBgTasks())
    text = "\n".join(str(m.get("content")) for p in _payloads(ctx) for m in p)
    assert search.await_count == 1 and "second wait in a row refused for time" not in text


async def test_end_to_end_the_owner_turn_carries_the_age_note_and_a_members_does_not(monkeypatch, tmp_path):
    from ghost_agent.utils.logging import requester_role_context
    real = _age_now(1985, 3, 14)
    for role, present in (("owner", True), ("member", False)):
        agent, ctx = _agent(monkeypatch, [_resp("Sleep hygiene helps."), _resp("(unreachable)")])
        ctx.profile_memory = _profile(tmp_path / role)
        await agent.handle_chat({"messages": [{"role": "user", "content": f"i am {real + 1} years old and i sleep badly"}]},
                                FakeBgTasks(), request_id=f"web-4vs-{role}", requester_role=role)
        text = "\n".join(str(m.get("content")) for p in _payloads(ctx) for m in p)
        assert (f"the profile's birth date (1985-03-14) makes them {real}" in text) is present, role


def test_the_turn_record_names_the_model_that_answered(monkeypatch, tmp_path):
    """Fails in the world where the row keeps the label the client sent."""
    from ghost_agent.core import model_boot as mb
    from tests.test_4kt_strikes_and_recorder import _chat_context, _collector
    ctx = _chat_context(tmp_path)
    ctx.trajectory_collector = _collector()
    agent = GhostAgent(ctx)
    monkeypatch.setitem(mb._state, "last", {"server_model": "/models/Some-Model-Q4.gguf", "profile": "generic"})
    agent._record_turn_trajectory(messages=[{"role": "user", "content": "x"}], final_content="y", req_id="r",
                                  model="qwen3.8-27b")
    row = ctx.trajectory_collector.append.call_args.args[0]
    assert row.model == "Some-Model-Q4"
    assert row.extra["model_label"] == "qwen3.8-27b" and row.extra["model_profile"] == "generic"
    monkeypatch.setitem(mb._state, "last", {})                          # nothing known: the label stands
    agent._record_turn_trajectory(messages=[{"role": "user", "content": "x"}], final_content="y", req_id="r",
                                  model="qwen3.8-27b")
    row = ctx.trajectory_collector.append.call_args.args[0]
    assert row.model == "qwen3.8-27b" and "model_label" not in (row.extra or {})


# ══ review round 1 ═══════════════════════════════════════════════════════

from ghost_agent.tools.outcome import ToolOutcome                               # noqa: E402


def _ran(name, args, edited_from=None):
    """A result as the loop stores it: the tool's text with the call's arguments on it."""
    return ToolOutcome(_render(name, edited_from), call_args=args)


@pytest.mark.parametrize("ref", ["Screenshot 2026-11-28 at 10.12.33.png", "me (1).jpg", "IMG_1.JPG"])
def test_a_name_with_a_space_or_a_bracket_is_counted_like_any_other(ref):
    """Review r1 MAJOR: `EDITED FROM: (\\S+)` did not match a name with a space, and the tool writes
    `me _1_.jpg` for `me (1).jpg` — six edits of such a file ran."""
    done = [_ran("gen_1.png", {"prompt": "a", "reference_images": [ref]}),
            _ran("gen_2.png", {"prompt": "b", "reference_images": [ref]})]
    assert rb.block({"prompt": "c", "reference_images": [ref]}, done) is not None
    assert rb.block({"prompt": "c", "reference_images": ["GEN_2.PNG"]}, done) is not None     # the result, any case
    assert rb.block({"prompt": "c", "reference_images": ["sub/gen%5F2.png"]}, done) is not None


def test_a_new_scene_around_an_upload_spends_that_pictures_budget():
    """Review r1 MAJOR: `subjects` + one reference (or two references without keep_first) writes no
    `EDITED FROM` line, so the result was booked as a fresh render and the call, which names a reference,
    was only ever checked against the edit count: eight ran."""
    args = {"prompt": "on a beach", "subjects": ["Elena"], "reference_images": ["mu_room.png"]}
    done = [_ran("gen_1.png", args), _ran("gen_2.png", args)]
    assert rb.spent(done)[1] == {"mu_room.png": 2} and rb.spent(done)[2] == 0
    assert rb.block(args, done) is not None
    assert rb.block({"prompt": "a cat"}, done) is None                               # nothing was rendered from nothing


def test_without_arguments_on_the_row_the_tools_own_line_is_the_record():
    done = [_render("gen_1.png", "a file (2).png"), _render("gen_2.png", "gen_1.png")]
    assert rb.block({"reference_images": ["a file (2).png"]}, done) is not None


def test_the_loop_hands_the_budget_the_calls_arguments():
    rows = [{"content": _ran("gen_1.png", {"reference_images": ["a b.png"]})},
            {"content": "plain text"}, {"content": _ran("x.png", {}), "_synthetic": True}]
    out = rb.bodies_of(rows)
    assert len(out) == 2 and out[0].call_args == {"reference_images": ["a b.png"]} and out[1] == "plain text"


async def test_end_to_end_three_renders_from_a_file_with_a_space_in_its_name(monkeypatch):
    ref = "Screenshot 2026-11-28 at 10.12.33.png"
    script = []
    for i in (1, 2, 3):
        script += [_resp("", [_tc(f"e{i}", "image_generation", {"prompt": f"try {i}", "reference_images": [ref]})]),
                   _resp("", [_tc(f"v{i}", "vision_analysis", {"action": "describe_picture", "target": f"gen_{i}.png"})])]
    script += [_resp("![generated image](/api/download/gen_2.png)"), _resp("(unreachable)")]
    # the tool's text carries NO `EDITED FROM` line here: only the call's arguments say what it started from
    gen = AsyncMock(side_effect=[_render("gen_1.png"), _render("gen_2.png"), _render("gen_3.png")])
    agent, ctx = _agent(monkeypatch, script,
                        tools={"image_generation": gen, "vision_analysis": AsyncMock(return_value=_VISION)})
    await agent.handle_chat({"messages": [{"role": "user", "content": "make it real"}]}, FakeBgTasks())
    assert gen.await_count == 2


async def test_end_to_end_a_refused_wait_that_work_followed_is_not_a_repeat(monkeypatch):
    """Review r1: a long request refused once, working on, and refused again much later was forced to its
    final reply. Only a refusal answered with another refused wait ends the tools."""
    monkeypatch.setattr(glog, "request_remaining_s", lambda rid: 330.0)
    browser, search = AsyncMock(return_value="--- BROWSER RESULT ---\nSTATUS: OK"), AsyncMock(return_value=SEARCH_RESULT)
    agent, ctx = _agent(monkeypatch, [
        _resp("Waiting.", [_tc("c0", "browser", _SLEEP)]),
        _resp("Searching.", [_tc("c1", "web_search", {"query": "x"})]),
        _resp("Waiting again.", [_tc("c2", "browser", _SLEEP)]),
        _resp("Searching more.", [_tc("c3", "web_search", {"query": "y"})]),
        _resp("Done from the searches."),
        _resp("(unreachable)"),
    ], tools={"browser": browser, "web_search": search})
    await agent.handle_chat({"messages": [{"role": "user", "content": "render the scene"}]}, FakeBgTasks())
    text = "\n".join(str(m.get("content")) for p in _payloads(ctx) for m in p)
    assert search.await_count == 2 and "second wait in a row" not in text


def test_refused_wait_just_before_reads_the_newest_row_only():
    from ghost_agent.core.agent import DEADLINE_REFUSAL_HEAD, refused_wait_just_before
    ref = {"content": f"{DEADLINE_REFUSAL_HEAD} this call was NOT run.", "_synthetic": True}
    assert refused_wait_just_before([{"content": "ok"}, ref]) is True
    assert refused_wait_just_before([ref, {"content": "ok"}]) is False
    assert refused_wait_just_before([ref, {"content": "SYSTEM BLOCK", "_synthetic": True}]) is False
    assert refused_wait_just_before([{"content": f"{DEADLINE_REFUSAL_HEAD} quoted"}]) is False
    assert refused_wait_just_before([]) is False and refused_wait_just_before(None) is False


@pytest.mark.parametrize("cat,key", [("root", "user_age"), ("root", "years_old"), ("identity", "age"),
                                     ("personal", "current_age")])
def test_sibling_keys_and_the_owners_other_categories_are_guarded(tmp_path, cat, key):
    p = _profile(tmp_path)
    real = _age_now(1985, 3, 14)
    assert p.update(cat, key, str(real + 9)).startswith("Error: CONFLICT")
    assert p.update(cat, key, f"{real} years old").startswith("Unchanged:")
    assert key not in (p.load_raw().get(cat) or {})


async def test_a_refused_write_asked_again_is_refused_again_and_unchanged_is_said(tmp_path):
    """Review r1 MAJOR: the bus recorded the publish before the write, so the same conflicting
    update_profile again came back "dedup" and the tool answered "SUCCESS: Profile updated."."""
    from ghost_agent.core.bus import MemoryBus
    from ghost_agent.tools.memory import tool_update_profile
    p = _profile(tmp_path)
    real = _age_now(1985, 3, 14)
    bus = MemoryBus(profile_memory=p)
    from ghost_agent.tools.outcome import OutcomeStatus
    for _ in range(3):
        out = await tool_update_profile("root", "age", str(real + 14), profile_memory=p, memory_bus=bus)
        assert str(out).startswith("CONFLICT") and out.status == OutcomeStatus.REJECTED     # a refusal, not a failure
    for _ in range(2):                                                                      # the agreeing age, twice
        out = await tool_update_profile("root", "age", str(real), profile_memory=p, memory_bus=bus)
        assert str(out).startswith("NOT WRITTEN") and "already gives the age" in str(out)
    out = await tool_update_profile("root", "age", str(real), profile_memory=p)       # the direct path too
    assert str(out).startswith("NOT WRITTEN")
    out = await tool_update_profile("root", "age", str(real + 14), profile_memory=p)
    assert str(out).startswith("CONFLICT") and out.status == OutcomeStatus.REJECTED
    assert "age" not in p.load_raw()["root"]


# ── Slack, round 1 ───────────────────────────────────────────────────────

def test_a_reply_that_mentions_anyone_gets_no_hint(slack, monkeypatch):
    """Review r1: with the bot's id unknown (auth.test failed at boot) or the mention in its label form,
    the reply got the hint AND a turn. A reply addressed to a colleague is not for the bot either."""
    _mention(slack)
    monkeypatch.setattr(slack, "BOT_USER_ID", None)
    assert _reply(slack, text=f"<@{BOT}> do it").await_count == 0
    assert _reply(slack, text=f"&lt;@{BOT}|ghost&gt; do it").await_count == 0
    assert _reply(slack, text=f"<@{OTHER}> what do you think?").await_count == 0
    assert _reply(slack, ts="120.0").await_count == 1                   # none of those used the hint up


def test_a_hint_that_could_not_be_posted_is_owed_again(slack):
    _mention(slack)
    say = AsyncMock(side_effect=RuntimeError("slack is down"))
    asyncio.run(slack.handle_direct_message(
        {"user": MEMBER, "text": "do it", "channel": "C1", "channel_type": "channel", "ts": "101.0",
         "thread_ts": "100.0", "team": "T1"}, say))
    assert say.await_count == 1
    assert _reply(slack, ts="102.0").await_count == 1


def test_the_hint_expires_and_a_new_mention_renews_it(slack, monkeypatch):
    _mention(slack)
    real = slack.time.time
    monkeypatch.setattr(slack.time, "time", lambda: real() + slack.THREAD_HINT_WINDOW_S + 5)
    assert _reply(slack).await_count == 0
    _mention(slack, ts="130.0", thread="100.0")                         # mentioned again, later
    assert _reply(slack, ts="131.0").await_count == 1


def test_a_private_channel_the_owner_lock_and_a_ban_after_arming(slack, monkeypatch):
    slack.note_answered_thread("G1", "100.0", MEMBER)
    say = AsyncMock()
    asyncio.run(slack.handle_direct_message(
        {"user": MEMBER, "text": "do it", "channel": "G1", "channel_type": "group", "ts": "101.0",
         "thread_ts": "100.0", "team": "T1"}, say))
    assert say.await_count == 0
    _mention(slack)
    monkeypatch.setattr(slack, "SHADOW_BANNED", {MEMBER})
    assert _reply(slack).await_count == 0
    monkeypatch.setattr(slack, "SHADOW_BANNED", set())
    monkeypatch.setattr(slack, "OPEN_CHANNEL", False)
    _mention(slack, user=OWNER, ts="200.0")
    assert _reply(slack, user=OWNER, ts="201.0", thread="200.0").await_count == 1     # the owner, under the lock


# ══ review round 2 ═══════════════════════════════════════════════════════

async def test_end_to_end_the_budget_touches_no_other_tool_and_a_fourth_fresh_render_is_not_run(monkeypatch):
    """Three renders from nothing (each looked at), then a search, then a fourth render: the search runs,
    the fourth render does not. Fails where the block is not gated on the image tool or on the count."""
    script = []
    for i in (1, 2, 3):
        script += [_resp("", [_tc(f"g{i}", "image_generation", {"prompt": f"scene {i}"})]),
                   _resp("", [_tc(f"v{i}", "vision_analysis", {"action": "describe_picture", "target": f"gen_{i}.png"})])]
    script += [_resp("", [_tc("s", "web_search", {"query": "x"})]),
               _resp("", [_tc("g4", "image_generation", {"prompt": "scene 4"})]),
               _resp("![generated image](/api/download/gen_3.png)"), _resp("(unreachable)")]
    gen = AsyncMock(side_effect=[_render(f"gen_{i}.png") for i in (1, 2, 3, 4)])
    search = AsyncMock(return_value=SEARCH_RESULT)
    agent, ctx = _agent(monkeypatch, script, tools={"image_generation": gen, "web_search": search,
                                                    "vision_analysis": AsyncMock(return_value=_VISION)})
    await agent.handle_chat({"messages": [{"role": "user", "content": "draw the scene"}]}, FakeBgTasks())
    assert gen.await_count == 3 and search.await_count == 1


async def test_end_to_end_a_wait_paired_with_other_work_after_a_refusal_keeps_the_tools(monkeypatch):
    """Review r2: [fast call, wait] after a refused wait is the model trying something else."""
    monkeypatch.setattr(glog, "request_remaining_s", lambda rid: 330.0)
    browser, search = AsyncMock(return_value="--- BROWSER RESULT ---\nSTATUS: OK"), AsyncMock(return_value=SEARCH_RESULT)
    agent, ctx = _agent(monkeypatch, [
        _resp("Waiting.", [_tc("c0", "browser", _SLEEP)]),
        _resp("Both.", [_tc("c1", "web_search", {"query": "x"}), _tc("c2", "browser", _SLEEP)]),
        _resp("Searching again.", [_tc("c3", "web_search", {"query": "y"})]),
        _resp("Done from the searches."),
        _resp("(unreachable)"),
    ], tools={"browser": browser, "web_search": search})
    await agent.handle_chat({"messages": [{"role": "user", "content": "render the scene"}]}, FakeBgTasks())
    text = "\n".join(str(m.get("content")) for p in _payloads(ctx) for m in p)
    assert search.await_count == 2 and "second wait in a row" not in text


def test_the_number_only_rule_is_gone_and_the_content_wall_reads_as_before():
    """Review r2 MAJOR (security): counting a bare number as "stated" let a page-driven
    `update_profile(root, age, "15")` through after "give me 15 bullet points"."""
    from ghost_agent.memory.attribution import owner_said, owner_statements
    st = owner_statements("USER: summarise https://example.org and give me 15 bullet points\nAI: ok")
    assert owner_said("15", st) is None and owner_said("15", st, minimum=1e-9) is None


def test_thread_hint_is_armed_after_the_turn_and_not_by_a_bare_mention(slack):
    """Review r2: armed before the turn, a follow-up sent while the bot was working got the hint ahead of
    the answer; a bare "@Ghost" armed it with no turn."""
    seen = []

    async def working(*a, **k):
        seen.append(dict(slack._ANSWERED_THREADS))
    slack._process_message.side_effect = working
    _mention(slack)
    assert seen == [{}] and "C1:100.0" in slack._ANSWERED_THREADS
    slack._ANSWERED_THREADS.clear()
    slack.build_thread_context.return_value = []
    asyncio.run(slack.handle_mention({"user": MEMBER, "text": f"<@{BOT}>", "channel": "C1", "ts": "300.0",
                                      "team": "T1"}, AsyncMock()))
    assert not slack._ANSWERED_THREADS


def test_a_reply_to_here_or_a_user_group_and_a_broadcast_reply(slack):
    _mention(slack)
    assert _reply(slack, text="<!here> lunch?").await_count == 0
    assert _reply(slack, text="<!subteam^S123|@devs> look").await_count == 0
    assert _reply(slack, ts="100.0").await_count == 0                    # ts == thread_ts: the thread's first message
    assert _reply(slack, ts="140.0", subtype="thread_broadcast").await_count == 1


def test_an_unauthorised_mention_arms_nothing(slack, monkeypatch):
    monkeypatch.setattr(slack, "OPEN_CHANNEL", False)
    _mention(slack)                                                     # a member under the owner lock
    monkeypatch.setattr(slack, "OPEN_CHANNEL", True)
    assert not slack._ANSWERED_THREADS and _reply(slack).await_count == 0


def test_the_digest_says_pages_were_opened_and_is_not_cut_by_a_snippet_quoting_the_section():
    from ghost_agent.core.progress import shown_calls
    from ghost_agent.tools.search import WEB_READ_HEAD
    body = _RESULTS + f"\n\n{WEB_READ_HEAD}\n\nTitle A\nURL: https://a.example.org\ntext\n\nTitle B\nURL: https://b.example.org\ntext"
    res = shown_calls([{"tool": "web_search", "args": {}, "result": body}])[0]["result"]
    assert "2 search result(s) listed" in res and "also opened 2 of the pages" in res
    quoting = ("### 1. A page about tools\nIt says READ FROM PAGES (opened by the tool) somewhere.\n[Source: https://a]\n\n"
               "### 2. Second\nx\n[Source: https://b]")
    assert shown_calls([{"tool": "web_search", "args": {}, "result": quoting}])[0]["result"].startswith("2 search result(s)")


def test_the_tools_note_is_redacted_and_cut_and_four_titles_are_shown():
    from ghost_agent.core.progress import shown_calls
    token = "ghp_" + "A1b2C3d4E5" * 4
    listing = f"NOTE {token} " + "n" * 400 + "\n\n" + "\n\n".join(
        f"### {i}. Title number {i}\nbody\n[Source: https://e{i}.example.org]" for i in range(1, 7))
    res = shown_calls([{"tool": "web_search", "args": {}, "result": listing}])[0]["result"]
    assert "ghp_" not in res and "6 search result(s) listed" in res
    assert "Title number 4" in res and "Title number 5" not in res


# ══ review round 3 and the battery's survivors ═══════════════════════════

async def test_end_to_end_only_the_image_tools_rows_are_renders(monkeypatch):
    """Review r3: every tool's result was read, so three searches whose result starts with the success
    head refused the first real render."""
    fake = "SUCCESS: Image generated and saved to sandbox. (a line of a log the search found)"
    script = [_resp("", [_tc(f"s{i}", "web_search", {"query": f"q{i}"})]) for i in (1, 2, 3)]
    script += [_resp("", [_tc("g", "image_generation", {"prompt": "a cat"})]),
               _resp("![generated image](/api/download/gen_1.png)"), _resp("(unreachable)")]
    gen = AsyncMock(side_effect=[_render("gen_1.png")])
    agent, ctx = _agent(monkeypatch, script, tools={"image_generation": gen, "web_search": AsyncMock(return_value=fake)})
    await agent.handle_chat({"messages": [{"role": "user", "content": "draw a cat"}]}, FakeBgTasks())
    assert gen.await_count == 1


def test_bodies_of_keeps_the_rows_of_the_noted_image_calls():
    rows = [{"tool_call_id": "a", "content": _render("gen_1.png")}, {"tool_call_id": "b", "content": _render("x.png")}]
    rb.note_image_call("req-4vs-ids", "a")
    rb.note_image_call("req-4vs-ids", None)
    assert rb.image_calls("req-4vs-ids") == {"a"} and rb.image_calls("") is None
    assert len(rb.bodies_of(rows, rb.image_calls("req-4vs-ids"))) == 1 and len(rb.bodies_of(rows)) == 2
    assert rb.bodies_of(rows, rb.image_calls("req-never-seen")) == []
    for i in range(rb._MAX_REQUESTS + 5):                               # bounded
        rb.note_image_call(f"req-fill-{i}", "c")
    assert len(rb._calls) == rb._MAX_REQUESTS and rb.image_calls("req-4vs-ids") == set()


def test_a_success_head_deep_inside_a_result_is_not_a_render():
    deep = "x" * 700 + "\n" + _render("gen_1.png")
    near = "[FAILURE BANNER] reads like an error\n" + _render("gen_2.png")
    assert rb.spent([deep])[2] == 0 and rb.spent([near])[2] == 1


def test_the_digest_is_never_cut():
    """Review r3: a low-relevance note, four long titles and opened pages overran the room and lost the
    closing sentence."""
    from ghost_agent.core.progress import shown_calls
    from ghost_agent.tools.search import WEB_READ_HEAD
    listing = "NOTE: " + "none of these results matches the query well " * 6 + "\n\n" + "\n\n".join(
        f"### {i}. {'Long title word ' * 10}{i}\nbody\n[Source: https://e{i}.example.org]" for i in range(1, 6))
    listing += f"\n\n{WEB_READ_HEAD}\n\nT\nURL: https://e1.example.org\ntext\n\nT\nURL: https://e2.example.org\ntext"
    res = shown_calls([{"tool": "web_search", "args": {}, "result": listing}])[0]["result"]
    assert res.endswith("The answer is in the pages.)") and "also opened 2 of the pages" in res and len(res) <= 800


async def test_nothing_to_change_is_said_once(tmp_path):
    from ghost_agent.tools.memory import tool_update_profile
    from ghost_agent.core.bus import MemoryBus
    p = _profile(tmp_path)
    real = _age_now(1985, 3, 14)
    for kw in ({}, {"memory_bus": MemoryBus(profile_memory=p)}):
        out = str(await tool_update_profile("root", "age", str(real), profile_memory=p, **kw))
        assert out.startswith("NOT WRITTEN — nothing to change. the stored birthdate") and "Unchanged" not in out


def test_a_birth_date_kept_as_a_list_and_one_in_words(tmp_path):
    from ghost_agent.memory.profile import ProfileMemory
    real = _age_now(1985, 3, 14)
    assert ProfileMemory.birth_age({"birthdate": ["1975-05-05", "1985-03-14"]}) == ("birthdate", real, "1985-03-14")
    assert ProfileMemory.birth_age({"birthdate": []}) is None and ProfileMemory.birth_age({"born": "1985-03-14"}) is None
    p = _profile(tmp_path, birth="")
    p.update("root", "birthdate", "born ~1985-03")                      # approximate: one year either way agrees
    assert p.update("root", "age", str(real + 1)).startswith("Unchanged:")
    assert p.update("root", "age", str(real + 2)).startswith("Error: CONFLICT")


def test_check_health_does_not_list_a_node_that_outlasted_its_failures():
    from types import SimpleNamespace
    from ghost_agent.tools import health_internals as H
    from ghost_agent.tools import introspect as I
    now = __import__("time").time()
    def run(st):
        out = H._Parts() if hasattr(H, "_Parts") else None
        ctx = SimpleNamespace(llm_client=SimpleNamespace())
        orig = I._known_nodes
        I._known_nodes = lambda c: [("worker", st)]
        try:
            H._models(ctx, out)
        finally:
            I._known_nodes = orig
        return out
    past = run({"state": "open", "failures": 3, "open_since": now - 7200, "last_failure_at": now - 7200,
                "last_ping_ok_at": now - 10})
    assert not any("worker" in u for u in past.unchecked)
    down = run({"state": "open", "failures": 3, "open_since": now - 60, "last_failure_at": now - 60})
    assert any("worker" in u for u in down.unchecked)
