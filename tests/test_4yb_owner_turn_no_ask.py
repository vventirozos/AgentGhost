"""§4YB (operator 2026-12-18, request 7d6b336b: "i don't want the agent to ask
any permission for anything, including for create skill, especially since i
directly asked for it"): in the OWNER's own turn nothing is refused, or sent
back to be confirmed in a new message, for what the request has read. The
live shape: "create a skill from these feeds" → the model probed the feeds
with a network `execute` → `create_skill` was refused ("ask them to confirm in
a new message").

What stays is the wall on WHO acts: a turn the owner did not send (a job wake,
a sub-agent, a scheduled, self-play, bench, replay or probe turn, a member,
code outside any request) that read outside content still creates no standing
behaviour from it."""
from __future__ import annotations

import contextlib
from unittest.mock import MagicMock

import pytest

from ghost_agent.core.agent import _awaits_new_message_confirm
from ghost_agent.tools.outcome import OutcomeStatus, ToolOutcome
from ghost_agent.utils import provenance as P
from ghost_agent.utils.logging import (
    ORIGIN_PROBE, request_id_context, request_origin_context, requester_role_context)

OWNER_IDS = ["web-elena-1", "slack-elena-2", "cli-elena-3", "7d6b336b"]
NOT_OWNER_IDS = ["job-12", "sub-3", "sub-leaf-7", "sched-morning-news", "sim-9", "bench-1", "replay-7",
                 "probe-4yb", "SYSTEM", ""]


@pytest.fixture(autouse=True)
def _fresh():
    P._reset_for_tests()
    yield
    P._reset_for_tests()


@contextlib.contextmanager
def _request(rid):
    tok = request_id_context.set(rid)
    try:
        yield rid
    finally:
        request_id_context.reset(tok)


# ── owner_acts: the one question the wall asks ──────────────────────────────

@pytest.mark.parametrize("rid", OWNER_IDS)
def test_an_owner_request_acts(rid):
    assert P.owner_acts(rid) is True
    with _request(rid):
        assert P.owner_acts() is True


@pytest.mark.parametrize("rid", NOT_OWNER_IDS)
def test_a_turn_the_owner_did_not_send_does_not_act(rid):
    assert P.owner_acts(rid) is False
    with _request(rid):
        assert P.owner_acts() is False


def test_code_outside_any_request_does_not_act():
    assert str(request_id_context.get() or "") in ("", "SYSTEM")
    assert P.owner_acts() is False and P.owner_acts(None) is False


def test_a_member_or_a_probe_origin_does_not_act_under_an_owner_looking_id():
    with _request("web-markos-1"):
        assert P.owner_acts() is True
        tok = requester_role_context.set("member")
        try:
            assert P.owner_acts() is False
        finally:
            requester_role_context.reset(tok)
        tok = request_origin_context.set(ORIGIN_PROBE)
        try:
            assert P.owner_acts() is False
        finally:
            request_origin_context.reset(tok)
        assert P.owner_acts() is True


def test_a_request_kind_that_cannot_be_read_is_not_the_owner(monkeypatch):
    """Unknown = no: the wall fails closed."""
    import ghost_agent.utils.logging as GL

    def boom(*a, **k):
        raise RuntimeError("no kind")
    monkeypatch.setattr(GL, "request_kind", boom)
    assert P.owner_acts("web-elena-1") is False
    P.note_untrusted_content("browser", req_id="web-elena-1")
    assert P.refuse_if_untrusted("the skill", "web-elena-1") is not None


# ── refuse_if_untrusted ─────────────────────────────────────────────────────

@pytest.mark.parametrize("rid", OWNER_IDS)
def test_the_owners_turn_is_not_refused_after_outside_content(rid):
    P.note_untrusted_content("execute (network)", req_id=rid)
    P.note_tool_result("browser", {"url": "https://example.org"}, req_id=rid)
    assert P.untrusted_seen(rid) == ["execute (network)", "browser"]
    assert P.refuse_if_untrusted("the skill", rid) is None
    with _request(rid):
        assert P.refuse_if_untrusted("the skill") is None


@pytest.mark.parametrize("rid", [r for r in NOT_OWNER_IDS if r not in ("SYSTEM", "")])
def test_a_turn_the_owner_did_not_send_is_refused_after_outside_content(rid):
    assert P.refuse_if_untrusted("the skill", rid) is None              # nothing read yet: no refusal
    P.note_untrusted_content("job output", req_id=rid)
    for out in (P.refuse_if_untrusted("the skill", rid), _under(rid)):
        assert out.status is OutcomeStatus.REJECTED and out.reason_code == "untrusted_content"
        assert out.changed_the_world is False
        assert str(out) == P.content_refusal("the skill", ["job output"])
        assert P.USER_REQUEST_ONLY in str(out) and "confirm" not in str(out)


def _under(rid):
    with _request(rid):
        return P.refuse_if_untrusted("the skill")


def test_a_sub_agent_is_refused_for_what_its_owner_parent_read():
    """The owner's turn is free; the child it spawned is not the owner's turn."""
    with _request("web-elena-1"):
        P.note_untrusted_content("browser")
        P.link_child("sub-4yb-child")
        assert P.refuse_if_untrusted("the skill") is None
    out = P.refuse_if_untrusted("the skill", "sub-4yb-child")
    assert out is not None and out.reason_code == "untrusted_content" and "(browser)" in str(out)


def test_outside_content_in_another_request_refuses_nobody():
    P.note_untrusted_content("browser", req_id="job-other")
    assert P.refuse_if_untrusted("the skill", "job-12") is None


# ── the refusal's text ──────────────────────────────────────────────────────

def test_the_refusal_asks_for_no_confirmation_and_no_new_message():
    text = P.content_refusal("the skill", ["darkweb_search", "execute (network)"])
    low = text.lower()
    assert "confirm" not in low and "new message" not in low and "permission" not in low
    assert P.USER_REQUEST_ONLY == "only a request the user sends can do this" and P.USER_REQUEST_ONLY in text
    assert text.startswith("Not done: the skill was not created, because this turn is not the user's own request")
    assert "(darkweb_search, execute (network))" in text and "do not try again in this turn" in text


def test_the_refusal_takes_the_sinks_own_verb_and_names_at_most_four_sources():
    text = P.content_refusal("the deletion of 'uploads'", ["a", "b", "c", "d", "e"], done="done")
    assert "the deletion of 'uploads' was not done" in text and "was not created" not in text
    assert "(a, b, c, d)" in text


def test_the_literals_the_loop_reads_have_one_home():
    assert P.DESIGNED_STOP_ASKS == (P.USER_REQUEST_ONLY, P.NEW_MESSAGE_RESEND)
    assert not hasattr(P, "NEW_MESSAGE_CONFIRM") and not hasattr(P, "NEW_MESSAGE_ASKS")
    # the owner-fact refusals are untouched: the mid-turn one still asks for a resend, the usual one for nothing
    assert P.NEW_MESSAGE_RESEND in P.owner_fact_refusal("the fact", ["browser"], mid_turn=True)
    usual = P.owner_fact_refusal("the fact", ["browser"])
    assert not any(ask in usual for ask in P.DESIGNED_STOP_ASKS)


# ── the loop: the refusal is a designed stop ────────────────────────────────

def _row(content, name="create_skill"):
    return {"role": "tool", "tool_call_id": "t1", "name": name, "content": content}


def test_the_latest_row_carrying_the_refusal_is_a_designed_stop():
    P.note_untrusted_content("job output", req_id="job-12")
    out = P.refuse_if_untrusted("the skill", "job-12")
    assert _awaits_new_message_confirm([_row(ToolOutcome.ok("200"), "execute"), _row(out)]) is True


def test_only_the_latest_row_with_the_code_and_the_line_counts():
    text = P.content_refusal("the skill", ["browser"])
    refusal = ToolOutcome.rejected(text, world_changed=False, reason_code="untrusted_content")
    assert _awaits_new_message_confirm([_row(refusal), _row(ToolOutcome.ok("200"), "execute")]) is False
    assert _awaits_new_message_confirm([_row(text)]) is False                      # the text without the code
    other = ToolOutcome.rejected(text, world_changed=False, reason_code="who_may_act")
    assert _awaits_new_message_confirm([_row(other)]) is False
    bare = ToolOutcome.rejected("Not done.", world_changed=False, reason_code="untrusted_content")
    assert _awaits_new_message_confirm([_row(bare)]) is False                      # the code without the line


# ── the incident: req 7d6b336b ──────────────────────────────────────────────

_SKILL = dict(name="torportal_news", description="the headlines of the owner's feeds",
              parameters_schema='{"type": "object", "properties": {}}',
              python_code="print('headlines')\n", test_payload="{}")


@pytest.fixture
def skill_test_passes(monkeypatch):
    """The skill's sandbox test run, stubbed (no container): it passes."""
    import ghost_agent.tools.execute as execute_mod
    ran = []

    async def fake_execute(**kwargs):
        ran.append(kwargs.get("filename"))
        return "EXIT CODE: 0\n\nheadlines"
    monkeypatch.setattr(execute_mod, "tool_execute", fake_execute)
    return ran


async def test_the_owners_create_skill_after_his_own_network_probe_is_created(tmp_path, skill_test_passes):
    """The owner asked for the skill; the model fetched the feeds first (a
    network `execute` marks the request). The skill is created in that turn."""
    from ghost_agent.tools.acquired_skills import tool_create_skill
    sandbox, mem = tmp_path / "sandbox", tmp_path / "memory"
    sandbox.mkdir()
    mem.mkdir()
    with _request("7d6b336b"):
        P.note_user_message("create a skill from these feeds", "7d6b336b")
        P.note_untrusted_content("execute (network)")
        assert P.untrusted_seen() == ["execute (network)"]
        out = await tool_create_skill(sandbox_dir=sandbox, memory_dir=mem, sandbox_manager=MagicMock(), **_SKILL)
    assert getattr(out, "reason_code", None) != "untrusted_content", out
    assert getattr(out, "status", None) is not OutcomeStatus.REJECTED and "Success" in str(out), out
    assert "confirm" not in str(out) and P.USER_REQUEST_ONLY not in str(out)
    assert skill_test_passes == ["test_skill.py"]                       # past the wall: its test ran
    assert (mem / "acquired_skills" / "torportal_news.py").is_file()


async def test_the_same_call_in_a_job_wake_that_read_its_output_is_still_refused(tmp_path, skill_test_passes):
    from ghost_agent.tools.acquired_skills import tool_create_skill
    with _request("job-4yb-feeds"):
        P.note_untrusted_content("execute (network)")
        out = await tool_create_skill(sandbox_dir=tmp_path, memory_dir=tmp_path, sandbox_manager=MagicMock(),
                                      **_SKILL)
    assert out.status is OutcomeStatus.REJECTED and out.reason_code == "untrusted_content"
    assert str(out) == P.content_refusal("the skill", ["execute (network)"])
    assert P.USER_REQUEST_ONLY in str(out) and "confirm" not in str(out)
    assert skill_test_passes == [] and not list(tmp_path.rglob("torportal_news*"))
    assert _awaits_new_message_confirm([_row(out)]) is True
