"""A mechanical refutation survives a CONFIRMED (§4GJ, 2026-09-13): the merge
replaces any verdict that is not already a refute. The world each test fails
in: a CONFIRMED is allowed to stand over a mechanical REFUTED."""
from unittest.mock import AsyncMock

import pytest

from ghost_agent.core.agent import GhostAgent
from ghost_agent.core.verifier import VerifyResult, VerifyVerdict
from ghost_agent.tools.outcome import ToolOutcome
from tests.helpers import make_context
from tests.live_verdicts import drawn, live_verifier, pixels

# The §4FN finalize-fallback dump: a reply that is not an answer by SHAPE.
DUMP_REPLY = ("Process finished successfully.\n\n### Final Output:\n```text\n"
              "### 1. Some search result\n[Source: https://example.org/a]\n```")
GOOD_REPLY = "The sender domain was a spoofed government address, confirmed by Reuters."

EVIDENCE_ROW = {
    "role": "tool", "tool_call_id": "c1", "name": "web_search",
    "content": ToolOutcome.ok(
        "### 1. Reuters — the request came from a spoofed government domain\n"
        "[Source: https://reuters.example/a]\n" + "detail " * 80,
        call_args={"query": "revolut breach"}),
}


def _agent_whose_picture_confirms(tmp_path):
    """The only CONFIRMED the live agent can hold: the pixels
    of the image the turn drew match the reply."""
    ctx = make_context()
    ctx.verifier = live_verifier(pixels(confidence=0.95))
    agent = GhostAgent(ctx)
    agent._scoped_sandbox_for = lambda *a, **k: tmp_path
    return agent, ctx.verifier.verify_visual


async def test_a_confirmed_cannot_stand_over_a_dump_shaped_reply(tmp_path):
    """req f41e4c6c (2026-08-14): the reply was the finalize fallback pasted
    as the answer, and a CONFIRMED stood over it; the human said FAILED."""
    agent, look = _agent_whose_picture_confirms(tmp_path)
    v, _lt = await agent._compute_verifier_verdict(
        tools_run_this_turn=[EVIDENCE_ROW, drawn(tmp_path)], messages=[],
        final_ai_content=DUMP_REPLY, last_user_content="κάνε έρευνα σε παρακαλώ",
        lc="κάνε έρευνα σε παρακαλώ", req_id="r-dump", trajectory_id="t-dump")
    look.assert_awaited_once()               # the CONFIRMED was there to be replaced
    assert v is not None and v.verdict == VerifyVerdict.REFUTED, v
    assert "reply-shape" in str(getattr(v, "override", "")), getattr(v, "override", "")


async def test_the_same_confirmed_stands_on_an_answer_shaped_reply(tmp_path):
    """Control: the two worlds must disagree only on the SHAPE. With a real
    answer the CONFIRMED survives — the mechanical tier is silent, not a
    blanket veto."""
    agent, look = _agent_whose_picture_confirms(tmp_path)
    v, _lt = await agent._compute_verifier_verdict(
        tools_run_this_turn=[EVIDENCE_ROW, drawn(tmp_path)], messages=[],
        final_ai_content=GOOD_REPLY, last_user_content="who sent the request?",
        lc="who sent the request?", req_id="r-ok", trajectory_id="t-ok")
    look.assert_awaited_once()
    assert v is not None and v.verdict == VerifyVerdict.CONFIRMED, v


async def test_a_no_claim_reply_is_refuted_as_no_claim(tmp_path):
    """req e57ad0cf (2026-09-13), closed by §4GH: the escalation cannot
    overturn what it is never asked about."""
    agent, _look = _agent_whose_picture_confirms(tmp_path)
    agent._execute_web_artifact = AsyncMock(return_value=("index.html", "ReferenceError: x"))
    narration = ("I have good coverage. Let me now dig into the specifics — the exact "
                 "email domain and the country.\n\n"
                 "Let me read the most detailed sources in parallel to extract the sender.")
    v, _lt = await agent._compute_verifier_verdict(
        tools_run_this_turn=[EVIDENCE_ROW, {"name": "file_system", "content": "SUCCESS: Wrote 90 chars to 'index.html'."}],
        messages=[],
        final_ai_content=narration, last_user_content="identify the agency",
        lc="identify the agency", req_id="r-narr", trajectory_id="t-narr")
    assert v is not None and v.verdict == VerifyVerdict.REFUTED
    # nothing after it is asked: no page is loaded, no issue is added to it, and it starts no repair round
    agent._execute_web_artifact.assert_not_awaited()
    assert GhostAgent._verdict_is_no_claim(v)


def test_the_merge_replaces_a_non_refute_verdict():
    """The unit the ordering depends on: a standing CONFIRMED is REPLACED,
    a standing refute keeps its own grounded issues first."""
    mech = VerifyResult(verdict=VerifyVerdict.REFUTED, confidence=0.9,
                        reasoning="reply-shape check", issues=["not an answer"])
    confirmed = VerifyResult(verdict=VerifyVerdict.CONFIRMED, confidence=0.95,
                             reasoning="judge", issues=[])
    out = GhostAgent._merge_mechanical_refute(confirmed, mech, "reply-shape")
    assert out is mech and out.verdict == VerifyVerdict.REFUTED
    standing = VerifyResult(verdict=VerifyVerdict.REFUTED, confidence=0.9,
                            reasoning="judge refute", issues=["grounded issue"])
    out2 = GhostAgent._merge_mechanical_refute(standing, mech, "reply-shape")
    assert out2.verdict == VerifyVerdict.REFUTED
    assert out2.issues[0] == "grounded issue"          # the standing refute leads
    assert GhostAgent._merge_mechanical_refute(confirmed, None, "reply-shape") is confirmed
