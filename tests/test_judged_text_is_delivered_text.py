"""The in-loop verifier judges the DELIVERED view — 2026-09-24.

The in-loop verdict was computed on the raw accumulated reply and
fingerprinted as such; finalisation then trimmed working narration
(`reply_smoothing`), the fingerprint no longer matched, and the verdict was
recomputed on the delivered text (slack-e6…: 26.7 s in-loop with an
escalation, then 23.3 s again). Both readers now go through
`reply_smoothing.delivery_view`, so the judged text IS the delivered text
and the in-loop verdict is reused.
"""
import asyncio
import json

import pytest
from unittest.mock import AsyncMock

from ghost_agent.core.agent import GhostAgent
from ghost_agent.core.reply_smoothing import delivery_view, smooth_gated, treat_reply
from tests.helpers import FakeBgTasks, make_context
from tests.live_verdicts import drawn, live_verifier, pixels, record_verdicts


def _resp(content, tool_calls=None):
    return {"choices": [{"message": {"role": "assistant", "content": content,
                                     "tool_calls": tool_calls or []}}]}


def _tc(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


NARRATED = ("Let me check the second source as well.\n\n"
            "The Tzaneio hospital was founded in 1873 by Nikitas Tzannis, per both sources.")


async def _run(monkeypatch, tmp_path, async_mode="0"):
    """The turn draws a picture as well: its pixels give a real verdict, and only
    a real verdict is judged again when finalize changed the text (§5AV)."""
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", async_mode)
    monkeypatch.setenv("GHOST_MECHANICAL_REPAIR_BUDGET", "5")   # async: the in-loop verdict is awaited
    monkeypatch.setenv("GHOST_EVIDENCE_GATE", "0")
    ctx = make_context()
    ctx.verifier = live_verifier(pixels())
    judged = record_verdicts(monkeypatch)
    agent = GhostAgent(ctx)
    search = AsyncMock(return_value="### 1. Tzaneio\nFounded 1873 by Nikitas Tzannis.\n")
    picture = drawn(tmp_path)
    agent._scoped_sandbox_for = lambda *a, **k: tmp_path
    agent.available_tools = {"web_search": search, "image_generation": AsyncMock(return_value=picture["content"])}
    ctx.llm_client.chat_completion = AsyncMock(side_effect=[
        _resp("", [_tc("c0", "web_search", {"query": "Tzaneio founded"}),
                   _tc("c1", "web_search", {"query": "Tzaneio founder"}),
                   _tc("c2", "image_generation", {"prompt": "the Tzaneio hospital"})]),
        _resp(NARRATED),
        _resp("(unreachable)"),
    ])
    out, _, _ = await agent.handle_chat(
        {"messages": [{"role": "user", "content": "Use web search: when was the Tzaneio hospital founded and by whom?"}]},
        FakeBgTasks())
    await asyncio.sleep(0.02)               # a recompute may run after the reply
    assert all(v is not None for _text, v in judged), judged
    return out, [text for text, _verdict in judged]


@pytest.mark.parametrize("async_mode", ["0", "1"])   # R4 pins review: production runs async
async def test_one_verdict_and_it_was_about_the_delivered_text(monkeypatch, tmp_path, async_mode):
    out, judged = await _run(monkeypatch, tmp_path, async_mode)
    assert "Let me check" not in out and "1873" in out            # narration trimmed at delivery
    assert len(judged) == 1, judged                                 # no recompute after the trim
    assert "Let me check" not in judged[0]                          # judged the delivered view


def test_the_two_readers_share_one_gate():
    text = "Let me look at the other file.\n\nThe port is 8080 and the timeout 30 s, as documented."
    two = [{"name": "file_system"}, {"name": "file_system"}]
    assert delivery_view(text, two) == treat_reply(text, n_real_tools=2) == smooth_gated(text, 2)
    assert delivery_view(text, two[:1]) == text == treat_reply(text, n_real_tools=1)
    assert "Let me look" not in delivery_view(text, two)


def test_delivery_view_never_raises_and_is_idempotent():
    assert delivery_view(None, None) is None
    text = "Let me look.\n\nThe port is 8080 and the timeout 30 s, as documented in the README."
    once = delivery_view(text, [{}, {}])
    assert delivery_view(once, [{}, {}]) == once


@pytest.mark.parametrize("answer", [
    "I have enough evidence to build a case against the contractor.",
    "I have sufficient details to complete the booking.",
    "I have enough information to do that.",
    "I have enough data to make a recommendation: go with PostgreSQL.",
])
def test_an_i_have_enough_paragraph_is_never_trimmed(answer):
    """§4KJ added an "I have enough data to <verb>…" beat; four review rounds
    found it deleting delivered answers (a lexical proxy for "is this a
    beat?") and it was REMOVED. Pinned as a non-final paragraph, where the
    beat pass would drop it."""
    from ghost_agent.core.reply_smoothing import smooth_reply
    text = answer + "\n\nThe details follow in the attached file, section 2."
    assert answer in smooth_reply(text)



async def test_finalize_smooths_only_behind_the_real_tool_gate(monkeypatch):
    """R4 pins review: the helper was pinned, not finalize's use of it. One
    REAL tool plus one REJECTED call is one real tool: the narration stays."""
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "0")
    monkeypatch.setenv("GHOST_EVIDENCE_GATE", "0")
    ctx = make_context()
    agent = GhostAgent(ctx)
    agent.available_tools = {"web_search": AsyncMock(return_value="### 1. x\nthe answer is 42\n"),
                             "learn_skill": AsyncMock(return_value="x")}
    agent.disabled_tools = {"learn_skill"}
    ctx.llm_client.chat_completion = AsyncMock(side_effect=[
        _resp("", [_tc("c0", "web_search", {"query": "x"}), _tc("c1", "learn_skill", {"lesson": "y"})]),
        _resp(NARRATED), _resp("(unreachable)")])
    out, _, _ = await agent.handle_chat(
        {"messages": [{"role": "user", "content": "Use web search: when was the Tzaneio hospital founded?"}]}, FakeBgTasks())
    assert "Let me check the second source" in out


# --- §4TE: finalize reports its trims to the reply tap ---------------------------

async def test_finalize_reports_the_smoothing_trim_to_the_tap(monkeypatch, tmp_path):
    """The wiring, through the real finalize: without it the CLI prints every
    trimmed reply twice, and no unit test of the tap would notice."""
    from ghost_agent.core.reply_tap import ReplyTap, reply_tap_context
    tap = ReplyTap("r1", "m", 1)
    token = reply_tap_context.set(tap)
    try:
        out, _ = await _run(monkeypatch, tmp_path)
    finally:
        reply_tap_context.reset(token)
    assert "Let me check" not in out
    assert tap._trims[0] == NARRATED and tap._trims[-1] == out
    tap.sent = NARRATED                 # what the stream showed
    closing = b"".join(tap.finish(out)).decode()
    assert '"trimmed": true' in closing


async def test_finalize_reports_the_text_beside_tool_calls_as_a_trim_too(monkeypatch):
    """Req 9fca34d5: dropped beside-call text, then trimmed narration."""
    from ghost_agent.core.reply_tap import ReplyTap, reply_tap_context
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "0")
    monkeypatch.setenv("GHOST_EVIDENCE_GATE", "0")
    beside = "The register lists two founding dates for this building, 1873 and 1875."   # no beat: only the pre-tool drop removes it
    ctx = make_context()
    agent = GhostAgent(ctx)
    agent.available_tools = {"web_search": AsyncMock(return_value="### 1. x\nFounded 1873.\n")}
    ctx.llm_client.chat_completion = AsyncMock(side_effect=[
        _resp(beside, [_tc("c0", "web_search", {"query": "a"}), _tc("c1", "web_search", {"query": "b"})]),
        _resp(beside + "\n\n" + NARRATED + " " + "The building stands on its original site. " * 8),
        _resp("(unreachable)")])     # long enough to stand as an answer without the beside text
    tap = ReplyTap("r1", "m", 1)
    token = reply_tap_context.set(tap)
    try:
        out, _, _ = await agent.handle_chat(
            {"messages": [{"role": "user", "content": "Use web search: when was the Tzaneio hospital founded?"}]},
            FakeBgTasks())
    finally:
        reply_tap_context.reset(token)
    assert beside not in out and "Let me check" not in out and "1873" in out
    assert len(tap._trims) >= 3 and beside in tap._trims[0] and tap._trims[-1] == out
