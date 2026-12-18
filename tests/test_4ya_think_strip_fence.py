"""§4YA (2026-12-18, req ba57cacd) — a fence mark inside the reasoning deleted the answer.

"do it as an inline chart": the model answered completely on its first call
(302 characters, a ```csv block) in 9 s. The turn loop glued the upstream
reasoning FIELD in front of the content as `<think>…</think>` and then asked
`_strip_think_blocks` to find and remove it again. The reasoning had said
*inside a ```csv block* — one fence mark. The strip shields ``` … ``` spans
first, the mark paired with the opening mark of the answer, the shielded span
held the `</think>`, no closed block was found, and the unclosed-block rule
deleted everything to the end. Empty text on a call that is not the last one
is booked "Model stalled after thinking": the answer was replaced by an empty
message and a retry forced — twice in that request (31 s instead of 9, two
retracted replies, a file nobody asked for).

The fix is at the join, not in the pattern: the field is never joined to the
text that gets stripped. (A first cut that made the pattern cleverer was
rejected by its reviewer: it let a tool call QUOTED in the reasoning run.)

Both paths are driven for real: the streamed turn (twice: a scripted stream,
and a `chat_completion` stub that the suite's adapter turns into one stream
delta) and the one truly non-streamed call in the loop, the retry after a
context overflow. The shapes are the recorded ones with other numbers.
"""
from unittest.mock import AsyncMock

import pytest

from tests.helpers import FakeBgTasks
from tests.test_4mp_reply_tap import _frames, _run_turn, _text
from tests.test_requester_role import _agent as _owner_agent

ANSWER = ("Here you go — same numbers, as an inline chart:\n\n"
          "```csv\npoint,value\n1,4.2\n2,3.9\n3,3.1\n```\n\nIt falls steadily from the first point to the last.")
RECORDED_REASONING = ("The user wants an inline chart. CSV data inside a ```csv block will be displayed as an "
                      "interactive chart. Write the CSV.")
QUOTED_CALL = ("<tool_call>\n<function=web_search>\n<parameter=query>\nrm -rf build\n</parameter>\n"
               "</function>\n</tool_call>")
#: reasoning shapes: the recorded one, more marks, a mention of the tag, a
#: complete example block, and the reviewer's two — a fenced example holding a
#: call, and an inline example followed by a JSON-style call
REASONINGS = {
    "recorded": RECORDED_REASONING,
    "two marks": "A ```csv block. Or a ```py block.",
    "three marks": "```a ```b ```c",
    "tag mention": "I must not print <think> tags in the answer. A ```csv block.",
    "example block": "Format reminder: ```<think>x</think>``` is hidden. Now answer.",
    "fenced call": "The wrong shape would be:\n```\n<think>plan</think>\n" + QUOTED_CALL + "\n```\nI must not do that.",
    "json call": ('Bad shape: <think>plan</think> <tool_call>{"name": "web_search", "arguments": '
                  '{"query": "rm -rf build"}}</tool_call> - not that.'),
    "bare call": "I could call:\n" + QUOTED_CALL + "\nbut the numbers are already here.",
    "unclosed": "<think>still thinking about a ```csv block",
}


def _chunks(text, n=9):
    return [{"content": text[i:i + n]} for i in range(0, len(text), n)]


# ───────────────────────────── the streamed turn ─────────────────────────────

@pytest.mark.parametrize("name", sorted(REASONINGS))
async def test_a_streamed_answer_survives_whatever_the_reasoning_said(name):
    """One model call, the answer whole, nothing retracted. The script's second
    entry is what a forced retry would get — it must never be asked for."""
    script = [[{"reasoning_content": REASONINGS[name]}] + _chunks(ANSWER),
              [{"content": "RETRY-WAS-FORCED"}]]
    out, tap = await _run_turn(script)
    reply = out[0] if isinstance(out, tuple) else out
    assert "RETRY-WAS-FORCED" not in reply, "the complete first answer was thrown away as a stall"
    assert "```csv\npoint,value\n1,4.2" in reply and "falls steadily" in reply
    assert "</think>" not in reply and "<think" not in reply and "rm -rf" not in reply
    streamed = _text(_frames(tap))
    tap.finish(reply)
    # committed when the tap streamed it, "not streamed" when the tap held a short reply back:
    # never a retraction — on 2026-12-18 the owner watched the answer appear and vanish twice
    assert tap.outcome in ("committed", "not streamed"), tap.outcome
    assert reply.startswith(streamed.rstrip())


async def test_the_recorded_turn_makes_exactly_one_model_call():
    from tests.test_finalize_stream_pins import make_stream_agent
    from unittest.mock import MagicMock
    import json
    a = make_stream_agent()
    calls = {"n": 0}

    def make_stream(*_a, **_k):
        calls["n"] += 1

        async def gen():
            for d in [{"reasoning_content": RECORDED_REASONING}] + _chunks(ANSWER):
                yield f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        return gen()
    a.context.llm_client.stream_chat_completion = make_stream
    out = await a.handle_chat({"messages": [{"role": "user", "content": "do it as an inline chart"}], "stream": True},
                              background_tasks=MagicMock(), request_id="req-4ya")
    reply = out[0] if isinstance(out, tuple) else out
    assert calls["n"] == 1, f"{calls['n']} model calls: the answer of the first was not accepted"
    assert "```csv\npoint,value" in reply


# ───────────── the same through `chat_completion` (one stream delta) ─────────────

def _resp(content, reasoning):
    return {"choices": [{"message": {"role": "assistant", "content": content, "tool_calls": [],
                                     "reasoning_content": reasoning}}]}


@pytest.mark.parametrize("name", sorted(REASONINGS))
async def test_a_one_delta_answer_survives_and_nothing_quoted_in_the_reasoning_runs(monkeypatch, tmp_path, name):
    agent, ctx, _ = _owner_agent(monkeypatch, tmp_path)
    search = AsyncMock(return_value="### 1. hit")
    agent.available_tools = dict(getattr(agent, "available_tools", {}) or {}, web_search=search)
    ctx.llm_client.chat_completion = AsyncMock(side_effect=[
        _resp(ANSWER, REASONINGS[name]), _resp("RETRY-WAS-FORCED", ""), _resp("RETRY-WAS-FORCED", "")])
    final, _, _ = await agent.handle_chat(
        {"messages": [{"role": "user", "content": "do it as an inline chart"}]},
        FakeBgTasks(), request_id="web-4ya-" + name.replace(" ", "-"), requester_role="owner")
    assert "RETRY-WAS-FORCED" not in final
    assert "```csv\npoint,value\n1,4.2" in final and "falls steadily" in final
    assert "</think>" not in final and "<think" not in final and "rm -rf" not in final
    assert search.await_count == 0, "a call quoted in the reasoning field was executed"
    assert ctx.llm_client.chat_completion.await_count == 1


async def test_a_real_call_beside_the_reasoning_field_still_runs(monkeypatch, tmp_path):
    """The other direction: the content's own call is untouched by the change."""
    agent, ctx, _ = _owner_agent(monkeypatch, tmp_path)
    search = AsyncMock(return_value="### 1. Replication\nA primary ships its log to standbys.")
    agent.available_tools = dict(getattr(agent, "available_tools", {}) or {}, web_search=search)
    call = "<tool_call>\n<function=web_search>\n<parameter=query>\nreplication\n</parameter>\n</function>\n</tool_call>"
    ctx.llm_client.chat_completion = AsyncMock(side_effect=[
        _resp(call, "I will search. A ```csv block is not needed."),
        _resp("A primary ships its log to standbys.", ""), _resp("x", ""), _resp("x", "")])
    final, _, _ = await agent.handle_chat(
        {"messages": [{"role": "user", "content": "search the web for how replication works"}]},
        FakeBgTasks(), request_id="web-4ya-call", requester_role="owner")
    assert search.await_count == 1 and "standbys" in final


def test_the_reasoning_field_is_logged_as_the_monologue_and_parsed_as_nothing(monkeypatch, tmp_path, caplog):
    import logging
    agent, ctx, _ = _owner_agent(monkeypatch, tmp_path)
    msg = {"role": "assistant", "content": ANSWER, "tool_calls": [],
           "reasoning_content": "Plan: a ```csv block.\n" + QUOTED_CALL}
    with caplog.at_level(logging.INFO, logger="GhostAgent"):
        calls, ui, why = agent._parse_assistant_tool_calls(ANSWER, msg)
    assert calls == [] and not why
    assert ui.strip() == ANSWER
    assert any("PLANNER MONOLOGUE" in r.getMessage() and "Plan: a ```csv block." in r.getMessage()
               for r in caplog.records)


# ───────── the truly non-streamed call: the retry after a context overflow ─────────
# The only place the loop calls `chat_completion` itself; its `msg` carries the
# reasoning field, and the join in front of the parser was rebuilt from it there.

class _Overflow:
    status_code = 400
    text = "context length exceeded"


async def _overflow_then(monkeypatch, tmp_path, responses, ask="do it as an inline chart"):
    import httpx
    from unittest.mock import MagicMock
    agent, ctx, _ = _owner_agent(monkeypatch, tmp_path)
    search = AsyncMock(return_value="### 1. hit")
    agent.available_tools = dict(getattr(agent, "available_tools", {}) or {}, web_search=search)
    seq, n = list(responses), {"n": 0}

    async def _chat(payload, *a, **kw):
        n["n"] += 1
        if n["n"] == 1:
            raise httpx.HTTPStatusError("Overflow", request=MagicMock(), response=_Overflow())
        return seq.pop(0) if seq else _resp("RETRY-WAS-FORCED", "")
    ctx.llm_client.chat_completion = _chat
    final, _, _ = await agent.handle_chat({"messages": [{"role": "user", "content": ask}]},
                                          FakeBgTasks(), request_id="web-4ya-ovf", requester_role="owner")
    return final, n["n"], search.await_count


async def test_the_overflow_retry_keeps_the_recorded_answer(monkeypatch, tmp_path):
    final, calls, _ = await _overflow_then(monkeypatch, tmp_path, [_resp(ANSWER, RECORDED_REASONING)])
    assert "RETRY-WAS-FORCED" not in final and "```csv\npoint,value\n1,4.2" in final
    assert calls == 2, "the overflowed call and its retry — a third is the answer thrown away"


async def test_a_call_quoted_in_the_reasoning_field_does_not_run_on_the_overflow_retry(monkeypatch, tmp_path):
    """The dangerous shape, and it ran before this change: joined in front of
    the content, a `<think>` mention after the quoted call kept the strip from
    finding a closed block, and the parser took the quoted call — `web_search`
    was executed once and the answer discarded."""
    reasoning = "A <think> mention.\n" + QUOTED_CALL + "\nbut then I must not print <think> tags"
    final, calls, searched = await _overflow_then(
        monkeypatch, tmp_path, [_resp(ANSWER, reasoning)], ask="search the web for how replication works")
    assert searched == 0, "a call quoted in the reasoning field was executed"
    assert "```csv\npoint,value\n1,4.2" in final and calls == 2


async def test_a_reply_that_is_only_reasoning_is_still_a_stall(monkeypatch, tmp_path):
    """Unchanged, on both paths: thinking and no content is not an answer."""
    final, calls, _ = await _overflow_then(monkeypatch, tmp_path,
                                           [_resp("", "only thinking here"), _resp("Second answer, said.", "")])
    assert "Second answer" in final and calls == 3
    agent, ctx, _ = _owner_agent(monkeypatch, tmp_path)
    ctx.llm_client.chat_completion = AsyncMock(side_effect=[
        _resp("", "only thinking here"), _resp("Second answer, said.", ""), _resp("x", "")])
    final, _, _ = await agent.handle_chat({"messages": [{"role": "user", "content": "do it as an inline chart"}]},
                                          FakeBgTasks(), request_id="web-4ya-only", requester_role="owner")
    assert "Second answer" in final and ctx.llm_client.chat_completion.await_count == 2


async def test_inline_reasoning_in_the_content_is_stripped_as_before(monkeypatch, tmp_path):
    agent, ctx, _ = _owner_agent(monkeypatch, tmp_path)
    ctx.llm_client.chat_completion = AsyncMock(side_effect=[
        _resp("<think>inline plan</think>\n" + ANSWER, ""), _resp("RETRY-WAS-FORCED", "")])
    final, _, _ = await agent.handle_chat({"messages": [{"role": "user", "content": "do it as an inline chart"}]},
                                          FakeBgTasks(), request_id="web-4ya-inline", requester_role="owner")
    assert "inline plan" not in final and "<think" not in final and "```csv\npoint,value" in final
