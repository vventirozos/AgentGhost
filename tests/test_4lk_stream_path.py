"""§4LK (2026-10-04): the streamed reply path — what the web UI receives.
Each test names the world it fails in."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.test_stream_forced_final_retry import _drive
from ghost_agent.core.reply_smoothing import UNPARSED_TOOL_CALL_NOTE



# ── a streamed final that tried to call a tool did not answer ─────────────────
@pytest.mark.asyncio
async def test_a_short_sentence_plus_a_tool_call_gets_the_answer_retry():
    """Fails where req b46518f0's reply was "Let me check what I was actually
    carrying before you came back." plus the "could not be parsed" note — the
    lexical narration test read "you" as addressed to the user."""
    turn = ("Let me check what I was actually carrying before you came back."
            "\\n\\n<tool_call>\\n<function=self_state>\\n<parameter=action>read</parameter>\\n</function>\\n</tool_call>")
    client, durable, retries = await _drive([turn.replace("\\\\n", "\\n")],
                                            retry_reply="I was carrying the question about your birthday plans.",
                                            prefix="", tools=[])
    assert len(retries) == 1 and "birthday plans" in client and "birthday plans" in durable


@pytest.mark.asyncio
async def test_a_full_answer_with_a_stray_call_is_not_retried():
    answer = ("## Summary\\n\\n" + "PostgreSQL 18.6 is the current minor release, published on 13 August 2026; "
              "it fixes several planner bugs and a replication slot leak. " * 3)
    turn = answer + "\\n\\n<tool_call>\\n<function=web_search>\\n<parameter=query>x</parameter>\\n</function>\\n</tool_call>"
    client, durable, retries = await _drive([turn.replace("\\\\n", "\\n")], retry_reply="SECOND", prefix="", tools=[])
    assert len(retries) == 0 and "PostgreSQL 18.6" in client and "SECOND" not in client


@pytest.mark.parametrize("text,tool,narr", [
    ("Let me check what I was actually carrying before you came back.", True, True),
    ("Let me check what I was actually carrying before you came back.", False, False),   # no call: addressed
    ("The capital of Australia is Canberra.", True, False),                               # an answer
])
def test_an_announcement_that_says_you_is_narration_only_when_a_call_followed(text, tool, narr):
    from ghost_agent.core.reply_smoothing import narration_only
    assert narration_only(text, tool_attempt=tool) is narr


@pytest.mark.asyncio
async def test_the_non_streamed_final_retries_an_announcement_that_says_you(monkeypatch):
    """The same world on the internal path: a tools-off final whose text only
    announces ("…before you came back.") and whose call was dropped."""
    from tests.helpers import FakeBgTasks
    from tests.test_forced_final_no_answer import _agent, _resp, _tc, FIRST
    agent, ctx = _agent(monkeypatch, [
        _resp("Let me close task 1.", FIRST),
        _resp("Let me check what I was actually carrying before you came back.",
              [_tc("c2", "self_state", {"action": "read"})]),
        _resp("I was carrying one thing: the open question about your birthday plans."),
        _resp("(unreachable)"),
    ])
    out, _, _ = await agent.handle_chat({"messages": [{"role": "user", "content": "start task 1"}]},
                                        FakeBgTasks())
    assert "birthday plans" in out


# ── what the streamed record and the stream itself carry ─────────────────────
from tests.test_finalize_stream_pins import make_stream_agent, sse
from tests.test_stream_forced_final_retry import _state


async def _drive2(deltas, *, prefix="", tools=(), pre_tool=(), request="q", verify=False):
    a = make_stream_agent()
    a.context.args.no_verifier = not verify
    if verify:
        a.context.verifier = MagicMock()

    async def _fake_verdict(**kw):
        return None
    a._compute_verifier_verdict = _fake_verdict
    a.context.journal = MagicMock()
    a.context.metacog = MagicMock(); a.context.metacog.enabled = False
    a._journal_append_safe = AsyncMock()
    a._record_episode_safe = AsyncMock()
    a._judge_hydration_safe = MagicMock()
    a._write_project_work_log_safe = AsyncMock()
    a._record_turn_trajectory = MagicMock()
    a._attach_late_verdict_handler = MagicMock()

    async def final_stream(payload, use_coding=False):
        for d in deltas:
            yield sse({"content": d})
        yield b"data: [DONE]\n\n"
    a.context.llm_client.stream_chat_completion = final_stream
    a.context.llm_client.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": "X"}}]})
    reg = MagicMock(); reg.is_cancelled.return_value = False
    st = _state(reg, list(tools), prefix)
    st.pre_tool_segments = tuple(pre_tool)
    st.last_user_content = request
    gen, _, _ = a._stream_final_generation(st)
    chunks = [c async for c in gen]
    client = "".join(
        (json.loads(c.decode()[6:]).get("choices") or [{}])[0].get("delta", {}).get("content") or ""
        for c in chunks if c.startswith(b"data: ") and c.strip() != b"data: [DONE]")
    kw = a._record_turn_trajectory.call_args.kwargs if a._record_turn_trajectory.called else {}
    return client, kw, a


_WRITE = {"name": "file_system", "content": "SUCCESS: wrote 1204 bytes to 'app.py'."}
_ANSWER = ("I rewrote app.py so the parser handles the empty-header case and the date column, "
           "and added the retry around the upload step; the CLI flags are unchanged. " * 2)


@pytest.mark.asyncio
async def test_a_streamed_final_after_an_untested_write_is_flagged_and_failed():
    """Fails where the streamed path — unlike finalize — said nothing and
    recorded no failure for a write that was never run."""
    client, kw, _ = await _drive2([_ANSWER, " I tested it."], tools=[_WRITE], request="fix app.py")
    assert "⚠ Unverified" in client and "⚠ Unverified" in kw["final_content"]
    assert kw["verifier"] == "failed"


@pytest.mark.asyncio
async def test_a_write_the_user_asked_not_to_run_is_said_not_failed():
    client, kw, _ = await _drive2([_ANSWER], tools=[_WRITE], request="edit app.py but don't run it")
    assert "Not run, as you asked" in client and kw["verifier"] is None


@pytest.mark.asyncio
async def test_the_previous_turns_banner_is_not_recorded_as_this_answer():
    """Fails where the record (trajectory, post-mortem lessons, calibration)
    stored the previous turn's correction banner as this turn's answer."""
    banner = "⚠️ **Correction to my previous answer:** the year was 2017.\n\n---\n\n"
    client, kw, _ = await _drive2([_ANSWER], prefix=banner)
    assert client.startswith("⚠️") and "Correction to my previous answer" not in kw["final_content"]


@pytest.mark.asyncio
async def test_the_streamed_record_drops_text_written_beside_lookups():
    narration = "Let me pull the release notes first."
    client, kw, _ = await _drive2([_ANSWER], prefix=narration + "\n\n", pre_tool=[narration],
                                  tools=[{"name": "web_search", "content": "results"}])
    # §4OH: the stream now leaves the beat out too (a trailing "Let me…" beside the last
    # lookup) — the client and the record hold ONE text (was: shown live, dropped from the record)
    assert narration not in client and narration not in kw["final_content"]


# ── corrections reach the owner ──────────────────────────────────────────────
from tests.test_critic_async import agent  # noqa: E402,F401 — fixture


@pytest.mark.parametrize("text", [
    "I'll double-check, but you should be fine to upgrade now.",
    "Let me confirm, but yes, you can delete the old branch.",
    "I'll check — you're right that the port is wrong.",
    "Let me check that for you — should I also update the lockfile?",
    "Θα το ελέγξω, αλλά μπορείς να το αναβαθμίσεις χωρίς πρόβλημα.",
    "Ας το ελέγξω, αλλά ναι, μπορείτε να διαγράψετε το παλιό branch.",
])
def test_an_answer_addressed_to_the_user_is_not_narration_even_with_a_call(text):
    from ghost_agent.core.reply_smoothing import narration_only
    assert narration_only(text, tool_attempt=True) is False




def test_the_registry_hands_the_agent_to_knowledge_base(monkeypatch):
    import ghost_agent.tools.registry as R
    from tests.helpers import make_context
    seen = {}

    async def fake(**kw):
        seen.update(kw)
        return "ok"
    monkeypatch.setattr(R, "tool_knowledge_base", fake)
    ctx = make_context()
    ctx.agent = object()
    ctx.tor_proxy = None
    tools = R.get_available_tools(ctx)
    asyncio.run(tools["knowledge_base"](action="list_docs"))
    assert seen.get("owner_agent") is ctx.agent
