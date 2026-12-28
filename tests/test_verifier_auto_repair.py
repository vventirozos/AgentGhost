"""Verifier-gate AUTO-REPAIR loop (bounded in-loop re-attempt).

When the verifier REFUTES the final answer (high confidence) — or the
turn finalised on an unverified mutation — the agent gets up to
`_MAX_VERIFIER_REPAIRS` extra in-loop attempts to FIX the issue (the
critique is injected and the turn loop re-runs via `continue`) instead
of shipping a noted-but-wrong answer. These tests drive the real
`handle_chat` with a mocked LLM and the LIVE setting (the LLM judge off,
§5AV: the refutes come from the request's own word limit, tests/live_verdicts.py)
and assert the re-entry, the bound, the single-verdict cost on the clean
path, and that error/abort answers are never repaired.
"""
from __future__ import annotations

import asyncio

import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from ghost_agent.core.agent import GhostAgent, GhostContext
from ghost_agent.core.verifier import VerifyVerdict
from tests.live_verdicts import CAP, CAP_ISSUE, drawn, live_verifier, pixels, record_verdicts


# --------------------------------------------------------------------------
# Fixture
# --------------------------------------------------------------------------

@pytest.fixture
def agent():
    ctx = MagicMock(spec=GhostContext)
    ctx.args = MagicMock()
    ctx.args.temperature = 0.7
    ctx.args.max_context = 8000
    ctx.args.smart_memory = 0.0
    ctx.args.model = "Qwen-Test"
    ctx.llm_client = MagicMock()
    ctx.profile_memory = MagicMock()
    ctx.profile_memory.get_context_string.return_value = ""
    ctx.memory_system = MagicMock()
    ctx.memory_system.search = MagicMock(return_value="")
    ctx.cached_sandbox_state = None
    ctx.sandbox_dir = "/tmp/sandbox"
    # verifier is attached per-test (None by default → gate skipped).
    ctx.verifier = None
    return GhostAgent(ctx)


def _tool_call(name="execute", args='{"content": "print(40+2)"}', tid="t1"):
    return {"choices": [{"message": {"content": "working", "tool_calls": [
        {"id": tid, "function": {"name": name, "arguments": args}}]}}]}


def _final(text):
    return {"choices": [{"message": {"content": text, "tool_calls": []}}]}


async def _settled(verdicts, n):
    """The verdict of the shipped answer runs as a late background task; give
    it the loop before counting (a bound, then whatever the count is)."""
    for _ in range(200):
        if len(verdicts) >= n:
            break
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.01)
    return len(verdicts)


async def _run(agent, user, llm_side_effects):
    agent.context.llm_client.chat_completion = AsyncMock(side_effect=list(llm_side_effects))
    body = {"messages": [{"role": "user", "content": user}], "model": "Qwen-Test"}
    with patch("ghost_agent.core.agent.pretty_log"):
        result, _, _ = await agent.handle_chat(body, background_tasks=MagicMock())
    return result


# --------------------------------------------------------------------------
# Core: REFUTED → repair → CONFIRMED
# --------------------------------------------------------------------------

async def test_refuted_then_repaired_ships_corrected_answer(agent, monkeypatch):
    agent.available_tools["execute"] = AsyncMock(return_value="OUTPUT: 7")
    agent.context.verifier = live_verifier()
    verdicts = record_verdicts(monkeypatch)

    result = await _run(agent, f"compute the answer and report it. {CAP}", [
        _tool_call(),
        _final("The answer is 7, which the run above printed."),   # refuted: 9 words of 6
        _final("Corrected: the answer is 42."),                    # repaired → nothing to refute
    ])

    assert "42" in result          # shipped the repaired answer
    assert "The answer is 7" not in result  # not the refuted one
    assert await _settled(verdicts, 2) == 2  # one verdict per finalisation, no double-call
    assert [getattr(v, "verdict", None) for _t, v in verdicts] == [VerifyVerdict.REFUTED, None]


async def test_repair_injects_critique_into_conversation(agent):
    agent.available_tools["execute"] = AsyncMock(return_value="OUTPUT: 7")
    agent.context.verifier = live_verifier()

    captured = {}
    orig = agent.context.llm_client
    # Spy on the messages handed to the 3rd (post-repair) LLM call.
    calls = []
    async def _spy(payload, *a, **k):
        calls.append([m.get("content", "") for m in payload.get("messages", [])])
        seq = [_tool_call(), _final("It is 7, which the run above printed."), _final("Corrected: 42")]
        return seq[len(calls) - 1]
    agent.context.llm_client.chat_completion = AsyncMock(side_effect=_spy)
    body = {"messages": [{"role": "user", "content": f"compute it. {CAP}"}], "model": "Qwen-Test"}
    with patch("ghost_agent.core.agent.pretty_log"):
        await agent.handle_chat(body, background_tasks=MagicMock())

    # The 3rd call's message history must contain the verifier critique.
    third = "\n".join(calls[-1])
    assert "REFUTED" in third and CAP_ISSUE in third


# --------------------------------------------------------------------------
# Clean path: nothing to refute → no repair, exactly one verdict
# --------------------------------------------------------------------------

async def test_clean_answer_no_repair_single_verdict(agent, monkeypatch):
    """`_run` scripts two model calls: a repair round would ask for a third
    and end in an error. World where it fails: a clean verdict is computed
    twice, or a reply with nothing to refute is sent back for repair."""
    agent.available_tools["execute"] = AsyncMock(return_value="OUTPUT: 42")
    agent.context.verifier = live_verifier()
    verdicts = record_verdicts(monkeypatch)

    result = await _run(agent, f"compute the answer. {CAP}", [
        _tool_call(),
        _final("The answer is 42."),
    ])

    assert "42" in result
    # Verdict computed once at finalisation and REUSED post-loop (cache):
    # no second verdict on the clean success path.
    assert await _settled(verdicts, 1) == 1
    assert agent.context.llm_client.chat_completion.await_count == 2


# --------------------------------------------------------------------------
# Bound: budget is respected (no infinite repair)
# --------------------------------------------------------------------------

async def test_repair_budget_is_bounded(agent, monkeypatch):
    agent.available_tools["execute"] = AsyncMock(return_value="OUTPUT: 7")
    # Every attempt breaks the limit. With _MAX_VERIFIER_REPAIRS == 1 there
    # must be exactly ONE repair, then the answer ships (with the note).
    agent.context.verifier = live_verifier()
    verdicts = record_verdicts(monkeypatch)

    result = await _run(agent, f"compute the answer. {CAP}", [
        _tool_call(),
        _final("Attempt one: 7. The run above printed it."),
        _final("Attempt two: 8. The run above printed it."),
        _final("Attempt three: 9. The run above printed it."),   # should never be reached
    ])

    # Exactly one repair: the 2nd finalisation (turn 3) does not repair
    # (budget spent), so the post-loop gate verifies it → 2 verifier passes.
    assert await _settled(verdicts, 2) == 2
    assert all(v.verdict == VerifyVerdict.REFUTED for _t, v in verdicts)
    assert "Attempt two: 8." in result   # the single repaired answer ships
    assert "Attempt three" not in result
    assert agent._MAX_VERIFIER_REPAIRS == 1


# --------------------------------------------------------------------------
# Unverified mutation → repair (works even with no verifier installed)
# --------------------------------------------------------------------------

async def test_unverified_mutation_triggers_repair_without_verifier(agent):
    # No verifier; the last action is a file write that was never run.
    agent.context.verifier = None
    agent.available_tools["file_system"] = AsyncMock(return_value="SUCCESS: wrote 120 bytes to app.py")

    calls = []
    async def _spy(payload, *a, **k):
        calls.append([m.get("content", "") for m in payload.get("messages", [])])
        seq = [
            _tool_call(name="file_system", args='{"operation": "write", "path": "app.py", "content": "x=1"}'),
            _final("I wrote app.py. It works."),               # unverified mutation → repair
            _final("I ran app.py; it executes cleanly."),  # repaired
        ]
        return seq[len(calls) - 1]
    agent.context.llm_client.chat_completion = AsyncMock(side_effect=_spy)
    body = {"messages": [{"role": "user", "content": "create app.py that prints 1"}], "model": "Qwen-Test"}
    with patch("ghost_agent.core.agent.pretty_log"):
        result, _, _ = await agent.handle_chat(body, background_tasks=MagicMock())

    # A repair round fired: the "UNVERIFIED change" directive was injected
    # and the loop re-ran to a second answer.
    assert len(calls) == 3
    third = "\n".join(calls[-1])
    assert "UNVERIFIED change" in third
    assert "ran app.py" in result


# --------------------------------------------------------------------------
# WEB-EXEC fail-open closed: a CONFIRMED without execution is capped and,
# on an untested write, still forces the "actually RUN it" repair
# --------------------------------------------------------------------------

async def test_web_confirmed_without_exec_is_capped_and_repaired(
        agent, tmp_path, monkeypatch):
    """Live failure (2026-06-20): the turn wrote a web page, the WEB-EXEC
    probe logged 'skipped' (no browser tool here), and the verifier said
    CONFIRMED — pre-fix that shipped as a verified pass on a build that
    never ran. Post-fix the CONFIRMED is capped below 0.7 and the sync
    in-loop gate treats the untested write as unverified → repair round.

    2026-07-20: the FILE-ARTIFACT check now also re-reads every MUTATED
    file (not just prose-claimed ones), so the SUCCESS-claimed index.html
    must actually exist on disk here — otherwise the (correct) missing-
    mutated-file REFUTED path fires instead of the inconclusive cap this
    test is about."""
    (tmp_path / "index.html").write_text("<html></html>")
    monkeypatch.setattr(
        "ghost_agent.tools.file_system.project_scoped_sandbox",
        lambda ctx, stateful=False: (tmp_path, "/workspace"),
    )
    agent.available_tools["file_system"] = AsyncMock(
        return_value="SUCCESS: Wrote 5000 chars to 'index.html'.")  # ≥ UNVERIFIED_WRITE_MIN_CHARS: the repair round is the subject here
    # The pixels of the logo the turn also drew are confidently right BOTH
    # times (finalisation + the post-loop recompute after the repair round
    # reset the cache): a CONFIRMED that says nothing about the page.
    agent.available_tools["image_generation"] = AsyncMock(
        side_effect=lambda **k: drawn(tmp_path)["content"])
    agent.context.verifier = live_verifier()
    agent.context.verifier.verify_visual = AsyncMock(side_effect=lambda **k: pixels(confidence=0.95))
    verdicts = record_verdicts(monkeypatch)

    calls = []
    async def _spy(payload, *a, **k):
        calls.append([m.get("content", "") for m in payload.get("messages", [])])
        seq = [
            _tool_call(name="image_generation", args='{"prompt": "a logo"}', tid="t0"),
            _tool_call(name="file_system",
                       args='{"operation": "write", "path": "index.html", "content": "<html>"}'),
            _final("Done — the page renders nicely."),          # capped → repair
            _final("I loaded the page; it renders cleanly."),
        ]
        return seq[len(calls) - 1]
    agent.context.llm_client.chat_completion = AsyncMock(side_effect=_spy)
    body = {"messages": [{"role": "user", "content": "build me a web page with a logo"}],
            "model": "Qwen-Test"}
    with patch("ghost_agent.core.agent.pretty_log"):
        result, _, _ = await agent.handle_chat(body, background_tasks=MagicMock())

    # The repair directive fired despite the CONFIRMED verdict.
    assert len(calls) == 4
    third = "\n".join(calls[-1])
    assert "UNVERIFIED change" in third
    assert "renders cleanly" in result
    # Two verdicts: the capped finalisation verdict + the post-loop
    # recompute after the repair invalidated the cache.
    assert await _settled(verdicts, 2) == 2
    assert verdicts[0][1].verdict == VerifyVerdict.CONFIRMED and verdicts[0][1].confidence < 0.7


# --------------------------------------------------------------------------
# Safety: error/abort answers are never repaired
# --------------------------------------------------------------------------

async def test_no_repair_on_trivial_chat(agent, monkeypatch):
    # A strict trivial greeting never reaches the full loop / verifier.
    agent.context.verifier = live_verifier()
    verdicts = record_verdicts(monkeypatch)
    result = await _run(agent, "hi", [_final("Hello!")])
    await asyncio.sleep(0.02)
    assert "Hello!" in result
    assert all(v is None for _t, v in verdicts)     # nothing is refuted…
    assert agent.context.llm_client.chat_completion.await_count == 1    # …or repaired


# --------------------------------------------------------------------------
# REFUTED repair discards STALE INTERIM NARRATION from earlier turns
# --------------------------------------------------------------------------

async def test_refuted_repair_discards_stale_interim_narration(agent):
    """req 92a968fc (2026-07-25): an EARLIER turn's working narration said
    "All 7 tasks completed"; the refuted final turn's rewind only dropped
    the final turn's text, so the shipped reply said 7 in one paragraph
    and 6/6 in the next. A REFUTED repair now discards the WHOLE
    accumulated narration — the standalone corrected answer ships alone."""
    agent.available_tools["execute"] = AsyncMock(return_value="OUTPUT: 6 tasks total")
    agent.context.verifier = live_verifier()

    result = await _run(agent, f"finish the tasks and report status. {CAP}", [
        # Turn 1: tool call whose preamble narration carries the WRONG count.
        {"choices": [{"message": {
            "content": "All 7 tasks completed. Starting the service now.",
            "tool_calls": [{"id": "t1", "function": {
                "name": "execute", "arguments": '{"content": "ls"}'}}]}}]},
        _final("Summary: all 7 tasks are complete, as asked."),   # REFUTED (8 words of 6)
        _final("All 6 tasks completed (6/6)."),          # repaired
    ])

    assert "6/6" in result
    # The stale turn-1 narration must be gone, not just the refuted turn.
    assert "7 tasks" not in result


async def test_unverified_repair_keeps_prior_narration(agent, monkeypatch):
    """UNVERIFIED (untested write) is not a wrongness verdict — earlier
    narration stays; only the finalising turn's text is replaced. (§4LH
    drops text written alongside tool calls from the delivered reply; this
    test is about what the REPAIR keeps, so that step is off here.)"""
    monkeypatch.setenv("GHOST_DROP_PRE_TOOL_TEXT", "0")
    agent.context.verifier = None
    agent.available_tools["file_system"] = AsyncMock(
        return_value="SUCCESS: wrote 120 bytes to 'app.py'.")
    agent.available_tools["execute"] = AsyncMock(return_value="OUTPUT: ok, ran clean")

    result = await _run(agent, "write app.py and confirm", [
        {"choices": [{"message": {
            "content": "Writing the app file first.",
            "tool_calls": [{"id": "t1", "function": {
                "name": "file_system",
                "arguments": '{"operation": "write", "path": "app.py", "content": "x"}'}}]}}]},
        _final("Done — app.py is written and works."),                   # unverified mutation
        {"choices": [{"message": {
            "content": "Running it to verify.",
            "tool_calls": [{"id": "t2", "function": {
                "name": "execute", "arguments": '{"content": "python app.py"}'}}]}}]},
        _final("Verified: app.py runs clean."),
    ])

    assert "Verified: app.py runs clean." in result
    assert "Writing the app file first." in result   # earlier narration kept
