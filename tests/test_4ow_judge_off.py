"""The mechanical checks (page load, written files) with no LLM judge: what they
refute, how long a reply waits for them, and what the log says they do."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core.agent import GhostAgent
from ghost_agent.core.verifier import VerifyVerdict


def _agent(tmp_path, web=None):
    agent = GhostAgent.__new__(GhostAgent)
    agent.context = MagicMock()
    agent.context.sandbox_dir = str(tmp_path)
    agent.available_tools = {}
    agent._is_strict_trivial_chat = lambda lc: False
    agent._scoped_sandbox_for = lambda pid: tmp_path
    verifier = MagicMock()
    verifier.llm_client = MagicMock()
    verifier.llm_client.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": "{}"}}]})
    verifier.llm_client.route = AsyncMock(return_value=None)
    agent.context.verifier = verifier
    agent._execute_web_artifact = AsyncMock(return_value=web)
    return agent, verifier


def _no_model_call(verifier):
    verifier.llm_client.chat_completion.assert_not_awaited()
    verifier.llm_client.route.assert_not_awaited()


TOOLS = [{"role": "tool", "name": "file_system", "content": "SUCCESS: Wrote 1000 chars to 'index.html'."}]


async def _run(agent, tools=TOOLS, reply="Done! The game is ready.", request="build me a web game"):
    return await agent._compute_verifier_verdict(
        tools_run_this_turn=tools, messages=[{"role": "user", "content": request}],
        final_ai_content=reply, last_user_content=request, lc=request)


async def test_no_model_call_and_no_verdict_without_a_mechanical_finding(tmp_path):
    (tmp_path / "index.html").write_text("<html></html>")
    agent, verifier = _agent(tmp_path, web=("index.html", ""))
    v, _ = await _run(agent)
    _no_model_call(verifier)
    assert v is None


async def test_a_page_that_throws_is_still_refuted(tmp_path):
    (tmp_path / "index.html").write_text("<html></html>")
    agent, verifier = _agent(tmp_path, web=("index.html", "UNCAUGHT JS EXCEPTIONS (1)\n  • SyntaxError: x"))
    v, _ = await _run(agent)
    _no_model_call(verifier)
    assert v is not None and v.verdict == VerifyVerdict.REFUTED and "SyntaxError" in v.reasoning
    assert v.override == "web-exec"
    assert any("SyntaxError: x" in i for i in v.issues)          # r1: the repair round reads the error


async def test_a_code_turn_asks_no_model(tmp_path):
    agent, verifier = _agent(tmp_path)
    tools = [{"role": "tool", "name": "execute", "content": "EXIT CODE: 0\nhello"}]
    msgs = [{"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": "execute", "arguments": '{"command": "echo hello"}'}}]}]
    v, _ = await agent._compute_verifier_verdict(
        tools_run_this_turn=tools, messages=msgs, final_ai_content="It printed hello.",
        last_user_content="run echo hello", lc="run echo hello")
    _no_model_call(verifier)
    assert v is None


def test_an_empty_late_verdict_is_quiet(monkeypatch):
    agent = GhostAgent.__new__(GhostAgent)
    agent.context = MagicMock()
    agent.context.verifier.llm_client = MagicMock()
    lines = []
    monkeypatch.setattr(A, "pretty_log", lambda t, m, **k: lines.append((m, k.get("level", "INFO"))))
    agent._record_late_verdict(None, "tid", last_tool={"name": "file_system"})
    assert lines == []


async def test_a_missing_written_file_is_still_refuted(tmp_path):
    agent, verifier = _agent(tmp_path, web=None)
    tools = [{"role": "tool", "name": "file_system", "content": "SUCCESS: Wrote 900 chars to 'report.md'."}]
    v, _ = await _run(agent, tools=tools, reply="The report is in report.md.", request="write a report to report.md")
    _no_model_call(verifier)
    assert v is not None and v.verdict == VerifyVerdict.REFUTED
    assert "file-artifact" in str(getattr(v, "override", ""))


# ── §4OX: the mechanical repair window, and lines that say what runs ──

@pytest.mark.parametrize("raw,want", [(None, 15.0), ("", 15.0), ("8", 8.0), ("0", 0.0), ("-3", 0.0),
                                      ("500", 60.0), ("nan", 15.0), ("x", 15.0)])
def test_the_mechanical_budget(monkeypatch, raw, want):
    if raw is None:
        monkeypatch.delenv("GHOST_MECHANICAL_REPAIR_BUDGET", raising=False)
    else:
        monkeypatch.setenv("GHOST_MECHANICAL_REPAIR_BUDGET", raw)
    assert A.mechanical_repair_budget_s() == want


def test_the_repair_await_takes_the_mechanical_window(monkeypatch):
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    monkeypatch.delenv("GHOST_MECHANICAL_REPAIR_BUDGET", raising=False)
    agent = GhostAgent.__new__(GhostAgent)
    assert agent._critic_repair_await_budget() == 15.0
    monkeypatch.setenv("GHOST_MECHANICAL_REPAIR_BUDGET", "8")
    assert agent._critic_repair_await_budget() == 8.0


def test_no_async_no_await(monkeypatch):
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "0")
    assert GhostAgent.__new__(GhostAgent)._critic_repair_await_budget() == 0.0


def test_the_finalize_line_says_what_runs(monkeypatch):
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    agent = GhostAgent.__new__(GhostAgent)
    agent._late_verdict_running_map = {"t1": 1}
    kind, text = agent._no_verdict_reason("t1")
    assert kind == "deferred" and "mechanical checks running" in text
    kind, text = agent._no_verdict_reason("t-none")
    assert kind == "empty" and "mechanical checks found nothing" in text


def test_liveness_counts_mechanical_lines(tmp_path):
    import time as _t
    from ghost_agent.core import liveness as LV
    probe = next(p for p in LV.PROBES if p.name == "verifier.outcomes")
    (tmp_path / "system").mkdir()
    now = _t.strftime("%Y-%m-%d %H:%M:%S")
    (tmp_path / "system" / "ghost-agent.log").write_text(
        f"{now} - GhostStream - INFO - [ab12] verifier — mechanical checks running after the reply\n"
        f"{now} - GhostStream - INFO - [SYSTEM] verifier — mechanical checks on (page load, written files)\n"
        f"{now} - GhostStream - INFO - [ab12] verifier — mechanical checks found nothing to refute\n"
        f"{now} - GhostStream - INFO - [ab12] verifier — FILE-ARTIFACT clean: 1 of 1 written file(s) read\n"
        f"{now} - GhostStream - DEBUG - [ab12] thinking — the verifier mechanical checks\n")
    r = probe.fn(tmp_path)
    assert getattr(r, "count", None) == 2, r


def test_the_boot_banner_names_the_mechanical_checks():
    from ghost_agent import main as M
    from tests import pin_ast as P
    said = [P.U(c.args[1]) for c in P.calls(P.tree(M), "pretty_log") if len(c.args) > 1]
    assert [x for x in said if "mechanical checks on" in x] and not [x for x in said if "LLM judge" in x]


@pytest.mark.parametrize("block,want", [
    ("UNCAUGHT JS EXCEPTIONS (2)\n  • SyntaxError: Unexpected number\n  • TypeError: x", "SyntaxError: Unexpected number"),
    ("UNCAUGHT JS EXCEPTIONS (1)", ""), ("", "")])
def test_first_js_error(block, want):
    assert A._first_js_error(block) == want


@pytest.mark.parametrize("override,only", [("visual", True), ("", False),
                                           ("visual+file-artifact", False), ("web-exec", False)])
def test_image_only_refutes(override, only):
    from types import SimpleNamespace
    assert A._refute_is_image_only(SimpleNamespace(override=override)) is only


def test_the_repair_branch_leaves_images_and_dont_run_requests_to_the_late_path():
    from tests import pin_ast as P
    import ast
    t = P.tree(GhostAgent)
    tests = [P.U(n.test) for n in ast.walk(t) if isinstance(n, ast.If) and "_refute_is_image_only(_vr)" in P.U(n.test)]
    assert tests and "request_forbids_running(last_user_content)" in tests[0] and "_refuted and" in tests[0]



@pytest.mark.parametrize("kind,level", [("empty", "INFO"), ("lost", "WARNING"), ("deferred", "INFO")])
def test_no_verdict_levels(kind, level):
    assert A._no_verdict_level(kind) == level


@pytest.mark.parametrize("text,forbids", [
    ("Do not open or test the page, just write it and reply with the path.", True),
    ("just write it, do not execute.", True),
    ("do not run or test it", True),
    ("don't test the app", True),
    ("don't forget to run the tests", False),
    ("don't hesitate to run it", False),
    ("do not run the migration on prod without a backup", False),
])
def test_dont_run_phrasings(text, forbids):
    from ghost_agent.utils.constraints import request_forbids_running
    assert request_forbids_running(text) is forbids


async def test_a_picture_that_checks_out_does_not_cover_a_missing_file(tmp_path):
    """World where it fails: the pixels of the chart confirm at 0.95 and the
    report the reply names, which is not on disk, passes with them."""
    from tests.live_verdicts import drawn, live_verifier, pixels
    agent, _ = _agent(tmp_path, web=None)
    verifier = agent.context.verifier = live_verifier(pixels(confidence=0.95))
    tools = [{"role": "tool", "name": "file_system", "content": "SUCCESS: Wrote 900 chars to 'report.md'."},
             drawn(tmp_path)]
    v, _ = await _run(agent, tools=tools, reply="Done, I wrote report.md with the findings.",
                      request="build me the report")
    verifier.verify_visual.assert_awaited_once()
    assert v is not None and v.verdict == VerifyVerdict.REFUTED


def test_the_override_report_still_reads_rows_of_the_removed_judge():
    """World where it fails: rows written while the judge was on lose their tag."""
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "scripts" / "verdict_override_report.py"
    spec = importlib.util.spec_from_file_location("vor", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.override_tags({"escalation": "withheld", "binder_decided": True}) == ["claim-binding"]
    assert mod.override_tags({"escalation": "upheld"}) == ["(text judge)"]
