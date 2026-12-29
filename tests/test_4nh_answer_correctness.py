"""§4NH (2026-10-10): answer correctness — the bugs and instruments the
census root-causing found, and the no-tool knowledge check feeding replays."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


# ── the redactor ate figures from stored tables ───────────────────────

@pytest.mark.parametrize("text,kept", [
    ("2020 - 1,100 2021 - 1,343 2022 - 1,272", True),       # a table of figures and years
    ("price 3.100 2021", True),
    ("the 300 2024 models", True),               # a figure and a year, space-separated
])
def test_figures_and_years_are_not_phone_numbers(text, kept):
    """'1,100 2021' became <REDACTED_PHONE> in the stored trajectory, so a
    census grader saw invented figures the model had in fact read."""
    from ghost_agent.distill.redact import redact_text
    assert (redact_text(text) == text) is kept


@pytest.mark.parametrize("phone", ["call 555-0123 now", "+30 210 5550123", "(212) 555-0123", "212-555-0123",
                                   # review r1: forms a comma/dot lookbehind would have leaked
                                   "Τηλ.210 555 0123", "phones: 210 555 0123,210 555 0124", "Tel.(210) 555-0123",
                                   "call me at,555-0123"])
def test_real_phone_numbers_are_still_redacted(phone):
    from ghost_agent.distill.redact import redact_text
    out = redact_text(phone)
    assert "<REDACTED_PHONE>" in out and not any(g in out for g in ("555", "0124"))


# ── the project work log trusted the reply ────────────────────────────

def _wl_agent(failed: dict):
    from ghost_agent.core.agent import GhostAgent
    a = GhostAgent.__new__(GhostAgent)
    store = MagicMock()
    store.get_project.return_value = {"id": "p1", "title": "report", "goal": "write the report pdf"}
    a.context = SimpleNamespace(current_project_id="p1", project_store=store,
                                _project_work_files={"report.pdf"}, _project_work_tools={"file_system": 3},
                                _project_work_failed_tools=dict(failed), _project_work_cmds=[],
                                _turn_failure_texts=[], _project_work_pending=None)
    return a, store


@pytest.mark.parametrize("failed,outcome", [({"file_system": 3}, "had_failures"), ({}, "completed")])
def test_a_turn_whose_writes_failed_is_not_recorded_completed(failed, outcome):
    """3 failed file_system writes were recorded 'completed', and the reply's
    claimed PDF became the next briefing's fact."""
    a, store = _wl_agent(failed)
    asyncio.run(a._write_project_work_log_safe(
        last_user_content="write the report pdf for the project", final_ai_content="Done — report.pdf is written.",
        execution_failure_count=0))
    assert store.add_work_log.called, "the relevance gate skipped the write — the test proves nothing"
    kw = store.add_work_log.call_args.kwargs
    assert kw["outcome"] == outcome
    assert kw["note"].startswith("[unverified;") is bool(failed)


# ── introspect's overview kept its head and lost its tail ─────────────

def test_the_overview_keeps_its_last_sections_when_long(monkeypatch):
    """a97ca03e: the cut at the cap (then 3,200 chars) dropped the short sections at the end
    (§4NM: the post-mortem defects section is gone; the workspace line is
    the tail that must survive)."""
    from ghost_agent.tools import introspect as I
    monkeypatch.setattr(I, "_overview_selfhood", lambda sm, context=None: "S" * 900)
    monkeypatch.setattr(I, "_overview_activity", lambda ctx: "A" * 900)

    async def _long(ctx):
        return "L" * (I._OVERVIEW_MAX_CHARS - 1700)     # with the two 900s: over the cap (§4SV-b raised it)
    monkeypatch.setattr(I, "_overview_learning", _long)
    monkeypatch.setattr(I, "_overview_workspace", lambda ctx: "Workspace: 2 projects")
    out = asyncio.run(I._render_overview(None, SimpleNamespace()))
    assert len(out) <= I._OVERVIEW_MAX_CHARS + len(I._overview_use()) + 2
    assert "Workspace: 2 projects" in out
    assert "action='learning' for the rest" in out   # §4NN: the longest surface left gives way first


def test_a_passed_turn_keeps_its_note_plain():
    """Review r1: a write that failed then succeeded on retry, verifier PASSED —
    the note must not say "unverified" next to "verifier:passed"."""
    a, store = _wl_agent({"file_system": 1})
    asyncio.run(a._write_project_work_log_safe(
        last_user_content="write the report pdf for the project", final_ai_content="Done — report.pdf is written.",
        execution_failure_count=0, verifier_backfill=("passed", "ok")))
    kw = store.add_work_log.call_args.kwargs
    assert not kw["note"].startswith("[unverified")


def test_learning_warnings_lead_the_overview_section(monkeypatch):
    """Review r1: the shrink cuts this section from its END — the ⚠ lines
    must come first so a cut drops headlines, not warnings."""
    from ghost_agent.tools import introspect as I
    monkeypatch.setattr(I, "_learning_report_cached",
                        lambda md, args, allow_stale=True: ("### LEARNING HEALTH\nEPISODES: 3\n⚠ CONSUMER DEAD x", 0))
    out = asyncio.run(I._overview_learning(SimpleNamespace(memory_dir="/tmp", args=None)))
    assert "⚠ CONSUMER DEAD" in out and "EPISODES" not in out   # §4TD: the warnings ARE the section


def test_learning_warning_heading_keeps_its_detail(monkeypatch):
    """§4UI (req 126bbc5f): the overview kept "⚠ … REGRESSION:" and dropped the
    indented line under it; the agent invented a "quirk" for the bare word."""
    from ghost_agent.tools import introspect as I
    rep = ("### LEARNING HEALTH\n\n⚠ SOMETHING — REGRESSION:\n"
           "  1/10 calls; newest 2026-11-11\n\nNEXT: fine")
    monkeypatch.setattr(I, "_learning_report_cached", lambda md, args, allow_stale=True: (rep, 0))
    out = asyncio.run(I._overview_learning(SimpleNamespace(memory_dir="/tmp", args=None)))
    assert "⚠ SOMETHING — REGRESSION: 1/10 calls; newest 2026-11-11" in out
    assert "NEXT" not in out


def test_learning_warning_heading_without_detail_is_dropped():
    from ghost_agent.tools import introspect as I
    assert I._learning_warnings("⚠ BARE:\n⚠ REAL thing\n  └ not mine") == ["⚠ REAL thing"]
    assert I._learning_warnings("⚠ BARE:\nunindented") == []
