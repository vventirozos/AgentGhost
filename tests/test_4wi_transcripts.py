"""§4WI — req 10ead76e (2026-12-04): closing a project raised "keep-set was PARTIAL — recovered 9 unregistered
source file(s)". The nine were the probe tool's own transcripts; they were credited to the last task closed.

People and projects are fictional (Elena, Markos)."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from ghost_agent.core import probe_transcripts as PT
from ghost_agent.core import workspace_cleanup as WC
from ghost_agent.core.experiment_gate import cited_transcripts, kept_transcript_paths
from ghost_agent.memory.projects import ProjectStore
from ghost_agent.tools import projects as P
from ghost_agent.tools.outcome import OutcomeStatus
from ghost_agent.utils.logging import request_id_context

RUN = "# probe_model transcript\n\n## Prompt 1\nWhat do you notice?\n\n## Response 1\nI notice a steady hum of attention.\n"


@pytest.fixture
def store(tmp_path):
    return ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")


def _project(store):
    pid = store.create_project("Elena study", kind="GENERAL", goal="Run two experiments on the model and report")
    root = Path(store.ensure_workspace(pid))
    exp = store.add_task(pid, "Experiment A: run the prompts on the model → experiments/a.md")
    rev = store.add_task(pid, "Owner review: read the report")
    return pid, root, exp, rev


def _transcript(store, pid, root, rel, text=RUN):
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text)
    assert PT.record(store.memory_dir, pid, rel, text)


def _writeup(root, rel, cites):
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text("# Experiment A\n\nData: " + ", ".join(cites) + ".\n\n"
                            "> I notice a steady hum of attention.\n\n" + "The run shows a stable report. " * 20)


async def _close(store, pid, tid, **kw):
    ctx = SimpleNamespace(project_store=store, scratchpad=None, graph_memory=None, workspace_model=None,
                          current_project_id=pid, last_user_content="", sandbox_manager=None,
                          conversation_key="conv-elena")
    tok = request_id_context.set("req-4wi")
    try:
        return await P.tool_manage_projects(ctx, action="task_update", task_id=tid, status="DONE", **kw)
    finally:
        request_id_context.reset(tok)


# ── the close registers the transcripts it cites ─────────────────────────────

async def test_a_close_registers_the_transcripts_its_writeup_cites(store):
    pid, root, exp, _ = _project(store)
    _transcript(store, pid, root, "results/a-runs.md")
    _transcript(store, pid, root, "results/a-batch2.md", RUN + "\n(second batch)\n")
    _transcript(store, pid, root, "results/other.md", RUN + "\n(another experiment)\n")
    _writeup(root, "experiments/a.md", ["results/a-runs.md", "results/a-batch2.md"])
    out = await _close(store, pid, exp, result="Ran experiment A; write-up in experiments/a.md",
                       deliverables=["experiments/a.md"])
    assert out.status is OutcomeStatus.OK, str(out)[:300]
    arts = {a["payload"]: a["task_id"] for a in store.list_artifacts(project_id=pid) if a["kind"] == "file"}
    assert arts == {"experiments/a.md": exp, "results/a-runs.md": exp, "results/a-batch2.md": exp}


def test_cited_transcripts_reads_the_result_text_and_skips_what_is_registered_or_gone(store):
    pid, root, exp, rev = _project(store)
    _transcript(store, pid, root, "results/a-runs.md")
    _transcript(store, pid, root, "results/b-runs.md", RUN + "\n(b)\n")
    _transcript(store, pid, root, "results/gone.md", RUN + "\n(gone)\n")
    (root / "results/gone.md").unlink()
    text = "data in results/a-runs.md, results/b-runs.md and results/gone.md"
    assert cited_transcripts(store, pid, [], text) == ["results/a-runs.md", "results/b-runs.md"]
    store.register_file_artifact(rev, "results/b-runs.md")
    assert cited_transcripts(store, pid, [], text) == ["results/a-runs.md"]
    assert cited_transcripts(store, pid, [], "nothing named here") == []


def test_a_file_that_merely_shares_a_name_with_no_kept_transcript_is_not_registered(store):
    pid, root, exp, _ = _project(store)
    (root / "results").mkdir()
    (root / "results/notes.md").write_text("hand-written notes " * 30)          # never saved by the probe tool
    assert kept_transcript_paths(store, pid) == []
    assert cited_transcripts(store, pid, [], "see results/notes.md") == []


# ── the sweep keeps transcripts and credits them to nobody ───────────────────

def test_the_sweep_keeps_saved_transcripts_without_recovering_them(store, monkeypatch):
    said = []
    monkeypatch.setattr(WC, "pretty_log", lambda *a, **k: said.append(" ".join(str(x) for x in a)))
    pid, root, exp, rev = _project(store)
    _transcript(store, pid, root, "results/a-runs.md")
    _transcript(store, pid, root, "results/uncited.md", RUN + "\n(nobody cites this)\n")
    _writeup(root, "experiments/a.md", ["results/a-runs.md"])
    store.register_file_artifact(exp, "experiments/a.md")
    for t in (exp, rev):
        store.update_task(t, status="DONE", result_summary="done")
    out = WC.sweep_project_workspace(store, pid)
    assert not out.get("recovered")
    assert not any("PARTIAL" in line for line in said)
    assert store.list_deliverables(pid) == ["experiments/a.md"]                  # nothing put on the last task
    assert (root / "results/a-runs.md").exists() and (root / "results/uncited.md").exists()


def test_the_sweep_still_recovers_an_unregistered_file_the_probe_tool_did_not_write(store):
    pid, root, exp, rev = _project(store)
    _transcript(store, pid, root, "results/a-runs.md")
    _writeup(root, "experiments/a.md", ["results/a-runs.md"])
    (root / "analysis.py").write_text("print('scores')\n" * 10)
    store.register_file_artifact(exp, "experiments/a.md")
    out = WC.sweep_project_workspace(store, pid)
    assert out.get("recovered") == ["analysis.py"]
    assert "results/a-runs.md" not in store.list_deliverables(pid)


def test_an_unattended_close_registers_the_transcripts_too(store):
    import time
    from ghost_agent.core.coding_executor import CodingResult
    from ghost_agent.core.project_advancer import _finalize_coding
    from ghost_agent.core.planning import ProjectPlan
    pid = store.create_project("Markos study", kind="GENERAL", goal="Summarise the collected notes")
    root = Path(store.ensure_workspace(pid))
    tid = store.add_task(pid, "Summarise the notes → summary.md")
    _transcript(store, pid, root, "results/runs.md")
    (root / "summary.md").write_text("Summary of the notes; raw answers in results/runs.md.\n" + "More text. " * 30)
    plan = ProjectPlan(store, pid)
    nxt = plan.next_ready_leaf()
    cres = CodingResult(ok=True, verified=True, summary="Wrote summary.md", files=["summary.md"])
    res = _finalize_coding(SimpleNamespace(project_store=store), store, plan, pid, nxt, cres, time.time())
    assert res.ok, res
    arts = {a["payload"]: a["task_id"] for a in store.list_artifacts(project_id=pid) if a["kind"] == "file"}
    assert arts.get("results/runs.md") == tid and arts.get("summary.md") == tid


# ── review round 1 ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("typed", ["./results/d.md", "projects/{pid}/results/d.md"])
def test_a_save_path_typed_another_way_is_the_same_file(store, typed):
    pid, root, exp, rev = _project(store)
    (root / "results").mkdir()
    (root / "results/d.md").write_text(RUN)
    assert PT.record(store.memory_dir, pid, typed.format(pid=pid), RUN)
    assert kept_transcript_paths(store, pid) == ["results/d.md"]
    assert cited_transcripts(store, pid, [], "data: results/d.md") == ["results/d.md"]
    store.register_file_artifact(exp, "results/d.md")
    assert cited_transcripts(store, pid, [], "data: results/d.md") == []


def test_a_file_written_over_a_transcript_is_not_registered_as_one(store):
    pid, root, exp, _ = _project(store)
    _transcript(store, pid, root, "results/o.md")
    (root / "results/o.md").write_text("my own tidy summary of the answers\n")
    assert cited_transcripts(store, pid, [], "data: results/o.md") == []


def test_a_long_transcript_still_matches_its_kept_copy(store):
    pid, root, exp, _ = _project(store)
    _transcript(store, pid, root, "results/long.md", RUN + "answer line with words\n" * 60000)
    assert cited_transcripts(store, pid, [], "data: results/long.md") == ["results/long.md"]


def test_a_citation_one_file_away_counts(store):
    pid, root, exp, _ = _project(store)
    _transcript(store, pid, root, "results/a-runs.md")
    _writeup(root, "experiments/a.md", ["results/a-runs.md"])
    (root / "report.md").write_text("Full write-up in experiments/a.md.\n")
    assert cited_transcripts(store, pid, ["report.md"], "") == ["results/a-runs.md"]
    assert cited_transcripts(store, pid, [], "Wrote experiments/a.md") == ["results/a-runs.md"]


def test_a_summary_closed_first_does_not_take_another_tasks_transcripts(store):
    pid, root, exp, rev = _project(store)
    _transcript(store, pid, root, "results/a-runs.md")
    _writeup(root, "experiments/a.md", ["results/a-runs.md"])
    store.register_file_artifact(exp, "experiments/a.md")                   # the experiment task's write-up
    (root / "final.md").write_text("Summary; details in experiments/a.md.\n")
    assert cited_transcripts(store, pid, ["final.md"], "") == []
    assert cited_transcripts(store, pid, ["experiments/a.md"], "") == ["results/a-runs.md"]


def test_work_written_over_a_transcript_path_is_still_judged(store):
    pid, root, exp, _ = _project(store)
    _transcript(store, pid, root, "results/a.md")
    assert P._files_for_task(store, pid, exp, ["results/a.md"]) == {}
    (root / "results/a.md").write_text("my own work, to be judged\n")
    assert list(P._files_for_task(store, pid, exp, ["results/a.md"])) == ["results/a.md"]


def test_the_sweep_keeps_a_transcript_whose_save_path_was_typed_with_a_prefix(store):
    pid, root, exp, rev = _project(store)
    (root / "results").mkdir()
    (root / "results/d.md").write_text(RUN)
    assert PT.record(store.memory_dir, pid, f"projects/{pid}/results/d.md", RUN)
    _writeup(root, "experiments/a.md", [])
    store.register_file_artifact(exp, "experiments/a.md")
    out = WC.sweep_project_workspace(store, pid)
    assert not out.get("recovered") and (root / "results/d.md").exists()


def test_the_constraint_judge_is_not_handed_raw_transcripts(store):
    pid, root, exp, _ = _project(store)
    for i in range(9):
        _transcript(store, pid, root, f"results/r{i}.md", RUN + f"\n(run {i})\n")
        store.register_file_artifact(exp, f"results/r{i}.md")
    _writeup(root, "experiments/a.md", ["results/r0.md"])
    store.register_file_artifact(exp, "experiments/a.md")
    assert list(P._files_for_task(store, pid, exp)) == ["experiments/a.md"]


@pytest.mark.parametrize("verified,registered", [(True, True), (False, False)])
def test_an_unattended_build_that_is_held_gets_no_transcripts(store, verified, registered):
    import time
    from ghost_agent.core.coding_executor import CodingResult
    from ghost_agent.core.planning import ProjectPlan
    from ghost_agent.core.project_advancer import _finalize_coding
    pid = store.create_project("Markos app", kind="CODING", goal="Build the notes app")
    root = Path(store.ensure_workspace(pid))
    tid = store.add_task(pid, "notes.py: build the notes module")
    _transcript(store, pid, root, "results/runs.md")
    (root / "notes.py").write_text("# sample answers in results/runs.md\nprint('notes')\n" * 5)
    plan = ProjectPlan(store, pid)
    cres = CodingResult(ok=True, verified=verified, summary="Built notes.py", files=["notes.py"])
    _finalize_coding(SimpleNamespace(project_store=store), store, plan, pid, plan.next_ready_leaf(), cres,
                     time.time())
    assert ("results/runs.md" in store.list_deliverables(pid)) is registered


async def test_a_close_that_ends_failed_keeps_no_transcripts(store):
    pid, root, exp, _ = _project(store)
    _transcript(store, pid, root, "results/a-runs.md")
    ctx = SimpleNamespace(project_store=store, scratchpad=None, graph_memory=None, workspace_model=None,
                          current_project_id=pid, last_user_content="", sandbox_manager=None,
                          conversation_key="conv-elena")
    await P.tool_manage_projects(ctx, action="task_update", task_id=exp, status="DONE",
                                 result="Ran it; data in results/a-runs.md", deliverables=["experiments/a.md"])
    assert store.get_task(exp)["status"] != "DONE"               # the declared write-up was never written
    assert "results/a-runs.md" not in store.list_deliverables(pid)


def test_same_length_different_bytes_is_not_the_transcript(store):
    pid, root, exp, _ = _project(store)
    _transcript(store, pid, root, "results/s.md")
    (root / "results/s.md").write_text(RUN.replace("steady", "STEADY"))
    assert cited_transcripts(store, pid, [], "data: results/s.md") == []
