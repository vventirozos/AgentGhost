"""§4WF — gaps in the project flow seen in requests 3af76bb9 ("redo every single task, throw away all existing
results") and 000fe1a0 (the redo itself), 2026-12-04.

Every test fails in the world before its fix. People and projects are fictional (Elena, Markos, Kosmas)."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from ghost_agent.memory.projects import ProjectStore
from ghost_agent.tools import projects as P
from ghost_agent.tools.outcome import OutcomeStatus
from ghost_agent.utils.logging import request_id_context


@pytest.fixture
def store(tmp_path):
    return ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")


@pytest.fixture
def ran(monkeypatch):
    from ghost_agent.core import project_advancer as PA
    calls = []

    async def fake_many(*a, **k):
        calls.append(1)
        return PA.AdvanceManyResult([], "count_reached", None)
    monkeypatch.setattr(PA, "advance_many", fake_many)
    return calls


def _ctx(store, pid=None):
    return SimpleNamespace(project_store=store, scratchpad=None, graph_memory=None, workspace_model=None,
                           current_project_id=pid, last_user_content="", sandbox_manager=None,
                           conversation_key="conv-elena")


class _rid:
    def __init__(self, rid):
        self.rid = rid

    def __enter__(self):
        self.tok = request_id_context.set(self.rid)

    def __exit__(self, *a):
        request_id_context.reset(self.tok)


def _j(out):
    s = str(getattr(out, "text", None) or out)
    return json.loads(s[s.index("{"):])


def _code(out):
    return getattr(out, "reason_code", None)


async def _call(ctx, action, **kw):
    return await P.tool_manage_projects_for_model(ctx, action=action, **kw)


def _study(store, done=3, open_=1):
    """A project with ``done`` finished tasks and ``open_`` open ones; returns (pid, done ids, open ids)."""
    pid = store.create_project("Elena study", kind="CODING", goal="g")
    d = [store.add_task(pid, f"Chapter {i} → ch{i}.md") for i in range(done)]
    for t in d:
        store.update_task(t, status="DONE", result_summary="written")
    o = [store.add_task(pid, f"Open {i} → open{i}.md") for i in range(open_)]
    return pid, d, o


# ── task_delete takes task_ids ───────────────────────────────────────────────

async def test_task_delete_takes_a_list_of_ids(store):
    """3af76bb9: `task_delete task_ids=[nine ids]` answered "task_id is required"; nine calls followed."""
    pid, d, o = _study(store)
    ctx = _ctx(store, pid)
    with _rid("req-4wf-del"):
        out = await _call(ctx, "task_delete", task_ids=d)
    assert out.status is OutcomeStatus.OK and _j(out)["deleted"] == d and _j(out)["count"] == 3
    assert [t["id"] for t in store.list_tasks(pid)] == o


async def test_task_delete_with_a_list_names_what_it_did_not_find(store):
    pid, d, o = _study(store)
    ctx = _ctx(store, pid)
    with _rid("req-4wf-del-missing"):
        out = _j(await _call(ctx, "task_delete", task_ids=[d[0], "0123456789ab"]))
        none = await _call(ctx, "task_delete", task_ids=["0123456789ab", "ba9876543210"])
    assert out["deleted"] == [d[0]] and out["not_found"] == ["0123456789ab"]
    assert none.status is OutcomeStatus.REJECTED and "task(s) not found" in str(none)
    assert len(store.list_tasks(pid)) == 3


async def test_task_delete_refuses_a_list_that_spans_two_projects(store):
    """The who-may-act gate judges the project of the FIRST id, so every id must be that project's."""
    pid, d, _ = _study(store)
    other, d2, _ = _study(store)
    ctx = _ctx(store, pid)
    with _rid("req-4wf-del-two"):
        out = await _call(ctx, "task_delete", task_ids=[d[0], d2[0]])
    assert out.status is OutcomeStatus.REJECTED and "more than one project" in str(out)
    assert store.get_task(d[0]) and store.get_task(d2[0])


async def test_the_gate_reads_the_project_of_a_list(store):
    pid, d, _ = _study(store)
    other = store.create_project("Markos notes", kind="CODING", goal="g")
    target = P._gate_target(_ctx(store, other), store, "task_delete", {"task_ids": d})
    assert (target or {}).get("id") == pid


async def test_task_delete_counts_a_child_that_went_with_its_parent(store):
    pid = store.create_project("Kosmas game", kind="CODING", goal="g")
    parent = store.add_task(pid, "Phase one")
    child = store.add_task(pid, "Board → board.js", parent_id=parent)
    ctx = _ctx(store, pid)
    with _rid("req-4wf-del-cascade"):
        out = _j(await _call(ctx, "task_delete", task_ids=[parent, child]))
    assert out["deleted"] == [parent, child] and not store.list_tasks(pid)


async def test_task_id_and_task_ids_together_delete_all_of_them(store):
    pid, d, _ = _study(store)
    ctx = _ctx(store, pid)
    with _rid("req-4wf-del-both"):
        out = _j(await _call(ctx, "task_delete", task_id=d[0], task_ids=d[1:]))
    assert out["deleted"] == d


async def test_deleted_tasks_leave_the_projects_per_task_lists(store):
    """After 3af76bb9's deletes `quote_check_tasks` still named two tasks that no longer existed."""
    pid, d, o = _study(store)
    store.update_project(pid, metadata={"quote_check_tasks": [d[0], d[1], o[0]], "independent_tasks": [d[2]]})
    ctx = _ctx(store, pid)
    with _rid("req-4wf-del-lists"):
        await _call(ctx, "task_delete", task_ids=d[:1])
        await _call(ctx, "task_delete", task_id=d[2])
    md = store.get_project(pid)["metadata"]
    assert md["quote_check_tasks"] == [d[1], o[0]] and md["independent_tasks"] == []


# ── replan redo=true ─────────────────────────────────────────────────────────

SUBS = ["Review → review.md", "Report → report.md"]


async def test_replan_redo_replaces_the_done_tasks_too(store):
    pid, d, o = _study(store)
    store.update_project(pid, metadata={"quote_check_tasks": [d[0]]})
    ctx = _ctx(store, pid)
    with _rid("req-4wf-redo"):
        out = _j(await _call(ctx, "replan", subtasks=SUBS, redo=True, go_ahead=True))
    left = store.list_tasks(pid)
    assert [t["id"] for t in left] == out["created"] and len(left) == 2
    assert all(t["status"] == "PENDING" for t in left)
    assert out["replanned"]["removed_done_tasks"] == 3 and out["replanned"]["removed_open_tasks"] == 1
    assert out["replanned"]["kept_done_tasks"] == 0
    assert store.get_project(pid)["metadata"]["quote_check_tasks"] == []
    ledger = store.get_ledger(pid)
    assert "REDONE: all 4 task(s) (3 done) replaced by 2" in ledger and "done task(s) kept" not in ledger


async def test_replan_without_redo_still_keeps_the_done_tasks(store):
    pid, d, o = _study(store)
    ctx = _ctx(store, pid)
    with _rid("req-4wf-noredo"):
        out = _j(await _call(ctx, "replan", subtasks=SUBS))
        out2 = _j(await _call(ctx, "replan", subtasks=SUBS, redo=False))
    assert out["replanned"] == {"removed_open_tasks": 1, "kept_done_tasks": 3}
    assert "removed_done_tasks" not in out2["replanned"]
    assert {t["id"] for t in store.list_tasks(pid)} >= set(d)


async def test_replan_redo_with_no_new_task_changes_nothing(store):
    pid, d, o = _study(store)
    ctx = _ctx(store, pid)
    with _rid("req-4wf-redo-blank"):
        out = await _call(ctx, "replan", subtasks=["  ", ""], redo=True)
    assert out.status is OutcomeStatus.REJECTED and len(store.list_tasks(pid)) == 4


def test_the_model_is_told_about_redo_and_the_list_delete():
    fn = P.MANAGE_PROJECTS_TOOL_DEF["function"]
    assert "redo=true: done tasks go too" in fn["description"]
    assert "task_update · task_delete (both: task_ids=[…] for many)" in fn["description"]
    assert fn["parameters"]["properties"]["redo"] == {"type": "boolean"}
    assert len(json.dumps(P.MANAGE_PROJECTS_TOOL_DEF)) < 7000


# ── the briefing's task tree shows every task ────────────────────────────────

async def test_every_task_of_a_long_plan_is_in_the_briefings_tree(store):
    """3af76bb9: nine tasks of 300–640 characters; the tree was cut at 3,500 and the model listed them again."""
    pid = store.create_project("Elena study", kind="CODING", goal="g")
    ids = [store.add_task(pid, f"Task {i}: " + "a long description of the work to be done here " * 12 + f"→ out{i}.md")
           for i in range(9)]
    store.update_task(ids[0], status="DONE", result_summary="x")
    ctx = _ctx(store, pid)
    with _rid("req-4wf-tree"):
        tree = _j(await _call(ctx, "status"))["briefing"]["task_tree"]
    lines = tree.splitlines()
    assert all(any(f"[{t}]" in ln for ln in lines) for t in ids), tree[:400]
    assert "tree truncated" not in tree and max(len(ln) for ln in lines) <= P.TREE_LINE_CHARS
    assert sum(ln.rstrip().endswith("(DONE)") for ln in lines) == 1
    assert sum(ln.rstrip().endswith("(PENDING)") for ln in lines) == 8


def test_a_short_tree_is_not_touched_and_a_huge_one_still_says_where_the_rest_is():
    short = "⏳ [aaaaaaaaaaaa] Board → board.js (PENDING)\n✅ [bbbbbbbbbbbb] Rules → rules.js (DONE)"
    assert P._tree_for_briefing(short) == short
    huge = "\n".join(f"⏳ [{i:012d}] " + "x" * 300 + " (PENDING)" for i in range(40))
    out = P._tree_for_briefing(huge)
    assert out.endswith("(tree truncated — use action=task_list for the rest)") and len(out) < P.TREE_CHARS + 80


# ── task_list shows the order a close waits for ──────────────────────────────

async def test_task_list_shows_depends_on(store):
    """000fe1a0: a DONE close was refused by the dependencies gate on an order the list did not show."""
    pid = store.create_project("Kosmas game", kind="CODING", goal="g")
    a = store.add_task(pid, "Board → board.js")
    b = store.add_task(pid, "Rules → rules.js")
    ctx = _ctx(store, pid)
    with _rid("req-4wf-deps"):
        await _call(ctx, "task_update", task_id=b, depends_on=[a])
        rows = {t["id"]: t for t in _j(await _call(ctx, "task_list"))["tasks"]}
    assert rows[b]["depends_on"] == [a]


# ── a file named only in a task's text ───────────────────────────────────────

async def test_a_plan_call_names_the_tasks_whose_file_is_only_in_the_text(store):
    """000fe1a0: "write experiments/e5-analysis.md" with no deliverable declared closed DONE without the file."""
    pid = store.create_project("Elena study", kind="CODING", goal="g")
    ctx = _ctx(store, pid)
    with _rid("req-4wf-prose"):
        out = _j(await _call(ctx, "task_decompose", subtasks=[
            "Run the cross-model check and write experiments/e5-analysis.md with the numbers",
            "Report → report.md", "Compare versions 2.0 and 3.1 of the protocol"]))
    rows = out["no_deliverable_declared"]
    assert [r["id"] for r in rows] == [out["created"][0]] and rows[0]["names"] == ["experiments/e5-analysis.md"]
    assert "deliverable" in out["no_deliverable_note"]


async def test_a_plan_whose_files_are_all_declared_carries_no_note(store):
    pid = store.create_project("Elena study", kind="CODING", goal="g")
    ctx = _ctx(store, pid)
    with _rid("req-4wf-prose-none"):
        out = _j(await _call(ctx, "task_decompose", subtasks=["Review → review.md", "Report → report.md"]))
        made = _j(await _call(_ctx(store), "create", title="Markos notes",
                              subtasks=["Collect the notes into notes.md", "Index → index.md"]))
    assert "no_deliverable_declared" not in out and "no_deliverable_note" not in out
    assert [r["names"] for r in made["no_deliverable_declared"]] == [["notes.md"]]


# ── a repeat of a stated plan-only is a wall ─────────────────────────────────

async def test_a_repeated_refusal_of_a_stated_plan_only_is_a_who_may_act_wall(store, ran):
    """§4WE review 2: the loop's argument advice ("re-issue the SAME tool with that one thing corrected") cannot
    pass a plan-only the model stated — only the user's new message lifts it."""
    from ghost_agent.core.agent import _awaits_new_message_confirm, _is_wall
    from ghost_agent.distill.outcome_heuristics import is_designed_stop
    pid, _, _ = _study(store)
    ctx = _ctx(store, pid)
    with _rid("req-4wf-wall"):
        await _call(ctx, "replan", subtasks=SUBS, go_ahead=False)
        first = await _call(ctx, "autoadvance", count="all", go_ahead=True)
        second = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert _code(first) == "plan_only_request" and is_designed_stop(first) and not _is_wall(first)
    assert _code(second) == "plan_only_wall" and _is_wall(second) and not is_designed_stop(second)
    assert _awaits_new_message_confirm([{"name": "manage_projects", "content": second}])
    assert not ran


async def test_a_repeated_refusal_of_an_unstated_plan_only_is_not_a_wall(store, ran):
    """There the corrected argument (go_ahead=true) IS the way on: the argument advice is right."""
    from ghost_agent.core.agent import _is_wall
    pid, _, _ = _study(store)
    ctx = _ctx(store, pid)
    with _rid("req-4wf-nowall"):
        await _call(ctx, "replan", subtasks=SUBS)
        await _call(ctx, "autoadvance", count="all")
        second = await _call(ctx, "autoadvance", count="all")
        third = await _call(ctx, "autoadvance", count="all", go_ahead=True)
    assert _code(second) == "plan_only_repeated" and not _is_wall(second)
    assert _code(third) not in P.PLAN_ONLY_CODES and len(ran) == 1


# ── the experiment stop ──────────────────────────────────────────────────────

def _batch(stop):
    from ghost_agent.core import project_advancer as PA
    return PA.AdvanceManyResult(
        [{"task_id": "aaaaaaaaaaaa", "classification": "ok", "status": "DONE", "summary": "wrote protocol.md"},
         {"task_id": "bbbbbbbbbbbb", "classification": "held", "status": "PENDING",
          "summary": "model experiment: run E1 on the main model"}], stop, None, not_run=["bbbbbbbbbbbb"])


def test_the_experiment_stop_lets_the_model_read_what_the_experiment_needs():
    """000fe1a0: "do it NOW" stood beside "Do NOT read the full built file(s) back" — and the experiment needed
    the protocol the batch had just written."""
    text = P._advance_batch_instruction(_batch("model_experiment"), None)
    assert "do it NOW" in text and "bbbbbbbbbbbb" in text
    assert "Do NOT read the full built file(s) back" not in text
    assert "Read what this task needs" in text
    other = P._advance_batch_instruction(_batch("failed"), None)
    assert "Do NOT read the full built file(s) back" in other            # the other stops keep it


# ── the log's figure mask keeps ids ──────────────────────────────────────────

@pytest.mark.parametrize("line,masked", [
    ("I switched to project 41f745517fe4 and listed its tasks.", "I switched to project 41f745517fe4 and listed its tasks."),
    ("Elena's fund is worth €1,234.56, up 12% over 3 days.", "Elena's fund is worth #, up # over # days."),
    ("Deleted task b9149fe85cf0 and 2 more.", "Deleted task b9149fe85cf0 and # more."),
    ("The run of 20261204 cost 1500.", "The run of # cost #."),                      # digits only: a figure
    ("Paid 12345678 for it.", "Paid # for it."),
])
def test_the_log_mask_hides_figures_and_keeps_ids(line, masked):
    from ghost_agent.core.progress import mask_figures
    assert mask_figures(line) == masked


# ── the failure banner says when its label is cut ────────────────────────────

def test_a_cut_banner_label_is_marked():
    from ghost_agent.core.agent import _banner_label
    long = "NOT started: " + "x" * 300
    assert _banner_label(long) == long[:200] + "…"
    assert _banner_label("ERROR: task not found") == "ERROR: task not found"
    assert _banner_label("y" * 200) == "y" * 200


# ── the step sentence is told when a call was refused ────────────────────────

def test_the_narrator_is_told_a_call_was_refused_outside_the_quoted_result():
    """3af76bb9: the step line read "the plan was only for pacing" — the worker took a refusal for a result."""
    from ghost_agent.core.progress import _FENCE_OPEN, build_prompt
    calls = [{"tool": "manage_projects.autoadvance", "args": {"count": "all"}, "how": "refused",
              "result": "ERROR: NOT started: go_ahead was not given on this request's plan call."},
             {"tool": "execute", "args": {"command": "python run.py"}, "how": "failed", "result": "EXIT CODE: 1"},
             {"tool": "file_system.read", "args": {"path": "a.md"}, "result": "# A"}]
    text = build_prompt("redo it", "", calls)
    rows = [ln for ln in text.splitlines() if ln.startswith("- ")]
    assert rows[0].endswith("REFUSED: it did not run") and rows[1].endswith("FAILED")
    assert "REFUSED" not in rows[2] and "FAILED" not in rows[2] and _FENCE_OPEN not in rows[0]
    assert "A step marked REFUSED did nothing" in text


def test_the_narrator_reads_refused_and_failed_from_the_calls_own_status():
    from ghost_agent.core.progress import ProgressNarrator
    from ghost_agent.tools.outcome import ToolOutcome

    class Tap:
        def progress(self, *_a, **_k):
            pass
    n = ProgressNarrator(Tap(), object(), "redo it")
    n._running = True                                   # no worker call in this test: the job stays pending
    n.after_batch([{"name": "manage_projects", "content": ToolOutcome.rejected("ERROR: NOT started")},
                   {"name": "execute", "content": ToolOutcome.failed("EXIT CODE: 1")},
                   {"name": "file_system", "content": ToolOutcome.ok("# A")}])
    assert [c["how"] for c in n._pending["calls"]] == ["refused", "failed", ""]


# ── an ignored argument is named on a refusal ────────────────────────────────

async def test_a_refused_call_names_the_arguments_it_did_not_read(store):
    pid, d, _ = _study(store)
    ctx = _ctx(store, pid)
    with _rid("req-4wf-args"):
        bad = await _call(ctx, "task_delete", tasks=d, summary="x")
        good = await _call(ctx, "task_list", tasks=d)
    assert bad.status is OutcomeStatus.REJECTED and str(bad).endswith("(Not read — no such argument: tasks.)")
    assert bad.reason_code == "manage_projects_refused"
    assert "Not read" not in str(good) and _j(good)["tasks"]


def test_the_description_names_only_actions_the_model_can_call():
    fn = P.MANAGE_PROJECTS_TOOL_DEF["function"]
    enum = set(fn["parameters"]["properties"]["action"]["enum"])
    assert "cleanup" not in enum and "set_dependency" not in enum
    assert "cleanup" not in fn["description"] and "set_dependency" not in fn["description"]


# ── the change log lists what the owner's batch wrote ────────────────────────

def test_a_task_turn_of_the_owners_request_is_the_owners_change(monkeypatch):
    """000fe1a0: change #4 listed 13 files and not the three its batch wrote — a task turn's context is marked
    simulated, so its writes were never noted and the folder diff dropped them as too old."""
    ctx = SimpleNamespace(simulated=True)
    monkeypatch.setattr(P, "_job_wake_starter", lambda c: False)
    monkeypatch.setattr(P, "_owner_turn_now", lambda: False)
    monkeypatch.setattr(P, "_owner_task_turn", lambda c=None: True)
    assert P._owner_change_turn(ctx)
    monkeypatch.setattr(P, "_owner_task_turn", lambda c=None: False)
    assert not P._owner_change_turn(ctx)                 # any other simulated turn is still nobody's change
    monkeypatch.setattr(P, "_owner_turn_now", lambda: True)
    assert not P._owner_change_turn(ctx)


# ── a removed file leaves the manifest's readers ─────────────────────────────

def _folder(store, pid):
    from pathlib import Path
    root = Path(store._default_workspace(pid))
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_the_map_and_the_file_map_do_not_list_a_file_that_is_gone(store):
    """3af76bb9 removed five folders with `rm -rf`; PROJECT_MAP.md and every briefing went on listing 16 files."""
    pid, d, _ = _study(store)
    root = _folder(store, pid)
    (root / "kept.md").write_text("k")
    (root / "ch0.md").write_text("c")
    store.describe_file(pid, "kept.md", "the kept notes")
    store.describe_file(pid, "gone.md", "the old report")
    store.register_file_artifact(d[0], "ch0.md")
    store.register_file_artifact(d[1], "ch1.md")                    # a deliverable that is not on disk
    store.describe_file(pid, "ch1.md", "chapter one")
    store.describe_file(pid, "planned.md", "to be written by the last task")
    assert "gone.md" in store.present_file_manifest(pid)             # nothing says it was ever removed
    store.add_change(pid, ask="redo it", removed=["gone.md", "kept.md", "ch1.md"])
    assert set(store.get_file_manifest(pid)) >= {"kept.md", "gone.md", "ch1.md"}      # the record is not rewritten
    shown = store.present_file_manifest(pid)
    assert "kept.md" in shown and "gone.md" not in shown
    assert "planned.md" in shown                                     # described before it is written: it stays
    assert "ch1.md" in shown                                         # a deliverable's claim is flagged elsewhere
    store.render_project_map(pid)
    text = (root / "PROJECT_MAP.md").read_text()
    assert "kept.md" in text and "gone.md" not in text
    (root / "gone.md").write_text("back")                            # written later: it shows again
    assert "gone.md" in store.present_file_manifest(pid)


def test_nothing_is_hidden_when_the_folder_cannot_be_seen(tmp_path):
    bare = ProjectStore(tmp_path / "m2")                             # no sandbox root: unknown is not gone
    pid = bare.create_project("Markos notes", kind="CODING", goal="g")
    bare.describe_file(pid, "notes.md", "the notes")
    assert "notes.md" in bare.present_file_manifest(pid)
    assert bare.files_not_on_disk(pid, ["notes.md"]) == set()


def test_a_change_that_removed_a_file_takes_it_out_of_the_manifest(store):
    from ghost_agent.memory.projects import _manifest_removed
    pid, d, _ = _study(store)
    root = _folder(store, pid)
    (root / "still.md").write_text("s")
    for name in ("old.md", "still.md", "other.md"):
        store.describe_file(pid, name, "x")
    store.describe_file(pid, "delivered.md", "x")
    store.register_file_artifact(d[0], "delivered.md")
    _manifest_removed(store, pid, {"removed": ["old.md", "still.md", "delivered.md"]})
    mf = store.get_file_manifest(pid)
    assert "old.md" not in mf and "still.md" in mf and "other.md" in mf      # on disk again = not removed
    assert "delivered.md" in mf and "delivered.md" in store.list_deliverables(pid)   # a deliverable's row stays
    _manifest_removed(store, pid, {"removed": []})
    assert store.forget_manifest_files(pid, ["nope.md"]) == 0


# ── the sweep keeps the system's files and credits them to nobody ────────────

def _sweep(store, pid):
    from ghost_agent.core import workspace_cleanup as WC
    fn = getattr(WC, "sweep_project_workspace", None) or getattr(WC, "cleanup_project_workspace")
    return fn(store, pid)


def test_the_sweep_does_not_credit_the_systems_files_to_a_task(store, caplog):
    """000fe1a0: PROJECT_MAP.md, research/INDEX.md and a research brief became deliverables of the last task
    closed, under a "keep-set was PARTIAL" warning, though every close had named its files."""
    pid, d, _ = _study(store, done=2, open_=0)
    root = _folder(store, pid)
    (root / "research").mkdir()
    for name in ("ch0.md", "PROJECT_MAP.md", "PROJECT_CHANGES.md", "research/INDEX.md", "research/loops.md"):
        (root / name).write_text("text " * 40)
    store.register_file_artifact(d[0], "ch0.md")
    store.update_project(pid, metadata={"research_index": [{"topic": "loops", "path": "research/loops.md"}]})
    out = _sweep(store, pid)
    assert store.list_deliverables(pid) == ["ch0.md"]
    assert not out.get("recovered")
    assert all((root / n).exists() for n in ("PROJECT_MAP.md", "research/INDEX.md", "research/loops.md"))


def test_the_sweep_still_recovers_a_real_forgotten_file(store):
    pid, d, _ = _study(store, done=2, open_=0)
    root = _folder(store, pid)
    for name in ("ch0.md", "engine.py", "PROJECT_MAP.md"):
        (root / name).write_text("text " * 40)
    store.register_file_artifact(d[0], "ch0.md")
    out = _sweep(store, pid)
    assert out.get("recovered") == ["engine.py"] and "engine.py" in store.list_deliverables(pid)
    assert "PROJECT_MAP.md" not in store.list_deliverables(pid)


def test_a_folder_with_nothing_registered_recovers_its_files_and_not_the_systems(store):
    pid, d, _ = _study(store, done=1, open_=0)
    root = _folder(store, pid)
    for name in ("engine.py", "PROJECT_MAP.md"):
        (root / name).write_text("text " * 40)
    out = _sweep(store, pid)
    assert out.get("recovered") == ["engine.py"] and store.list_deliverables(pid) == ["engine.py"]
    assert (root / "PROJECT_MAP.md").exists()


# ── review round 1 ───────────────────────────────────────────────────────────

async def test_a_child_that_went_with_its_parent_leaves_the_lists_too(store):
    pid = store.create_project("Kosmas game", kind="CODING", goal="g")
    parent = store.add_task(pid, "Phase one")
    child = store.add_task(pid, "Board → board.js", parent_id=parent)
    other = store.add_task(pid, "Rules → rules.js")
    store.update_project(pid, metadata={"quote_check_tasks": [child, other], "independent_tasks": [child]})
    with _rid("req-4wf-r1-cascade"):
        await _call(_ctx(store, pid), "task_delete", task_ids=[parent])
    md = store.get_project(pid)["metadata"]
    assert md["quote_check_tasks"] == [other] and md["independent_tasks"] == []


async def test_a_redo_names_the_old_tasks_files(store):
    pid, d, _ = _study(store)
    store.register_file_artifact(d[0], "ch0.md")
    store.register_file_artifact(d[1], "ch1.md")
    with _rid("req-4wf-r1-oldfiles"):
        out = _j(await _call(_ctx(store, pid), "replan", subtasks=SUBS, redo=True))
        plain = _j(await _call(_ctx(store, pid), "replan", subtasks=SUBS))
    assert out["replanned"]["old_files"] == ["ch0.md", "ch1.md"] and "old_files" not in plain["replanned"]


async def test_list_delete_on_a_released_project_is_refused(store):
    pid, d, _ = _study(store)
    store.update_project(pid, status="RELEASED")
    with _rid("req-4wf-r1-released"):
        out = await _call(_ctx(store, pid), "task_delete", task_ids=d)
    assert out.status is OutcomeStatus.REJECTED and len(store.list_tasks(pid)) == 4


@pytest.mark.parametrize("text,names", [
    ("Write ./notes/plan.md for Elena", ["./notes/plan.md"]),
    ("Save the page as app.min.js", ["app.min.js"]),
    ("Mail markos@example.sh about it", []),
    ("Build the Button.jsx component", ["Button.jsx"]),
    ("Compare versions 2.0 and 3.1", []),
])
def test_file_names_in_a_tasks_text(text, names):
    note = P._prose_file_note([("t1", text)])
    assert [r["names"] for r in note.get("no_deliverable_declared", [])] == ([names] if names else [])


def test_false_and_zero_are_not_ignored_arguments():
    assert P._ignored_args({"flag": False, "n": 0, "tasks": ["a"], "action": "task_list"}) == ["tasks"]


# ── review round 2: the store, the change log and the sweep, end to end ──────

import shutil
import time
from pathlib import Path


class _turn:
    """A request's context variables: its id and its scope."""
    def __init__(self, rid, pid, origin=None):
        from ghost_agent.core import request_scope as RS
        self.RS, self.rid = RS, rid
        self.scope = RS.RequestScope(project_id=pid, origin=origin or RS.ORIGIN_OWNER)

    def __enter__(self):
        self.tok = request_id_context.set(self.rid)
        self.st = self.RS.install(self.scope)

    def __exit__(self, *a):
        self.RS.reset(self.st)
        request_id_context.reset(self.tok)


def _live(store, pid, ask, simulated=False):
    return SimpleNamespace(project_store=store, current_project_id=pid, last_user_content=ask,
                           simulated=simulated, conversation_key="conv-elena")


def test_the_owners_entry_lists_the_files_its_batch_wrote(store):
    """000fe1a0 end to end: the task turns (simulated contexts, `sub-ptask-…` ids under the owner's request)
    write three files, then the owner's turn writes one — the entry lists all four."""
    from ghost_agent.memory.projects import flush_change_log, request_root, set_request_parent, watch_project
    pid, _, _ = _study(store)
    root = _folder(store, pid)
    ROOT, task_rid = "a1b2c3d4e5f60718", "sub-ptask-aaaaaaaaaaaa-0a0b0c"
    owner = _live(store, pid, "proceed with all items.")
    with _turn(ROOT, pid):
        P.begin_request_watch(owner, ROOT, "proceed with all items.")
        time.sleep(2.2)
        set_request_parent(task_rid, ROOT)
        watch_project(store, pid, key=request_root(ROOT))
        iso = _live(store, pid, "TASK PROMPT", simulated=True)
        with _turn(task_rid, pid):
            for n in ("t1.md", "t2.md", "t3.md"):
                P.prepare_project_write(iso, str(root / n))
                (root / n).write_text("task")
                P.note_project_write(iso, str(root / n))
        time.sleep(2.5)
        P.prepare_project_write(owner, str(root / "own.md"))
        (root / "own.md").write_text("x")
        P.note_project_write(owner, str(root / "own.md"))
        assert flush_change_log(ROOT, reply="Done.") == 1
    entry = store.list_changes(pid)[0]
    assert sorted(entry["added"]) == ["own.md", "t1.md", "t2.md", "t3.md"]
    assert entry["ask"] == "proceed with all items."


def test_an_unattended_task_turn_writes_its_own_entry(store):
    """Review 2: every task turn's context is simulated, so its entry was never marked as written."""
    from ghost_agent.core import request_scope as RS
    from ghost_agent.memory.projects import flush_change_log, watch_project
    pid, _, _ = _study(store)
    root = _folder(store, pid)
    rid = "sub-ptask-bbbbbbbbbbbb-0a0b0c"
    watch_project(store, pid, key=rid, ask="task: add the index", source="task", task_id="bbbbbbbbbbbb")
    iso = _live(store, pid, "TASK", simulated=True)
    with _turn(rid, pid, RS.ORIGIN_UNATTENDED):
        time.sleep(1.5)
        P.prepare_project_write(iso, str(root / "index.md"))
        (root / "index.md").write_text("task")
        P.note_project_write(iso, str(root / "index.md"))
    assert flush_change_log(rid) == 1
    assert store.list_changes(pid)[0]["added"] == ["index.md"]


def _owner_request(store, pid, rid, ask, fn):
    from ghost_agent.memory.projects import flush_change_log
    live = _live(store, pid, ask)
    with _turn(rid, pid):
        P.begin_request_watch(live, rid, ask)
        time.sleep(1.3)
        P.prepare_project_write(live, project_id=pid, evidence=True)
        fn(live)
        return flush_change_log(rid, reply="Done.")


def test_a_request_that_removes_files_cleans_the_manifest_and_the_map(store):
    """3af76bb9 end to end: `rm -rf` in an owner request → the rows go, PROJECT_MAP.md is rewritten, a
    deliverable's row and description stay, and a row spelt in another case is matched."""
    pid, d, _ = _study(store)
    root = _folder(store, pid)
    (root / "old").mkdir()
    for n in ("keep.md", "old/a.md", "old/b.md", "Readme.md"):
        (root / n).write_text("x")
    for n in ("keep.md", "old/a.md", "old/b.md"):
        store.describe_file(pid, n, "desc of " + n)
    store.describe_file(pid, "README.md", "the readme")
    store.register_file_artifact(d[0], "old/b.md")
    store.render_project_map(pid)
    assert "old/a.md" in (root / "PROJECT_MAP.md").read_text()

    def rm(_live_ctx):
        shutil.rmtree(root / "old")
        (root / "Readme.md").unlink()
    assert _owner_request(store, pid, "11112222aaaabbbb", "throw the old results away", rm) == 1
    mf = store.get_file_manifest(pid)
    assert "old/a.md" not in mf and "README.md" not in mf and "keep.md" in mf
    assert mf["old/b.md"]["desc"] == "desc of old/b.md"                  # a deliverable's row stays
    text = (root / "PROJECT_MAP.md").read_text()
    assert "old/a.md" not in text and "keep.md" in text


def test_a_row_described_after_the_removal_is_shown(store):
    pid, _, _ = _study(store)
    _folder(store, pid)
    store.describe_file(pid, "report.md", "the first report")
    store.add_change(pid, ask="redo", removed=["report.md"], ts=time.time() + 5)
    assert "report.md" not in store.present_file_manifest(pid)
    mf = store.get_file_manifest(pid)
    mf["report.md"]["ts"] = time.time() + 60                            # described again, after the removal
    store.update_project(pid, metadata={"file_manifest": mf})
    assert "report.md" in store.present_file_manifest(pid)


async def test_the_briefing_and_status_do_not_list_a_removed_file(store):
    from ghost_agent.core.prompts import build_project_briefing
    pid, _, _ = _study(store)
    root = _folder(store, pid)
    (root / "engine.py").write_text("x")
    store.describe_file(pid, "engine.py", "the game engine loop")
    store.describe_file(pid, "legacy_engine.py", "the old engine loop")
    store.add_change(pid, ask="redo", removed=["legacy_engine.py"], ts=time.time() + 5)
    with _rid("req-4wf-r2-readers"):
        fm = _j(await _call(_ctx(store, pid), "status"))["briefing"]["file_map"]
    assert "engine.py" in fm and "legacy_engine.py" not in fm
    text = build_project_briefing(store, pid, request_text="fix the engine loop")
    assert "the old engine loop" not in text and "the game engine loop" in text    # the picker's descriptions


def test_forgetting_a_row_goes_through_the_path_contract(store):
    pid, _, _ = _study(store)
    store.describe_file(pid, "notes.md", "x")
    assert store.forget_manifest_files(pid, [f"projects/{pid}/notes.md"]) == 1
    assert "notes.md" not in store.get_file_manifest(pid)


def test_a_research_file_the_model_wrote_is_still_recovered(store):
    """Review 2: the research index lists hand-written files too (origin direct_write) — those are deliverables."""
    pid, d, _ = _study(store, done=2, open_=0)
    root = _folder(store, pid)
    (root / "research").mkdir()
    for n in ("ch0.md", "research/literature-review.md", "research/loops.md"):
        (root / n).write_text("text " * 40)
    store.register_file_artifact(d[0], "ch0.md")
    store.update_project(pid, metadata={"research_index": [
        {"topic": "review", "path": "research/literature-review.md", "origin": "direct_write"},
        {"topic": "loops", "path": "research/loops.md"}]})
    out = _sweep(store, pid)
    assert out.get("recovered") == ["research/literature-review.md"]
    assert store.list_deliverables(pid) == ["ch0.md", "research/literature-review.md"]


def test_a_folder_holding_only_the_systems_files_recovers_nothing(store, monkeypatch):
    from ghost_agent.core import workspace_cleanup as WC
    said = []
    monkeypatch.setattr(WC, "pretty_log", lambda *a, **k: said.append(" ".join(str(x) for x in a)))
    pid, _, _ = _study(store, done=1, open_=0)
    root = _folder(store, pid)
    (root / "PROJECT_MAP.md").write_text("text " * 40)
    out = _sweep(store, pid)
    assert not out.get("recovered") and store.list_deliverables(pid) == []
    assert not any("no deliverables were registered" in line for line in said)
    assert (root / "PROJECT_MAP.md").exists()


@pytest.mark.parametrize("line,masked", [
    ("Paid from de89370400440532013000 today.", "Paid from de# today."),
    ("Ref 12345678a and 1234567e5.", "Ref #a and #e#."),
    ("Account be68539007547034 was debited.", "Account be# was debited."),
    ("A digest 0123456789abcdef0123456789abcdef.", "A digest #abcdef#abcdef."),
    ("Request 3af76bb9 on c40d12d2bef7.", "Request 3af76bb9 on c40d12d2bef7."),
])
def test_the_log_mask_keeps_short_ids_only(line, masked):
    from ghost_agent.core.progress import mask_figures
    assert mask_figures(line) == masked
