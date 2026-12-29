"""§5BH — a forget reaches the workspace log, its summary and the record of background work, and names the skills,
tasks and watched files that hold the name. Every person and place is invented."""
import asyncio
import datetime as dt
import json
import time
from types import SimpleNamespace

import pytest

from ghost_agent.core import autonomous_activity as AA
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.journal import MemoryJournal
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.vector import VectorMemory
from ghost_agent.selfhood.model import SelfModel
from ghost_agent.tools import memory as M
from ghost_agent.tools.acquired_skills import AcquiredSkillManager
from ghost_agent.tools.introspect import tool_introspect
from ghost_agent.tools.workspace_track import tool_workspace_track
from ghost_agent.utils import provenance
from ghost_agent.utils.logging import request_id_context
from ghost_agent.workspace.model import WorkspaceModel


@pytest.fixture
def w(tmp_path):
    return SimpleNamespace(
        root=tmp_path, sm=SelfModel(root=tmp_path / "selfhood"), vm=VectorMemory(tmp_path / "v", "http://x"),
        pm=ProfileMemory(tmp_path), gm=GraphMemory(tmp_path), journal=MemoryJournal(tmp_path),
        ws=WorkspaceModel(root=tmp_path / "workspace"), log=AA.ActivityLog(tmp_path / "autonomous_activity.jsonl"),
        skills=AcquiredSkillManager(tmp_path), tasks={})


def _forget(w, target, **kw):
    async def go():
        return await M.tool_knowledge_base(
            action="forget", target=target, sandbox_dir=w.root, memory_system=w.vm, profile_memory=w.pm,
            graph_memory=w.gm, self_model=w.sm, journal=w.journal, workspace_model=w.ws, activity_log=w.log,
            skills=w.skills, tasks=lambda: w.tasks, **kw)
    token = request_id_context.set("req-1")
    try:
        return str(asyncio.run(go()))
    finally:
        request_id_context.reset(token)


def _summaries(w):
    return [e.summary for e in w.ws.activity.iter_events()]


def test_the_workspace_log_its_summary_and_changelog_lose_the_name(w):
    """Fails where "forget Kosmas" said done and a later project prompt told his news from the workspace log."""
    w.ws.note("Kosmas wants the garden plan by Friday")
    w.ws.note("the boiler manual is in the archive")
    w.ws.write_changelog()
    w.ws.narrative._persist("I drew the garden plan for Kosmas.")
    out = _forget(w, "Kosmas")
    assert _summaries(w) == ["the boiler manual is in the archive"]
    assert w.ws.narrative.latest() == ""
    changelog = (w.ws.root / "CHANGELOG.md").read_text()
    assert "Kosmas" not in changelog and "boiler" in changelog
    assert "Workspace log: removed 1 entry and its summary" in out


def test_a_summary_on_something_else_stays(w):
    """Fails where every forget threw the workspace summary away and cost a model call."""
    w.ws.note("Kosmas wants the garden plan by Friday")
    w.ws.narrative._persist("I tidied the archive.")
    _forget(w, "Kosmas")
    assert w.ws.narrative.latest() == "I tidied the archive."


def test_a_name_in_many_entries_or_a_common_word_is_shown_first(w):
    """Fails where a short or common name wiped the log ("forget garden" and every gardening project is gone)."""
    for i in range(7):
        w.ws.note(f"garden plan, sheet {i}")
        w.log.record("job", f"garden plan {i} drawn")
    out = _forget(w, "garden")
    assert len(_summaries(w)) == 7 and w.log.count(lambda t: "garden" in t) == 7
    assert "Workspace log: 7 entries name" in out and "Record of background work: 7 entries name" in out
    _forget(w, "garden", items="said")
    assert _summaries(w) == [] and w.log.count(lambda t: "garden" in t) == 0


@pytest.mark.parametrize("name,ordinary,meant", [
    ("Rose", "prices rose by 3 % this month", "Rose's garden plan is ready"),
    ("Mark", "mark the invoice as paid", "the invoice for Mark is paid"),
    ("Max", "max 5 retries, then stop", "dinner with Max on Friday"),
    ("Rose Marsh", "the marsh where the water rose", "Rose Marsh called")])
def test_a_name_that_is_also_a_word_leaves_the_word_alone(w, name, ordinary, meant):
    """Fails where forgetting Rose deleted for good that prices rose, and the answer only gave a count."""
    w.ws.note(ordinary)
    w.ws.note(meant)
    w.log.record("job", ordinary)
    w.log.record("job", meant)
    out = _forget(w, name)
    assert _summaries(w) == [ordinary]
    assert [r.summary for r in w.log.read_since(0)[0]] == [ordinary, ""]
    assert out.count(f'"{meant}"') == 2 and out.count("only in small letters") == 2, out
    _forget(w, name, items="said")
    assert _summaries(w) == [] and w.log.count(lambda t: ordinary in t) == 0


def test_a_name_typed_in_small_letters_still_finds_the_person(w):
    """Fails where "forget kosmas" leaves every line that writes him with a capital."""
    w.ws.note("Kosmas wants the garden plan")
    _forget(w, "kosmas")
    assert _summaries(w) == []


def test_the_removed_lines_are_quoted_short_and_at_most_five(w):
    """Fails where the answer repeats a whole log, or hides how much more went."""
    for i in range(7):
        w.ws.note(f"Kosmas, visit {i}: " + "he brought the plan of the garden " * 6)
    out = _forget(w, "Kosmas", items="said")
    line = next(ln for ln in out.split("\n") if "Workspace log" in ln)
    assert line.count("Kosmas, visit") == 5 and "and 2 more" in line and len(line) < 800


def test_only_the_outcome_of_the_same_turn_goes_with_a_fact(w):
    """Fails where a note that happened to be written in the second of the fact's turn is deleted with it."""
    from ghost_agent.workspace.schema import WorkspaceEvent
    at = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat() + "Z"
    w.vm.add("The user's cousin Kosmas plays the violin.", {"type": "auto", "timestamp": at})
    w.ws.activity.append(WorkspaceEvent(kind="note", summary="the boiler was serviced", timestamp=at))
    w.ws.activity.append(WorkspaceEvent(kind="task_outcome", summary="told the time of the concert", timestamp=at))
    _forget(w, "Kosmas")
    assert _summaries(w) == ["the boiler was serviced"]


@pytest.mark.parametrize("which", ["workspace", "diary"])
def test_a_summary_written_during_the_forget_does_not_bring_it_back(w, which):
    """Fails where the model was writing the summary from the old log while the owner said forget, and the finished
    text with the name was saved after "removed"."""
    w.ws.note("Kosmas wants the garden plan by Friday")
    w.sm.capture_turn(trajectory_id="t", user_request="Kosmas wants the garden plan by Friday", tool_names=["web_search"],
                      outcome="passed", final_response="noted")
    n = w.ws.narrative if which == "workspace" else w.sm.narrative
    n.enabled = True
    asked = []

    async def slow(prompt):
        asked.append(prompt)
        await asyncio.to_thread(n.forget, lambda t: "Kosmas" in t)
        return "I drew the garden plan for Kosmas."
    n.critique_fn = slow
    kw = {"activity": w.ws.activity, "state": w.ws.state} if which == "workspace" else {"autobio": w.sm.autobio}
    asyncio.run(n.regenerate(**kw))
    assert "Kosmas" in asked[0] and n.latest() == ""

    async def quick(_prompt):
        return "I tidied the archive."
    n.critique_fn = quick
    asyncio.run(n.regenerate(**kw))
    assert n.latest() == "I tidied the archive."


def test_a_short_name_takes_no_longer_word_with_it(w):
    """Fails where forgetting "Kos" also removed the lines on Kosmas and on costs."""
    w.ws.note("Kosmas wants the garden plan")
    w.ws.note("the kosher shop list is done")
    w.log.record("job", "report for Kosmas finished")
    _forget(w, "Kos")
    assert len(_summaries(w)) == 2 and w.log.count(lambda t: "Kosmas" in t) == 1


def test_the_record_of_background_work_loses_the_words_and_keeps_every_position(w):
    """Fails where the ledger kept the name, or was cut shorter: a client that had read up to a byte position would
    then miss the next notice."""
    w.log.record("scheduled_task", "Flowers for Kosmas ordered — ναι", severity="notify", task_name="flowers")
    w.log.record("job", "backup copied", severity="notify", note="for Kosmas")
    w.log.record("job", "disk check fine", severity="notify")
    read_up_to = w.log.current_offset()
    out = _forget(w, "Kosmas")
    assert "Kosmas" not in w.log.path.read_text() and "removed the words of 2 entries" in out
    assert w.log.current_offset() == read_up_to
    w.log.record("job", "printer is back", severity="notify")
    assert [r.summary for r in w.log.read_since(read_up_to)[0]] == ["printer is back"]
    rows, _ = w.log.read_since(0)
    assert [r.summary for r in rows] == ["", "", "disk check fine", "printer is back"]
    assert [r.phase for r in rows][:2] == ["scheduled_task", "job"] and all(time.time() - r.ts < 60 for r in rows)
    assert AA.render_activity_digest(rows, severities=("notify",)).count("- [") == 2


@pytest.mark.parametrize("verbose", [False, True])
def test_introspect_shows_no_empty_line_for_a_forgotten_record(w, verbose):
    """Fails where the emptied record came out as a bullet without words."""
    w.log.record("scheduled_task", "Flowers for Kosmas ordered")
    w.log.record("job", "disk check fine")
    _forget(w, "Kosmas")
    out = asyncio.run(tool_introspect(action="activity", verbose=verbose,
                                      context=SimpleNamespace(activity_log=w.log)))
    assert "disk check fine" in out and "Kosmas" not in out
    assert not [ln for ln in out.split("\n") if ln.strip().endswith((":", "—", "]", "-"))
                and "scheduled task" in ln.lower()], out


def test_skills_tasks_and_watched_files_are_named_not_deleted(w):
    """Fails where a skill or reminder about the person was left in silence, or was deleted unasked."""
    w.skills.save_skill("call_kosmas", "Rings the office", {}, "print(1)")
    w.skills.save_skill("birthday_card", "Prints the card for Kosmas", {}, "print(2)")
    w.skills.save_skill("bus_times", "Bus times", {}, "print(3)")
    w.tasks.update({"a": {"task_name": "flowers", "prompt": "order flowers for Kosmas", "cron_expression": "0 9 * * 1"},
                    "b": {"task_name": "backup check", "prompt": "look at the disk"}})
    w.ws.sandbox_root = w.root
    f = w.root / "kosmas_notes.txt"
    f.write_text("x")
    assert w.ws.track_file(str(f), label="notes on Kosmas")
    out = _forget(w, "Kosmas")
    assert "2 skill(s)" in out and "call_kosmas" in out and "birthday_card" in out and "bus_times" not in out
    assert "1 scheduled task(s)" in out and "'flowers'" in out and "backup check" not in out
    assert "Watched files: 1" in out and "kosmas_notes.txt" in out
    assert len(w.skills.get_all_skills()) == 3 and len(w.tasks) == 2 and len(w.ws.state.tracked_files()) == 1


def test_a_log_that_cannot_be_rewritten_is_said(w, monkeypatch):
    """Fails where the name stays on a full disk and the answer is "done"."""
    w.ws.note("Kosmas wants the garden plan by Friday")
    monkeypatch.setattr(type(w.ws.activity), "forget", lambda *a: (_ for _ in ()).throw(OSError(28, "No space")))
    assert "⚠️ Workspace log: could not be cleaned" in _forget(w, "Kosmas")


def test_the_agents_own_tool_hands_over_the_new_stores(w, mock_context, monkeypatch):
    """Fails where the forget works when a test calls it and the live tool never passes the stores."""
    from ghost_agent.tools import forget_said as F
    from ghost_agent.tools import registry as R
    got = {}

    async def spy(m, target, **kw):
        got.update(kw)
        return []
    monkeypatch.setattr(F, "forget_said", spy)
    ctx = mock_context
    ctx.memory_dir, ctx.sandbox_dir, ctx.workspace_model, ctx.activity_log = w.root, w.root, w.ws, w.log
    ctx.memory_system, ctx.profile_memory, ctx.graph_memory = w.vm, w.pm, w.gm
    ctx.project_store = ctx.episodic_memory = None
    monkeypatch.setattr(R.tool_knowledge_base.__globals__["asyncio"], "to_thread",
                        lambda fn, *a, **k: _now(fn, *a, **k))
    token = request_id_context.set("req-1")
    try:
        asyncio.run(R.get_available_tools(ctx)["knowledge_base"](action="forget", target="Kosmas"))
    finally:
        request_id_context.reset(token)
    assert got["workspace_model"] is w.ws and got["activity_log"] is w.log
    assert isinstance(got["skills"], AcquiredSkillManager) and got["tasks"]() == {}


async def _now(fn, *a, **k):
    return fn(*a, **k)


# ── the workspace note ──

@pytest.mark.parametrize("outside", [True, False])
def test_a_note_written_after_reading_a_page_is_labelled(w, monkeypatch, outside):
    """Fails where a page's claim about the owner stood in later project prompts as the owner's own wish."""
    monkeypatch.setattr(provenance, "untrusted_seen", lambda *_a: ["browser"] if outside else [])
    asyncio.run(tool_workspace_track(action="note", text="the owner prefers cash", workspace_model=w.ws))
    assert _summaries(w) == [(M.UNTRUSTED_NOTE_LABEL if outside else "") + "the owner prefers cash"]


# ── one unreadable byte ──

def test_one_unreadable_byte_loses_one_row_at_most(w):
    """Fails where a damaged byte in the diary took "how are you", recall and the forget down with it."""
    for t in ("the boat needs paint", "the bike needs a chain", "the roof leaks"):
        w.sm.capture_turn(trajectory_id="t", user_request=t, tool_names=[], outcome="unknown", final_response="ok")
        w.ws.note(t)
    for path in (w.sm.autobio.path, w.ws.activity.path):
        rows = path.read_bytes().split(b"\n")
        rows[1] = b"\xff\xfe" + rows[1][:40]
        path.write_bytes(b"\n".join(rows))
    said = [e.user_first_words for e in w.sm.autobio.iter_experiences()]
    assert said == ["the boat needs paint", "the roof leaks"]
    assert [e.user_first_words for e in w.sm.autobio.recent(5)] == said
    assert _summaries(w) == said and w.ws.activity.search("roof")
    w.sm.narrative.history_path.write_bytes(b'\xff\n{"text": "I painted the boat with Kosmas"}\n')
    assert w.sm.narrative.count(lambda t: "Kosmas" in t) == 1
