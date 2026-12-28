"""§5AZ — autopilot: every end of an unattended task reaches the owner once, a project the owner paused or closed stays
so, one stuck task does not take every day, and the web "advance" marks the project like any owner batch."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from ghost_agent.core import project_advancer as PA
from ghost_agent.core import project_turns as PT
from ghost_agent.core.autonomous_activity import ActivityLog
from ghost_agent.core.planning import ProjectPlan, TaskStatus
from ghost_agent.core.project_digest import render_digest, summarize_since
from ghost_agent.memory.projects import TASK_ATTEMPT_EVENT, ProjectStore
from ghost_agent.tools.outcome import ToolOutcome
from ghost_agent.tools.projects import tool_manage_projects
from ghost_agent.utils.logging import event_origin_context, request_id_context
from tests.test_4ul_autopilot_turns import _FakeTools, _ctx, _executor


@pytest.fixture(autouse=True)
def _turns(monkeypatch):
    monkeypatch.setenv("GHOST_PROJECT_TASK_TURNS", "1")
    PA._NOTIFIED_HOLDS.clear()


@pytest.fixture
def store(tmp_path):
    return ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")


@pytest.fixture
def ctx(store, tmp_path):
    c = _ctx(store)
    c.pushes = []
    c.activity_log = ActivityLog(tmp_path / "activity.jsonl", on_notify=lambda r: c.pushes.append(r.summary))
    return c


def _plan(store, *descs, title="Ferry site", **meta):
    pid = store.create_project(title, kind="CODING", goal="a site about the Kos ferries")
    ids = [store.add_task(pid, d) for d in descs]
    store.update_project(pid, metadata={"autopilot": True, **meta})
    return pid, ids


def _model(monkeypatch, store, script):
    """The model of each task turn: ``script(mp, tools, kw)`` with ``mp(task, status, result)`` = its task_update."""
    from ghost_agent.core import coding_loop as cl

    async def fake(context, **kw):
        agent = _FakeTools([])

        async def mp(**k):
            st = PT._norm_status(k.get("status"))
            for t in PT._task_ids(k):
                ProjectPlan(store, store.get_task(t)["project_id"]).update_status(t, TaskStatus[st],
                                                                                  result=k.get("result") or "")
            return ToolOutcome.ok("updated")
        agent.base["manage_projects"] = agent.available_tools["manage_projects"] = mp
        kw["prepare_agent"](agent)

        async def close(task, status, result):
            return await agent.available_tools["manage_projects"](action="task_update", task_id=task, status=status,
                                                                  result=result)
        return await script(close, agent.available_tools, kw) or "done"
    monkeypatch.setattr(cl, "run_leaf_turn", fake)


def _mine(store, pid):
    """The task the running turn works on."""
    return next(t["id"] for t in store.list_tasks(pid) if t["status"] == "IN_PROGRESS")


async def _build(tools):
    await tools["file_system"](operation="write", path="a.py", content="x")
    await tools["execute"](command="python a.py")


async def _step(ctx, pid):
    return await PA.advance_unattended(ctx, pid, tool_runner=lambda *a, **k: None, coding_executor=_executor())


def _digest(store, since=0):
    return render_digest(summarize_since(store, since))


# ── 1. each outcome once ────────────────────────────────────────────────────────────────────────────────────────────
async def test_done_failed_and_waiting_each_reach_the_owner_once_with_their_cause(ctx, store, monkeypatch):
    """Fails where the turn's own DONE, FAILED and WAITING wrote only a `task_turn` row: an empty digest, no push."""
    pid, (a, b, c, _d) = _plan(store, "Build the page", "Compile the timetable", "Fetch the prices", "Last bit")

    async def go(close, tools, kw):
        await _build(tools)
        t = _mine(store, pid)
        await close(t, *{a: ("DONE", "built and ran it"), b: ("FAILED", "the source is gone"),
                         c: ("WAITING", "needs the ferry API key from Elena")}[t])
    _model(monkeypatch, store, go)
    for _ in range(4):
        await _step(ctx, pid)
    out = _digest(store)
    assert [out.count(x) for x in ("Build the page", "Compile the timetable", "Fetch the prices", "Last bit")] == \
        [1, 1, 1, 0]
    assert "Compile the timetable — the source is gone" in out
    assert "Fetch the prices — needs the ferry API key from Elena" in out.split("need your input")[1]
    assert "I advanced 1 task(s) on 1 project(s)" in out
    assert len(ctx.pushes) == 2, ctx.pushes
    assert "FAILED: Compile the timetable — the source is gone" in ctx.pushes[0]
    assert "needs your input: Fetch the prices — needs the ferry API key" in ctx.pushes[1]
    assert _digest(store, summarize_since(store, 0).new_event_id) == ""            # and never again


async def test_a_plan_of_small_tasks_pushes_nothing_and_shows_one_line(ctx, store, monkeypatch):
    """Fails where every finished task is a message of its own, or the finished plan is a second line beside them."""
    pid, _ = _plan(store, *[f"Build part {i}" for i in range(12)])

    async def go(close, tools, kw):
        await _build(tools)
        await close(_mine(store, pid), "DONE", "ok")
    _model(monkeypatch, store, go)
    for _ in range(12):
        await _step(ctx, pid)
    out = _digest(store)
    assert ctx.pushes == [] and "I advanced 12 task(s)" in out
    lines = [ln for ln in out.splitlines() if "[Ferry site]" in ln]
    assert len(lines) == 1 and "all planned work done" in lines[0] and "and 7 more" in lines[0]


async def test_many_tasks_that_all_need_the_owner_do_not_push_one_by_one(ctx, store, monkeypatch):
    """Fails where thirty independent tasks that each ask are thirty pushes in one night (also after a restart: the
    count is the project's, not the process's). The digest still has each of them."""
    n = PA.UNATTENDED_PUSHES_PER_DAY + 3
    pid, ids = _plan(store, *[f"Fetch table {i}" for i in range(n)])
    store.update_project(pid, metadata={"independent_tasks": ids})

    async def go(close, tools, kw):
        t = _mine(store, pid)
        await close(t, "WAITING", f"which year for {t}?")
    _model(monkeypatch, store, go)
    for _ in range(n):
        await _step(ctx, pid)
        PA._NOTIFIED_HOLDS.clear()
    assert len(ctx.pushes) == PA.UNATTENDED_PUSHES_PER_DAY and "in our next chat" in ctx.pushes[-1]
    assert len(summarize_since(store, 0).needs_user) == n


async def test_one_turn_that_closes_subtasks_is_one_push(ctx, store, monkeypatch):
    """Fails where a turn that split its task and could not do two parts sends two pushes, or where the BLOCKED parent
    is told beside the subtask that failed."""
    pid, (a,) = _plan(store, "Build the app")

    async def go(close, tools, kw):
        kids = [store.add_task(pid, f"Part {i}", parent_id=a) for i in range(3)]
        for k, st in zip(kids, ("DONE", "FAILED", "FAILED")):
            await _build(tools)
            await close(k, st, f"because {st}")
    _model(monkeypatch, store, go)
    await _step(ctx, pid)
    out = _digest(store)
    assert store.get_task(a)["status"] == "BLOCKED"
    assert len(ctx.pushes) == 1 and "Part 1" in ctx.pushes[0] and "Part 2" in ctx.pushes[0]
    assert out.count("Part 1") == out.count("Part 2") == 1 and "Build the app" not in out
    assert "→ FAILED" not in out                     # the project's own end is in those lines already


async def test_a_task_closed_through_its_subtasks_is_one_done_line(ctx, store, monkeypatch):
    """Fails where the subtasks of a finished task are counted as tasks of their own beside it."""
    pid, (a,) = _plan(store, "Build the app")

    async def go(close, tools, kw):
        for k in [store.add_task(pid, f"Part {i}", parent_id=a) for i in range(3)]:
            await _build(tools)
            await close(k, "DONE", "ok")
    _model(monkeypatch, store, go)
    await _step(ctx, pid)
    assert store.get_task(a)["status"] == "DONE"
    assert [d for _t, d, _p in summarize_since(store, 0).done] == ["Build the app"]


@pytest.mark.parametrize("end,said", [("BLOCKED", "waits for the vendor key"), (None, "I looked at the files")])
async def test_a_turn_that_blocks_or_just_ends_is_told_with_its_words(ctx, store, monkeypatch, end, said):
    """Fails where only DONE / FAILED / WAITING are ends: a BLOCKED (nobody but the owner lifts it) and a turn that
    ended without closing its task stayed silent."""
    pid, (a,) = _plan(store, "Fetch the prices")

    async def go(close, tools, kw):
        if end:
            await close(a, end, said)
        return said
    _model(monkeypatch, store, go)
    await _step(ctx, pid)
    assert store.get_task(a)["status"] == (end or "FAILED")
    assert len(ctx.pushes) == 1 and said in ctx.pushes[0] and _digest(store).count("Fetch the prices") == 1


async def test_a_reopened_line_is_not_said_beside_the_same_tasks_line(store):
    """Fails where work added to a FAILED project and then done is "done" and "reopened (new task added)"."""
    pid, _ = _plan(store, "Build the page")
    tok = event_origin_context.set("autopilot")
    try:
        for d in ("Add a legend", "Add a scale"):
            store.update_project(pid, status="FAILED")
            t = store.add_task(pid, d)
        store.log_event(pid, t, "autoadvance_step", {"description": d})
    finally:
        event_origin_context.reset(tok)
    res = summarize_since(store, 0)
    assert len(res.done) == 1 and len(res.milestones) == 1 and "reopened" in res.milestones[0]


async def test_a_project_the_owner_put_away_mid_step_pushes_nothing(ctx, store, monkeypatch):
    """Fails where a deleted project still rings "needs your input"."""
    pid, (a,) = _plan(store, "Fetch the prices")

    async def go(close, tools, kw):
        store.update_project(pid, status="ARCHIVED")
        await close(a, "WAITING", "which year?")
    _model(monkeypatch, store, go)
    await _step(ctx, pid)
    assert store.get_task(a)["status"] == "NEEDS_USER" and ctx.pushes == []


async def test_a_task_waiting_for_the_labs_host_is_not_told_as_needing_the_owner(ctx, store, monkeypatch):
    """Fails where any open wait reads as "needs you": the task waits for a lab and starts again by itself. After the
    third such wait it does wait for the owner — and used to say so to nobody."""
    from ghost_agent.core import lab_waits as LW
    pid, (a,) = _plan(store, "Measure on a lab")
    monkeypatch.setattr(LW, "take_seen", lambda _k: ("labs_down", 0))

    async def nobody(*x, **k):
        return set()
    monkeypatch.setattr(LW, "held_ids", nobody)

    async def go(close, tools, kw):
        return "the labs host did not answer"
    _model(monkeypatch, store, go)
    for _ in range(LW.MAX_ROUNDS):
        await _step(ctx, pid)
        assert store.get_task(a)["status"] == "PENDING"
    assert ctx.pushes == [] and _digest(store) == ""
    assert store.list_task_events(pid, a, TASK_ATTEMPT_EVENT) == []       # nor is it an attempt of the task
    await _step(ctx, pid)
    assert store.get_task(a)["wait_on"] == "owner"
    assert len(ctx.pushes) == 1 and _digest(store).count("Measure on a lab") == 1


async def test_a_held_done_is_one_digest_line_and_one_push(ctx, store, monkeypatch):
    """Fails where the hold (its own event, with the files the re-check reads) is told a second time by the common end."""
    pid, (a,) = _plan(store, "Build the widget → a.py")

    async def go(close, tools, kw):
        await tools["file_system"](operation="write", path="a.py", content="x")
        await close(a, "DONE", "wrote it")
    _model(monkeypatch, store, go)
    await _step(ctx, pid)
    assert store.get_task(a)["wait_on"] == "owner_turn"
    evs = store.list_task_events(pid, a, "autoadvance_needs_user")
    assert len(evs) == 1 and "files" in evs[0]["payload"] and len(ctx.pushes) == 1


async def test_a_step_stopped_from_outside_still_tells_what_it_had_finished(ctx, store, monkeypatch):
    """Fails where the outcome is told only on the normal end: a batch cut at its limit right after a FAILED."""
    pid, (a,) = _plan(store, "Compile the timetable")

    async def go(close, tools, kw):
        await close(a, "FAILED", "the source is gone")
        raise asyncio.CancelledError()
    _model(monkeypatch, store, go)
    with pytest.raises(asyncio.CancelledError):
        await _step(ctx, pid)
    assert len(ctx.pushes) == 1 and "the source is gone" in _digest(store)


async def test_the_owners_own_run_is_in_neither_channel(ctx, store, monkeypatch):
    """Fails where the owner's batch is told back to the owner as something done while they were away."""
    pid, (a, b) = _plan(store, "Build the page", "Fetch the prices")

    async def go(close, tools, kw):
        t = _mine(store, pid)
        await close(t, "DONE" if t == a else "WAITING", "which year?")
    _model(monkeypatch, store, go)
    for _ in range(2):
        await PA.advance_once(ctx, pid, owner_requested=True, tool_runner=lambda *x, **k: None,
                              coding_executor=_executor())
    assert store.get_task(b)["status"] == "NEEDS_USER"
    assert ctx.pushes == [] and _digest(store) == ""


async def test_a_probes_step_pushes_nothing(ctx, store, monkeypatch):
    """Fails where a diagnostic run rings the owner."""
    pid, (a,) = _plan(store, "Compile the timetable")

    async def go(close, tools, kw):
        await close(a, "FAILED", "gone")
    _model(monkeypatch, store, go)
    tok = request_id_context.set("probe-1a2b")
    try:
        await _step(ctx, pid)
        PA._record_failed_activity(ctx, pid, "Compile the timetable", "gone")      # nor any other writer in a probe
    finally:
        request_id_context.reset(tok)
    assert store.get_task(a)["status"] == "FAILED" and ctx.pushes == [] and _digest(store) == ""


async def test_the_newest_end_of_a_task_is_its_only_line(ctx, store):
    """Fails where a task held, then failed, then done after all is three lines."""
    pid, (a, b) = _plan(store, "Build the page", "Compile the timetable")
    tok = event_origin_context.set("autopilot")
    try:
        for t in (a, b):
            store.log_event(pid, t, "autoadvance_needs_user", {"description": "x", "reason": "old"})
            store.log_event(pid, t, "autoadvance_failed", {"description": "x", "reason": "newer"})
    finally:
        event_origin_context.reset(tok)
    store.update_task(a, status="DONE")
    res = summarize_since(store, 0)
    assert res.needs_user == [] and [(d, p) for _t, d, p in res.failed] == [("x — newer", pid)]


async def test_two_projects_of_the_same_name_keep_their_own_ends(store):
    """Fails where the digest groups by title: one project's "all planned work done" lands on the other's line."""
    for i in range(2):
        pid, (a, *_r) = _plan(store, *(["Only task"] if i else ["First", "Second"]))
        tok = event_origin_context.set("autopilot")
        try:
            store.log_event(pid, a, "autoadvance_step", {})
            store.update_task(a, status="DONE")
        finally:
            event_origin_context.reset(tok)
    lines = [ln for ln in _digest(store).splitlines() if "[Ferry site]" in ln]
    assert len(lines) == 2 and [("First" in ln, "all planned" in ln) for ln in sorted(lines)] == \
        [(True, False), (False, True)]


# ── the mislabelled event ───────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("status", ["WAITING", "PENDING"])
async def test_a_status_the_turn_set_is_not_booked_as_someone_elses(ctx, store, monkeypatch, status):
    """Fails where only DONE and FAILED count as the turn's: its own WAITING was logged `by: other`."""
    pid, (a,) = _plan(store, "Fetch the prices")

    async def go(close, tools, kw):
        await close(a, status, "which year?")
    _model(monkeypatch, store, go)
    res = await _step(ctx, pid)
    assert "by" not in store.list_task_events(pid, a, "task_turn")[-1]["payload"]
    assert status == "PENDING" or "which year?" in res.summary


async def test_a_status_the_owner_set_mid_turn_is_theirs_and_not_told(ctx, store, monkeypatch):
    """The other side: the owner paused the task while the turn ran — `by: other`, no push, no line."""
    pid, (a,) = _plan(store, "Fetch the prices")

    async def go(close, tools, kw):
        store.update_task(a, status="PAUSED")
    _model(monkeypatch, store, go)
    await _step(ctx, pid)
    assert store.list_task_events(pid, a, "task_turn")[-1]["payload"]["by"] == "other"
    assert ctx.pushes == [] and _digest(store) == ""


# ── 2. PAUSED and DONE are the owner's ──────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("closed", ["PAUSED", "DONE"])
@pytest.mark.parametrize("how", ["task_add", "task_decompose", "subtask"])
async def test_an_unattended_turn_never_takes_the_project_back(ctx, store, monkeypatch, closed, how):
    """Fails where a follow-up the turn adds sets a project the owner has just paused or closed back to ACTIVE — and
    the next step runs."""
    pid, (a, b) = _plan(store, "Build the page", "Build the map")
    before = len(store.list_tasks(pid))
    said = []

    async def go(close, tools, kw):
        store.update_project(pid, status=closed)               # the owner, from the chat, while the step runs
        if how == "task_add":
            said.append(await tool_manage_projects(ctx, action="task_add", project_id=pid, description="Add a legend"))
        elif how == "task_decompose":
            said.append(await tool_manage_projects(ctx, action="task_decompose", project_id=pid,
                                                   subtasks=["Draw the coast", "Draw the ports"]))
        else:                                                   # a subtask it made is set running
            kid = store.add_task(pid, "Part one", parent_id=b)
            store.update_task(kid, status="IN_PROGRESS")
        await _build(tools)
        await close(a, "DONE", "built")
    _model(monkeypatch, store, go)
    await _step(ctx, pid)
    assert store.get_project(pid)["status"] == closed
    assert len(store.list_tasks(pid)) > before                  # the work is on the list
    assert store.list_events(pid, event_type="project_reopened") == []
    if said:
        assert f"the project stays {closed}" in str(said[0])
    out = _digest(store)
    assert "Build the page" in out and "reopened" not in out    # what the step did is told, also of a paused project
    assert (await _step(ctx, pid)).classification == "blocked"


@pytest.mark.parametrize("closed", ["PAUSED", "DONE"])
async def test_the_owners_add_reopens_as_before(ctx, store, closed):
    """Fails where the wall is on the status, not on who writes."""
    pid, _ = _plan(store, "Build the page")
    store.update_project(pid, status=closed)
    tok = request_id_context.set("4f2a9c")
    try:
        said = await tool_manage_projects(ctx, action="task_add", project_id=pid, description="Add a legend")
    finally:
        request_id_context.reset(tok)
    assert store.get_project(pid)["status"] == "ACTIVE" and "project stays" not in str(said)


@pytest.mark.parametrize("origin,after", [("autopilot", "PAUSED"), ("scheduled", "PAUSED"), ("job", "PAUSED"),
                                          ("sub-agent", "PAUSED"), ("owner", "ACTIVE"), ("system", "ACTIVE")])
def test_who_may_take_a_project_out_of_paused(store, origin, after):
    """A revived task follows the same rule as a new one, for everyone who writes with nobody there."""
    pid, (a, b) = _plan(store, "Build the page", "Build the map")
    store.update_task(a, status="DONE")
    store.update_project(pid, status="PAUSED")
    tok = event_origin_context.set(origin)
    try:
        store.update_task(a, status="PENDING")
        assert store.get_project(pid)["status"] == after
        store.add_task(pid, "One more")
        assert store.get_project(pid)["status"] == after
    finally:
        event_origin_context.reset(tok)


def test_failed_needs_user_and_blocked_follow_the_tasks_whoever_adds(store):
    """Those three are the roll-up's reading of the tasks, not the owner's word: with new open work they are not true
    any more, and a project left in one would never run what was added."""
    for st in ("FAILED", "NEEDS_USER", "BLOCKED"):
        pid, _ = _plan(store, "Build the page", title=st)
        store.update_project(pid, status=st)
        tok = event_origin_context.set("autopilot")
        try:
            store.add_task(pid, "One more")
        finally:
            event_origin_context.reset(tok)
        assert store.get_project(pid)["status"] == "ACTIVE", st


def test_a_closed_projects_constraints_stay_retired_when_unattended_work_is_added(store):
    """Fails where the add leaves the project DONE but its old rules go back into every request."""
    pid, (a,) = _plan(store, "Build the page", constraints=["Greek labels only"])
    store.update_task(a, status="DONE")                         # the plan is finished
    store.update_project(pid, status="DONE")
    tok = event_origin_context.set("autopilot")
    try:
        store.add_task(pid, "One more")
    finally:
        event_origin_context.reset(tok)
    assert not store.get_project(pid)["metadata"].get("constraints")


# ── 3. three attempts of one task ───────────────────────────────────────────────────────────────────────────────────
def _timeouts(monkeypatch, store, pid, stuck, runs, write=None):
    async def go(close, tools, kw):
        t = _mine(store, pid)
        runs.append(t)
        if t in stuck:
            if write:
                p = store.sandbox_root / "projects" / pid / write(len(runs))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("half")
            raise asyncio.TimeoutError()
        await _build(tools)
        await close(t, "DONE", "ok")
    _model(monkeypatch, store, go)


async def test_a_task_that_never_gets_anywhere_fails_after_three_tries_and_the_next_one_runs(ctx, tmp_path, store,
                                                                                           monkeypatch):
    """Fails where the count lives in the day or in the process: a task that always runs out of time took every step
    of every day, the tasks behind it none, and nobody was told. One attempt a day here, each in a "new process"."""
    pid, (a, b) = _plan(store, "Build the huge importer", "Build the small page")
    runs = []
    _timeouts(monkeypatch, store, pid, {a}, runs, write=lambda n: f"part{n}.csv")
    for day in range(1, 5):
        monkeypatch.setattr(PA, "_today", lambda d=day: f"2027-01-{d:02d}")
        ctx.project_store = ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")
        await _step(ctx, pid)
    assert runs == [a, a, a, b]
    row = store.get_task(a)
    assert row["status"] == "FAILED" and "3 attempts" in row["failure_reason"] and "out of time" in row["failure_reason"]
    assert all(f"part{i}.csv" in row["failure_reason"] for i in (1, 2, 3))
    assert store.get_task(b)["status"] == "DONE"
    assert len(ctx.pushes) == 1 and "Build the huge importer" in ctx.pushes[0]
    out = _digest(store)
    assert out.count("Build the huge importer") == 1 and "part1.csv" in out


async def test_a_failed_task_does_not_fail_the_project_while_work_is_open(ctx, store, monkeypatch):
    """Fails where closing the stuck task ends the project: the rest still runs; only when nothing is left open does
    the project read FAILED."""
    pid, (a, b, c) = _plan(store, "Build the huge importer", "Build the page", "Build the map")
    _timeouts(monkeypatch, store, pid, {a}, [])
    for i in range(3):
        await _step(ctx, pid)
    assert store.get_task(a)["status"] == "FAILED" and store.get_project(pid)["status"] == "ACTIVE"
    monkeypatch.setattr(PA, "_today", lambda: "2027-01-02")
    await _step(ctx, pid)
    assert store.get_task(b)["status"] == "DONE" and store.get_project(pid)["status"] == "ACTIVE"
    await _step(ctx, pid)
    assert store.get_task(c)["status"] == "DONE" and store.get_project(pid)["status"] == "FAILED"


async def _attempts(store, pid, tid):
    return len(store.list_task_events(pid, tid, TASK_ATTEMPT_EVENT))


@pytest.mark.parametrize("why", ["owner request", "stopped", "model server", "job", "no turn"])
async def test_what_is_not_the_tasks_fault_is_not_an_attempt(ctx, store, monkeypatch, why):
    """Fails where any step that left the task open counts: a night of the owner chatting, restarts, a dead model
    server or a long job would close good tasks FAILED."""
    pid, (a,) = _plan(store, "Build the importer")
    rid = {}

    async def go(close, tools, kw):
        rid["v"] = kw["request_id"]
        if why == "owner request":
            from ghost_agent.core.llm import BackgroundDeferred
            raise BackgroundDeferred("busy")
        if why == "stopped":
            raise asyncio.CancelledError()
        if why == "model server":
            return "[ATTEMPT_ABORTED_UPSTREAM] the server closed the connection"
        raise asyncio.TimeoutError()
    _model(monkeypatch, store, go)
    if why == "job":
        from ghost_agent.sandbox import jobs as J
        monkeypatch.setattr(J, "get_job_supervisor", lambda _s: SimpleNamespace(
            list_entries=lambda: [{"id": "job-1", "state": "running", "started_by": rid["v"]}]))
    if why == "no turn":
        monkeypatch.setattr(PT, "task_turn_prompt", lambda *x: 1 / 0)
    for day in range(1, 5):
        monkeypatch.setattr(PA, "_today", lambda d=day: f"2027-01-{d:02d}")
        try:
            await _step(ctx, pid)
        except asyncio.CancelledError:
            pass
    assert await _attempts(store, pid, a) == 0 and store.get_task(a)["status"] == "PENDING"


async def test_a_step_with_no_time_for_a_turn_is_not_an_attempt(ctx, store, monkeypatch):
    """Fails where a batch at the end of its time closes the task it never started."""
    pid, (a,) = _plan(store, "Build the importer")
    _timeouts(monkeypatch, store, pid, set(), [])
    res = await PA.advance_unattended(ctx, pid, tool_runner=lambda *x, **k: None, coding_executor=_executor(),
                                      step_timeout_s=61)
    assert res.summary.startswith(PA.OUT_OF_TIME_PREFIX) and await _attempts(store, pid, a) == 0


async def test_a_finished_job_no_longer_excuses_the_task(ctx, store, monkeypatch):
    """Fails where any job on record — landed, or another task's — keeps the task open for ever."""
    pid, (a, b) = _plan(store, "Build the importer", "Other")
    _timeouts(monkeypatch, store, pid, {a}, [])
    from ghost_agent.sandbox import jobs as J
    monkeypatch.setattr(J, "get_job_supervisor", lambda _s: SimpleNamespace(list_entries=lambda: [
        {"state": "done", "started_by": f"{PT.TASK_TURN_RID_PREFIX}{a[:12]}-1"},
        {"state": "running", "started_by": f"{PT.TASK_TURN_RID_PREFIX}{b[:12]}-1"}]))
    await _step(ctx, pid)
    assert await _attempts(store, pid, a) == 1


@pytest.mark.parametrize("edit,left", [
    (dict(description="Build a small importer"), 0), (dict(postconditions=["reads a csv"]), 0),
    (dict(description="Build the importer"), 2),                # the same text again is no edit
    (dict(actual_cost=3.0), 2)])
async def test_an_owners_edit_of_the_task_starts_the_count_again(ctx, store, monkeypatch, edit, left):
    """Fails where a task the owner has just rewritten is closed FAILED at its first new try — or where any write
    (a cost stamp) clears the count."""
    pid, (a,) = _plan(store, "Build the importer")
    _timeouts(monkeypatch, store, pid, {a}, [])
    for _ in range(2):
        await _step(ctx, pid)
    assert await _attempts(store, pid, a) == 2
    tok = request_id_context.set("4f2a9c")
    try:
        store.update_task(a, **edit)
    finally:
        request_id_context.reset(tok)
    assert await _attempts(store, pid, a) == left


async def test_the_turns_own_rewording_does_not_start_the_count_again(ctx, store, monkeypatch):
    """Fails where the stuck model resets its own count by editing its task."""
    pid, (a,) = _plan(store, "Build the importer")

    async def go(close, tools, kw):
        store.update_task(a, description=f"Build the importer, take {kw['request_id']}")
        raise asyncio.TimeoutError()
    _model(monkeypatch, store, go)
    for _ in range(3):
        await _step(ctx, pid)
    assert store.get_task(a)["status"] == "FAILED"


async def test_a_task_that_waited_for_the_owner_starts_again_from_zero(ctx, store, monkeypatch):
    """Fails where tries before an answered question still count after it."""
    pid, (a,) = _plan(store, "Build the importer")
    n = []

    async def go(close, tools, kw):
        n.append(1)
        if len(n) == 3:
            await close(a, "WAITING", "which year?")
            return
        raise asyncio.TimeoutError()
    _model(monkeypatch, store, go)
    for _ in range(3):
        await _step(ctx, pid)
    store.update_task(a, status="PENDING")                      # the owner answered
    monkeypatch.setattr(PA, "_today", lambda: "2027-01-02")
    await _step(ctx, pid)
    assert await _attempts(store, pid, a) == 1 and store.get_task(a)["status"] == "PENDING"


async def test_a_task_split_by_its_turn_is_not_an_attempt(ctx, store, monkeypatch):
    """Fails where the split (its subtasks are the work now) counts against the parent."""
    pid, (a,) = _plan(store, "Build the importer")

    async def go(close, tools, kw):
        store.add_task(pid, "Read the csv", parent_id=a)
    _model(monkeypatch, store, go)
    await _step(ctx, pid)
    assert await _attempts(store, pid, a) == 0


# ── 4. the web "advance" ────────────────────────────────────────────────────────────────────────────────────────────
async def test_two_web_advances_do_not_run_together_and_autopilot_waits(ctx, store, monkeypatch):
    """Fails where the route looks only for an unattended step: a second click, a batch in the chat and a scheduled
    step all started beside it in the same folder."""
    from ghost_agent.api import projects_routes as R
    from ghost_agent.tools import registry as RG
    pid, _ = _plan(store, "Build the page", "Build the map")
    inside, seen = asyncio.Event(), []
    go_on = asyncio.Event()

    async def adv(c, p, **kw):
        seen.append(p)
        inside.set()
        await go_on.wait()
        return PA.AdvanceResult(True, None, "idle", "nothing")
    monkeypatch.setattr(R, "advance_once", adv)
    monkeypatch.setattr(R, "_mark_foreground", lambda *a, **k: None)
    monkeypatch.setattr(R, "_context", lambda r: ctx)
    monkeypatch.setattr(R, "_store", lambda r: store)
    monkeypatch.setattr(R, "get_agent", lambda r: SimpleNamespace())
    monkeypatch.setattr(RG, "get_available_tools", lambda c: {"x": None})
    req = SimpleNamespace(headers={})
    first = asyncio.ensure_future(R.advance_project(pid, req))
    await asyncio.wait_for(inside.wait(), 5)
    with pytest.raises(HTTPException) as e:
        await asyncio.wait_for(R.advance_project(pid, req), 5)
    assert e.value.status_code == 409 and len(seen) == 1
    assert (await PA.advance_many(ctx, pid, max_tasks=1, owner_requested=True)).stop_reason == "batch_running"
    assert "another unattended step" in (await _step(ctx, pid)).summary
    go_on.set()
    assert (await first)["ok"] is True
    assert (await R.advance_project(pid, req))["ok"] is True     # the marker is gone with the step
    # a step of autopilot that is already running: 409, and the marker does not stay behind
    store.update_project(pid, metadata={"step_in_flight": {"boot": PA._BOOT_ID, "ts": PA.time.time(), "id": "x"}})
    with pytest.raises(HTTPException) as e:
        await R.advance_project(pid, req)
    assert e.value.status_code == 409 and "autopilot" in e.value.detail
    assert not PA._owner_batch_live(store.get_project(pid)["metadata"])


# ── a model call put off for the owner's request ────────────────────────────────────────────────────────────────────
def _busy_llm(ctx):
    """The step's own model call waited behind the owner's request and gave up."""
    from ghost_agent.core.llm import LaneDeferred
    asked = []

    async def chat_completion(payload, **kw):
        asked.append(kw.get("task_label"))
        raise LaneDeferred("the owner's request is running")
    ctx.llm_client = SimpleNamespace(chat_completion=chat_completion, foreground_requests=0)
    return asked


@pytest.mark.parametrize("where", ["classifier", "self analysis", "brief", "command", "tool"])
async def test_a_deferred_model_call_puts_the_step_off(ctx, store, monkeypatch, where):
    """Fails where the deferral reads as a failed call: keywords instead of the classifier, a web search instead of
    the self-analysis, a brief with no summary (task DONE), or the task FAILED."""
    from ghost_agent.core.llm import BackgroundDeferred
    monkeypatch.setenv("GHOST_PROJECT_TASK_TURNS", "0")
    asked, ran = _busy_llm(ctx), []
    pid = store.create_project("Ferry notes", kind="GENERAL", goal="ferry history")
    a = store.add_task(pid, "Analyse your own memory architecture" if where == "self analysis"
                       else "Compare the ferry lines of Kos")
    store.update_project(pid, metadata={"autopilot": True})

    async def runner(name, args):
        ran.append(name)
        if where == "tool":
            raise BackgroundDeferred("busy")
        return "1. Ferries\n   https://example.org/f\n[Source: https://example.org/f] Lines run daily."

    async def says(label):
        return label
    classify = {"classifier": PA.default_llm_classifier(ctx, background=True),
                "command": lambda d: says("coding")}.get(where, lambda d: says("research"))
    res = await PA.advance_unattended(ctx, pid, tool_runner=runner, llm_classifier=classify,
                                      code_generator=PA.default_code_generator(ctx))
    assert res.classification == "deferred" and store.get_task(a)["status"] == "PENDING"
    assert ran == {"brief": ["web_search"], "tool": ["web_search"]}.get(where, [])
    assert len(asked) == (0 if where == "tool" else 1)
    m = store.get_project(pid)["metadata"]
    assert not m.get("no_progress_streak") and not m.get("unattended_steps_today") and not m.get("steps_used")
    assert await _attempts(store, pid, a) == 0 and ctx.pushes == [] and _digest(store) == ""


async def test_a_classifier_that_really_failed_still_falls_back_to_the_keywords(ctx, store):
    """The other side: a dead worker is a failed call — the step goes on, and the phase's error hook hears of it."""
    heard = []

    async def chat_completion(payload, **kw):
        raise OSError("worker down")
    ctx.llm_client = SimpleNamespace(chat_completion=chat_completion, foreground_requests=0)
    got = await PA.default_llm_classifier(ctx, on_error=heard.append)("Research the ferry lines")
    assert got == "research" and len(heard) == 1


@pytest.mark.parametrize("what", ["one topic", "topics", "own summarizer", "search"])
async def test_a_research_run_put_off_writes_no_brief(ctx, store, what):
    """Fails where a deferred summary is an empty one: the raw search text is filed as the finding."""
    from ghost_agent.core.llm import BackgroundDeferred
    from ghost_agent.core.project_research import research_project, research_topic
    _busy_llm(ctx)
    pid, _ = _plan(store, "Compare the ferry lines")

    async def runner(name, args):
        if what == "search":
            raise BackgroundDeferred("busy")
        return "1. Ferries https://example.org/f"

    async def own(topic, out):
        raise BackgroundDeferred("busy")
    with pytest.raises(BackgroundDeferred):
        if what == "topics":
            await research_project(ctx, pid, tool_runner=runner)
        else:
            await research_topic(ctx, pid, "Kos ferries", tool_runner=runner,
                                 llm_summarizer=own if what == "own summarizer" else None)
    assert not list((store.sandbox_root / "projects" / pid).rglob("*.md"))


@pytest.mark.parametrize("retry", [False, True])
async def test_a_close_whose_constraint_check_was_put_off_is_not_a_pass(ctx, store, monkeypatch, retry):
    """Fails where the check that never ran lets the DONE through (every call of an idle turn is a background one), or
    where the turn that then ends with its task open is booked FAILED."""
    from ghost_agent.core import coding_loop as cl
    pid, (a,) = _plan(store, "Build the page → a.py")
    store.update_task(a, constraints=["Greek labels only"])
    asked = _busy_llm(ctx)
    f = store.sandbox_root / "projects" / pid / "a.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("print('hello')\n")

    async def fake(context, **kw):
        from ghost_agent.core.llm import BackgroundDeferred
        agent = _FakeTools([])

        async def mp(**k):
            return await tool_manage_projects(ctx, project_id=pid, **k)
        agent.base["manage_projects"] = agent.available_tools["manage_projects"] = mp
        kw["prepare_agent"](agent)
        await _build(agent.available_tools)
        for _ in range(1 + retry):
            with pytest.raises(BackgroundDeferred):
                await agent.available_tools["manage_projects"](action="task_update", task_id=a, status="DONE",
                                                               result="built a.py and ran it", deliverables=["a.py"])
        return "I could not close it"
    monkeypatch.setattr(cl, "run_leaf_turn", fake)
    res = await _step(ctx, pid)
    assert asked and store.get_task(a)["status"] == "PENDING"
    assert res.classification == "deferred" and await _attempts(store, pid, a) == 0 and ctx.pushes == []


async def test_the_confirming_check_put_off_is_not_a_pass_either(ctx, monkeypatch):
    """Fails where the small model said "violates" and the main model's confirmation, put off, counts as "no"."""
    from ghost_agent.core.build_gates import constraint_gate
    from ghost_agent.core.llm import BackgroundDeferred

    async def chat_completion(payload, *, use_worker=False, **kw):
        if not use_worker:
            raise BackgroundDeferred("busy")
        return {"served_by": "worker", "choices": [{"message": {"content":
                '{"violates": true, "constraint": "Greek labels only", "evidence": "a.py"}'}}]}
    ctx.llm_client = SimpleNamespace(chat_completion=chat_completion)
    from ghost_agent.core import llm as L
    monkeypatch.setattr(L, "served_leg", lambda d: {"served_by": "worker"})
    with pytest.raises(BackgroundDeferred):
        await constraint_gate(ctx, ["Greek labels only"], {"a.py": "x"}, is_background=False)
