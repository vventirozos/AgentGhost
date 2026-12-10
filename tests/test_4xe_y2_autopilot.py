"""§4XE (reader B) — unattended autopilot fairness and batch bookkeeping.

B-M1: a resting project (daily cap / no-progress / runtime / owner cap / a step running) was never stamped, so the
idle loop's least-recently-advanced pick chose it every tick and starved every other autopilot project.
MINORs: a stopped (cancelled) unattended step spent nothing of the daily allowance; the owner's batch did not mark
itself in flight (a scheduled step could build beside it; two owner batches could run at once); the cap stop did not
say which cap.
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from ghost_agent.core import project_advancer as A
from ghost_agent.memory.projects import ProjectStore


def _store(tmp_path):
    return ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")


def _ctx(store):
    return SimpleNamespace(project_store=store, llm_client=None, args=SimpleNamespace())


def _idle_pick(store):
    """The idle loop's own pick (core/agent.py): least recently advanced among `idle_candidates`."""
    c = A.idle_candidates(store)
    if not c:
        return None
    return min(c, key=lambda p: float((p.get("metadata") or {}).get("last_autoadvance_ts", 0) or 0))["id"]


def _two_projects(tmp_path, a_meta):
    store = _store(tmp_path)
    a = store.create_project("A rests")
    b = store.create_project("B waits")
    for p in (a, b):
        store.add_task(p, "build something")
    store.update_project(a, metadata=dict({"autopilot": True, "last_autoadvance_ts": 100.0}, **a_meta))
    store.update_project(b, metadata={"autopilot": True, "last_autoadvance_ts": 200.0})
    return store, a, b


@pytest.mark.parametrize("a_meta", [
    {"unattended_day": None, "unattended_steps_today": 30},                       # the daily cap
    {"unattended_day": None, "no_progress_streak": A.NO_PROGRESS_PAUSE_AT},      # three steps that moved nothing
    {"unattended_day": None, "unattended_runtime_seconds": 7 * 3600},            # the runtime cap
    {"runtime_cap_seconds": 10, "runtime_used_seconds": 50},                      # an owner cap
], ids=["daily_cap", "no_progress", "runtime", "owner_cap"])
def test_a_resting_project_is_not_the_idle_pick(tmp_path, a_meta):
    """Fails where the resting A (advanced longest ago) was the pick on every tick — B never ran."""
    if "unattended_day" in a_meta:
        a_meta = dict(a_meta, unattended_day=A._today())
    store, a, b = _two_projects(tmp_path, a_meta)
    assert A.rest_reason(store.get_project(a)["metadata"]) is not None
    assert _idle_pick(store) == b


def test_a_count_from_another_day_does_not_rest(tmp_path):
    store, a, b = _two_projects(tmp_path, {"unattended_day": "2000-01-01", "unattended_steps_today": 30,
                                           "no_progress_streak": 5})
    assert A.rest_reason(store.get_project(a)["metadata"]) is None
    assert _idle_pick(store) == a                    # yesterday's cap is not today's: A is first again


async def test_every_unattended_run_rotates_the_project(tmp_path):
    """A rest, or "another step is running", returned unstamped: the project stayed the least-recently-advanced pick
    whatever the picker skipped. Fails where `last_autoadvance_ts` stayed 100."""
    store, a, b = _two_projects(tmp_path, {"unattended_day": A._today(), "unattended_steps_today": 30})
    r = await A.advance_unattended(_ctx(store), a)
    assert r.classification == "blocked" and "daily cap of 30" in r.summary
    assert float(store.get_project(a)["metadata"]["last_autoadvance_ts"]) > 200.0
    # a step of this process still running on the project
    store.update_project(b, metadata={"step_in_flight": {"boot": A._BOOT_ID, "ts": time.time(), "id": "x"}})
    r = await A.advance_unattended(_ctx(store), b)
    assert r.summary.startswith("another unattended step")
    assert float(store.get_project(b)["metadata"]["last_autoadvance_ts"]) > 200.0


async def test_a_stopped_step_that_worked_counts_toward_the_daily_cap(tmp_path, monkeypatch):
    """Fails where a cancelled step (a scheduled batch at its limit, a Stop) booked runtime only."""
    store = _store(tmp_path)
    pid = store.create_project("P")
    tid = store.add_task(pid, "build")
    store.update_project(pid, metadata={"autopilot": True})

    async def claims_then_stopped(context, project_id, *a, claim_sink=None, **kw):
        claim_sink.append(tid)
        store.update_task(tid, status="IN_PROGRESS")
        raise asyncio.CancelledError()
    monkeypatch.setattr(A, "advance_once", claims_then_stopped)
    with pytest.raises(asyncio.CancelledError):
        await A.advance_unattended(_ctx(store), pid)
    m = store.get_project(pid)["metadata"]
    assert int(m.get("unattended_steps_today") or 0) == 1
    assert m.get("unattended_day") == A._today()


async def test_a_stopped_step_that_claimed_nothing_spends_nothing(tmp_path, monkeypatch):
    store = _store(tmp_path)
    pid = store.create_project("P")
    store.update_project(pid, metadata={"autopilot": True})

    async def stopped(context, project_id, *a, claim_sink=None, **kw):
        raise asyncio.CancelledError()
    monkeypatch.setattr(A, "advance_once", stopped)
    with pytest.raises(asyncio.CancelledError):
        await A.advance_unattended(_ctx(store), pid)
    assert int(store.get_project(pid)["metadata"].get("unattended_steps_today") or 0) == 0


async def test_the_owners_batch_is_in_flight(tmp_path, monkeypatch):
    """Fails where a scheduled step ran beside the owner's batch, and a second owner batch started too."""
    store = _store(tmp_path)
    pid = store.create_project("P")
    store.add_task(pid, "build")
    store.update_project(pid, metadata={"autopilot": True})
    ctx = _ctx(store)
    inner = {"scheduled": None, "second": None, "depth": 0}

    async def fake_once(context, project_id, *a, owner_requested=False, **kw):
        inner["depth"] += 1
        if inner["depth"] == 1:
            inner["scheduled"] = await A.advance_unattended(ctx, pid)
            inner["second"] = await A.advance_many(ctx, pid, max_tasks=1, owner_requested=True)
        return A.AdvanceResult(True, None, "idle", "no ready leaf")
    monkeypatch.setattr(A, "advance_once", fake_once)
    out = await A.advance_many(ctx, pid, max_tasks=1, owner_requested=True)
    assert inner["depth"] == 1                                   # nothing ran beside the owner's batch
    assert inner["scheduled"].classification == "blocked"
    assert "the owner's own batch" in inner["scheduled"].summary
    assert inner["second"].stop_reason == "batch_running"
    assert out.stop_reason != "batch_running"
    # the marker is gone once the batch ends: the next owner batch runs
    assert not A._owner_batch_live(store.get_project(pid)["metadata"])
    inner["depth"] = 1                                           # (no nested calls this time)
    again = await A.advance_many(ctx, pid, max_tasks=1, owner_requested=True)
    assert again.stop_reason != "batch_running"


async def test_a_dead_processes_owner_marker_does_not_block(tmp_path, monkeypatch):
    store = _store(tmp_path)
    pid = store.create_project("P")
    store.update_project(pid, metadata={"autopilot": True, A.OWNER_BATCH_KEY: {"boot": "old-boot", "ts": time.time(),
                                                                                 "id": "z"}})
    calls = []

    async def fake_once(context, project_id, *a, **kw):
        calls.append(1)
        return A.AdvanceResult(True, None, "idle", "no ready leaf")
    monkeypatch.setattr(A, "advance_once", fake_once)
    await A.advance_unattended(_ctx(store), pid)
    assert calls == [1]


async def test_the_cap_stop_names_the_cap(tmp_path):
    """Fails where a scheduled batch at the daily cap said only "not ACTIVE, or its allowance is used"."""
    from ghost_agent.tools.projects import _advance_batch_instruction
    store = _store(tmp_path)
    pid = store.create_project("P")
    store.add_task(pid, "build")
    store.update_project(pid, metadata={"autopilot": True, "unattended_day": A._today(),
                                        "unattended_steps_today": 5, "unattended_per_day": 5})
    out = await A.advance_many(_ctx(store), pid, max_tasks=3, owner_requested=False)
    assert out.stop_reason == "budget_or_inactive"
    assert "daily cap of 5 unattended tasks" in out.detail
    assert "daily cap of 5 unattended tasks" in _advance_batch_instruction(out, 3)


async def test_a_long_owner_step_keeps_its_marker_fresh(tmp_path, monkeypatch):
    """r1 minor: the marker was refreshed only BEFORE each step — a step longer than the freshness window let a
    scheduled step start beside it. A heartbeat refreshes it while the step runs."""
    store = _store(tmp_path)
    pid = store.create_project("P")
    store.add_task(pid, "build")
    store.update_project(pid, metadata={"autopilot": True})
    ctx = _ctx(store)
    monkeypatch.setattr(A, "OWNER_BATCH_HEARTBEAT_S", 0.01)
    seen = {}

    async def fake_once(context, project_id, *a, **kw):
        t0 = store.get_project(pid)["metadata"][A.OWNER_BATCH_KEY]["ts"]
        await asyncio.sleep(0.3)                                 # the step runs on …
        seen["ts"] = (t0, store.get_project(pid)["metadata"][A.OWNER_BATCH_KEY]["ts"])
        return A.AdvanceResult(True, None, "idle", "no ready leaf")
    monkeypatch.setattr(A, "advance_once", fake_once)
    await A.advance_many(ctx, pid, max_tasks=1, owner_requested=True)
    assert seen["ts"][1] > seen["ts"][0]                         # … and its marker was refreshed meanwhile
    assert not A._owner_batch_live(store.get_project(pid)["metadata"])


def test_a_resting_project_still_says_it_rests_once_a_day(tmp_path):
    """r2 m6: the pick skips a resting project, so the gate that wrote its "resting" line never ran — the line was
    gone. The pick writes it, once per project per day."""
    store, a, b = _two_projects(tmp_path, {"unattended_day": A._today(), "unattended_steps_today": 30})
    for _ in range(3):
        A.idle_candidates(store)
    ev = store.list_events(a, event_type="autopilot_resting")
    assert len(ev) == 1 and ev[0]["payload"]["kind"] == "daily_cap" and ev[0]["payload"]["day"] == A._today()
    assert store.list_events(b, event_type="autopilot_resting") == []
