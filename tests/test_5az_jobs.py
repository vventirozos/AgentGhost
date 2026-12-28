"""§5AZ: background jobs, their follow-up turns and the notices about them.

The real reaper loop drives a real supervisor over files; only the sandbox and the model are stand-ins (the model of
the attempt tests runs inside the real `handle_chat`). Invented data only.
"""
import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import ghost_agent.main as M
from ghost_agent.core import autonomous_activity as AA
from ghost_agent.core.autonomous_activity import ActivityLog
from ghost_agent.sandbox import jobs as J
from ghost_agent.tools import notify_tool as N

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _5ao_app import OWNER, make_app  # noqa: E402
from test_5au_calls import drive as drive_agent, make as make_agent  # noqa: E402
from test_sandbox_job_promotion import FakeSandbox  # noqa: E402

A, B = "job-aaaaaaaa", "job-bbbbbbbb"
GEN = {"State": {"StartedAt": "2026-12-28T10:00:00Z"}}


class SB:
    """No shell: every pid in ``alive`` answers."""

    def __init__(self, ws):
        self.host_workspace, self.container, self.alive = Path(ws), None, {4242}
        self.host_workspace.mkdir(parents=True, exist_ok=True)

    def execute(self, cmd, timeout=60, workdir=None, **k):
        pid = next((p for p in self.alive if str(p) in cmd), None)
        if pid and ("-TERM" in cmd or "sig TERM" in cmd):
            self.alive = set()
        return ("", 0) if pid else ("", 1)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    def clear():
        for s in (M._RESUMED_JOBS, M._LOST_TOLD, M._resume_times, M._DEFER_LOGGED, N._sent_timestamps,
                  AA._SCHED_PAGES, AA._SCHED_LAST_OK, J._LIVE_INFLIGHT):
            s.clear()
    clear()
    monkeypatch.setattr(M, "_SANDBOX_JOB_REAP_EVERY_S", 0.03)
    monkeypatch.setenv("GHOST_QUIET_HOURS", "off")          # these tests also run at night
    yield clear
    clear()


def world(tmp, handler=None):
    """(context, supervisor, wakes); a wake is (request id, prompt)."""
    sb = SB(tmp / "ws")
    (tmp / "mem").mkdir(exist_ok=True)
    ctx = SimpleNamespace(sandbox_manager=sb, activity_log=ActivityLog(tmp / "act.jsonl"), project_store=None,
                          args=SimpleNamespace(model="m"), llm_client=SimpleNamespace(foreground_requests=0),
                          memory_dir=tmp / "mem")
    wakes = []

    class Agent:
        context = ctx

        async def handle_chat(self, body, bg, request_id=None, **k):
            if callable(body.get("_history_refresh")):
                await body["_history_refresh"]()          # as the real one, once it holds the lock
            wakes.append((request_id, body["messages"][0]["content"]))
            return (await handler(request_id) if handler else "Looked at it."), None, None
    ctx.agent = Agent()
    return ctx, J.get_job_supervisor(sb), wakes


def row(jid, state="running", **x):
    r = dict(id=jid, state=state, pid=4242, command="python3 build.py", exit_code=None, project_id=None,
             started_by="ab12cd34", started_at=time.time(), promoted_at=time.time(), deadline_at=time.time() + 600)
    r.update(x)
    return r


def start(sup, *rows):
    """Running rows, recorded as `_promote` records them."""
    with sup._lock:
        reg = sup._load()
        for r in rows:
            reg[r["id"]] = r
        sup._save(reg)
        for r in rows:
            sup._record_launch(r["id"], r["started_by"], r["command"], r)


def land(sup, jid, state="done", **x):
    with sup._lock:
        reg = sup._load()
        assert sup._land(jid, reg[jid], reg, state, **{"exit_code": 0, **x})
        sup._save(reg)


def landed(sup, jid, state="done", exit_code=0, **x):
    start(sup, row(jid, **x))
    land(sup, jid, state, exit_code=exit_code)


async def until(cond, secs=5.0):
    end = time.monotonic() + secs
    while not cond():
        assert time.monotonic() < end, "did not happen"
        await asyncio.sleep(0.01)


class sweeping:
    def __init__(self, ctx):
        self.ctx = ctx

    async def __aenter__(self):
        M._arm_reaper_stop(self.ctx)
        self.task = asyncio.create_task(M._reap_sandbox_jobs(self.ctx))
        return self.task

    async def __aexit__(self, *a):
        M._ask_reaper_to_stop(self.ctx)
        self.task.cancel()
        await asyncio.wait({self.task}, timeout=3)


def records(ctx):
    return ctx.activity_log.read_since(0)[0]


def pages(ctx):
    return [r.summary for r in records(ctx) if r.severity == "notify"]


# ── 1: a follow-up the agent does not survive ───────────────────────────────

async def test_a_follow_up_that_dies_with_the_agent_is_not_run_for_ever(tmp_path, _fresh):
    """World: the follow-up takes the agent down (or a restart cuts it); every boot ran it again, silently."""
    async def never(rid):
        await asyncio.sleep(99)
    seen = []
    for boot in range(5):
        _fresh()
        ctx, sup, wakes = world(tmp_path, never)
        if boot == 0:
            landed(sup, A, exit_code=1)
        async with sweeping(ctx):
            await asyncio.sleep(0.25)
        seen.append(wakes)
    assert [len(w) for w in seen] == [1, 1, 0, 0, 0]
    assert "already started once" not in seen[0][0][1]
    assert "already started once" in seen[1][0][1] and "do not repeat" in seen[1][0][1]
    told = [p for p in pages(ctx) if A in p]
    assert len(told) == 1 and "exit 1" in told[0] and "cut 2 times" in told[0]
    assert sup.pending_wakes() == []


async def test_a_deferred_follow_up_spends_no_attempt(tmp_path):
    """World: the owner chats for an hour while a job waits; its follow-up was given up without ever starting."""
    ctx, sup, wakes = world(tmp_path)
    landed(sup, A)
    ctx.llm_client.foreground_requests = 1
    async with sweeping(ctx):
        await asyncio.sleep(0.3)
        assert not wakes and sup.pending_wakes()[0]["wake_attempts"] == 0
        ctx.llm_client.foreground_requests = 0
        await until(lambda: wakes)
    assert "already started once" not in wakes[0][1]


async def test_the_attempt_is_on_disk_before_the_model_is_asked(tmp_path):
    """World: counted after the turn (or never, by the real chat path) — a crash inside it leaves no trace."""
    ctx, sup, _ = world(tmp_path)
    landed(sup, A)
    agent = make_agent(tmp_path / "ws")
    at_model = []

    async def real(body, bg, request_id=None, **k):
        async def look(**kw):
            at_model.append(sup._load_launches()[A].get("wake_attempts"))
            return "ok"
        agent.available_tools["look"] = look
        hook = body["_history_refresh"]
        inner = agent.handle_chat

        async def with_hook(b, **kw):
            return await inner({**b, "_history_refresh": hook}, **kw)
        agent.handle_chat = with_hook
        out, _ = await drive_agent(agent, {"calls": [{"id": "c1", "function": {"name": "look", "arguments": "{}"}}]},
                                   user=body["messages"][0]["content"])
        return out, None, None
    ctx.agent.handle_chat = real
    async with sweeping(ctx):
        await until(lambda: not sup.pending_wakes(), 30)
    assert at_model == [1]


# ── 2: a result whose record is gone ────────────────────────────────────────

@pytest.mark.parametrize("how", ["deleted", "damaged"])
async def test_a_job_whose_record_is_gone_is_told_once(tmp_path, how, _fresh):
    """World: a command cleans the workspace, `.jobs` included; the job's end was never told to anybody."""
    ctx, sup, wakes = world(tmp_path)
    start(sup, row(A))
    sup._registry_path.unlink() if how == "deleted" else sup._registry_path.write_text('{"job-aaa')
    for _ in range(2):                                   # and not again after a restart
        _fresh()
        async with sweeping(ctx):
            await asyncio.sleep(0.25)
    assert not wakes and [p for p in pages(ctx) if A in p and "not delivered" in p] == pages(ctx)
    assert len(pages(ctx)) == 1


async def test_nothing_is_called_lost_that_is_not(tmp_path):
    """World: the first boot after this deploy pages about jobs of the old version, cancelled or collected ones."""
    ctx, sup, wakes = world(tmp_path)
    sup._record_launch("job-00000001", "ab12cd34", "old version")              # no row, no new fields
    start(sup, row("job-00000002"), row("job-00000003"), row("job-00000004", started_by="probe-1"))
    assert sup.cancel("job-00000002")[0] is True                                # cancelled, then its row goes
    sup.sandbox.alive = {4242}
    start(sup, row(B))
    land(sup, "job-00000003")
    sup.mark_woken("job-00000003")                                              # collected
    with sup._lock:
        reg = sup._load()
        for j in ("job-00000002", "job-00000003", "job-00000004"):
            reg.pop(j)
        sup._save(reg)
    async with sweeping(ctx):
        await asyncio.sleep(0.25)
    assert not wakes and not records(ctx)
    assert sup.get(B)["state"] == "running"


def test_an_unreadable_record_is_not_a_lost_one(tmp_path):
    """World: one failed read of the registry pages about every running job."""
    ctx, sup, _ = world(tmp_path)
    start(sup, row(A))
    os.chmod(sup._registry_path, 0)
    try:
        assert sup.lost_launches() == []
    finally:
        os.chmod(sup._registry_path, 0o600)
    assert sup.lost_launches() == []


async def test_a_result_that_waits_is_not_trimmed(tmp_path):
    """World: 25 jobs end while the owner is busy; five rows were trimmed and never followed up nor told."""
    ctx, sup, wakes = world(tmp_path)
    ids = [f"job-{i:08x}" for i in range(1, 26)]
    start(sup, *[row(j) for j in ids])
    for j in ids:
        land(sup, j)
    sup.reap()
    assert {e["id"] for e in sup.pending_wakes()} == set(ids)
    for j in ids:
        sup.mark_woken(j)
    with sup._lock:
        reg = sup._load()
        sup._trim_terminal(reg)
    assert len(reg) == J._MAX_TERMINAL_ROWS


def test_waiting_results_are_bounded_too(tmp_path):
    """World: wakes never come (jobs switched off mid-way) and the registry grows for ever."""
    ctx, sup, _ = world(tmp_path)
    ids = [f"job-{i:08x}" for i in range(1, J._MAX_OWED_ROWS + 6)]
    start(sup, *[row(j) for j in ids])
    with sup._lock:
        reg = sup._load()
        for n, j in enumerate(ids):
            sup._land(j, reg[j], reg, "done", exit_code=0)
            reg[j]["finished_at"] = 1000.0 + n
        sup._save(reg)
    with sup._lock:
        reg = sup._load()
        sup._trim_terminal(reg)
        sup._save(reg)
    assert len(sup._load()) == J._MAX_OWED_ROWS
    assert {r["id"] for r in sup.lost_launches()} == set(ids[:5])


def test_a_full_launch_store_drops_what_was_delivered_first(tmp_path, monkeypatch):
    """World: the store is full; the oldest record goes, and it is the one job whose result nobody has seen."""
    ctx, sup, _ = world(tmp_path)
    monkeypatch.setattr(sup, "_LAUNCH_STORE_MAX", 3)
    ids = [f"job-{i:08x}" for i in range(1, 7)]
    for n, j in enumerate(ids[:3]):
        start(sup, row(j))
    sup.mark_woken(ids[1])
    start(sup, row(ids[3]))
    assert set(sup._load_launches()) == {ids[0], ids[2], ids[3]}
    start(sup, row(ids[4]))                                   # all owed: then the oldest
    assert set(sup._load_launches()) == {ids[2], ids[3], ids[4]}


# ── 3: the sweep goes on while a follow-up runs ─────────────────────────────

async def test_the_sweep_goes_on_during_a_follow_up_and_only_one_runs(tmp_path):
    """World: a 40-minute follow-up; a runaway job passes its lifetime cap and nobody ends it until the turn is over."""
    gate, now, most = asyncio.Event(), [0], [0]

    async def slow(rid):
        now[0] += 1
        most[0] = max(most[0], now[0])
        await gate.wait()
        now[0] -= 1
    ctx, sup, wakes = world(tmp_path, slow)
    landed(sup, A)
    async with sweeping(ctx):
        await until(lambda: wakes)
        start(sup, row(B, deadline_at=time.time() - 1))
        await until(lambda: sup.get(B)["state"] == "expired")
        await asyncio.sleep(0.2)
        assert len(wakes) == 1
        gate.set()
        await until(lambda: len(wakes) == 2)
    assert most[0] == 1


@pytest.mark.parametrize("how", ["stop", "cancel"])
async def test_shutdown_still_waits_for_the_follow_up_or_cancels_it(tmp_path, how):
    """World: the loop returns while its follow-up still runs — shutdown closes the stores under it."""
    gate, ended = asyncio.Event(), []

    async def slow(rid):
        try:
            await gate.wait()
            ended.append("finished")
            return "Looked at it."
        except asyncio.CancelledError:
            ended.append("cancelled")
            raise
    ctx, sup, wakes = world(tmp_path, slow)
    landed(sup, A)
    async with sweeping(ctx) as task:
        await until(lambda: wakes)
        if how == "stop":
            M._ask_reaper_to_stop(ctx)
            await asyncio.sleep(0.2)
            assert not task.done()
            gate.set()
        else:
            task.cancel()
        await asyncio.wait({task}, timeout=3)
        assert task.done() and ended == ["finished" if how == "stop" else "cancelled"]
    assert bool(sup.pending_wakes()) is (how == "cancel")


def _hanging_model():
    """A model server that takes the question and never answers."""
    hits = []

    async def serve(reader, writer):
        hits.append(1)
        try:
            await reader.read(4096)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            await writer.drain()
            await asyncio.sleep(60)
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()
    return serve, hits


async def test_a_follow_up_cut_by_the_shutdown_is_run_again_at_the_next_start(tmp_path, monkeypatch, _fresh):
    """World: a restart while a follow-up runs. The client closed under it, the abort text was paged as the job's
    result and the job stamped; attempt 2 never came. The turn, the client and its socket are real."""
    from unittest.mock import patch

    from ghost_agent.core.llm import LLMClient
    monkeypatch.setattr(M, "_WAKE_END_GRACE_S", 0.5)
    serve, hits = _hanging_model()
    srv = await asyncio.start_server(serve, "127.0.0.1", 0)
    ctx, sup, _ = world(tmp_path)
    landed(sup, A)
    agent = make_agent(tmp_path / "ws")
    client = LLMClient(f"http://127.0.0.1:{srv.sockets[0].getsockname()[1]}")
    agent.context.llm_client.stream_chat_completion = client.stream_chat_completion
    ctx.agent.handle_chat = agent.handle_chat
    with patch("ghost_agent.core.agent.get_active_tool_definitions", return_value=[]):
        async with sweeping(ctx) as task:
            await until(lambda: hits, 20)
            M._ask_reaper_to_stop(ctx)
            t0 = time.monotonic()
            await M._cut_wake_at_shutdown(ctx)
            assert task.done() and time.monotonic() - t0 < 2
            await client.close()
    srv.close()
    assert not pages(ctx) and [e["wake_attempts"] for e in sup.pending_wakes()] == [1]
    _fresh()
    ctx, sup, wakes = world(tmp_path)
    async with sweeping(ctx):
        await until(lambda: wakes and not sup.pending_wakes())
    assert "already started once" in wakes[0][1] and len(pages(ctx)) == 1


@pytest.mark.parametrize("how", ["swallows the cancel", "the model went first", "raises"])
async def test_what_a_follow_up_says_while_the_agent_goes_down_is_not_its_result(tmp_path, monkeypatch, how):
    """World: the turn answers its own cancel with a text, or the model server stops seconds before the agent does."""
    from ghost_agent.core.agent import cancel_note
    monkeypatch.setattr(M, "_WAKE_END_GRACE_S", 0.2)
    go = asyncio.Event()

    async def turn(rid):
        try:
            await go.wait()
        except asyncio.CancelledError:
            return "I looked at the build."
        if how == "raises":
            raise RuntimeError("connection refused")
        return cancel_note("the model server is not reachable", has_text=False)
    ctx, sup, wakes = world(tmp_path, turn)
    landed(sup, A)
    async with sweeping(ctx) as task:
        await until(lambda: sup._load_launches()[A].get("wake_attempts"))
        M._ask_reaper_to_stop(ctx)
        if how != "swallows the cancel":
            go.set()
        await M._cut_wake_at_shutdown(ctx)
        assert task.done()
    assert not pages(ctx) and [e["id"] for e in sup.pending_wakes()] == [A]


@pytest.mark.parametrize("clock", [False, True])
async def test_a_follow_up_that_ends_during_the_shutdown_is_told_once(tmp_path, clock):
    """World: it was nearly done (or reached its own time limit) when the stop came, and its result is thrown away."""
    from ghost_agent.core.agent import HARD_LIMIT_REASON, cancel_note
    go = asyncio.Event()

    async def turn(rid):
        await go.wait()
        return "The build passed." + (f"\n\n{cancel_note(HARD_LIMIT_REASON, has_text=True)}" if clock else "")
    ctx, sup, wakes = world(tmp_path, turn)
    landed(sup, A)
    async with sweeping(ctx) as task:
        await until(lambda: sup._load_launches()[A].get("wake_attempts"))
        M._ask_reaper_to_stop(ctx)
        asyncio.get_running_loop().call_later(0.1, go.set)
        await M._cut_wake_at_shutdown(ctx)
        assert task.done()
    assert len(pages(ctx)) == 1 and "The build passed." in pages(ctx)[0] and not sup.pending_wakes()


async def test_a_result_that_was_told_is_stamped_even_when_the_cut_comes_between(tmp_path, monkeypatch):
    """World: the cut lands after the page and before the stamp: the next start does the whole follow-up again."""
    monkeypatch.setattr(M, "_WAKE_END_GRACE_S", 0.1)
    # one worker thread, busy when the turn ends: the stamp has to queue
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))

    async def turn(rid):
        asyncio.get_running_loop().run_in_executor(None, time.sleep, 0.8)
        return "The build passed."
    ctx, sup, wakes = world(tmp_path, turn)
    landed(sup, A)
    async with sweeping(ctx):
        await until(lambda: pages(ctx))
        M._ask_reaper_to_stop(ctx)
        await M._cut_wake_at_shutdown(ctx)
        await until(lambda: not sup.pending_wakes())
    assert len(pages(ctx)) == 1


async def test_the_shutdown_ends_the_follow_up_before_the_model_client_closes(monkeypatch):
    """World: the real lifespan closes the client first; the turn under it comes back with an abort text."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from helpers import scratch_dir
    order, up = [], asyncio.Event()

    async def wake():
        up.set()
        try:
            await asyncio.sleep(60)
        finally:
            order.append("follow-up ended")

    async def loop(context, wakes):
        wakes[:] = [asyncio.ensure_future(wake())]
        await context._reaper_stop.wait()
    monkeypatch.setattr(M, "_reap_sandbox_jobs_loop", loop)
    monkeypatch.setattr(M, "_WAKE_END_GRACE_S", 0.2)
    app = MagicMock()
    app.state.args = MagicMock(no_memory=True, worker_nodes_parsed=[], visual_nodes_parsed=[], coding_nodes_parsed=[],
                               critic_nodes_parsed=[], image_gen_nodes_parsed=[], upstream_url="http://mock")
    app.state.context = MagicMock(tor_proxy=None, sandbox_manager=None, memory_dir=os.path.join(scratch_dir("home"), "memory"))
    agent = MagicMock()
    agent.biological_watchdog = AsyncMock(side_effect=lambda: asyncio.sleep(0))
    client = MagicMock()
    client.close = AsyncMock(side_effect=lambda: order.append("client closed"))
    with patch("ghost_agent.main.LLMClient", return_value=client), \
            patch("ghost_agent.main.importlib.util.find_spec", return_value=True), \
            patch("ghost_agent.main.register_lazy_sandbox"), \
            patch("ghost_agent.main.DockerSandbox", side_effect=RuntimeError("no container service here")), \
            patch("ghost_agent.main.ProfileMemory"), patch("ghost_agent.main.GraphMemory"), \
            patch("ghost_agent.main.GhostAgent", return_value=agent):
        async with M.lifespan(app):
            await asyncio.wait_for(up.wait(), 10)
    assert order == ["follow-up ended", "client closed"]


async def test_a_scheduled_task_gives_way_to_a_follow_up(tmp_path):
    """World: a cron task fires into a running follow-up and queues behind it for up to 45 minutes."""
    from ghost_agent.tools.tasks import should_defer_scheduled_task
    seen = []

    async def turn(rid):
        seen.append(should_defer_scheduled_task(ctx.llm_client))
    ctx, sup, wakes = world(tmp_path, turn)
    landed(sup, A)
    async with sweeping(ctx):
        await until(lambda: not sup.pending_wakes())
    assert seen == [True] and not should_defer_scheduled_task(ctx.llm_client)


# ── 4: the hourly cap tells how the job ended ───────────────────────────────

@pytest.mark.parametrize("state,code,ok", [("done", 1, False), ("done", 0, True), ("expired", None, False)])
async def test_the_capped_notice_says_how_the_job_ended(tmp_path, state, code, ok):
    """World: a failed build over the cap was booked "finished", ok."""
    ctx, sup, wakes = world(tmp_path)
    landed(sup, A, state, exit_code=code)
    M._resume_times[:] = [time.time()] * M._MAX_RESUMES_PER_HOUR
    async with sweeping(ctx):
        await until(lambda: pages(ctx))
    (rec,) = [r for r in records(ctx) if r.phase != "job"]
    assert not wakes and rec.severity == "notify" and str(rec.meta["ok"]) == str(ok)
    assert (f"exit {code}" in rec.summary) is (code is not None) and state in rec.summary


# ── 5: one page per result ──────────────────────────────────────────────────

@pytest.mark.parametrize("limited", [False, True])
async def test_one_page_per_result(tmp_path, limited):
    """World: the follow-up notifies the owner and its conclusion pages again. Limited: the notification was refused
    by the hourly limit, and then nothing at all reached the owner."""
    from ghost_agent.utils.logging import request_id_context
    if limited:
        N._sent_timestamps[:] = [time.time()] * N._MAX_PER_HOUR

    async def tells(rid):
        tok = request_id_context.set(rid + "#2")
        try:
            N.open_request(rid + "#2")
            await N.tool_notify_operator("The nightly build passed", context=ctx)
            N.flush_held(rid + "#2")
        finally:
            request_id_context.reset(tok)
        return "The nightly build passed."
    ctx, sup, wakes = world(tmp_path, tells)
    landed(sup, A)
    async with sweeping(ctx):
        await until(lambda: any(r.phase != "job" and A in r.summary for r in records(ctx)))
    assert len(pages(ctx)) == 1
    assert len([r for r in records(ctx) if r.phase != "job" and A in r.summary]) == 1      # the conclusion is in the ledger either way


# ── 6: the workspace does not decide what the agent believes ────────────────

async def test_a_forged_end_and_project_are_not_believed(tmp_path):
    """World: a command writes its running job "done, exit 0, project X": supervision ended and X got a turn."""
    ctx, sup, wakes = world(tmp_path)
    start(sup, row(A, project_id="p-own"))
    reg = json.loads(sup._registry_path.read_text())
    reg[A].update(state="done", exit_code=0, reported_at=None, woken_at=None, project_id="p-other")
    sup._registry_path.write_text(json.dumps(reg))
    async with sweeping(ctx):
        await asyncio.sleep(0.2)
        assert not wakes and sup.get(A)["state"] == "running" and sup.get(A)["project_id"] == "p-own"
    land(sup, A, exit_code=3)
    reg = json.loads(sup._registry_path.read_text())
    reg[A]["exit_code"] = 0
    sup._registry_path.write_text(json.dumps(reg))
    assert sup.pending_wakes()[0]["exit_code"] == 3


async def test_a_job_of_the_previous_version_still_wakes(tmp_path):
    """World: a job that landed just before the deploy is put back to running, or never followed up."""
    ctx, sup, wakes = world(tmp_path)
    with sup._lock:
        sup._save({A: row(A, "done", exit_code=0, reported_at=None, woken_at=None, finished_at=time.time())})
        sup._save_launches({A: {"started_by": "ab12cd34", "command": "make", "at": time.time(), "woken": False}})
    async with sweeping(ctx):
        await until(lambda: wakes)
    assert "EXIT CODE: 0" in wakes[0][1]


# ── 7, 8: real processes ────────────────────────────────────────────────────

class Real(FakeSandbox):
    def __init__(self, ws, cid="c1"):
        super().__init__(ws)
        self.container = SimpleNamespace(id=cid, attrs=GEN)


def _gone(pid):
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return not r or r.startswith("Z")


def test_cancel_of_a_job_that_had_finished_keeps_its_result(tmp_path):
    """World: the job ended a second ago with exit 3; "cancelled" was written over it and the code was gone."""
    sup = J.SandboxJobSupervisor(Real(tmp_path / "ws"))
    entry, why = sup.start_detached("sh -c 'echo hi; sleep 1.2; exit 3'", label="x")
    assert entry, why
    end = time.monotonic() + 10
    while sup._read_exit(entry["id"]) is None and time.monotonic() < end:
        time.sleep(0.05)
    killed, said = sup.cancel(entry["id"])
    assert killed is False and "already finished (exit 3)" in said
    got = sup.get(entry["id"])
    assert got["state"] == "done" and got["exit_code"] == 3
    assert sup.pending_wakes() == [] and sup.lost_launches() == []


def _cut_run(tmp_path):
    """An agent process that dies while it waits for a command. Returns (workspace, job id, pid of the command)."""
    ws = tmp_path / "ws"
    code = (f"import sys; sys.path[:0] = {[str(Path(J.__file__).parents[2]), str(Path(__file__).parent)]!r}\n"
            "from pathlib import Path\nfrom test_5az_jobs import Real, J\n"
            f"J.SandboxJobSupervisor(Real(Path({str(ws)!r}))).run('sleep 60', timeout=600)\n")
    p = subprocess.Popen([sys.executable, "-c", code], env={**os.environ, "GHOST_API_KEY": "test-ghost-key"},
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    store = tmp_path / "system" / "sandbox_job_inflight.json"
    try:
        end = time.monotonic() + 40
        while time.monotonic() < end:
            if store.exists() and list(ws.glob(".jobs/*.pid")):
                (jid, rec), = json.loads(store.read_text()).items()
                if (ws / ".jobs" / f"{jid}.pid").read_text().strip():
                    return ws, jid, rec["pid"], p
            time.sleep(0.05)
        raise AssertionError("the command did not start")
    except BaseException:
        p.kill()
        raise


@pytest.mark.parametrize("case", ["cut", "other container", "pid file differs", "agent alive"])
def test_a_command_cut_with_its_agent_is_ended_only_when_it_is_that_command(tmp_path, case):
    """World: the agent dies while it waits for a command; the command and its log ran on with no cap, for ever.
    In the other cases the number may be somebody else's process: nothing is signalled."""
    ws, jid, pid, agent = _cut_run(tmp_path)
    try:
        if case != "agent alive":
            agent.send_signal(signal.SIGKILL)
            agent.wait(10)
        if case == "pid file differs":
            (ws / ".jobs" / f"{jid}.pid").write_text(str(pid + 1))
        sup = J.SandboxJobSupervisor(Real(ws, "c2" if case == "other container" else "c1"))
        out = sup.reap_cut_runs()
        left = sorted(f.name for f in (ws / ".jobs").glob("job-*"))
        assert _gone(pid) is (case == "cut")
        assert out[{"cut": "ended", "other container": "cleaned"}.get(case, "left")] == [jid]
        assert bool(left) is (case in ("pid file differs", "agent alive"))
        assert (jid in sup._load_inflight()) is bool(left)
    finally:
        agent.kill()
        agent.wait(10)
        for stop in (lambda: os.killpg(pid, 9), lambda: os.kill(pid, 9)):
            try:
                stop()
            except OSError:
                pass


def test_a_container_that_does_not_answer_at_boot_is_asked_again(tmp_path):
    """World: the sandbox comes up after the agent: the one check at boot learned nothing and the command stayed."""
    ws, jid, pid, agent = _cut_run(tmp_path)
    try:
        agent.kill()
        agent.wait(10)
        sup = J.SandboxJobSupervisor(Real(ws))
        up, sup.sandbox.container = sup.sandbox.container, None
        sup.reap()
        assert not _gone(pid) and jid in sup._load_inflight()
        sup.sandbox.container = up
        sup.reap()
        assert _gone(pid) and not list((ws / ".jobs").glob("job-*"))
    finally:
        try:
            os.killpg(pid, 9)
        except OSError:
            pass


def test_a_sweep_does_not_touch_a_command_this_agent_waits_for(tmp_path):
    """World: the sweep takes a command of this very process, a minute into its run, for a cut one and kills it."""
    sup = J.SandboxJobSupervisor(Real(tmp_path / "ws"))
    done = []
    t = threading.Thread(target=lambda: done.append(sup.run("sh -c 'sleep 3; echo built'", timeout=60)))
    t.start()
    end = time.monotonic() + 10
    while not (sup._load_inflight() and list(sup.host_dir.glob("*.pid"))) and time.monotonic() < end:
        time.sleep(0.02)
    time.sleep(0.3)
    assert sup.reap_cut_runs() == {"ended": [], "cleaned": [], "left": []}
    t.join(20)
    assert b"built" in done[0][0] and done[0][1] == 0
    assert sup._load_inflight() == {} and not J._LIVE_INFLIGHT


def _noted(tmp_path, agent_pid=99999999, at=None):
    """A run noted by an agent that is gone, its process number alive. Returns (supervisor, signals sent)."""
    sb, sent = SB(tmp_path / "ws"), []
    sb.container = SimpleNamespace(id="c1", attrs=GEN)
    real = sb.execute

    def execute(cmd, *a, **k):
        if "-TERM" in cmd or "sig TERM" in cmd:
            sent.append(cmd)
        return real(cmd, *a, **k)
    sb.execute = execute
    sup = J.SandboxJobSupervisor(sb)
    sup._write_script(A, "true", 60)
    sup._note_inflight(A, 4242)
    (sup.host_dir / f"{A}.pid").write_text("4242\n")
    J._LIVE_INFLIGHT.clear()
    data = json.loads(sup._inflight_store.read_text())
    data[A].update(agent_pid=agent_pid, at=time.time() if at is None else at)
    sup._inflight_store.write_text(json.dumps(data))
    return J.SandboxJobSupervisor(sb), sent


@pytest.mark.parametrize("ended", [True, False])
def test_a_cut_command_that_had_ended_is_never_signalled(tmp_path, ended):
    """World: the command ended with its agent, its number went to the owner's web server, and the boot killed that."""
    sup, sent = _noted(tmp_path)
    if ended:
        (sup.host_dir / f"{A}.exit").write_text(f"{sup._nonces[A]} 0\n")
    out = sup.reap_cut_runs()
    assert bool(sent) is not ended and out["cleaned" if ended else "ended"] == [A]
    assert not list(sup.host_dir.glob("job-*")) and sup._load_inflight() == {}


@pytest.mark.parametrize("case", ["ends later", "number reused", "a day old"])
def test_a_number_that_looks_like_a_live_agent_does_not_keep_a_cut_command_for_ever(tmp_path, monkeypatch, case):
    """World: the dead agent's process number belongs to another program (or a second agent) at boot; the run was left
    and no sweep asked again."""
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        now = time.time()
        if case == "a day old":                               # when that program began cannot be read
            import psutil
            monkeypatch.setattr(psutil, "Process", lambda pid: (_ for _ in ()).throw(psutil.AccessDenied(pid)))
        sup, sent = _noted(tmp_path, other.pid, {"ends later": now, "number reused": now - 3600,
                                                 "a day old": now - 90000}[case])
        if case == "ends later":
            sup.reap()
            sup.reap()
            assert not sent and A in sup._load_inflight()
            other.kill()
            other.wait(10)
        sup.reap()
        assert len(sent) >= 1 and sup._load_inflight() == {}
        asked = []
        sup.reap_cut_runs = lambda: asked.append(1)
        sup.reap()
        assert not asked
    finally:
        other.kill()
        other.wait(10)


def test_old_files_of_no_job_go_and_all_others_stay(tmp_path):
    """World: files of cut commands from before this version stay for good; or the clean-up takes a live job's log."""
    ctx, sup, _ = world(tmp_path)
    start(sup, row(A))
    old = time.time() - 30 * 86400
    for name, when in ((f"{A}.log", old), (f"{B}.log", old), (f"{B}.cmd.sh", old), ("job-cccccccc.log", time.time()),
                       ("job-dddddddd.notes.txt", old), ("notes.txt", old)):
        (sup.host_dir / name).write_text("x")
        os.utime(sup.host_dir / name, (when, when))
    assert sup.reap_cut_runs() == {"ended": [], "cleaned": [B], "left": []}
    assert {f.name for f in sup.host_dir.iterdir()} - {"registry.json"} == {
        f"{A}.log", "job-cccccccc.log", "job-dddddddd.notes.txt", "notes.txt"}


# ── 9: damaged delivery positions ───────────────────────────────────────────

def test_damaged_delivery_positions_do_not_skip_the_waiting_notices():
    """World: notify_consumers.json is torn; every client was "new", started at the end, and its notices were gone."""
    app, agent = make_app()
    c = TestClient(app)
    log = agent.context.activity_log = ActivityLog(agent.context.memory_dir.parent / "autonomous_activity.jsonl")
    path = agent.context.memory_dir.parent / "notify_consumers.json"

    def ask(who):
        return c.get("/api/notifications/pending", params={"consumer": who}, headers=OWNER)
    log.record("job", "seen by both", severity="notify")
    for who in ("slack", "web-ui"):
        assert c.post("/api/notifications/ack", json={"consumer": who, "watermark": log.current_offset()},
                      headers=OWNER).json()["ok"]
    log.record("job", "the Kos backup failed", severity="notify")
    path.write_text('{"slack": 1')
    assert "the Kos backup failed" in ask("slack").text and "seen by both" not in ask("slack").text
    assert c.post("/api/notifications/ack", json={"consumer": "slack", "watermark": log.current_offset()},
                  headers=OWNER).json()["ok"]
    assert "the Kos backup failed" in ask("web-ui").text
    os.chmod(path, 0)
    try:
        assert ask("web-ui").status_code == 503
    finally:
        os.chmod(path, 0o600)
    assert "the Kos backup failed" in ask("web-ui").text


# ── 10: the clock set back ──────────────────────────────────────────────────

async def test_a_clock_set_back_does_not_hold_the_hourly_limits(tmp_path):
    """World: the clock was two hours ahead and is corrected: no notification and no follow-up for two hours."""
    ahead = time.time() + 7200
    N._sent_timestamps[:] = [ahead] * N._MAX_PER_HOUR
    M._resume_times[:] = [ahead] * M._MAX_RESUMES_PER_HOUR
    AA._SCHED_PAGES[A] = [ahead] * 50
    assert not N._rate_limited()
    ctx, sup, wakes = world(tmp_path)
    landed(sup, A)
    async with sweeping(ctx):
        await until(lambda: wakes and pages(ctx))
    N._sent_timestamps[:] = [time.time()] * N._MAX_PER_HOUR
    assert N._rate_limited()


# ── 11: a chain of follow-ups ───────────────────────────────────────────────

async def test_a_chain_of_follow_ups_ends_and_the_owner_is_told(tmp_path, monkeypatch):
    """World: each follow-up starts the next job: 12 turns an hour, for ever, nobody asked."""
    monkeypatch.setattr(M, "_MAX_RESUMES_PER_HOUR", 1000)
    n = [0]

    async def again(rid):
        n[0] += 1
        landed(sup, f"job-{n[0]:08x}", started_by=rid + ("#2" if n[0] % 2 else ""))
        return "Started the next one."
    ctx, sup, wakes = world(tmp_path, again)
    landed(sup, A)
    async with sweeping(ctx):
        await until(lambda: any("in a row" in p for p in pages(ctx)), 20)
        await asyncio.sleep(0.2)
        assert len(wakes) == M._MAX_WAKE_GENERATION
        landed(sup, B)                                     # the owner's next job starts at 0
        await until(lambda: len(wakes) > M._MAX_WAKE_GENERATION)
    assert sup._load_launches()[B]["generation"] == 0


# ── round 3: the owner's stop of a follow-up ────────────────────────────────

@pytest.mark.parametrize("how", ["queued", "forced"])
async def test_a_follow_up_the_owner_stops_does_not_start_again(tmp_path, how):
    """World: the stop reaches the follow-up as a cancel, as a shutdown does; it was started again at the next sweep, and
    the owner was told the agent went down."""
    from ghost_agent.core.turns import get_turn_registry
    ctx, sup, _ = world(tmp_path)
    landed(sup, A)
    agent, starts = make_agent(tmp_path / "ws"), []
    real, reg = agent.handle_chat, get_turn_registry(agent)

    async def chat(body, bg, request_id=None, **k):
        starts.append(request_id)
        return await real(body, bg, request_id=request_id, **k)
    ctx.agent.handle_chat = chat
    ctx.agent.turn_registry = reg
    if how == "forced":
        async def wedged(*a, **k):
            await asyncio.sleep(99)
            yield b""
        agent.context.llm_client.stream_chat_completion = wedged
        agent.context.llm_client.chat_completion = lambda *a, **k: asyncio.sleep(99)
    else:
        await agent.agent_semaphore.acquire()         # another turn holds the lock
    async with sweeping(ctx):
        await until(lambda: any(t.running == (how == "forced") for t in reg.list()))
        await asyncio.sleep(0.2)
        reg.cancel(reg.list()[0].req_id, hard=(how == "forced"))
        await until(lambda: not sup.pending_wakes())
        await asyncio.sleep(0.2)
        # only a turn that said nothing: a forced stop, or one still in the queue
        said = [r.summary for r in records(ctx) if A in r.summary and "follow-up" in r.summary]
    assert len(starts) == 1 and not [p for p in pages(ctx) if "went down" in p]
    assert len(said) == 1 and "stopped" in said[0], said
