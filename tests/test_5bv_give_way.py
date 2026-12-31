"""§5BV: a scheduled run gives way to a message that waits behind it, and has a time limit.

The scheduler block of `main.lifespan` runs as it is written (the harness of `test_5az_tasks`); only the agent's turn
is a stand-in. Seen live: an owner's message stood 4 min 20 s behind a parcel check, until its client gave up."""
import asyncio
import datetime as dt
import time
from types import SimpleNamespace

import pytest

import ghost_agent.main as M
from ghost_agent.core.agent import cancel_note
from ghost_agent.core.turns import REASON_GAVE_WAY, TurnCancelled, get_turn_registry
from ghost_agent.tools import tasks as T
from ghost_agent.utils import logging as L
from tests.test_5az_tasks import UTC, _Box, _down, _file, _fire, _ids, _make, _watch, world  # noqa: F401

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(M, "GIVE_WAY_POLL_S", 0.01)


class _Turns:
    """The task's turn: works until it is stopped or let go; keeps what it was asked."""

    def __init__(self):
        self.go, self.seen, self.stops = asyncio.Event(), [], []

    async def __call__(self, t):
        while not self.go.is_set():
            await asyncio.sleep(0.005)
            if t.cancelled:
                self.stops.append(t.reason)
                raise TurnCancelled(t.req_id, t.reason)
        return "all good"


async def _start(world, expr="0 9 * * *", setup=None):
    turns = _Turns()
    w = await world(turns)
    real = w.agent.handle_chat

    async def handle(body, bg, request_id=None, **kw):
        turns.seen.append(body["messages"][0]["content"] if body.get("messages") else "")
        return await real(body, bg, request_id=request_id, **kw)
    w.agent.handle_chat = handle
    if expr:
        await _make(w, expr=expr)
        jid = next(iter(_ids(w)))
        await _fire(w, jid, 0.05)
        assert w.agent.calls == [f"sched-{jid}"]
        return w, turns, jid
    return w, turns, None


async def _message(w, kind="owner", rid="chatcmpl-1"):
    """A message of somebody: registered, then waiting for the turn lock, as `handle_chat` does it."""
    reg = get_turn_registry(w.agent)
    t = reg.register(rid, kind=kind)
    try:
        async with w.agent.lock:
            reg.mark_running(t.req_id)
            return time.monotonic()
    finally:
        reg.unregister(t.req_id, t)


@pytest.mark.parametrize("kind", ["owner", "member"])
@pytest.mark.parametrize("expr", ["0 9 * * *", "interval:21600"])
async def test_a_waiting_message_goes_first_and_the_task_comes_back(world, kind, expr):
    w, turns, jid = await _start(world, expr)
    await asyncio.wait_for(_message(w, kind), 1)
    await asyncio.sleep(0.05)
    assert turns.stops == [REASON_GAVE_WAY] and not T._RUNS
    assert not w.log.rows                                             # neither a result nor a failure
    rec = _file(w)[jid]
    assert "run_started_ts" not in rec and rec["gave_way_ts"] == rec["waiting_ts"]
    again = w.s.get_job(f"{jid}__retry")
    assert 590 < (again.next_run_time - dt.datetime.now(UTC)).total_seconds() < 601
    turns.go.set()
    await _fire(w, again.id)
    assert w.log.pages == ["'Report': all good"]
    assert "part-way" not in turns.seen[0] and "stopped part-way to let a message through" in turns.seen[1]
    assert not {"gave_way_ts", "waiting_ts", "run_started_ts"} & set(_file(w)[jid]) and _ids(w) == {jid}
    await _fire(w, jid)
    assert "part-way" not in turns.seen[2]                            # the note was for one run


async def test_it_gives_way_every_time(world):
    w, turns, jid = await _start(world)
    for n in range(1, 4):
        await asyncio.wait_for(_message(w), 1)
        await asyncio.sleep(0.05)
        assert len(turns.stops) == n
        await _fire(w, f"{jid}__retry", 0.05)
    assert not w.log.rows


@pytest.mark.parametrize("kind", ["probe", "background", "job", "test", ""])
async def test_nobody_else_stops_it(world, kind):
    w, turns, jid = await _start(world)
    msg = asyncio.create_task(_message(w, kind))
    await asyncio.sleep(0.1)
    assert not turns.stops and not msg.done()
    turns.go.set()
    await asyncio.wait_for(msg, 1)
    await asyncio.sleep(0.05)
    assert w.log.pages == ["'Report': all good"]


async def test_a_build_or_a_written_answer_is_not_cut(world):
    w, turns, jid = await _start(world)
    mine = get_turn_registry(w.agent).get(f"sched-{jid}")
    mine.tool_stop = SimpleNamespace(running_tools=lambda: ["manage_projects"], request=lambda: True)
    msg = asyncio.create_task(_message(w))
    await asyncio.sleep(0.08)
    assert not turns.stops
    mine.tool_stop, mine.finalizing = None, True
    await asyncio.sleep(0.08)
    assert not turns.stops
    mine.finalizing = False                                           # the build returned: now it does
    await asyncio.wait_for(msg, 1)
    assert turns.stops


async def test_a_running_tool_is_stopped_first(world):
    w, turns, jid = await _start(world)
    asked = []
    get_turn_registry(w.agent).get(f"sched-{jid}").tool_stop = SimpleNamespace(
        running_tools=lambda: ["browser"], request=lambda: asked.append(len(turns.stops)) or True)
    await asyncio.wait_for(_message(w), 1)
    assert asked == [0]


async def test_a_one_time_task_is_not_lost(world):
    at = "at:" + (dt.datetime.now(UTC) + dt.timedelta(hours=1)).isoformat()
    w, turns, jid = await _start(world, at)
    await asyncio.wait_for(_message(w), 1)
    await asyncio.sleep(0.05)
    assert _ids(w) == {jid} and jid in _file(w)
    turns.go.set()
    await _fire(w, jid)
    assert w.log.pages == ["'Report': all good"] and _file(w) == {} and not _ids(w)


async def test_a_restart_before_it_comes_back_runs_it_and_says_nothing(world):
    w, turns, jid = await _start(world)
    await asyncio.wait_for(_message(w), 1)
    await asyncio.sleep(0.05)
    _down(w)
    w = await world()
    assert not w.log.rows and f"{jid}__catchup" in _ids(w)            # not "was interrupted by a restart"
    await _fire(w, f"{jid}__catchup")
    assert w.log.pages == ["'Report': all good"] and "gave_way_ts" not in _file(w)[jid]


async def test_a_stop_in_between_is_final(world):
    w, turns, jid = await _start(world)
    await asyncio.wait_for(_message(w), 1)
    await asyncio.sleep(0.05)
    assert "SUCCESS" in str(await T.tool_stop_task("Report", w.s))
    assert not _ids(w) and _file(w) == {}


async def test_a_watch_keeps_its_edge(world):
    turns = _Turns()
    w = await world(turns, _Box(("yes", 0)))
    jid = await _watch(w)
    await _fire(w, jid, 0.3)
    assert len(w.agent.calls) == 1
    await asyncio.wait_for(_message(w), 1)
    await asyncio.sleep(0.05)
    assert not _file(w)[jid]["last_fired"] and _ids(w) == {jid}       # no run of its own: the next check fires it
    turns.go.set()
    await _fire(w, jid, 0.3)
    rec = _file(w)[jid]
    assert len(w.agent.calls) == 2 and rec["last_fired"] and "gave_way_ts" not in rec


async def test_a_probe_with_a_members_role_does_not_stop_it(world):
    w, turns, jid = await _start(world)
    msg = asyncio.create_task(_message(w, "member", "probe-1"))
    await asyncio.sleep(0.1)
    assert not turns.stops
    turns.go.set()
    await asyncio.wait_for(msg, 1)


async def test_the_next_event_of_a_watch_is_another_one(world):
    """The condition cleared before the reaction ran again: the event after it must not be told "do not do it twice"."""
    turns, box = _Turns(), _Box(("yes", 0))
    w = await world(turns, box)
    jid = await _watch(w)
    await _fire(w, jid, 0.3)
    await asyncio.wait_for(_message(w), 1)
    await asyncio.sleep(0.05)
    assert "gave_way_ts" in _file(w)[jid]
    box.answer = ("", 1)
    await _fire(w, jid, 0.3)
    assert "gave_way_ts" not in _file(w)[jid]


async def test_a_second_run_cut_by_a_restart_leaves_no_note(world):
    w, turns, jid = await _start(world)
    await asyncio.wait_for(_message(w), 1)
    await asyncio.sleep(0.05)
    await _fire(w, f"{jid}__retry", 0.1)
    assert {"gave_way_ts", "run_started_ts"} <= set(_file(w)[jid])
    _down(w)
    w = await world()
    assert len(w.log.pages) == 1 and "interrupted by a restart" in w.log.pages[0]
    assert not {"gave_way_ts", "run_started_ts"} & set(_file(w)[jid])


async def test_the_regular_time_inside_the_ten_minutes_is_one_run(world):
    """The regular fire is put off (somebody is busy) while the retry is pending: both ran."""
    w, turns, jid = await _start(world)
    await asyncio.wait_for(_message(w), 1)
    await asyncio.sleep(0.05)
    w.ctx.llm_client.foreground_requests = 1
    await _fire(w, jid)
    assert _ids(w) == {jid}
    w.ctx.llm_client.foreground_requests = 0
    turns.go.set()
    await _fire(w, jid)
    assert len(w.agent.calls) == 2 and _ids(w) == {jid}
    assert w.s.get_job(jid).next_run_time > dt.datetime.now(UTC) + dt.timedelta(minutes=5)


async def test_a_projects_own_task_keeps_its_time(monkeypatch):
    seen = []

    async def _hc(body, bg, request_id=None, **kw):
        seen.append(L.client_deadline_context.get())
        return "ok", None, None
    monkeypatch.delenv("GHOST_SCHED_TASK_S", raising=False)
    monkeypatch.setattr(M, "_project_turn_scope", lambda ctx, pid: (None, ""))
    ctx = SimpleNamespace(agent=SimpleNamespace(handle_chat=_hc), llm_client=SimpleNamespace(foreground_requests=0))
    for pid in ("abc", None):
        await M._handle_chat_foreground(ctx, {"messages": []}, "sched-x", project_id=pid)
    assert seen == [0.0, 300.0]


async def test_a_held_message_is_dropped_not_sent():
    from ghost_agent.tools import notify_tool as N
    N._reset_holds_for_tests()
    log = SimpleNamespace(record=lambda *a, **k: 1 / 0)
    N.open_request("sched-x")
    N._OPEN["sched-x"] = {"message": "The parcel is here", "context": SimpleNamespace(activity_log=log), "changed": []}
    N.drop_held("sched-x")
    assert N.flush_held("sched-x", ended_early="x") is None and "sched-x" not in N._OPEN


async def test_the_watcher_ends_with_its_run(world):
    w, turns, jid = await _start(world)
    assert [t for t in asyncio.all_tasks() if t.get_name() == "give-way"]
    turns.go.set()
    await asyncio.sleep(0.05)
    assert not [t for t in asyncio.all_tasks() if t.get_name() == "give-way"]


async def test_the_reason_is_found_in_the_agents_own_note():
    """`_gave_way` reads what `cancel_note` writes, with and without text before it, and nothing else."""
    for has_text in (True, False):
        assert M._gave_way("Half." * has_text + cancel_note(REASON_GAVE_WAY, has_text=has_text))
    assert not M._gave_way(cancel_note("cancelled by user", has_text=True)) and not M._gave_way(None)


async def test_the_limit_is_the_budget_in_force(monkeypatch):
    monkeypatch.delenv("GHOST_SCHED_TASK_S", raising=False)
    from ghost_agent.core.agent import effective_report_floor, hard_limit_applies
    limit = M.unattended_turn_deadline_s("sched-x")
    tok = L.client_deadline_context.set(limit)
    try:
        assert L.base_deadline_s("sched-x") == 300.0 and hard_limit_applies(limit)
        assert effective_report_floor(limit) == 75.0                  # the last quarter is for the report
    finally:
        L.client_deadline_context.reset(tok)
