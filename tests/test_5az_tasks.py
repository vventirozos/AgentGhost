"""§5AZ (2026-12-28): scheduled tasks and watches. Each test names the world it fails in.

The scheduler block of `main.lifespan` runs here as it is written (`_boot`), on a real AsyncIOScheduler and a real
store file; only the agent's turn and the sandbox's container are stand-ins."""
import ast
import asyncio
import datetime as dt
import errno
import json
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import ghost_agent.main as M
from ghost_agent.core import autonomous_activity as AA
from ghost_agent.core.turns import TurnCancelled, get_turn_registry
from ghost_agent.tools import tasks as T
from ghost_agent.utils import json_store as JS

pytestmark = pytest.mark.asyncio
UTC = dt.timezone.utc


def _block():
    tree = ast.parse(Path(M.__file__).read_text(encoding="utf-8"))
    life = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "lifespan")
    block = next(n for n in life.body if isinstance(n, ast.Try)
                 and any(isinstance(x, ast.AsyncFunctionDef) and x.name == "_run_proactive_task" for x in n.body))
    fn = ast.parse("async def boot(context, args):\n    pass\n    return locals()").body[0]
    fn.body[0] = block
    g = dict(vars(M))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), M.__file__, "exec"), g)
    return g["boot"]


class _Log:
    def __init__(self):
        self.rows = []

    def record(self, phase, summary, severity=None, **meta):
        self.rows.append(SimpleNamespace(text=summary, page=severity == AA.SEVERITY_NOTIFY, **meta))

    @property
    def pages(self):
        return [r.text for r in self.rows if r.page]


class _Agent:
    """Turns as `handle_chat` runs them: registered, one at a time, cancellable."""

    def __init__(self, turn):
        self.turn, self.calls = turn, []
        self.lock = asyncio.Semaphore(1)

    async def handle_chat(self, body, bg, request_id=None, **kw):
        reg = get_turn_registry(self)
        t = reg.register(request_id)
        try:
            async with self.lock:
                reg.mark_running(t.req_id)
                self.calls.append(request_id)
                try:
                    return (await self.turn(t) if self.turn else "all good"), None, request_id
                except TurnCancelled as c:
                    return f"Half of it.\n\n_(Turn cancelled: {c.reason}.)_", None, request_id
        finally:
            reg.unregister(t.req_id, t)


class _Box:
    """A sandbox manager whose answers the test sets."""

    def __init__(self, answer=("", 0)):
        self.answer, self.before = answer, None

    def execute(self, cmd, timeout=600, **kw):
        if self.before:
            self.before()
        return self.answer


@pytest.fixture
async def world(tmp_path, monkeypatch):
    """`await world(turn=…, box=…)` = the agent boots on this store; a second call is a restart."""
    for name in ("task_store_path", "run_proactive_task_fn", "run_watch_condition_fn", "cancel_run_fn", "report_fn"):
        monkeypatch.setattr(T, name, None)
    monkeypatch.setattr(T, "_RUNS", set())
    monkeypatch.setitem(T._STORE_STATE, "unreadable", False)
    T._UNSAVED.update(path=None, cleared=False, recs={})
    (tmp_path / "system").mkdir()
    up = []

    async def boot(turn=None, box=None, projects=None):
        AA._SCHED_LAST_OK.clear()
        AA._SCHED_PAGES.clear()
        T._RUNS.clear()
        agent = _Agent(turn)
        ctx = SimpleNamespace(agent=agent, llm_client=SimpleNamespace(foreground_requests=0), activity_log=_Log(),
                              sandbox_manager=box, workspace_model=None, project_store=projects,
                              memory_dir=tmp_path / "system" / "memory")
        agent.context = ctx
        ns = await _block()(ctx, SimpleNamespace(model="m"))
        assert ctx.scheduler is not None
        w = SimpleNamespace(ctx=ctx, agent=agent, log=ctx.activity_log, s=ctx.scheduler, ns=ns,
                            store=tmp_path / "system" / "scheduled_tasks.json")
        up.append(w)
        return w
    yield boot
    for w in up:
        if w.s.running:
            w.s.shutdown(wait=False)
    for t in asyncio.all_tasks():
        if t.get_name() == "task-store-retry":
            t.cancel()
    await asyncio.sleep(0)


def _down(w):
    w.s.shutdown(wait=False)


def _put(path, **recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tasks": recs}))


def _file(w):
    return json.loads(w.store.read_text())["tasks"] if w.store.exists() else {}


def _cron(ts):
    d = dt.datetime.fromtimestamp(ts, UTC)
    return f"{d.minute} {d.hour} * * *"


def _rec(expr, now, last=None, created=None, **kw):
    r = {"task_name": "Report", "prompt": "p", "cron_expression": expr, "created_at": created or now - 9 * 86400,
         "last_fire_ts": 0.0 if last is None else last}
    r.update(kw)
    return r


def _ids(w):
    return {j.id for j in w.s.get_jobs()}


async def _fire(w, job_id, settle=0.15):
    w.s.modify_job(job_id, next_run_time=dt.datetime.now(UTC))
    await asyncio.sleep(settle)


async def _make(w, name="Report", expr="0 9 * * *", **kw):
    out = await T.tool_manage_tasks(action="create", scheduler=w.s, task_name=name, cron_expression=expr, prompt="p", **kw)
    return str(out)


async def _watch(w, name="Shop", cmd="check"):
    out = await T.tool_manage_tasks(action="watch", scheduler=w.s, task_name=name, check_command=cmd, prompt="tell Elena",
                                    interval_secs=60)
    assert "Watch" in str(out)
    return next(j.id for j in w.s.get_jobs() if j.name == name)


# ── 1: the check is a shell command ─────────────────────────────────────────
class _LocalContainer:
    """docker-py's own word splitting, run on this machine."""
    id = None

    def __init__(self, cwd):
        self.cwd = cwd

    def exec_run(self, cmd, **kw):
        from docker.utils import split_command
        p = subprocess.run(split_command(cmd), capture_output=True, cwd=self.cwd)
        return SimpleNamespace(output=p.stdout + p.stderr, exit_code=p.returncode)


def _real_box(tmp_path):
    from ghost_agent.sandbox.docker import DockerSandbox
    b = DockerSandbox.__new__(DockerSandbox)
    b.container, b.tor_proxy, b.host_workspace = _LocalContainer(str(tmp_path)), None, str(tmp_path)
    b.ensure_running = b.invalidate_ready = b.mark_ready = lambda *a, **k: None
    b._sidecar_mode = lambda: False
    return b


needs_timeout = pytest.mark.skipif(not (shutil.which("timeout") and shutil.which("bash")), reason="no timeout/bash")


@needs_timeout
@pytest.mark.parametrize("cmd,fires", [
    ("grep -q ' ERROR ' app.log", True), ("! grep -q NOPE app.log", True), ("[ $(echo 95) -gt 90 ]", True),
    ("test -f app.log && test -s app.log", True), ("cat app.log | grep -q ERROR", True), ("ls *.log", True),
    ("yes ERROR | grep -q ERROR", True),                      # 141 under execute's pipefail
    ("echo hi | grep -q NOPE", False), ("grep -q ERROR app.log | grep -q never", False),
    ("grep -q x missing.log", False),
])
async def test_a_check_is_run_by_a_shell(world, tmp_path, cmd, fires):
    """Fails where the words went to `timeout` with no shell: `$(…)`, `!`, `|`, `&&` were plain arguments, so a
    check was false for ever, or true by accident."""
    (tmp_path / "app.log").write_text("x ERROR y\n")
    w = await world(box=_real_box(tmp_path))
    jid = await _watch(w, cmd=cmd)
    for _ in range(4):
        await w.ns["_run_watch_condition"](jid)
    assert len(w.agent.calls) == (1 if fires else 0)
    assert not [p for p in w.log.pages if "cannot run" in p]        # a missing file is an answer, not a broken check


@needs_timeout
@pytest.mark.parametrize("cmd", ["if true; then", "echo 'x", "no-such-command-5az", "touch ran; ("])
async def test_a_check_that_cannot_run_is_told_once(world, tmp_path, cmd):
    """Fails where a syntax error (bash's exit 2) read as "condition false" for ever."""
    w = await world(box=_real_box(tmp_path))
    jid = await _watch(w, cmd=cmd)
    for _ in range(6):
        await w.ns["_run_watch_condition"](jid)
    assert len(w.log.pages) == 1 and "cannot run" in w.log.pages[0] and not w.agent.calls
    assert not (tmp_path / "ran").exists()


@needs_timeout
async def test_the_time_limit_ends_the_whole_pipeline(tmp_path):
    """Fails where the limit killed only the shell and `sleep` ran on after every poll."""
    box = _real_box(tmp_path)
    t0 = time.time()
    _out, code = await asyncio.to_thread(box.execute, T.check_in_shell("sleep 47.5123 | sleep 47.5124"), 1)
    assert code in T.CHECK_DID_NOT_RUN and time.time() - t0 < 20
    await asyncio.sleep(0.2)
    ps = subprocess.run(["ps", "-Ao", "args"], capture_output=True, text=True).stdout.splitlines()
    assert not [p for p in ps if p.strip().startswith("sleep 47.512")]


# ── 2: a sandbox that is down is not "false" ────────────────────────────────
async def test_an_outage_neither_rearms_nor_hides(world, tmp_path):
    """Fails where docker's failure came back as exit 1 = "condition false": the edge was re-armed, a condition true
    all along fired again after each outage, and a sandbox that stayed down was never mentioned."""
    real = _real_box(tmp_path)

    def gone(*a, **k):
        raise RuntimeError("docker is not running")
    real.ensure_running = gone
    fault = real.execute("true", 5)
    assert fault[1] == 1 and fault[0].startswith("[SANDBOX INFRA ERROR")
    box = _Box()
    w = await world(box=box)
    jid = await _watch(w)
    for a in (("", 0), fault, ("", 0), fault, fault, ("", 0)):
        box.answer = a
        await w.ns["_run_watch_condition"](jid)
    assert len(w.agent.calls) == 1
    n = len(w.log.pages)
    box.answer = fault
    for _ in range(20):
        await w.ns["_run_watch_condition"](jid)
    assert len(w.log.pages) == n + 1


async def test_no_sandbox_at_all_is_told(world):
    """Fails where a watch with no sandbox manager returned in silence at every poll."""
    w = await world(box=None)
    jid = await _watch(w)
    for _ in range(5):
        await w.ns["_run_watch_condition"](jid)
    assert len(w.log.pages) == 1 and "sandbox is not available" in w.log.pages[0]


# ── 3: one writer at a time ─────────────────────────────────────────────────
async def test_two_tasks_of_the_same_minute_keep_both_marks(world):
    """Fails where two worker threads loaded, changed and saved the store at once: one mark was lost, and the next
    restart ran that task again."""
    now = time.time()
    for _ in range(8):
        w = await world()
        _down(w)
        _put(w.store, a=_rec(_cron(now - 120), now, now - 86400), b=_rec(_cron(now - 120), now, now - 86400))
        w = await world()
        for j in ("a", "b"):
            w.s.remove_job(f"{j}__catchup")
            w.s.modify_job(j, next_run_time=dt.datetime.now(UTC))
        await asyncio.sleep(0.15)
        assert len(w.agent.calls) == 2
        _down(w)
        w = await world()
        assert _ids(w) == {"a", "b"}                         # no missed run
        _down(w)


async def test_a_task_made_or_stopped_during_a_fire_stays_so(world, monkeypatch):
    """Fails where the fire's save, begun before, wrote the old map back: the new task vanished from the store, the
    stopped one came back at the next restart."""
    w = await world()
    await _make(w, "Old")
    await _make(w, "Gone")
    old, gone = (next(j.id for j in w.s.get_jobs() if j.name == n) for n in ("Old", "Gone"))
    real, entered = JS.write_json_atomic, asyncio.Event()
    loop = asyncio.get_running_loop()

    def slow(*a, **k):
        loop.call_soon_threadsafe(entered.set)
        time.sleep(0.15)
        return real(*a, **k)
    run = T.begin_run(old)
    monkeypatch.setattr(JS, "write_json_atomic", slow)
    t = asyncio.create_task(asyncio.to_thread(T.note_run_started, run, time.time()))
    await entered.wait()
    monkeypatch.setattr(JS, "write_json_atomic", real)
    assert (await _make(w, "New")).startswith("SUCCESS")
    assert str(await T.tool_stop_task("Gone", w.s)).startswith("SUCCESS")
    await t
    assert {r["task_name"] for r in _file(w).values()} == {"Old", "New"} and gone not in _file(w)
    assert _file(w)[old]["run_started_ts"]


# ── 4: cut short by a restart ───────────────────────────────────────────────
@pytest.mark.parametrize("expr", ["cron", "interval:86400", "at"])
async def test_a_run_a_restart_cut_short_is_told_once_and_not_repeated(world, expr):
    """Fails where the run was marked done before it ran: killed in the middle, nobody was told."""
    now = time.time()

    async def long(t):
        await asyncio.sleep(60)
    w = await world(long)
    e = {"cron": _cron(now - 120), "at": "at:2099-01-01T00:00Z"}.get(expr, expr)
    await _make(w, expr=e)
    jid = w.s.get_jobs()[0].id
    await _fire(w, jid)
    assert w.agent.calls == [f"sched-{jid}"]
    _down(w)                                                 # the executor cancels the run
    await asyncio.sleep(0.1)
    w = await world()
    assert len(w.log.pages) == 1 and "interrupted by a restart" in w.log.pages[0]
    assert _ids(w) == (set() if expr == "at" else {jid})
    _down(w)
    w = await world()
    assert not w.log.rows and not w.agent.calls


@pytest.mark.parametrize("how", ["ok", "raises", "cancelled", "archived"])
async def test_a_run_that_ended_leaves_no_mark(world, how):
    """Fails where the mark outlived the run and the next boot told the owner of a restart that never was."""
    async def turn(t):
        if how == "raises":
            raise RuntimeError("db down")
        if how == "cancelled":
            t.task.cancel()
            get_turn_registry(w.agent)._stopped_tasks.add(t.task)
            await asyncio.sleep(5)
        return "fine"
    projects = SimpleNamespace(get_project=lambda pid: {"status": "ARCHIVED"}) if how == "archived" else None
    w = await world(turn, projects=projects)
    await _make(w)
    jid = w.s.get_jobs()[0].id
    if how == "archived":
        T._update_task_store(lambda t: t[jid].update(owner="project:p1") or True)
    await _fire(w, jid)
    assert "run_started_ts" not in _file(w)[jid] and _file(w)[jid]["last_fire_ts"]
    if how in ("raises", "cancelled"):
        assert len(w.log.pages) == 1 and "FAILED" in w.log.pages[0]
    _down(w)
    w = await world()
    assert not w.log.rows


async def test_a_real_failure_after_an_interruption_still_pages(world):
    """Fails where the interruption was booked as the task's failure: the next one read "already told"."""
    now = time.time()

    async def bad(t):
        raise RuntimeError("db down")
    w = await world(bad)
    _down(w)
    _put(w.store, a=_rec("0 9 * * *", now, now - 60, run_started_ts=now - 60))
    w = await world(bad)
    await _fire(w, "a")
    assert len(w.log.pages) == 2


# ── 5, 10: late and missed runs ─────────────────────────────────────────────
@pytest.mark.parametrize("expr", ["cron", "interval:86400"])
async def test_a_fire_the_machine_slept_through_runs_once(world, expr):
    """Fails where a fire more than 300 s late was dropped with a line in APScheduler's own log."""
    now = time.time()
    w = await world()
    _down(w)
    late = now - 600
    _put(w.store, a=_rec(_cron(late) if expr == "cron" else expr, now, now - 86400 - 600, created=late - 5 * 86400))
    w = await world()
    w.s.remove_job("a__catchup")                             # as if it had been up all along
    w.s.modify_job("a", next_run_time=dt.datetime.fromtimestamp(late, UTC).replace(second=0))
    await asyncio.sleep(0.1)
    assert not w.agent.calls and _ids(w) == {"a", "a__catchup"}
    await _fire(w, "a__catchup")
    assert len(w.agent.calls) == 1 and _ids(w) == {"a"} and w.log.pages == ["'Report': all good"]


async def test_a_late_watch_only_polls_again(world):
    """Fails where a missed poll was made up for by running the reaction, whatever the condition."""
    now = time.time()
    w = await world(box=_Box(("", 1)))
    _put(w.store, a=_rec("interval:3600", now, created=now - 86400 - 900, kind="watch", check_command="check"))
    T.on_job_missed(w.s, SimpleNamespace(job_id="a", scheduled_run_time=now - 900))
    T.restore_persisted_tasks(w.s)
    assert _ids(w) == {"a"} and not w.log.rows


async def test_the_scheduler_reads_the_wall_clock_every_minute(world):
    """Fails where its one timer was asyncio's, which stands still while the machine sleeps: a fire due in 9 hours
    came 8 hours late after 8 hours of sleep."""
    w = await world()
    await _make(w, expr="at:2099-01-01T00:00Z")
    await asyncio.sleep(0.05)
    assert w.s._timeout.when() - asyncio.get_running_loop().time() <= 60


@pytest.mark.parametrize("expr,last,missed", [
    ("cron", 3 * 86400, True),                # several slots missed, the newest two minutes ago
    ("interval:86400", 86400, True), ("interval:86400", 3 * 86400, True),
    ("cron", 0, False), ("interval:86400", 0, False),           # it ran at that slot
    ("interval:60", 3600, False),             # it comes round in a minute anyway
])
async def test_a_run_missed_during_downtime_runs_once(world, expr, last, missed):
    """Fails where only the FIRST slot after the last run was looked at (two missed days: none was run), and an
    interval task was never caught up (a daily one waited another day)."""
    now = time.time()
    slot = now - 120
    w = await world()
    _down(w)
    _put(w.store, a=_rec(_cron(slot) if expr == "cron" else expr, now, slot - last + 1,
                         created=slot - 5 * 86400))
    w = await world()
    assert _ids(w) == ({"a", "a__catchup"} if missed else {"a"})


async def test_a_miss_older_than_the_window_waits_for_its_next_slot(world):
    now = time.time()
    w = await world()
    _down(w)
    _put(w.store, a=_rec(_cron(now - 7 * 3600), now, now - 86400 - 7 * 3600))
    w = await world()
    assert _ids(w) == {"a"} and not w.log.rows


async def test_an_older_record_is_not_caught_up_for_runs_it_never_noted(world):
    """Fails where the first boot of this version ran every daily interval task of the older one again."""
    now = time.time()
    w = await world()
    _down(w)
    r = _rec("interval:86400", now, created=now - 86400 * 3 - 120)
    del r["last_fire_ts"]
    _put(w.store, a=r)
    w = await world()
    assert _ids(w) == {"a"} and _file(w)["a"]["last_fire_ts"] >= now - 1


async def test_a_regular_run_takes_the_place_of_the_missed_one(world):
    """Fails where an hourly task ran at its slot and again as the missed run a minute later."""
    now = time.time()
    w = await world()
    _down(w)
    d = dt.datetime.fromtimestamp(now - 120, UTC)
    _put(w.store, a=_rec(f"{d.minute} * * * *", now, now - 3700))
    w = await world()
    assert "a__catchup" in _ids(w)
    await _fire(w, "a")
    assert _ids(w) == {"a"} and len(w.agent.calls) == 1


# ── 6: a store that cannot be written ───────────────────────────────────────
async def test_a_watch_keeps_its_edge_when_the_disk_is_full(world, monkeypatch):
    """Fails where the edge lived only in the file: a condition that stays true started a whole turn every minute;
    and a watch made then said "active for this session" and never polled."""
    w = await world(box=_Box())
    first = await _watch(w, "First")
    real = JS.write_json_atomic

    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(JS, "write_json_atomic", full)
    second = await _watch(w, "Second")
    for _ in range(5):
        await w.ns["_run_watch_condition"](first)
        await w.ns["_run_watch_condition"](second)
    assert w.agent.calls == [f"sched-{first}", f"sched-{second}"]
    assert second not in _file(w)
    monkeypatch.setattr(JS, "write_json_atomic", real)
    await _make(w, "Third")                                 # the next save that works carries them
    assert _file(w)[first]["last_fired"] and _file(w)[second]["last_fired"]


async def test_stop_all_on_a_full_disk_holds_for_the_session(world, monkeypatch):
    w = await world(box=_Box())
    jid = await _watch(w)
    real = JS.write_json_atomic
    monkeypatch.setattr(JS, "write_json_atomic", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "full")))
    assert str(await T.tool_stop_all_tasks(w.s)).startswith("PARTIAL")
    assert T.get_watch_record(jid) == {}
    monkeypatch.setattr(JS, "write_json_atomic", real)
    await _make(w, "New")
    assert [r["task_name"] for r in _file(w).values()] == ["New"]


# ── 7: a cancelled run with text ────────────────────────────────────────────
async def test_a_cancelled_run_that_had_text_is_not_a_success(world):
    """Fails where the stop note was looked for at the START of the reply only."""
    async def turn(t):
        raise TurnCancelled(t.req_id, "owner request")
    w = await world(turn)
    await _make(w)
    await _fire(w, w.s.get_jobs()[0].id)
    assert len(w.log.pages) == 1 and "FAILED" in w.log.pages[0] and "Half of it." in w.log.pages[0]


async def test_a_reply_that_mentions_the_note_is_a_result():
    from ghost_agent.core.agent import unattended_reply_status
    assert unattended_reply_status("Three replies end in `_(Turn cancelled: x.)_` this week.") == "ok"


# ── 8: stop stops ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("everything", [True, False])
@pytest.mark.parametrize("state", ["queued", "running", "deaf"])
async def test_stop_reaches_the_run_in_flight(world, state, everything):
    """Fails where the job was removed, "SUCCESS" was said, and the run that had started went on and paged its
    result."""
    go = asyncio.Event()

    async def turn(t):
        while not go.is_set():
            await asyncio.sleep(0.01)
            if t.cancelled and state == "running":
                raise TurnCancelled(t.req_id, t.reason)
        return "sent the mail"
    w = await world(turn)
    if state == "queued":
        await w.agent.lock.acquire()
    await _make(w, "Mail", "interval:3600")
    await _fire(w, w.s.get_jobs()[0].id, 0.1)
    out = str(await (T.tool_stop_all_tasks(w.s) if everything else T.tool_stop_task("Mail", w.s)))
    assert out.startswith("SUCCESS") and ("told to stop" in out) == (state != "queued")
    await asyncio.sleep(0.05)
    go.set()
    if state == "queued":
        w.agent.lock.release()
    await asyncio.sleep(0.1)
    assert bool(w.agent.calls) == (state != "queued")
    assert not w.log.pages and len(w.log.rows) == 1 and "stopped by you" in w.log.rows[0].text
    assert _file(w) == {} and not T._RUNS


async def test_stop_before_the_turn_begins(world, monkeypatch):
    """Fails where a stop between the fire and the turn's start found no turn to cancel, and the turn began."""
    w = await world()
    await _make(w, "Mail")
    jid = w.s.get_jobs()[0].id
    real = T.note_run_started
    monkeypatch.setattr(T, "note_run_started", lambda *a: (time.sleep(0.15), real(*a)))
    w.s.modify_job(jid, next_run_time=dt.datetime.now(UTC))
    await asyncio.sleep(0.05)
    assert "stopped too" in str(await T.tool_stop_task("Mail", w.s))
    await asyncio.sleep(0.3)
    assert not w.agent.calls and not w.log.pages and _file(w) == {}


async def test_a_stop_that_cannot_reach_the_run_says_so(world, monkeypatch):
    async def turn(t):
        await asyncio.sleep(0.3)
    w = await world(turn)
    await _make(w, "Mail")
    await _fire(w, w.s.get_jobs()[0].id, 0.1)
    monkeypatch.setattr(T, "cancel_run_fn", None)
    assert "still running" in str(await T.tool_stop_task("Mail", w.s))


async def test_a_project_delete_stops_the_run_from_its_worker_thread(world):
    async def turn(t):
        while not t.cancelled:
            await asyncio.sleep(0.01)
        raise TurnCancelled(t.req_id, t.reason)
    w = await world(turn)
    await _make(w)
    jid = w.s.get_jobs()[0].id
    await _fire(w, jid, 0.1)
    assert await asyncio.to_thread(T.remove_project_schedule, w.s, jid)
    await asyncio.sleep(0.1)
    assert not w.log.pages and not T._RUNS and _file(w) == {}


async def test_a_watch_stopped_during_its_check_does_not_react(world):
    """Fails where the check's answer was acted on after the watch was gone."""
    box = _Box()
    w = await world(box=box)
    jid = await _watch(w)
    box.before = lambda: time.sleep(0.15)
    t = asyncio.create_task(w.ns["_run_watch_condition"](jid))
    await asyncio.sleep(0.05)
    await T.tool_stop_task("Shop", w.s)
    await t
    assert not w.agent.calls


async def test_the_end_of_a_stopped_run_leaves_a_new_task_of_that_name_alone(world):
    """Fails where the old run's end removed the one-time task made meanwhile (one name, one id)."""
    async def turn(t):
        while not t.cancelled:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)
        return "late"
    w = await world(turn)
    await _make(w, "Mail", "at:2099-01-01T00:00Z")
    jid = w.s.get_jobs()[0].id
    await _fire(w, jid, 0.05)
    await T.tool_stop_task("Mail", w.s)
    assert (await _make(w, "Mail", "at:2099-02-01T00:00Z")).startswith("SUCCESS")
    await asyncio.sleep(0.25)
    assert not T._RUNS and _file(w)[jid]["cron_expression"].startswith("at:2099-02") and _ids(w) == {jid}


# ── 9, 11, 13 ───────────────────────────────────────────────────────────────
async def test_a_watch_made_anew_is_told_when_it_cannot_run_either(world):
    """Fails where the count of the stopped watch went on under the same name and never passed 3 again."""
    w = await world(box=_Box(("not found", 127)))
    for n in (1, 2):
        jid = await _watch(w)
        for _ in range(5):
            await w.ns["_run_watch_condition"](jid)
        assert len([r for r in w.log.rows if "cannot run" in r.text]) == n
        await T.tool_stop_task("Shop", w.s)


async def test_a_failing_missed_run_is_the_tasks_own_failure(world):
    """Fails where it was booked under `…__catchup`: the same fault paged twice."""
    now = time.time()

    async def bad(t):
        raise RuntimeError("db down")
    w = await world()
    _down(w)
    _put(w.store, a=_rec(_cron(now - 120), now, now - 86400 - 60))
    w = await world(bad)
    await _fire(w, "a__catchup")
    await _fire(w, "a")
    assert len(w.agent.calls) == 2 and len(w.log.pages) == 1
    assert {r.job_id for r in w.log.rows} == {"a"} and "'Report' FAILED" in w.log.pages[0]


@pytest.mark.parametrize("field,days", [("5-1", "fri sat sun mon"), ("1,5-0", "mon fri sat sun"), ("6-0", "sat sun"),
                                        ("5-7", "fri sat sun"), ("7-2", "sun mon tue"), ("5-1/2", "fri sun"),
                                        ("1-5", "mon tue wed thu fri")])
async def test_a_weekday_range_wraps_the_week(field, days):
    """Fails where 5-0 was an empty range: "1,5-0" was accepted and ran on Mondays only."""
    t, d, seen = T.cron_trigger(f"0 9 * * {field}"), dt.datetime(2026, 12, 27, 10, tzinfo=UTC), set()
    for _ in range(14):
        d = t.get_next_fire_time(None, d + dt.timedelta(minutes=1))
        seen.add(d.strftime("%a").lower())
    assert seen == set(days.split())


async def test_a_weekday_out_of_range_is_refused():
    for bad in ("9-1", "1-9", "8"):
        with pytest.raises(ValueError):
            T.cron_trigger(f"0 9 * * {bad}")


# ── 12: once ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("raw,utc", [("2027-03-01T17:00+02:00", "2027-03-01 15:00"), ("2027-03-01T17:00Z", "2027-03-01 17:00"),
                                     ("2027-03-01T17:00:30", "2027-03-01 17:00"), ("2027-03-01 17:00", "2027-03-01 17:00")])
async def test_a_one_time_task_is_set_for_the_moment_meant(world, raw, utc):
    w = await world()
    out = await _make(w, "Pills", f"at:{raw}")
    assert out.startswith("SUCCESS") and utc in out and "once" in out
    assert w.s.get_jobs()[0].next_run_time.astimezone(UTC).strftime("%Y-%m-%d %H:%M") == utc
    assert " | once" in await T.tool_list_tasks(w.s)


async def test_a_time_that_is_past_or_unreadable_is_refused(world):
    """Fails where it was accepted: it fired at once, or a year later as a cron."""
    w = await world()
    out = await _make(w, expr="at:2020-01-01T00:00Z")
    assert "already past" in out and dt.datetime.now(UTC).strftime("the time now is %Y-%m-%d") in out
    for bad in ("at:tomorrow", "at:", "at:2099-01-01", "at:17:00"):
        assert "malformed one-time" in await _make(w, expr=bad)
    assert not w.s.get_jobs() and not _file(w)


@pytest.mark.parametrize("fails", [False, True])
async def test_a_one_time_task_runs_once_and_is_gone(world, fails):
    seen = []

    async def turn(t):
        seen.append((dict(_file(w)), await T.tool_list_tasks(w.s)))
        if fails:
            raise RuntimeError("no mail server")
        return "done it"
    w = await world(turn)
    await _make(w, "Pills", "at:2099-01-01T00:00Z")
    await _fire(w, w.s.get_jobs()[0].id)
    assert seen[0][0] and "running now" in seen[0][1]        # still in the store while it runs
    assert len(w.log.pages) == 1 and ("FAILED" in w.log.pages[0]) == fails and "'Pills'" in w.log.pages[0]
    assert not _file(w) and not w.s.get_jobs()
    _down(w)
    w = await world()
    assert not w.log.rows and not w.s.get_jobs()


async def test_a_one_time_task_gives_way_to_a_live_request(world):
    """Fails where its only job was spent by the deferral, and it never ran."""
    w = await world()
    await _make(w, "Pills", "at:2099-01-01T00:00Z")
    jid = w.s.get_jobs()[0].id
    w.ctx.llm_client.foreground_requests = 1
    await _fire(w, jid)
    assert not w.agent.calls and _file(w) and _ids(w) == {jid} and w.s.get_job(jid).name == "Pills"
    w.ctx.llm_client.foreground_requests = 0
    await _fire(w, jid)
    assert len(w.agent.calls) == 1 and not _file(w)


@pytest.mark.parametrize("ago,runs", [(3600, True), (7 * 3600, False)])
@pytest.mark.parametrize("asleep", [False, True])
async def test_a_one_time_task_missed_while_away(world, ago, runs, asleep):
    """Fails where it vanished without a word."""
    now = time.time()
    w = await world()
    rec = _rec("at:" + dt.datetime.fromtimestamp(now - ago, UTC).isoformat(), now, created=now - 86400)
    if asleep:
        _put(w.store, a=rec)
        T._add_job(w.s, "a", "Report", "p", rec["cron_expression"])
        await asyncio.sleep(0.1)
    else:
        _down(w)
        _put(w.store, a=rec)
        w = await world()
    if runs:
        assert _ids(w) == {"a"} and not w.agent.calls
        await _fire(w, "a")
        assert len(w.agent.calls) == 1 and w.log.pages == ["'Report': all good"]
    else:
        assert not w.s.get_jobs() and len(w.log.pages) == 1 and "did not run" in w.log.pages[0]
    assert _file(w) == {}


async def test_a_one_time_task_of_an_archived_project_is_told(world):
    w = await world(projects=SimpleNamespace(get_project=lambda pid: {"status": "ARCHIVED"}))
    await _make(w, "Pills", "at:2099-01-01T00:00Z")
    jid = w.s.get_jobs()[0].id
    T._update_task_store(lambda t: t[jid].update(owner="project:p1") or True)
    await _fire(w, jid)
    assert not w.agent.calls and _file(w) == {} and len(w.log.pages) == 1 and "archived" in w.log.pages[0]


# ── 14: a store that cannot be read at boot ─────────────────────────────────
async def test_a_store_that_reads_later_brings_its_tasks_back(world, monkeypatch):
    """Fails where no task ran until the next restart, and `list` said there were none."""
    now = time.time()
    w = await world()
    _down(w)
    _put(w.store, a=_rec("0 9 * * *", now, now - 60))
    real, bad = Path.read_text, [True]

    def read(self, *a, **k):
        if bad[0] and self == w.store:
            raise PermissionError(errno.EACCES, "denied")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(T.restore_when_readable, "__defaults__", (0.05,))
    w = await world()
    await asyncio.sleep(0.02)
    assert len(w.log.pages) == 1 and "could not be read" in w.log.pages[0]
    assert "could not be read" in await T.tool_list_tasks(w.s)
    assert (await _make(w, "New")).startswith("PARTIAL")
    new = w.s.get_jobs()[0]
    bad[0] = False
    await asyncio.sleep(0.2)
    assert _ids(w) == {"a", new.id} and "WARNING" not in await T.tool_list_tasks(w.s) and len(w.log.pages) == 1
