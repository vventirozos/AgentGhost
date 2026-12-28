"""§5AU C-13 (operator 12-28): a tool call that has been running for minutes is said — one WARNING line and one note on
the running step the owner's client already shows, at 3, 10 and 30 minutes. Nothing is cut; the model is told nothing."""
import asyncio

import pytest

import ghost_agent.core.agent as A
from ghost_agent.core import progress as PR
from ghost_agent.core.reply_tap import reply_tap_context
from ghost_agent.utils import tool_stop as TS
from tests.test_5au_calls import calls, drive, make


class Tap:
    """The owner's client that shows steps (`X-Ghost-Progress: steps`)."""
    progress_wanted, progress_sentences, progress_results = True, False, False

    def __init__(self):
        self.frames = []

    def progress(self, step):
        self.frames.append(step)

    def __getattr__(self, name):                 # the rest of a tap: nothing to do here
        return lambda *a, **k: None

    @property
    def notes(self):
        return [f["detail"] for f in self.frames if "still running" in str(f.get("detail"))]


class Clock:
    def __init__(self, loop):
        self.at, self.loop, self.real = 0.0, loop, loop.time

    def time(self):
        return self.real() + self.at

    async def to(self, seconds):
        self.at = seconds
        for _ in range(6):
            await asyncio.sleep(0)

    def timers(self):
        return [h for h in self.loop._scheduled if not h.cancelled() and "_say_call_is_slow" in repr(h)]


@pytest.fixture
def said(monkeypatch):
    lines = []
    monkeypatch.setattr(A, "pretty_log", lambda title, content="", **k: lines.append((title, content, k.get("level"))))
    return lines


async def start(monkeypatch, *items, stop=None):
    """Run calls ``(tool, args, awaitable)`` as the turn loop does, on a clock the test moves."""
    clock = Clock(asyncio.get_running_loop())
    monkeypatch.setattr(clock.loop, "time", clock.time)
    sink = [None] * len(items)
    task = asyncio.ensure_future(A._run_in_written_order(
        [(i, t, A._side_by_side(t, a), A._timed_tool_coro(c, sink, i, t, a)) for i, (t, a, c) in enumerate(items)], stop))
    await clock.to(0)
    return clock, task


async def until(event, value="done"):
    await event.wait()
    if isinstance(value, Exception):
        raise value
    return value


async def test_a_call_is_said_once_at_each_mark(monkeypatch, said):
    """World where it fails: a command that hangs for an hour is silent."""
    end = asyncio.Event()
    clock, task = await start(monkeypatch, ("execute", {"command": "pytest -q --token hunter2"}, until(end)))
    seen = []
    for at in (170, 185, 590, 605, 1790, 1805, 7200):
        await clock.to(at)
        seen.append(len(said))
    assert seen == [0, 1, 1, 2, 2, 3, 3]
    assert [c for _, c, _ in said] == [f"execute pytest · {m} min (nothing is cut)" for m in (3, 10, 30)]
    assert {(t, lv) for t, _, lv in said} == {("Tool Still Running", "WARNING")}
    assert not task.done()                               # nothing is cut
    end.set()
    assert await task == {0: "done"} and clock.timers() == []


@pytest.mark.parametrize("tool", ["execute", "file_system", "web_search", "delegate"])
@pytest.mark.parametrize("how", ["success", "error"])
async def test_a_call_that_ends_leaves_no_timer(monkeypatch, said, tool, how):
    """World where it fails: a finished call is reported as running, three minutes later."""
    end = asyncio.Event()
    clock, task = await start(monkeypatch, (tool, {}, until(end, "ok" if how == "success" else OSError("x"))))
    assert len(clock.timers()) == 3
    end.set()
    await task
    assert clock.timers() == []
    await clock.to(4000)
    assert said == []


@pytest.mark.parametrize("how", ["stop", "cancel"])
async def test_stop_and_cancel_leave_no_timer(monkeypatch, said, how):
    stop = TS.ToolStop()
    clock, task = await start(monkeypatch, ("execute", {"command": "sleep 9"}, until(asyncio.Event())),
                              ("execute", {"command": "ls"}, until(asyncio.Event())), stop=stop)
    assert len(clock.timers()) == 3                      # the second call has not started: it has no timer
    if how == "stop":
        stop.request()
        await asyncio.wait_for(task, 5)
    else:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert clock.timers() == []
    await clock.to(4000)
    assert said == []


async def test_two_calls_side_by_side_have_their_own(monkeypatch, said):
    a, b = asyncio.Event(), asyncio.Event()
    clock, task = await start(monkeypatch, ("web_search", {"query": "kos"}, until(a)),
                              ("system_utility", {"action": "check_weather"}, until(b)))
    await clock.to(185)
    assert sorted(c for _, c, _ in said) == ["system_utility.check_weather · 3 min (nothing is cut)",
                                             "web_search · 3 min (nothing is cut)"]
    a.set()
    await clock.to(605)
    assert len(said) == 3 and said[-1][1].startswith("system_utility")
    b.set()
    await task


@pytest.mark.parametrize("args,shown", [
    ({"command": "API_KEY=hunter2 ./run.sh"}, "execute"),
    ({"command": "curl -H 'Authorization: Bearer hunter2' https://example.org"}, "execute curl"),
    ({"operation": "write", "path": "site/a.md", "content": "hunter2"}, "execute.write site/a.md"),
    ({"operation": "navigate", "url": "https://elena:hunter2@example.org/x?key=hunter2"}, "execute.navigate example.org"),
    ({"query": "hunter2"}, "execute"), ({"url": "http://[hunter2"}, "execute"), (None, "execute"), ("hunter2", "execute")])
def test_the_line_never_holds_what_may_be_a_secret(said, args, shown):
    A._say_call_is_slow("execute", args, 180)
    assert [c for _, c, _ in said] == [f"{shown} · 3 min (nothing is cut)"]


# ───────────── through the loop: who sees it ─────────────

async def _turn(tmp_path, monkeypatch, tap):
    monkeypatch.setattr(A, "SLOW_CALL_NOTES_S", (0.05, 0.1, 60))

    async def execute(**kw):
        await asyncio.sleep(0.3)
        return "EXIT CODE: 0\nthe build is ready"
    token = reply_tap_context.set(tap)
    try:
        return await drive(make(tmp_path, execute=execute), {"calls": calls(("execute", {"command": "make hunter2"}))})
    finally:
        reply_tap_context.reset(token)


async def test_the_owners_client_gets_a_note_and_the_model_nothing(tmp_path, monkeypatch):
    """World where it fails: the note is not sent on the running step, or it reaches the model or the reply."""
    tap = Tap()
    out, m = await _turn(tmp_path, monkeypatch, tap)
    assert tap.notes == ["still running: execute (0 min)"] * 2
    running = next(f for f in tap.frames if f.get("running"))
    assert all(f["seq"] == running["seq"] for f in tap.frames if "still running" in str(f.get("detail")))
    assert "still running: execute" not in str(m.seen) and "still running: execute" not in out and "the build is ready" in m.text(1)


async def test_nobody_else_is_shown_a_note(tmp_path, monkeypatch):
    """A member, a public surface and a client that did not ask for steps have no steps, so no note."""
    tap = Tap()
    tap.progress_wanted = False
    await _turn(tmp_path, monkeypatch, tap)
    assert tap.notes == []
    assert PR.running_step() is None                     # no request at all: nothing, and no error
    PR.note_running("still running: execute (3 min)", None)


async def test_a_note_goes_when_its_call_ends_and_never_lands_on_a_later_step(monkeypatch, said):
    """World where it fails: the first command took four minutes and ended; while the second runs the owner reads
    "still running: execute (3 min)". Or a call that ignored its cancel writes on the next step."""
    tap = Tap()
    parent = PR.ProgressNarrator.__new__(PR.ProgressNarrator)
    parent.closed, parent.tap, parent._live = False, tap, {"seq": 1}
    token = PR._PARENT.set(parent)
    try:
        a, b = asyncio.Event(), asyncio.Event()
        clock, task = await start(monkeypatch, ("web_search", {"query": "kos"}, until(a)), ("web_search", {"query": "kal"}, until(b)))
        await clock.to(200)
        a.set()
        await clock.to(201)
        assert [f["detail"].split(" ended after ")[0] for f in tap.frames] == ["still running: web_search (3 min)"] * 2 + ["web_search"]
        parent._live = {"seq": 2}
        await clock.to(605)
        b.set()
        await task
        assert len(tap.frames) == 3 and len(said) == 3
    finally:
        PR._PARENT.reset(token)


async def test_a_short_call_writes_no_note_at_its_end(tmp_path, monkeypatch):
    tap = Tap()
    monkeypatch.setattr(A, "SLOW_CALL_NOTES_S", (60, 120, 180))
    token = reply_tap_context.set(tap)
    try:
        await drive(make(tmp_path), {"calls": calls(("execute", {"command": "ls"}))})
    finally:
        reply_tap_context.reset(token)
    assert not [f for f in tap.frames if "ended after" in str(f.get("detail"))]


async def test_a_project_run_is_not_said_itself(monkeypatch, said):
    """World where it fails: each healthy run of a project's tasks is a warning, over the line of what it does."""
    end = asyncio.Event()
    clock, task = await start(monkeypatch, ("manage_projects", {"action": "advance"}, until(end)))
    await clock.to(4000)
    end.set()
    await task
    assert said == []
