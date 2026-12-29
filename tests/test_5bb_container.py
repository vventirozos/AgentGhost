"""§5BB: the sandbox container — "the probe could not run" is no reason to remove it, docker silent costs one
deadline, a command is started once, what is said about the output is true. The daemon is a fake with the answers the
real one gave (docker 29); the probe's shell line runs in a real `sh` over a folder."""
import asyncio
import errno
import re
import subprocess
import threading
import time
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ghost_agent.sandbox import docker as dk
from ghost_agent.sandbox.docker import (DockerSandbox, SandboxDaemonTimeout, SandboxExecCut, SandboxFault,
                                        SandboxStateUnknown)


Res = namedtuple("Res", "exit_code output")          # docker-py's ExecResult


class NotFound(Exception):
    status_code = 404


class APIError(Exception):
    def __init__(self, text, status_code=500):
        super().__init__(text)
        self.status_code = status_code


def _iso(ago=0.0):
    return (datetime.now(timezone.utc) - timedelta(seconds=ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


class Ctr:
    """One container. ``sees``: the folder its /workspace is; ``broken``: what every exec answers instead."""

    def __init__(self, world, sees, status="running", broken=None, created_ago=4000):
        self.world, self.sees, self.status, self.broken = world, sees, status, broken
        self.id = f"c{len(world.made)}"
        self.starts = self.stops = 0
        self.start_fails = []
        self.attrs = {"Created": _iso(created_ago), "State": {"StartedAt": _iso(created_ago)},
                      "HostConfig": {"NetworkMode": "none"}, "Mounts": [], "NetworkSettings": {"Networks": {}},
                      "Config": {"Env": []}}
        world.made.append(self)

    def reload(self):
        self.world.http()
        if self.world.box is not self:
            raise NotFound("No such container: x")

    def exec_run(self, cmd, **kw):
        self.world.http()
        self.world.execs.append(cmd)
        if self.world.box is not self:
            raise NotFound("No such container: x")
        if self.status != "running":
            raise APIError(f"container is {self.status}", 409)
        if self.broken is not None:
            if isinstance(self.broken, Exception):
                raise self.broken
            return Res(exit_code=self.broken[0], output=self.broken[1])
        if "mount_sync" not in cmd and "MOUNT_IS_STALE" not in cmd:
            return Res(exit_code=0, output=b"")
        r = subprocess.run(cmd.replace("/workspace", str(self.sees)).replace("sleep 0.2", "sleep 0"), shell=True, capture_output=True, cwd="/")
        return Res(exit_code=r.returncode, output=r.stdout + r.stderr)

    def start(self):
        self.world.http()
        self.starts += 1
        if self.start_fails:
            raise self.start_fails.pop(0)
        self.status = "running"
        self.world.on_start(self)

    unpause = start

    def stop(self, timeout=10):
        self.stops += 1
        self.status = "exited"

    def remove(self, force=False):
        self.world.removed.append(self)
        if self.world.box is self:
            self.world.box = None


class World:
    def __init__(self, ws):
        self.ws, self.made, self.removed, self.execs = ws, [], [], []
        self.box, self.down, self.calls = None, None, 0
        self.on_start = lambda c: None
        self.containers = SimpleNamespace(get=self.get, run=self.run, list=lambda **k: [])
        self.images = MagicMock()
        self.api = SimpleNamespace(stats=lambda *a, **k: {"pids_stats": {}})

    def http(self):
        self.calls += 1
        if self.down:
            raise self.down

    def get(self, name):
        self.http()
        if self.box is None:
            raise NotFound(f"No such container: {name}")
        return self.box

    def run(self, **kw):
        self.http()
        self.box = Ctr(self, self.ws, created_ago=0)
        return self.box


@pytest.fixture
def world(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    w = World(ws)
    sb = DockerSandbox(ws, None, network="none")
    sb.client, sb.NotFound, sb.APIError = w, NotFound, APIError
    monkeypatch.setattr(dk.time, "sleep", lambda s: None)
    for name in ("_gate_adopted_sandbox", "_retire_other_python", "_recreate_if_cut_off"):
        monkeypatch.setattr(sb, name, lambda *a, **k: False)
    monkeypatch.setattr(sb, "_chromium_binary_present", lambda: True)
    w.sb = sb
    return w


def _used(w, **kw):
    """A container this agent already works with."""
    w.box = Ctr(w, kw.pop("sees", w.ws), **kw)
    w.sb.container = w.box
    w.sb._env_verified = w.sb._was_used = True
    return w.box


# ------------------------------------------------------------ 1. unknown keeps the container

@pytest.mark.parametrize("broken", [
    (126, b"OCI runtime exec failed: exec failed: unable to start container process: fork/exec: "
          b"resource temporarily unavailable"),
    (255, b"runc exec: can't start: Resource temporarily unavailable"),
    (2, b"sh: 0: Cannot fork"),
    (9, b""),
    (137, b""),
    (None, b""),
    APIError("Internal Server Error (\"can't open exec fifo\")"),
    ConnectionError("Connection aborted."),
])
def test_a_probe_that_could_not_run_keeps_the_container(world, broken):
    """Fails where: two failed probes meant "not ready", and the healthy container went with its services."""
    c = _used(world, broken=broken)
    with pytest.raises(SandboxStateUnknown) as e:
        world.sb.ensure_running()
    assert world.removed == [] and c.stops == 0 and world.box is c
    assert "Nothing ran" in str(e.value) and "kept" in str(e.value)
    c.broken = None
    world.sb.ensure_running()                                    # and it works again by itself
    assert world.sb.container is c


def test_the_message_names_a_full_process_table(world):
    """Fails where: "resource temporarily unavailable" was all the model read."""
    _used(world, broken=(255, b"Resource temporarily unavailable"))
    world.api.stats = lambda *a, **k: {"pids_stats": {"limit": 60, "current": 60}}
    with pytest.raises(SandboxStateUnknown, match="limit of 60 processes"):
        world.sb.ensure_running()


@pytest.mark.parametrize("some_file", [True, False])
def test_a_full_host_disk_is_not_a_broken_container(world, monkeypatch, some_file):
    """Fails where: the probe's own file could not be written (ENOSPC) and the container was replaced for it."""
    from ghost_agent.utils import host_paths
    c = _used(world)
    if some_file:
        (world.ws / "it's here.txt").write_text("Kos")

    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(host_paths, "write_into_sandbox", full)
    world.sb.ensure_running()
    assert world.sb.container is c and world.removed == []


# ------------------------------------------------------------ 1. what is certain still heals

@pytest.mark.parametrize("broken", [
    (127, b'OCI runtime exec failed: exec failed: exec: "sh": executable file not found in $PATH'),
    (127, b"OCI runtime exec failed: stat /bin/bash: no such file or directory"),
    (126, b'exec: "sh": permission denied'),
])
def test_a_container_without_a_shell_is_replaced(world, broken):
    """Fails where: an OCI error was always "unknown" — the container could never work again."""
    c = _used(world, broken=broken)
    world.sb.ensure_running()
    assert world.removed == [c] and world.sb.container is world.made[-1] is not c
    assert "no working shell" in world.sb._lost_note and "are gone" in world.sb._lost_note


def test_a_mount_of_another_folder_is_replaced(world, tmp_path):
    """Fails where: a container that shows an old folder is taken for good."""
    old = tmp_path / "moved-away"
    old.mkdir()
    c = _used(world, sees=old)
    world.sb.ensure_running()
    assert world.removed == [c]


def test_a_stale_mount_is_seen_with_a_full_disk_too(world, tmp_path, monkeypatch):
    from ghost_agent.utils import host_paths
    old = tmp_path / "moved-away"
    old.mkdir()
    (world.ws / "a.txt").write_text("Kos")
    c = _used(world, sees=old)
    monkeypatch.setattr(host_paths, "write_into_sandbox", MagicMock(side_effect=OSError(errno.ENOSPC, "full")))
    monkeypatch.setattr(world.sb, "_try_resume_stopped", lambda: False)
    world.sb.ensure_running()
    assert c in world.removed


def test_a_removed_container_is_made_again(world):
    c = _used(world)
    world.box = None
    world.sb.ensure_running()
    assert world.sb.container is not c and world.sb.container.status == "running"
    assert "had been removed" in world.sb._lost_note


@pytest.mark.parametrize("status", ["exited", "created", "paused"])
def test_a_stopped_container_is_started_not_replaced(world, status):
    c = _used(world, status=status)
    world.sb.ensure_running()
    assert c.starts == 1 and world.removed == [] and world.sb.container is c
    assert ("was started again" in world.sb._lost_note) is (status == "exited")


def test_a_dead_container_is_replaced(world):
    c = _used(world, status="dead")
    world.sb.ensure_running()
    assert world.removed == [c]


def test_a_start_that_docker_refuses_is_tried_twice_then_replaced(world):
    """Fails where: one refused start removed it, or a refusal for good left it for ever."""
    c = _used(world, status="exited")
    c.start_fails = [APIError("mount failed")]
    world.sb.ensure_running()
    assert c.starts == 2 and world.removed == []
    c.status, c.start_fails = "exited", [APIError("mount failed")] * 2
    world.sb.invalidate_ready()
    world.sb.ensure_running()
    assert world.removed == [c]


@pytest.mark.parametrize("err", [ConnectionError("Read timed out."), APIError("no space left on device")])
def test_a_start_that_was_not_answered_replaces_nothing(world, err):
    c = _used(world, status="exited")
    c.start_fails = [err]
    with pytest.raises(SandboxStateUnknown):
        world.sb.ensure_running()
    assert world.removed == []


# ------------------------------------------------------------ 1. unknown that never ends

def _clock(monkeypatch):
    now = [10_000.0]
    monkeypatch.setattr(dk.time, "monotonic", lambda: now[0])
    return now


def _stuck(world):
    with pytest.raises(SandboxStateUnknown) as e:
        world.sb.ensure_running()
    return str(e.value)


def test_no_command_for_five_minutes_restarts_it_once(world, monkeypatch):
    """Fails where: a container that lets nothing start stays like that for ever — or is restarted at the first sign."""
    now = _clock(monkeypatch)
    c = _used(world, broken=(255, b"Resource temporarily unavailable"))
    world.on_start = lambda c: setattr(c, "broken", None)
    for _ in range(5):
        assert "restarts the container" in _stuck(world)
        now[0] += 60
    assert c.stops == 0
    now[0] += 1
    world.sb.ensure_running()
    assert c.stops == 1 and c.starts == 1 and world.removed == []
    assert "let no command start for 5 min and was started again" in world.sb._lost_note


@pytest.mark.parametrize("gap", [160, 301, 600, 7200])
def test_it_heals_however_far_apart_the_tries_are(world, monkeypatch, gap):
    """Fails where: a pause of more than 300 s starts the count again — who came back every ten minutes was told "in
    about 300 s" for ever."""
    now = _clock(monkeypatch)
    c = _used(world, broken=(255, b"Resource temporarily unavailable"))
    world.on_start = lambda c: setattr(c, "broken", None)
    assert "the second failed command from now restarts the container" in _stuck(world)
    now[0] += gap
    assert "the next failed command from now restarts the container" in _stuck(world)
    now[0] += gap
    world.sb.ensure_running()
    assert c.stops == 1 and world.removed == []


def test_a_success_in_between_starts_the_count_anew(world, monkeypatch):
    """Fails where: three failures of a day, each followed by hours of work, restart the container."""
    now = _clock(monkeypatch)
    c = _used(world)
    for _ in range(5):
        c.broken = (255, b"Resource temporarily unavailable")
        _stuck(world)
        c.broken = None
        world.sb.invalidate_ready()
        world.sb.ensure_running()
        now[0] += 3600
    assert c.stops == 0


def test_many_failures_in_a_short_time_are_not_evidence(world, monkeypatch):
    now = _clock(monkeypatch)
    c = _used(world, broken=(255, b"Resource temporarily unavailable"))
    for _ in range(50):
        _stuck(world)
        now[0] += 5
    assert c.stops == 0


@pytest.mark.parametrize("kind", ["full", "unknown"])
@pytest.mark.parametrize("gap", [None, 1, 20, 100, 400])
def test_the_time_and_the_number_in_the_message_are_true(world, monkeypatch, gap, kind):
    """Fails where: the message names a moment at which the restart does not come, or it comes before."""
    now = _clock(monkeypatch)
    c = _used(world, broken=(255, b"Resource temporarily unavailable"))
    if kind == "full":
        world.api.stats = lambda *a, **k: {"pids_stats": {"current": 200, "limit": 200}}
    world.on_start = lambda c: setattr(c, "broken", None)
    said = _stuck(world)
    if gap is not None:                      # else: the message of the first failure
        now[0] += gap
        said = _stuck(world)
    m = re.search(r"the (second|next) failed command from now restarts the container(?:, (\d+) s from now)?", said)
    wait = int(m.group(2) or 0)
    assert m.group(1) == ("second" if gap is None else "next")
    if wait:
        now[0] += wait - 2
        _stuck(world)
        now[0] += 2
    world.sb.ensure_running()
    assert c.stops == 1


def test_a_full_process_table_that_docker_confirms_needs_less_time(world, monkeypatch):
    """Fails where: the old version healed at the first try, this one after 300 s although docker's own count is
    clear — or at the first sign."""
    now = _clock(monkeypatch)
    c = _used(world, broken=(255, b"Resource temporarily unavailable"))
    world.api.stats = lambda *a, **k: {"pids_stats": {"current": 200, "limit": 200}}
    world.on_start = lambda c: setattr(c, "broken", None)
    for _ in range(3):
        _stuck(world)
        now[0] += 15
    assert c.stops == 0
    world.sb.ensure_running()
    assert c.stops == 1 and world.removed == []


def test_a_restart_that_failed_is_tried_again_by_the_next_command(world, monkeypatch):
    """Fails where: a stop without an answer counts as the restart of the next 30 minutes."""
    now = _clock(monkeypatch)
    c = _used(world, broken=(255, b"Resource temporarily unavailable"))
    world.on_start = lambda c: setattr(c, "broken", None)
    real, c.stop = c.stop, MagicMock(side_effect=TimeoutError("Read timed out."))
    for _ in range(3):
        said = _stuck(world)
        now[0] += 150
    assert "A restart was tried and failed" in said and "kept" not in said
    c.stop = real
    world.sb.ensure_running()
    assert c.stops == 1


@pytest.mark.parametrize("answer", [
    b'exec: "chdir": permission denied', b"chdir to cwd (/workspace) set in config.json failed: no such file or directory",
    b"error mounting /proc: permission denied", b'exec: "/workspace/run.sh": permission denied',
    b"/workspace/push: no such file or directory"])
def test_an_answer_that_does_not_name_the_shell_replaces_nothing(world, answer):
    """Fails where: "permission denied" about anything removes the container."""
    c = _used(world, broken=(126, b"OCI runtime exec failed: exec failed: unable to start container process: " + answer))
    _stuck(world)
    assert world.removed == [] and c.stops == 0


def test_docker_silent_never_counts_against_the_container(world, monkeypatch):
    now = _clock(monkeypatch)
    c = _used(world)
    world.down = ConnectionError("Connection refused")
    for _ in range(20):
        assert "docker does not answer" in _stuck(world)
        now[0] += 60
    world.down = None
    world.sb.ensure_running()
    assert c.stops == 0 and world.sb.container is c


def test_docker_that_goes_silent_in_the_middle_never_counts_either(world, monkeypatch):
    """Fails where: docker shows the container, then nothing answers: that is docker's trouble, not the container's."""
    now = _clock(monkeypatch)
    c = _used(world, broken=ConnectionError("Connection refused"))
    real, asked = world.sb._docker_status, []

    def status():
        asked.append(1)
        if len(asked) % 2 == 0:
            raise SandboxStateUnknown("docker does not answer (inspect)", daemon=True)
        return real()
    monkeypatch.setattr(world.sb, "_docker_status", status)
    for _ in range(20):
        assert "docker does not answer" in _stuck(world)
        now[0] += 60
    assert c.stops == 0 and len(asked) == 40


def test_no_restart_storm(world, monkeypatch):
    """Fails where: a container that is stuck again after its restart is restarted every five minutes."""
    now = _clock(monkeypatch)
    c = _used(world, broken=(255, b"Resource temporarily unavailable"))
    world.on_start = lambda c: setattr(c, "broken", None)

    def an_hour_and(minutes):
        said = []
        for _ in range(minutes):
            world.sb.invalidate_ready()
            try:
                world.sb.ensure_running()
            except SandboxStateUnknown as e:
                said.append(str(e))
            now[0] += 60
        return said
    an_hour_and(6)
    assert c.stops == 1
    c.broken = (255, b"Resource temporarily unavailable")
    said = an_hour_and(24)
    assert c.stops == 1 and "Tell the owner" in said[-1]
    an_hour_and(10)
    assert c.stops == 2


def test_still_stuck_after_its_restart_is_replaced(world, monkeypatch):
    """Fails where: restarted, still unusable, kept."""
    now = _clock(monkeypatch)
    c = _used(world, broken=(255, b"Resource temporarily unavailable"))
    for _ in range(5):
        _stuck(world)
        now[0] += 61
    world.sb.ensure_running()
    assert world.removed == [c] and world.sb.container.status == "running"
    assert "installed at run time are gone" in world.sb._lost_note


# ------------------------------------------------------------ 3. docker accepts and never answers

def test_every_docker_call_has_a_deadline_that_fits():
    """Fails where: docker-py waits 60 s for an inspect, with the sandbox lock held."""
    seen = []
    api = SimpleNamespace(request=lambda m, u, **kw: seen.append((u.rsplit("/", 1)[-1], kw["timeout"])))
    dk._fit_docker_deadlines(SimpleNamespace(api=api))
    base = "http+docker://localhost/v1.51"
    for m, u in (("GET", "/containers/x/json"), ("POST", "/containers/x/exec"), ("POST", "/exec/ab/start"),
                 ("POST", "/commit"), ("POST", "/containers/create?name=x"), ("DELETE", "/containers/x")):
        api.request(m, base + u, timeout=60)
    api.request("POST", base + "/images/create", timeout=None)
    assert seen == [("json", 10.0), ("exec", 15.0), ("start", 30.0), ("commit", 900.0),
                    ("create?name=x", 60), ("x", 60), ("create", None)]


def test_a_silent_docker_is_asked_once(world):
    """Fails where: every look at the container waits for its own deadline (about 40 minutes in all)."""
    _used(world)
    world.down = TimeoutError("Read timed out. (read timeout=10)")
    _stuck(world)
    assert world.calls == 1


def test_who_waited_for_the_lock_takes_the_answer(world, monkeypatch):
    """Fails where: ten waiting commands ask a silent docker one after the other."""
    monkeypatch.undo()
    _used(world)
    world.sb.client = world
    world.sb.NotFound = NotFound
    gate, came = threading.Event(), []

    def slow():
        came.append(1)
        gate.wait(5)
        raise TimeoutError("Read timed out.")
    world.http = slow
    said = []

    def one():
        try:
            world.sb.ensure_running()
        except SandboxStateUnknown as e:
            said.append(str(e))
    ts = [threading.Thread(target=one) for _ in range(5)]
    [t.start() for t in ts]
    time.sleep(0.3)
    gate.set()
    [t.join(5) for t in ts]
    assert len(said) == 5 and len(came) == 1


def test_a_small_exec_does_not_get_the_install_limit(world, monkeypatch):
    """Fails where: `test -f <marker>` may hang for 20 minutes under the lock."""
    _used(world)
    asked = []
    monkeypatch.setattr(dk, "_QUICK_EXEC_DEADLINE_S", 0.05)
    world.sb.container.exec_run = lambda *a, **k: asked.append(1) or threading.Event().wait(2)
    with pytest.raises(SandboxDaemonTimeout):
        world.sb._exec_run("test -f /root/.x")


# ------------------------------------------------------------ 4 and 5. one start, and an honest end

class ExecApi:
    def __init__(self, frames=(b"begin\n", b"end\n"), inspects=({"ExitCode": 0, "Running": False},), start=None):
        self.frames, self.inspects, self.start = frames, list(inspects), start
        self.started = 0

    def exec_create(self, cid, cmd, **kw):
        if self.start == "no create":
            raise ConnectionError("refused")
        return {"Id": "e1"}

    def exec_start(self, exec_id, **kw):
        self.started += 1
        if self.start:
            raise ConnectionError(self.start)

        def go():
            for f in self.frames:
                if isinstance(f, Exception):
                    raise f
                yield f
        return go()

    def exec_inspect(self, exec_id):
        i = self.inspects.pop(0) if len(self.inspects) > 1 else self.inspects[0]
        if isinstance(i, Exception):
            raise i
        return i


def _run(world, api, **kw):
    c = _used(world)
    world.sb.mark_ready()
    world.api = api
    world.sb._exec_run = lambda *a, **k: world.execs.append("again") or Res(exit_code=0, output=b"twice")
    return world.sb.execute("sh -c 'echo one >> x'", 5, **kw)


RUNS, DONE = {"ExitCode": None, "Running": True}, {"ExitCode": 3, "Running": False}


def test_a_lost_exit_code_is_asked_again_not_run_again(world):
    """Fails where: the failed inspect fell back to the buffered exec, which ran the whole command a second time."""
    api = ExecApi(inspects=[ConnectionError("cut"), DONE])
    out, code = _run(world, api)
    assert (code, api.started, world.execs) == (3, 1, []) and out.startswith("begin\nend")


@pytest.mark.parametrize("api, words", [
    (dict(start="cut at the start"), "may still be running"),
    (dict(inspects=[ConnectionError("gone")]), "may still be running"),
    (dict(frames=[b"begin\n", ConnectionError("cut")], inspects=[DONE]), "ended with exit 3"),
])
def test_a_cut_command_is_reported_as_cut_and_never_started_again(world, api, words):
    api = ExecApi(**api)
    out, code = _run(world, api)
    assert isinstance(out, SandboxFault) and code == 1 and world.execs == [] and api.started == 1
    assert words in out and "NOT started a second time" in out


def test_a_stream_that_ended_before_its_program_is_not_a_success(world, monkeypatch):
    """Fails where: `('be', 0)` — the connection closed in the middle and the half output read as the whole one."""
    monkeypatch.setattr(dk, "_EXIT_LAG_S", 0.02)
    out, code = _run(world, ExecApi(frames=[b"be"], inspects=[RUNS, RUNS, RUNS, {"ExitCode": 0, "Running": False}]))
    assert code == 1 and "not whole" in out and out.rstrip().endswith("be") and "ended with exit 0" in out


def test_a_normal_end_is_not_called_cut(world):
    out, code = _run(world, ExecApi(inspects=[RUNS, {"ExitCode": 0, "Running": False}]))
    assert (out, code) == ("begin\nend\n", 0)


def test_what_was_never_sent_may_use_the_other_way(world):
    out, code = _run(world, ExecApi(start="no create"))
    assert out == "twice" and world.execs == ["again"]


# ------------------------------------------------------------ what the model is told

def test_the_note_goes_to_the_models_command_only(world):
    """Fails where: services had ended with the container and nothing said so — or a parsed probe got the note."""
    c = _used(world)
    world.sb.mark_ready()
    world.api = ExecApi(inspects=[{"ExitCode": 0}])
    world.sb._lost_note = "the sandbox container was replaced"
    assert world.sb.execute("true", 5)[0] == "begin\nend\n"
    first = world.sb.execute("true", 5, spill_large_output=True)[0]
    assert first.startswith("[SANDBOX NOTE: the sandbox container was replaced]")
    assert "NOTE" not in world.sb.execute("true", 5, spill_large_output=True)[0]


def test_a_saved_output_keeps_its_end_and_says_what_it_holds(world, monkeypatch):
    """Fails where: "Full output … saved" and the file ends in the middle, after 10 MB."""
    monkeypatch.setattr(dk, "SPILL_MAX_CHARS", 100_000)
    text = "FIRST\n" + "".join(f"line {i}\n" for i in range(40_000)) + "LAST\n"
    api = ExecApi(frames=[text.encode()], inspects=[{"ExitCode": 0}])
    out, _ = _run(world, api, spill_large_output=True)
    saved = (world.ws / re.search(r"saved to '([^']+)'", out).group(1)).read_text()
    assert saved.startswith("FIRST") and saved.rstrip().endswith("LAST") and len(saved) < 101_000
    assert "the middle is missing" in out and "Full output" not in out
    small = "x\n" * 45_000
    world.api = ExecApi(frames=[small.encode()], inspects=[{"ExitCode": 0}])
    out, _ = world.sb.execute("true", 5, spill_large_output=True)
    assert "[Full output (" in out


def test_the_exit_lines_of_a_pipe_are_found_before_that_pointer_too():
    from ghost_agent.tools import execute as ex
    for what in ("Full output", "Start and end of the output, the middle is missing"):
        pointer = f"\n[{what} (10240 KB) saved to '.ghost_runs/run_1.log' — look]"
        assert ex._PIPESTATUS_LINE_RE.search("\n__GHOST_PIPESTATUS=0 1\n" + pointer), what


# ------------------------------------------------------------ 9. two agents at once

def test_the_container_another_agent_just_made_is_used(world):
    """Fails where: it was "old", so it was removed under the other agent's first command."""
    theirs = []
    real_get = world.get

    def get(name):
        if not theirs:
            theirs.append(Ctr(world, world.ws, created_ago=0))
            world.http()
            world.box = theirs[0]
            raise NotFound("No such container")
        return real_get(name)
    world.containers.get = get
    world.sb.ensure_running()
    assert world.sb.container is theirs[0] and world.removed == []


def test_a_name_that_is_taken_and_not_shown_yet_is_waited_for(world):
    """Fails where: 409 at the create, 404 at the look right after it — the command failed (seen on real docker)."""
    looks = []

    def get(name):
        looks.append(1)
        if len(looks) < 6:
            raise NotFound("No such container")
        world.box = world.box or Ctr(world, world.ws, created_ago=0)
        return world.box

    def run(**kw):
        raise APIError("Conflict. The container name is already in use", 409)
    world.containers.get, world.containers.run = get, run
    world.sb.ensure_running()
    assert world.sb.container is world.box and world.removed == []


# ------------------------------------------------------------ 7 and 9. the network sidecar

def test_the_sidecar_another_agent_just_made_is_used(tmp_path, monkeypatch):
    """Fails where: the 409 read as "no sidecar", so the sandbox got no network."""
    from tests.test_4xc_sidecar import _fresh
    sb, made, runs = _fresh(tmp_path, monkeypatch)

    def run(**kw):
        runs.append(kw)
        sb.sidecar = made
        raise sb.APIError('409 Client Error: Conflict ("The container name "/x-net" is already in use")')
    sb.client.containers.run.side_effect = run
    assert sb._ensure_sidecar() is made and len(runs) == 1


def _no_network(tmp_path):
    from tests.test_sandbox_tor_egress import _stub
    sb = _stub(tmp_path)
    sb.container.attrs["HostConfig"]["NetworkMode"] = "none"
    sb.container.attrs["NetworkSettings"] = {"Networks": {"none": {}}}
    sb.sidecar = sb._sidecar = None
    sb._cut_off, sb._cut_off_at, sb._egress_state = True, 0.0, "blocked"
    return sb


def test_without_a_sidecar_image_the_sandbox_is_not_replaced(tmp_path):
    """Fails where: every 300 s the container went with its services, for a new one without a network either."""
    sb = _no_network(tmp_path)
    sb.client.images.get.side_effect = RuntimeError("No such image")
    c = sb.container
    assert sb._recreate_if_cut_off() is False
    assert sb.container is c and not c.remove.called and sb._egress_state == "blocked"
    assert sb._cut_off_recreate_due() is False


def test_with_a_new_sidecar_the_sandbox_is_replaced_and_the_sidecar_stays(tmp_path, monkeypatch):
    sb = _no_network(tmp_path)
    monkeypatch.setattr(sb, "_ensure_sidecar", lambda *a: "sidecar")
    gone = []
    monkeypatch.setattr(sb, "_remove_sidecar", lambda *a: gone.append(1))
    assert sb._recreate_if_cut_off() is True
    assert sb.container is None and gone == []


# ------------------------------------------------------------ 11. the memory watchdog

def _agent(sm, fg=0):
    from ghost_agent.core.agent import GhostAgent
    ag = GhostAgent.__new__(GhostAgent)
    ag.context = SimpleNamespace(sandbox_manager=sm, llm_client=SimpleNamespace(foreground_tasks=fg, foreground_requests=0))
    ag._current_rss_mb = lambda: 900.0
    return ag


@pytest.mark.parametrize("request_comes_in", [False, True])
def test_the_memory_watchdog_leaves_the_loop_free(monkeypatch, request_comes_in):
    """Fails where: stopping the container (10 s and more) ran on the event loop; or a request that came in while it
    stopped was cut off by the restart."""
    from ghost_agent.core import agent as ag_mod
    monkeypatch.setenv("GHOST_MAX_RSS_MB", "100")
    from ghost_agent.sandbox import services as sv
    monkeypatch.setattr(sv, "sandbox_has_live_work", lambda sm: (False, ""))
    closed, ticks, execs = [], [], []

    def close(remove=False):
        time.sleep(0.3)
        closed.append(threading.current_thread() is threading.main_thread())
        if request_comes_in:
            ag.context.llm_client.foreground_requests = 1
    ag = _agent(SimpleNamespace(close=close))
    monkeypatch.setattr(ag_mod.os, "execv", lambda *a: execs.append(a))

    async def main():
        async def tick():
            while True:
                ticks.append(1)
                await asyncio.sleep(0.01)
        t = asyncio.create_task(tick())
        await ag._rss_watchdog_step()
        t.cancel()
    asyncio.run(main())
    assert closed == [False] and len(ticks) > 10
    assert len(execs) == (0 if request_comes_in else 1)
