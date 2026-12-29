"""§5BB: the sandbox and its network sidecar under a docker that fails once, or for a while, at EVERY call in turn.

A stateful fake daemon: a container joins the namespace its owner has at that moment, a restarted owner has a new one,
two containers cannot have one name. For each world, each call number and each kind of failure:
- nothing that works is stopped, restarted or removed;
- the sandbox never starts in a network other than a sidecar's with loaded rules, or none;
- a command is let through only when the sandbox is in the running sidecar's network, or has none;
- as soon as docker answers again the pair works."""
import itertools
import threading
import time as real_time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ghost_agent.sandbox import docker as dk, tor_egress as T
from ghost_agent.sandbox.docker import DockerSandbox
from tests.test_5bb_container import APIError, NotFound, Res
from tests.test_sandbox_tor_egress import CHROMIUM_PRESENT, CONFINED_PRIVILEGES, SAVE_OK, TOR_OK, _text

BOX = "ghost-test-faults"
SIDE = BOX + "-net"


class ImageNotFound(NotFound):
    pass


class Timeout(Exception):
    def __init__(self):
        super().__init__("UnixHTTPConnectionPool(host='localhost', port=None): Read timed out. (read timeout=10)")


FAULTS = {"not found": lambda: NotFound("No such container"),
          "timeout": Timeout,
          "done, but the answer was lost": Timeout,
          "500": lambda: APIError("server error", 500),
          "refused": lambda: ConnectionError("Connection refused")}


class Clock:
    """The time module as docker.py sees it: a sleep takes no time and moves the clock."""

    def __init__(self):
        self.now = 1_800_000_000.0

    def time(self):
        self.now += 0.001
        return self.now

    monotonic = time

    def sleep(self, s):
        self.now += s

    def __getattr__(self, name):
        return getattr(real_time, name)


class Ctr:
    def __init__(self, d, name, mode, image, labels=None):
        self.d, self.name, self.id = d, name, f"{name[-3:]}{next(d.ids):09d}"
        self.mode, self.image, self.labels = mode, image, labels or {}
        self.state, self.ns, self.started, self.attrs = "created", None, "", {}
        self.networks = {"bridge": {}} if mode == "bridge" else {}
        self.rules = False

    # what docker shows, copied at an inspect only
    def show(self):
        self.status = self.state                     # as in docker-py: what the last inspect showed
        self.attrs = {
            "Created": "2027-01-15T07:00:00Z", "Mounts": [],
            "State": {"Status": self.state, "StartedAt": self.started},
            "HostConfig": {"NetworkMode": self.mode, **CONFINED_PRIVILEGES},
            "Config": {"Image": self.image, "User": "", "Labels": self.labels, "Env": []},
            "NetworkSettings": {"Networks": dict(self.networks)}}
        return self

    def boot(self):
        d = self.d
        if self.mode.startswith("container:"):
            owner = d.by_id(self.mode.split(":", 1)[1])
            if owner is None or owner.state != "running":
                raise APIError("cannot join network of a non running container", 409)
            assert owner.name == SIDE and owner.rules, "the sandbox started in a network without the rules"
            self.ns = owner.ns
        else:
            assert self.name == SIDE or self.mode == "none", f"the sandbox started in the network {self.mode}"
            self.ns = f"ns{next(d.ids)}"
        self.rules = self.name == SIDE               # its entrypoint loads them before anything else
        self.state, self.started = "running", d.stamp()

    def _there(self):
        if self not in self.d.all:
            raise NotFound("No such container: " + self.id)

    def _act(self, what, do):
        def go():
            self._there()
            self.d.acts.append((what, self.name))
            do()
        self.d.call(f"{what} {self.name}", go)

    def reload(self):
        self.d.call(f"inspect {self.name}", lambda: (self._there(), self.show()))

    def start(self):
        self._act("start", self.boot)

    def unpause(self):
        self._act("unpause", lambda: setattr(self, "state", "running"))

    def restart(self, timeout=10):
        def do():
            self.state = "exited"
            self.boot()
        self._act("restart", do)

    def stop(self, timeout=10):
        self._act("stop", lambda: setattr(self, "state", "exited"))

    def remove(self, force=False, v=False):
        self._act("remove", lambda: self.d.all.remove(self))

    def exec_run(self, cmd, *a, **k):
        return self.d.call(f"exec {self.name}", lambda: self._answer(_text(cmd)))

    def _answer(self, text):
        self._there()
        if self.state != "running":
            raise APIError(f"container is {self.state}", 409)
        if self.name == SIDE:
            if text == _text(T.rules_present_cmd()):
                return Res(0, SAVE_OK if self.rules else b"")
            return Res(0, TOR_OK.encode() if T.CHECK_URL in text else b"")
        if "MOUNT_IS_STALE" in text:
            return Res(0, b"OK\n")
        return Res(*CHROMIUM_PRESENT) if "ms-playwright" in text else Res(0, b"")


class Daemon:
    def __init__(self, clock):
        self.clock, self.ids, self.all, self.acts, self.log = clock, itertools.count(1), [], [], []
        self.n, self.fail, self.kind = 0, (), None
        self.image = True
        self.containers = SimpleNamespace(get=self.get, run=self.run, list=lambda **k: [])
        self.images = SimpleNamespace(get=self.get_image)
        self.networks = SimpleNamespace(get=lambda name: SimpleNamespace(disconnect=lambda c, force=False: self.call(
            f"disconnect {c.name}", lambda: (self.acts.append(("disconnect", c.name)), c.networks.pop(name, None)))))
        self.volumes, self.api = MagicMock(), SimpleNamespace(stats=lambda *a, **k: {"pids_stats": {}})

    def stamp(self):
        self.clock.now += 1.0
        return real_time.strftime("%Y-%m-%dT%H:%M:%S", real_time.gmtime(self.clock.now)) + f".{next(self.ids):09d}Z"

    def call(self, what, do):
        self.n += 1
        self.log.append(what)
        if self.n not in self.fail:
            return do()
        if self.kind == "done, but the answer was lost":
            do()
        raise FAULTS[self.kind]()

    def by_id(self, cid):
        return next((c for c in self.all if c.id == cid), None)

    def by_name(self, name):
        return next((c for c in self.all if c.name == name), None)

    def get(self, name):
        def do():
            c = self.by_name(name) or self.by_id(name)
            if c is None:
                raise NotFound(f"No such container: {name}")
            return c.show()
        return self.call(f"get {name}", do)

    def get_image(self, name):
        def do():
            if name == T.SIDECAR_IMAGE and not self.image:
                raise ImageNotFound(f"No such image: {name}")
            return MagicMock(attrs={"Config": {"Env": []}})
        return self.call(f"image {name}", do)

    def add(self, name, mode, **kw):
        if self.by_name(name):
            raise APIError(f'Conflict. The container name "/{name}" is already in use', 409)
        c = Ctr(self, name, mode, kw.get("image"), kw.get("labels"))
        self.all.append(c)
        c.boot()
        return c.show()

    def run(self, **kw):
        return self.call(f"run {kw['name']}", lambda: (self.acts.append(("run", kw["name"])),
                                                       self.add(kw["name"], kw.get("network_mode", "bridge"),
                                                                image=kw["image"], labels=kw.get("labels")))[1])


# ------------------------------------------------------------ the worlds

def _pair(d, sb):
    side = d.add(SIDE, "bridge", image=T.SIDECAR_IMAGE)
    d.add(BOX, f"container:{side.id}", image="x", labels={"ghost.owner_pid": "1"})
    d.acts.clear()


def healthy(d, sb):
    """In use by this agent."""
    _pair(d, sb)
    sb.ensure_running()


def healthy_new_agent(d, sb):
    _pair(d, sb)


def healthy_not_checked_yet(d, sb):
    healthy(d, sb)
    sb._tor_attempted, sb._egress_generation, sb._sidecar = False, None, None


def stopped_by_the_agent(d, sb):
    _pair(d, sb)
    d.by_name(BOX).state = d.by_name(SIDE).state = "exited"


def sandbox_stopped(d, sb):
    healthy(d, sb)
    d.by_name(BOX).state = "exited"


def paused(d, sb):
    healthy(d, sb)
    d.by_name(BOX).state = "paused"


def sidecar_restarted(d, sb):
    healthy(d, sb)
    d.by_name(SIDE).state = "exited"
    d.by_name(SIDE).boot()


def sidecar_stopped(d, sb):
    healthy(d, sb)
    d.by_name(SIDE).state = "exited"


def sidecar_gone(d, sb):
    healthy(d, sb)
    d.all.remove(d.by_name(SIDE))


def sidecar_of_an_old_image(d, sb):
    _pair(d, sb)
    d.by_name(SIDE).image = "ghost-sidecar:old"
    d.by_name(BOX).state = d.by_name(SIDE).state = "exited"


def no_network(d, sb):
    d.add(BOX, "none", image="x", labels={"ghost.owner_pid": "1"})


def on_a_bridge(d, sb):
    c = d.add(BOX, "none", image="x")
    c.mode, c.networks = "bridge", {"bridge": {}}


def cut_off(d, sb):
    healthy(d, sb)
    d.by_name(SIDE).networks.clear()
    sb._cut_off, sb._cut_off_at, sb._egress_state = True, 0.0, "blocked"


def nothing_there(d, sb):
    pass


WORLDS = {w.__name__: w for w in (healthy, healthy_new_agent, healthy_not_checked_yet, stopped_by_the_agent,
                                  sandbox_stopped, paused, sidecar_restarted, sidecar_stopped, sidecar_gone,
                                  sidecar_of_an_old_image, no_network, on_a_bridge, cut_off, nothing_there)}
#: what may happen to a container in each world, whatever fails (a create is always allowed)
ALLOWED = {"healthy": set(), "healthy_new_agent": set(), "healthy_not_checked_yet": set(),
           "stopped_by_the_agent": {("start", SIDE), ("start", BOX), ("restart", BOX)},
           "sandbox_stopped": {("start", BOX)}, "paused": {("unpause", BOX)},
           "sidecar_restarted": {("restart", BOX)},
           "sidecar_stopped": {("start", SIDE), ("restart", BOX), ("start", BOX)}}


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr(dk, "pretty_log", MagicMock())
    monkeypatch.setattr(dk.logger, "disabled", True)

    def _make(world):
        clock = Clock()
        monkeypatch.setattr(dk, "time", clock)
        d = Daemon(clock)
        sb = DockerSandbox.__new__(DockerSandbox)
        ws = tmp_path / "ws"
        ws.mkdir(exist_ok=True)
        sb.host_workspace, sb.image, sb.container_name = ws, "python:3.13-slim-bookworm", BOX
        sb.tor_proxy, sb.network_override = "socks5://127.0.0.1:9050", "bridge"
        sb.client, sb.docker_lib = d, MagicMock()
        sb.docker_lib.errors.ImageNotFound = sb.ImageNotFound = ImageNotFound
        sb.NotFound, sb.APIError = NotFound, APIError
        sb._lock, sb.container = threading.Lock(), None
        sb._last_ready_ok, sb._READY_TTL_S = float("-inf"), 0.0
        sb._was_used = True
        WORLDS[world](d, sb)
        sb.invalidate_ready()
        d.n, d.log, d.acts = 0, [], []
        return d, sb
    return _make


def _command(d, sb):
    """One command: "ok" (it would run now) or what was said instead."""
    try:
        sb.ensure_running()
    except Exception as e:  # noqa: BLE001
        return e
    box, side = d.by_name(BOX), d.by_name(SIDE)
    assert sb.container is box and box.state == "running", "let through without a running sandbox"
    joined = side is not None and side.state == "running" and box.ns == side.ns and side.networks
    assert joined or not sb._egress_state == "enforced", "called enforced outside the sidecar"
    return "ok" if joined else "no network"


def _calls(make, world):
    d, sb = make(world)
    assert _command(d, sb) == "ok", world
    return d.n, list(d.log)


def _check(make, world, kind, first, length):
    d, sb = make(world)
    d.kind, d.fail = kind, range(first, first + length)
    said = [_command(d, sb)]
    while d.n < d.fail[-1] and len(said) < 40:          # the failure lasts over several commands
        said.append(_command(d, sb))
    where = f"{world}: {kind} at call {first}+{length} ({d.log[first - 1] if len(d.log) >= first else '-'})"
    for _ in range(4):
        said.append(_command(d, sb))
        if said[-1] == "ok":
            break
        d.clock.now += 301
    assert said[-1] == "ok", f"{where}: does not come back: {said}"
    if world in ALLOWED:
        bad = [a for a in d.acts if a[0] != "run" and a not in ALLOWED[world]]
        assert not bad, f"{where}: {bad}; {said}"
    return said


@pytest.mark.parametrize("world", list(WORLDS))
def test_every_world_is_put_right_without_a_failure(make, world):
    d, sb = make(world)
    assert _command(d, sb) == "ok"
    if world in ALLOWED:
        assert [a for a in d.acts if a not in ALLOWED[world]] == []


@pytest.mark.parametrize("length", [1, 2, 3, 12])
@pytest.mark.parametrize("kind", list(FAULTS))
@pytest.mark.parametrize("world", list(WORLDS))
def test_a_failure_at_every_call(make, world, kind, length):
    """Fails where: an error is read as "not joined" or "there is none" — one inspect that timed out restarted a
    healthy sandbox, one failed sidecar lookup removed it."""
    if kind == "not found" and length > 1:
        pytest.skip("docker does not deny a container that exists again and again")
    if kind == "500" and length == 2:
        pytest.skip("a start that docker refuses twice, answering in between, is certain")
    total, _ = _calls(make, world)
    for n in range(1, total + 1, {1: 1, 2: 1, 3: 2, 12: 5}[length]):
        _check(make, world, kind, n, length)


def test_the_model_is_told_what_ended_with_the_restart(make):
    """Fails where: the sandbox is restarted into its sidecar's new network and nothing says that its services ended."""
    d, sb = make("sidecar_restarted")
    assert _command(d, sb) == "ok" and ("restart", BOX) in d.acts
    assert "services and background jobs that ran in it ended" in sb._lost_note
    d, sb = make("healthy")
    assert _command(d, sb) == "ok" and sb._lost_note == ""


@pytest.mark.parametrize("kind", ["not found", "timeout", "500", "refused"])
def test_only_docker_saying_so_makes_the_sidecar_image_missing(make, kind):
    """Fails where: a timeout writes "the sidecar image is missing, build it" and counts as missing."""
    d, sb = make("nothing_there")
    if kind == "not found":
        d.image = False
        assert sb._sidecar_image_there() is False
    else:
        d.kind, d.fail = kind, range(1, 9)
        with pytest.raises(dk.SandboxStateUnknown):
            sb._sidecar_image_there()
    assert dk.pretty_log.called is (kind == "not found")


def test_a_sidecar_that_cannot_be_made_costs_the_sandbox_nothing(make):
    """Its sidecar and the image are gone. Fails where: the sandbox goes too, for one without a network either."""
    d, sb = make("sidecar_gone")
    d.image, box = False, d.by_name(BOX)
    for _ in range(4):
        assert _command(d, sb) == "no network"
        d.clock.now += 400
    assert d.by_name(BOX) is box and d.acts == []
    d.image = True
    assert _command(d, sb) == "ok"


def test_a_silent_sidecar_is_restarted_after_300_s(make):
    """Fails where: a sidecar that runs and answers nothing blocks every command for ever."""
    d, sb = make("sidecar_restarted")
    side = d.by_name(SIDE)
    answer = side._answer
    side._answer = lambda text: Res(137, b"")
    said = []
    for _ in range(3):
        said.append(_command(d, sb))
        d.clock.now += 200
    assert all(isinstance(x, dk.SidecarProbeUnknown) for x in said)
    assert [a for a in d.acts if a[1] == SIDE] == [("restart", SIDE)]
    side._answer = answer
    assert _command(d, sb) == "ok"


def test_a_generation_that_cannot_be_read_is_not_a_new_one(make):
    """Fails where: one sidecar inspect without an answer gives another generation, and every service and job row of the
    container reads as dead; or the command runs although nobody knows whether the network is still the checked one."""
    d, sb = make("healthy")
    seen = sb._container_generation()
    d.log, d.n = [], 0
    for n in (1, 2):                                          # the sandbox's inspect, the sidecar's
        d.n, d.kind, d.fail = 0, "timeout", (n,)
        assert sb._container_generation() is None
    d.fail = ()
    assert sb._container_generation() == seen
    sb._container_generation = lambda: None
    assert isinstance(_command(d, sb), dk.SandboxStateUnknown)
    assert sb._egress_state == "enforced"                     # nothing was found wrong
    del sb._container_generation
    d.all.remove(d.by_name(SIDE))
    assert sb._container_generation() == seen[:2] + ("", "", "")


@pytest.mark.parametrize("kind", ["timeout", "refused"])
def test_a_sidecar_whose_create_got_no_answer_is_not_no_sidecar(make, kind):
    """Fails where: the sandbox is then created without a network and stays so for 300 s."""
    d, sb = make("nothing_there")
    d.kind, d.fail = kind, (1 + _calls(make, "nothing_there")[1].index(f"run {SIDE}"),)
    assert isinstance(_command(d, sb), dk.SandboxStateUnknown)
    assert d.by_name(BOX) is None
    assert _command(d, sb) == "ok"
