"""§5BB: services in the sandbox — the log keeps its newest 200 MB, a stop ends what the service started and nothing
else, a silent sandbox is not an answer, a full disk stops nobody from stopping."""
import errno
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ghost_agent.sandbox import registry_guard as rg
from ghost_agent.sandbox import services as sv
from ghost_agent.sandbox.services import ServiceSupervisor
from ghost_agent.tools import projects as P

REAL_KILLPG = os.killpg
REFUSED = "[SANDBOX INFRA ERROR — not your code] docker does not answer (Connection refused). Nothing ran."


# ------------------------------------------------------------ 2. the log keeps its newest part

def _keeper(tmp_path, program, cap, before=b""):
    log = tmp_path / "s.log"
    log.write_bytes(before)
    # (a Mac has no /proc: the log is reopened by its path there)
    code = sv._LOG_KEEPER_PL.replace("/proc/self/fd/1", str(log))
    return log, subprocess.Popen(["perl", "-e", code, str(cap), sys.executable, "-u", "-c", program],
                                 stdout=open(log, "ab"), stderr=subprocess.STDOUT, start_new_session=True)


def _until(cond, s=15):
    t = time.monotonic()
    while not cond():
        assert time.monotonic() - t < s, "did not happen"
        time.sleep(0.02)


needs_perl = pytest.mark.skipif(not shutil.which("perl"), reason="no perl")


@needs_perl
def test_a_fast_writer_stays_under_the_limit_and_loses_only_old_lines(tmp_path):
    """Fails where: the log grew until the disk was full; or the newest lines went, or lines in the middle."""
    log, p = _keeper(tmp_path, "import sys\nfor i in range(60000): sys.stdout.write(f'line {i}\\n')\n"
                               "print('err', file=sys.stderr); print('LAST')", 100_000)
    top = 0
    while p.poll() is None:
        top = max(top, log.stat().st_size)
        time.sleep(0.001)
    _until(lambda: log.read_bytes().endswith(b"LAST\n"))
    lines = log.read_text().splitlines()
    assert max(top, log.stat().st_size) <= 100_000
    assert lines[0].startswith("[older lines were dropped")
    n = [int(x.split()[1]) for x in lines if x.startswith("line ")]
    assert n == list(range(n[0], 60000)) and len(n) > 3000 and lines[-2:] == ["err", "LAST"]
    assert all(x.startswith("line ") for x in lines[1:-2])          # no piece of a line under the first one


@needs_perl
def test_a_small_log_is_untouched_and_the_program_keeps_its_pid_and_exit(tmp_path):
    log, p = _keeper(tmp_path, "import os,sys; print(os.getpid()); sys.exit(7)", 100_000)
    assert p.wait(10) == 7
    _until(lambda: log.stat().st_size > 0)
    assert log.read_text() == f"{p.pid}\n"


@needs_perl
def test_the_writer_is_not_a_child_of_the_service(tmp_path):
    """Fails where: a service that waits for all its children waits for the log writer for ever."""
    log, p = _keeper(tmp_path, "import os\ntry: os.wait()\nexcept ChildProcessError: print('no children')", 100_000)
    assert p.wait(10) == 0
    _until(lambda: "no children" in log.read_text())


@needs_perl
def test_the_writer_survives_a_stop_of_the_group_and_writes_the_end(tmp_path):
    """Fails where: the TERM of a stop ended the writer first, and the last lines of the service were lost."""
    log, p = _keeper(tmp_path, "import signal,sys,time\n"
                               "signal.signal(signal.SIGTERM, lambda *a: (print('bye'), sys.exit(0)))\n"
                               "print('up')\ntime.sleep(30)", 100_000)
    _until(lambda: "up" in log.read_text())
    REAL_KILLPG(p.pid, signal.SIGTERM)
    p.wait(10)
    _until(lambda: "bye" in log.read_text())


@needs_perl
def test_a_reader_that_holds_the_file_open_goes_on(tmp_path):
    """Fails where: the log is replaced by another file (`tail -f` and an open reader stop seeing it)."""
    log, p = _keeper(tmp_path, "import time\nfor i in range(9000): print('line',i)\ntime.sleep(0.5)\nprint('LAST')", 50_000)
    ino = log.stat().st_ino
    p.wait(20)
    _until(lambda: log.read_bytes().endswith(b"LAST\n"))
    assert log.stat().st_ino == ino


# ------------------------------------------------------------ the supervisor over a fake sandbox

class SB:
    """A sandbox whose processes are ``alive`` pids; ``left``: what the leftovers script finds."""

    def __init__(self, ws):
        self.host_workspace = ws
        self.calls, self.alive, self.refuse, self.left, self.lead = [], {}, False, [], "gone"
        self.missing_dirs = ()
        self.unread, self.asked_writers = [], 0
        self.next_pid, self.dies = 500, False

    def execute(self, cmd, timeout=600, **kw):
        self.calls.append(cmd)
        if self.refuse:
            return REFUSED, 1
        if cmd.startswith("test -d"):
            return "", int(any(d in cmd for d in self.missing_dirs))
        if "GHOST_LEFTOVERS" in cmd:
            found, end = self.left, cmd.rstrip().endswith(" end")
            if end:
                self.left = []
            fmt = lambda x: ",".join(map(str, x)) or "-"
            return f"GHOST_LEFTOVERS lead={self.lead} found={fmt(found)} left={fmt(self.left)}\n", 0
        if "unread" in cmd:
            self.asked_writers += 1
            return "".join(f"unread {p}\n" for p in self.unread), 0
        if "nohup" in cmd:
            self.next_pid += 1
            pid = self.next_pid
            stem = re.search(r"\.services/([\w-]+)\.cmd\.sh", cmd).group(1)
            (self.host_workspace / ".services" / f"{stem}.pid").write_text(f"{pid} {pid * 10}\n")
            if not self.dies:
                self.alive[pid] = str(pid * 10)
            return f"{pid}\n", 0
        if "sig TERM" in cmd:
            pid = int(re.search(r"S=(\d+)", cmd).group(1))
            self.alive.pop(pid, None)
            return "", 0
        m = re.search(r"kill -0 (\d+)", cmd)
        if m:
            began = re.search(r'\$\{20\}" = (\d+)', cmd)
            now = self.alive.get(int(m.group(1)))
            return "", int(now is None or (began is not None and began.group(1) != now))
        return "", 0


@pytest.fixture
def sb(tmp_path, monkeypatch):
    monkeypatch.setattr(sv.time, "sleep", lambda s: None)
    s = SB(tmp_path)
    s.sup = ServiceSupervisor(s)
    s.log = tmp_path / ".services" / "web.log"
    return s


def _row(sb, **kw):
    reg = sb.sup._load()
    key = next(iter(reg))
    reg[key].update(kw)
    sb.sup._save(reg)
    return reg[key]


def test_the_log_says_that_older_lines_were_dropped(sb):
    """Fails where: the tail of a log that lost its start looks like a whole one."""
    sb.sup.start("web", "sleep 9", port=0)
    head = sv._LOG_DROPPED + "200 MB]\n"
    sb.log.write_text(head + "".join(f"l{i}\n" for i in range(500)))
    out = sb.sup.logs("web", lines=3)
    assert out.splitlines()[1] == head.strip() and out.splitlines()[-3:] == ["l497", "l498", "l499"]
    assert sb.sup.logs("web", lines=1000).count("older lines were dropped") == 1
    sb.log.write_text("a\nb\n")
    assert "dropped" not in sb.sup.logs("web")


def test_a_log_of_an_older_agent_says_that_it_has_no_limit(sb):
    """Fails where: a server started before the update fills the disk and nothing names the way out."""
    sb.sup.start("web", "sleep 9", port=0)
    with open(sb.log, "wb") as f:
        f.truncate(sv.SERVICE_LOG_MAX_BYTES * 2)
        f.seek(0, 2)
        f.write(b"\nend\n")
    out = sb.sup.logs("web", lines=1)
    assert "400 MB" in out and "action='restart'" in out and out.endswith("end")


# ------------------------------------------------------------ 8. what the service started, and nothing else

class Proc:
    """A made-up /proc; the script runs in this process with `os.kill` taking processes out of it."""

    def __init__(self, root):
        self.root, self.killed, self.immortal = root, [], ()

    def add(self, pid, ppid=1, sid=None, token=None, state="S", env="PATH=/bin", name="w (x) y"):
        d = self.root / str(pid)
        d.mkdir()
        (d / "stat").write_text(f"{pid} ({name}) {state} {ppid} {pid} {sid or pid} 0 -1")
        e = [env] if env else []
        (d / "environ").write_bytes(b"\0".join(x.encode() for x in e + ([f"GHOST_SERVICE_TOKEN={token}"] if token else [])))

    def kill(self, pid, sig):
        self.killed.append((pid, int(sig)))
        if pid not in self.immortal and sig == self.takes.get(pid, 15):
            shutil.rmtree(self.root / str(pid), ignore_errors=True)

    takes = {}


T1, T2 = "a" * 32, "b" * 32


@pytest.fixture
def proc(tmp_path, monkeypatch):
    p = Proc(tmp_path / "proc")
    p.root.mkdir()
    p.add(1, 0)
    p.add(os.getpid(), 1, token=T1)                    # the script itself is never one of them
    monkeypatch.setattr(os, "kill", p.kill)
    import io, contextlib

    def ask(pid, token=T1, end=False):
        def ex(cmd, timeout):
            args = __import__("shlex").split(cmd)[4:]
            monkeypatch.setattr(sys, "argv", ["-c", *args[1:], str(p.root)])
            out = io.StringIO()
            now = [0.0]
            clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
            monkeypatch.setitem(sys.modules, "time", clock)
            try:
                with contextlib.redirect_stdout(out):
                    exec(compile(args[0], "leftovers", "exec"), {})
            finally:
                monkeypatch.setitem(sys.modules, "time", time)
            return out.getvalue(), 0
        return rg.leftovers(ex, pid, token, end=end)
    p.ask = ask
    return p


def test_workers_are_found_after_their_leader_ended(proc):
    """Fails where: the leader is gone, its workers hold the port, and the stop says "was already dead"."""
    proc.add(20, 1, sid=10, token=T1)                  # worker
    proc.add(21, 1, sid=21, token=T1)                  # worker in a session of its own
    proc.add(22, 21, token=None)                       # its child, with an environment of its own
    proc.add(23, 1, sid=10, token=None)                # same session, cleared environment
    proc.add(30, 1, token=T2)                          # another service
    proc.add(31, 1)                                    # anything else
    proc.add(32, 1, token=T1, state="Z")               # already ended
    r = proc.ask(10)
    assert (r["lead"], r["found"], r["left"]) == ("gone", [20, 21, 22, 23], [20, 21, 22, 23]) and proc.killed == []
    r = proc.ask(10, end=True)
    assert r["found"] == [20, 21, 22, 23] and r["left"] == []
    assert {p for p, _ in proc.killed} == {20, 21, 22, 23} and {s for _, s in proc.killed} == {15}


def test_a_worker_that_ignores_term_is_killed_and_an_immortal_one_is_named(proc):
    proc.add(20, 1, token=T1)
    proc.add(21, 1, token=T1)
    proc.takes, proc.immortal = {20: 9}, (21,)
    r = proc.ask(10, end=True)
    assert r["left"] == [21] and (20, 9) in proc.killed


def test_a_reused_number_is_never_hit(proc):
    """Fails where: pid and session number of an ended service belong to somebody else now."""
    proc.add(10, 1, sid=10)
    proc.add(11, 10, sid=10)
    r = proc.ask(10, end=True)
    assert r == {"lead": "other", "found": [], "left": []} and proc.killed == []


def test_whose_the_leader_is(proc):
    proc.add(10, 1, token=T1)
    proc.add(12, 1, env="")
    assert proc.ask(10)["lead"] == "ours" and proc.ask(12)["lead"] == "unknown" and proc.ask(13)["lead"] == "gone"


@pytest.mark.parametrize("token", ["", None, "x", "a" * 31, "a" * 32 + "; rm -rf /"])
def test_without_a_token_nothing_is_asked(token):
    assert rg.leftovers(lambda *a, **k: pytest.fail("asked"), 10, token, end=True) is None


@pytest.mark.parametrize("answer", ["", REFUSED, "GHOST_LEFTOVERS lead=x found=- left=-", "sh: python3: not found"])
def test_no_answer_is_not_an_empty_answer(answer):
    assert rg.leftovers(lambda *a, **k: (answer, 1), 10, T1) is None


def test_stop_ends_workers_of_an_ended_service(sb):
    """Fails where: "was already dead; removed" while three workers went on, without a row to stop them by."""
    sb.sup.start("web", "python3 app.py", port=0)
    sb.alive.clear()
    sb.left = [601, 602, 603]
    assert "3 process(es) it started still run (601, 602, 603)" in sb.sup.status("web")
    out = sb.sup.stop("web")
    assert "main process had already ended, 3 process(es)" in out and sb.sup._load() == {}


def test_a_stop_that_leaves_a_worker_is_no_stop(sb, monkeypatch):
    sb.sup.start("web", "python3 app.py", port=0)
    monkeypatch.setattr(rg, "leftovers", lambda *a, **k: {"lead": "gone", "found": [601], "left": [601]})
    out = sb.sup.stop("web")
    assert "did NOT stop" in out and "601" in out and len(sb.sup._load()) == 1


def test_the_recorded_start_time_tells_a_reused_pid(sb):
    """Fails where: another process got the number — status said RUNNING and stop killed it."""
    sb.sup.start("web", "python3 app.py", port=0)
    row = _row(sb)
    assert row["pid_start"] == str(row["pid"] * 10)
    sb.alive[row["pid"]] = "777"
    sb.calls.clear()
    assert "DEAD" in sb.sup.status("web")
    assert "already dead" in sb.sup.stop("web")
    assert not any("sig TERM" in c for c in sb.calls) and row["pid"] in sb.alive


def test_a_row_of_an_older_agent_is_told_by_its_token(sb):
    sb.sup.start("web", "python3 app.py", port=0)
    row = _row(sb, pid_start="")
    sb.lead = "other"
    assert "already dead" in sb.sup.stop("web") and row["pid"] in sb.alive
    sb.sup.start("old", "python3 app.py", port=0)
    row = _row(sb, pid_start="")
    sb.lead = "ours"
    assert "stopped" in sb.sup.stop("old") and row["pid"] not in sb.alive


def test_a_program_that_goes_to_the_background_leaves_nothing(sb):
    """Fails where: "exited immediately", the row is dropped, and its server runs on with nothing to stop it by."""
    sb.dies, sb.left = True, [601]
    out = sb.sup.start("web", "app --daemon", port=0)
    assert "exited immediately" in out and "1 process(es) running in the background; they were ended" in out
    assert "foreground" in out and sb.left == [] and sb.sup._load() == {}


def test_a_start_over_a_dead_row_ends_its_workers_first(sb):
    sb.sup.start("web", "python3 app.py", port=0)
    sb.alive.clear()
    sb.left = [601, 602]
    out = sb.sup.start("web", "python3 app.py", port=0)
    assert "RUNNING" in out and "2 process(es) left over from the last run of 'web' were ended" in out


def test_ageing_and_forget_do_not_lose_living_workers(sb, monkeypatch):
    """Fails where: the row of a dead service aged away while its workers still ran."""
    sb.sup.start("web", "python3 app.py", port=0)
    sb.alive.clear()
    sb.left = [601]
    monkeypatch.setattr(sb.sup, "_container_running_now", lambda: True)
    monkeypatch.setattr(sb.sup, "_died_at", lambda key, e: time.time() - 30 * 86400)
    sb.sup.age_dead_entries()
    assert len(sb.sup._load()) == 1
    key = next(iter(sb.sup._load()))
    assert sb.sup.forget(key) is True and sb.left == []
    sb.sup.start("web", "python3 app.py", port=0)
    sb.alive.clear()
    sb.sup.age_dead_entries()
    assert sb.sup._load() == {}                        # nothing runs any more: it ages away


# ------------------------------------------------------------ 6. a silent sandbox is not an answer

def test_start_with_a_silent_sandbox_says_so(sb):
    """Fails where: "workdir does not exist in the sandbox" — docker was down."""
    sb.refuse = True
    for kw in ({"workdir": "site"}, {"port": 8100}, {}):
        out = sb.sup.start("web", "python3 app.py", **kw)
        assert "was not started" in out and "docker does not answer" in out, kw
        assert "does not exist" not in out and out.reason_code == "sandbox_no_answer" and sb.sup._load() == {}


def test_a_missing_folder_is_still_a_missing_folder(sb):
    sb.missing_dirs = ("site",)
    assert "does not exist in the sandbox" in sb.sup.start("web", "python3 app.py", workdir="site", port=0)


def test_adopt_and_the_port_map_with_a_silent_sandbox(sb):
    """Fails where: "nothing is listening on port 8100" and "8100: free" about a server that runs."""
    sb.sup.start("web", "python3 app.py", port=0)
    sb.refuse = True
    out = sb.sup.adopt("zz", 8100)
    assert "not known what listens on port 8100" in out and "nothing is listening" not in out
    st = sb.sup.status()
    assert "Port map: not known" in st and ": free" not in st


def test_a_launch_without_an_answer_keeps_the_row(sb):
    """Fails where: the launch reached the sandbox, the answer did not, and the server ran on without a row."""
    real = sb.execute

    def ex(cmd, timeout=600, **kw):
        if "nohup" in cmd:
            sb.refuse = True
        return real(cmd, timeout, **kw)
    sb.execute = ex
    out = sb.sup.start("web", "python3 app.py", port=0)
    assert "NOT known whether" in out and "action='stop'" in out and len(sb.sup._load()) == 1
    assert "NOT stopped" in sb.sup.stop("web") or "UNKNOWN" in sb.sup.stop("web")
    assert len(sb.sup._load()) == 1
    sb.refuse, sb.left = False, [601]
    assert "stopped" in sb.sup.stop("web") and sb.left == [] and sb.sup._load() == {}


# ------------------------------------------------------------ 2. a full disk

def _full(sb, monkeypatch, on=lambda n: True):
    real, n = sb.sup._save, [0]

    def save(reg):
        n[0] += 1
        if on(n[0]):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(reg)
    monkeypatch.setattr(sb.sup, "_save", save)


def test_start_on_a_full_disk_launches_nothing(sb, monkeypatch):
    _full(sb, monkeypatch)
    out = sb.sup.start("web", "python3 app.py", port=0)
    assert "Nothing was launched" in out and "disk is full" in out and not any("nohup" in c for c in sb.calls)


def test_a_disk_that_fills_during_the_start(sb, monkeypatch):
    """Fails where: a raw OSError, and a running server whose row has no pid."""
    _full(sb, monkeypatch, on=lambda n: n > 1)
    out = sb.sup.start("web", "python3 app.py", port=0)
    assert "could not be saved" in out and "stopped again" in out and sb.alive == {}


def test_stop_on_a_full_disk_stops_and_says_what_stays(sb, monkeypatch):
    """Fails where: `stop` raised OSError — the service that filled the disk could not be stopped."""
    sb.sup.start("web", "python3 app.py", port=0)
    _full(sb, monkeypatch)
    out = sb.sup.stop("web")
    assert "Service 'web' stopped" in out and "still listed, as dead" in out and sb.alive == {}
    assert "still be listed" in sb.sup.stop_all() if hasattr(sb.sup, "stop_all") else True


# ------------------------------------------------------------ 10. the project's teardown

@pytest.mark.parametrize("ends", [True, False])
def test_a_refused_stop_is_not_counted_and_keeps_the_state(monkeypatch, ends):
    """Fails where: the hard delete said "1 service stopped" and removed the data under the running server."""
    row = {"key": "p1/web", "name": "web", "project_id": "p1", "workdir": "/workspace/projects/p1", "token": T1}

    class Sup:
        rows, purged = [row], []

        def list_entries(self):
            return list(self.rows)

        def stop(self, addr):
            if ends:
                self.rows = []
            return "…"

        def purge_state(self, addr):
            self.purged.append(addr)

        def _entry_state(self, e):
            return None
    sup = Sup()
    monkeypatch.setattr(sv, "get_service_supervisor", lambda sm: sup)
    n = P._stop_project_services(SimpleNamespace(sandbox_manager=object()), "p1", True)
    assert (n, sup.purged) == ((1, ["p1/web"]) if ends else (0, []))


# ------------------------------------------------------------ the log writer has ended

def test_a_service_without_its_log_writer_is_not_called_healthy(sb):
    """Fails where: the writer was killed, the server answers with nothing, and status says "RUNNING, listening"."""
    sb.sup.start("web", "sleep 9", port=0)
    pid = _row(sb)["pid"]
    assert "log writer" not in sb.sup.status() and "log writer" not in sb.sup.logs("web")
    sb.unread = [pid]
    for said in (sb.sup.status(), sb.sup.status("web"), sb.sup.logs("web")):
        assert "its log writer is gone" in said and "action='restart' name='web'" in said
    sb.alive.clear()
    assert "log writer" not in sb.sup.logs("web")               # it does not run at all: another matter


def test_the_sweep_says_once_that_a_log_writer_is_gone(sb, monkeypatch):
    """Fails where: nobody hears of it, or every sweep writes the same line again."""
    said = []
    monkeypatch.setattr(sv, "pretty_log", lambda title, text="", **k: said.append(text) if title == "Service Liveness" else None)
    monkeypatch.setattr(sb.sup, "_container_running_now", lambda: True)
    monkeypatch.setattr(sb.sup, "_egress_down", lambda: False)
    sb.sup.start("web", "sleep 9", port=0)
    sb.sup.start("api", "sleep 9", port=0)
    before = sb.asked_writers
    sb.sup.record_liveness()
    assert said == [] and sb.asked_writers == before + 1        # one command for all of them
    sb.unread = [_row(sb)["pid"]]
    sb.sup.record_liveness()
    sb.sup.record_liveness()
    assert len(said) == 1 and "the log writer of web is gone" in said[0]
    sb.unread = []
    sb.sup.record_liveness()
    sb.unread = [_row(sb)["pid"]]
    sb.sup.record_liveness()
    assert len(said) == 2


def test_no_answer_about_the_writer_says_nothing():
    """Fails where: a refused command or another number in the output reads as "gone"."""
    ask = lambda out: rg.output_unread(lambda cmd, timeout: (out, 1), [41, 42])
    assert ask(REFUSED) == ask("") == ask("unread 7\n") == ask("so unread 41 x\n") == set()
    assert ask("unread 42\n") == {42}
    assert rg.output_unread(lambda *a, **k: 1 / 0, [None, 0, "x"]) == set()


def test_the_question_itself(tmp_path, monkeypatch):
    """The real script over a folder that looks like /proc: read, unread, a file, a closed output, a socket (it refuses
    to be opened just like an unread pipe), no process."""
    for pid in ("11", "12", "13", "14", "16"):
        (tmp_path / pid / "fd").mkdir(parents=True)
    for pid in ("11", "12"):
        os.mkfifo(tmp_path / pid / "fd" / "1")
    (tmp_path / "13" / "fd" / "1").write_text("a log of an older agent")
    monkeypatch.chdir(tmp_path / "16" / "fd")
    sock = socket.socket(socket.AF_UNIX)
    sock.bind("1")
    sock.close()
    reader = os.open(tmp_path / "11" / "fd" / "1", os.O_RDONLY | os.O_NONBLOCK)
    try:
        r = subprocess.run([sys.executable, "-I", "-S", "-c", rg._UNREAD_PY, str(tmp_path), "11", "12", "13", "14", "15", "16"],
                           capture_output=True, text=True, timeout=30)
    finally:
        os.close(reader)
    assert r.stdout == "unread 12\n" and r.stderr == ""
    assert (tmp_path / "13" / "fd" / "1").read_text() == "a log of an older agent"
