"""§4XD (fixer X2): sandbox services and jobs after a container recreate.

M2  dead service rows are removed — `forget(key)` (run stop of an ended server) and maintenance ageing (> 7 days
    dead); a dead row's token authenticates for a short grace only; shutdown / the memory watchdog keep the
    container for LIVE services only.
M3  a stamped row is judged against the container identity read AFTER the container exists, never by its bare
    pid; nothing is signalled unless the stamp matches (AST enumeration of every pid check / signal site).
M4  every terminal job transition goes through `_land`, which fires the finish hook exactly once (AST
    enumeration of terminal state writes).
M5  a dead row holds no port lease.
minor: the port rewrite touches port tokens only.
"""
from __future__ import annotations

import ast
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ghost_agent.sandbox import jobs as J
from ghost_agent.sandbox import services as S
from ghost_agent.sandbox.services import ServiceSupervisor, valid_service_token

SRC = Path(S.__file__).resolve().parent

OLD_GEN = "old:2026-11-15T00:00:00Z"
NEW_ID, NEW_STARTED = "new", "2026-12-09T10:00:00Z"
NEW_GEN = f"{NEW_ID}:{NEW_STARTED}"


class Ctr:
    def __init__(self, cid=NEW_ID, started=NEW_STARTED):
        self.id = cid
        self.attrs = {"State": {"StartedAt": started}}

    def reload(self):
        pass


class SB:
    """Recording sandbox: no shell runs. ``alive``: pids `kill -0` answers for. ``create_on_exec``: the first exec
    creates the container (what the real manager's ensure_running inside execute does)."""

    def __init__(self, root, *, container=True, alive=(), create_on_exec=False, listening=False):
        self.host_workspace = Path(root)
        self.host_workspace.mkdir(parents=True, exist_ok=True)
        self.container = Ctr() if container else None
        self.alive = set(alive)
        self.create_on_exec = create_on_exec
        self.listening = listening
        self.calls = []

    def execute(self, cmd, timeout=600, **kw):
        self.calls.append(cmd)
        if self.container is None and self.create_on_exec:
            self.container = Ctr()
        if "sig TERM" in cmd or "kill -TERM" in cmd or "kill -KILL" in cmd:
            return ("GONE\n", 0)
        m = re.search(r"kill -0 (\d+)", cmd)
        if m:
            return ("", 0 if int(m.group(1)) in self.alive else 1)
        if "s.bind" in cmd:
            return ("", 0)
        if "connect_ex" in cmd:
            return ("", 0 if self.listening else 1)
        return ("", 0)

    def signals(self):
        return [c for c in self.calls if "kill -TERM" in c or "sig TERM" in c or "kill -KILL" in c]


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    monkeypatch.setattr(J, "_SENTINEL_GRACE_S", 0.0)


def _row(name, *, pid=4242, port=8100, gen=NEW_GEN, project=None, started=None, token=None, **kw):
    r = {"name": name, "command": f"python3 -m http.server {port}", "pid": pid, "port": port,
         "workdir": "/workspace", "started_at": time.time() - 60 if started is None else started,
         "project_id": project, "token": token or (name[:1] * 32), "container_id": gen}
    r.update(kw)
    return r


def _write_reg(root, rows):
    d = Path(root) / ".services"
    d.mkdir(parents=True, exist_ok=True)
    (d / "registry.json").write_text(json.dumps(rows))


def _reg(root):
    return json.loads((Path(root) / ".services" / "registry.json").read_text())


# =============================================================== the X1 interface: forget / dead_entries

def test_forget_removes_a_dead_row_and_revokes_its_token(tmp_path):
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {"web": _row("web", gen=OLD_GEN, token="w" * 32)})
    sup = ServiceSupervisor(sb)
    assert valid_service_token(sb, "w" * 32) is True            # just seen dead: inside the grace
    assert sup.forget("web") is True
    assert _reg(sb.host_workspace) == {}
    assert valid_service_token(sb, "w" * 32) is False
    assert sup.forget("web") is False                            # nothing left to forget
    assert sb.signals() == []                                    # a dead row's pid is never signalled


def test_forget_refuses_a_live_or_unknown_row(tmp_path):
    sb = SB(tmp_path / "ws", alive={4242})
    _write_reg(sb.host_workspace, {"live": _row("live"), "unk": _row("unk", pid=4343)})
    sup = ServiceSupervisor(sb)
    assert sup.forget("live") is False
    sb.container = None                                          # identity unreadable (and nothing creates one)
    assert sup.forget("unk") is False
    assert set(_reg(sb.host_workspace)) == {"live", "unk"}
    assert sup.forget("../../x") is False and sup.forget("") is False


def test_dead_entries_fields_and_reasons(tmp_path):
    sb = SB(tmp_path / "ws", alive={7})
    _write_reg(sb.host_workspace, {
        "p1:web": _row("web", project="p1", gen=OLD_GEN, port=8101),
        "api": _row("api", pid=99, port=8102),
        "half": _row("half", pid=None, port=8103),
        "ok": _row("ok", pid=7, port=8104),
    })
    sup = ServiceSupervisor(sb)
    dead = {d["key"]: d for d in sup.dead_entries()}
    assert set(dead) == {"p1:web", "api", "half"}
    assert dead["p1:web"]["reason"] == "sandbox recreated"
    assert dead["api"]["reason"] == "process exited"
    assert dead["half"]["reason"] == "launch never recorded a pid"
    d = dead["p1:web"]
    assert (d["name"], d["project_id"], d["port"]) == ("web", "p1", 8101)
    assert d["command"].startswith("python3") and d["died_at"] > 0 and d["dead_since"] > 0
    assert _reg(sb.host_workspace)["api"]["dead_since"] == pytest.approx(dead["api"]["dead_since"])


# =============================================================== M2: ageing, token grace, shutdown

def test_maintenance_ages_out_rows_dead_more_than_7_days(tmp_path):
    """The functional-probe leftovers: started ~3 weeks ago in an older container → removed by the FIRST sweep
    (their best-known death is their last sign of life, weeks old). A 2-day-dead row, a live row and an
    unknown row stay."""
    sb = SB(tmp_path / "ws", alive={11})
    old = time.time() - 21 * 86400
    _write_reg(sb.host_workspace, {
        f"c-{i:012d}:probe{i}": _row(f"probe{i}", gen=OLD_GEN, port=8100 + i, started=old, project=f"c-{i:012d}")
        for i in range(4)})
    reg = _reg(sb.host_workspace)
    reg["recent"] = _row("recent", gen=OLD_GEN, started=time.time() - 2 * 86400)
    reg["live"] = _row("live", pid=11)
    _write_reg(sb.host_workspace, reg)
    lines = []
    with patch.object(S, "pretty_log", lambda title, msg, **k: lines.append((title, msg))):
        removed = S.age_dead_services(sb)
    assert sorted(r["key"] for r in removed) == sorted(f"c-{i:012d}:probe{i}" for i in range(4))
    left = _reg(sb.host_workspace)
    assert set(left) == {"recent", "live"}
    assert left["live"]["alive_seen_at"] > 0
    aged = [m for t, m in lines if t == "Service Row Aged"]
    assert len(aged) == 4 and all(re.search(r"port 810\d · dead 2\d\.\d d", m) for m in aged)
    # a later death is dated from the last time maintenance saw it alive, not from its start
    sb.alive.clear()
    left["live"]["started_at"] = time.time() - 30 * 86400
    left["live"]["alive_seen_at"] = time.time() - 86400
    _write_reg(sb.host_workspace, left)
    assert S.age_dead_services(sb) == []
    # unknown identity: never aged
    sb.container = None
    assert S.age_dead_services(sb) == []


def test_ageing_skips_unknown_rows(tmp_path):
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {"u": _row("u", started=time.time() - 30 * 86400)})
    sup = ServiceSupervisor(sb)
    with patch.object(sup, "_pid_state", lambda pid: None):
        assert sup.age_dead_entries() == []
    assert set(_reg(sb.host_workspace)) == {"u"}


def test_dead_token_has_a_short_grace_then_is_refused(tmp_path):
    sb = SB(tmp_path / "ws", alive={5})
    _write_reg(sb.host_workspace, {"game": _row("game", pid=9, token="g" * 32),
                                   "live": _row("live", pid=5, token="l" * 32)})
    sup = S.get_service_supervisor(sb)
    assert sup.record_liveness() == {"game": False, "live": True}  # the reaper's sweep records the death
    reg = _reg(sb.host_workspace)
    assert reg["game"]["dead_since"] > 0
    assert valid_service_token(sb, "g" * 32) is True               # inside the grace
    reg["game"]["dead_since"] = time.time() - (S.DEAD_TOKEN_GRACE_S + 60)
    _write_reg(sb.host_workspace, reg)
    assert valid_service_token(sb, "g" * 32) is False
    assert valid_service_token(sb, "l" * 32) is True
    assert valid_service_token(sb, "x" * 32) is False
    assert sup.forget("game") is True
    assert valid_service_token(sb, "g" * 32) is False


def test_an_alive_reading_clears_a_recorded_death(tmp_path):
    """r1 m-1: one false-dead reading must not refuse a live service's token for good."""
    sb = SB(tmp_path / "ws", alive={4242})
    _write_reg(sb.host_workspace, {"web": _row("web", token="w" * 32, dead_since=time.time() - 601)})
    assert valid_service_token(sb, "w" * 32) is False               # what is recorded says dead
    assert S.get_service_supervisor(sb).entry_states() == {"web": True}
    assert "dead_since" not in _reg(sb.host_workspace)["web"]
    assert valid_service_token(sb, "w" * 32) is True


def test_any_alive_reading_clears_a_recorded_death(tmp_path):
    """m-1 at the single-row reading (shutdown's live_count, forget) — not only the full sweep."""
    sb = SB(tmp_path / "ws", alive={4242})
    _write_reg(sb.host_workspace, {"web": _row("web", token="w" * 32, dead_since=time.time() - 601)})
    sup = S.get_service_supervisor(sb)
    assert sup.live_count() == 1
    assert "dead_since" not in _reg(sb.host_workspace)["web"]


def test_a_launching_row_is_valid_and_its_reading_never_lands_on_the_finished_row(tmp_path):
    """The service's first act may be a token probe while its row is still provisional (pid None). It is valid;
    and a provisional "dead" reading must not land on the row the launch then saves (same token, real pid)."""
    sb = SB(tmp_path / "ws", alive={5})
    provisional = _row("web", pid=None, token="p" * 32, dead_since=time.time() - 3600)
    _write_reg(sb.host_workspace, {"web": provisional})
    sup = ServiceSupervisor(sb)
    assert valid_service_token(sb, "p" * 32) is True
    _write_reg(sb.host_workspace, {"web": _row("web", pid=5, token="p" * 32)})   # the launch finished
    sup._note_states({"web": (provisional, False)})               # a late write of the provisional reading
    assert "dead_since" not in _reg(sb.host_workspace)["web"]
    assert valid_service_token(sb, "p" * 32) is True


def test_the_token_check_does_no_container_work(tmp_path):
    """r1 M-B: it runs on the event loop — no exec, no ensure_running, nothing for a dead or unknown row."""
    sb = SB(tmp_path / "ws", container=False, alive={4242})
    ens = []
    sb.ensure_running = lambda: ens.append(1)
    _write_reg(sb.host_workspace, {"web": _row("web", token="w" * 32),
                                   "old": _row("old", gen=OLD_GEN, token="o" * 32)})
    assert valid_service_token(sb, "w" * 32) is True
    assert valid_service_token(sb, "o" * 32) is True                # no death recorded yet
    assert ens == [] and sb.calls == []


def test_the_token_check_never_waits_for_the_supervisor_lock(tmp_path):
    """r1 M-B: start() holds the lock across a whole launch; the auth dependency must not block the loop."""
    import asyncio
    import threading
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {"web": _row("web", pid=None, token="w" * 32)})
    sup = S.get_service_supervisor(sb)
    held, release = threading.Event(), threading.Event()

    def hold():
        with sup._lock:
            held.set()
            release.wait(5)
    threading.Thread(target=hold, daemon=True).start()
    held.wait()
    try:
        async def main():
            t0 = time.monotonic()
            ok = valid_service_token(sb, "w" * 32)
            return ok, time.monotonic() - t0
        ok, dt = asyncio.run(main())
    finally:
        release.set()
    assert ok is True and dt < 0.5


def test_shutdown_keeps_the_container_for_live_services_only(tmp_path):
    from ghost_agent.main import _sandbox_has_live_work
    sb = SB(tmp_path / "ws", alive={5})
    _write_reg(sb.host_workspace, {"a": _row("a", gen=OLD_GEN), "b": _row("b", pid=9)})
    assert _sandbox_has_live_work(sb) == (False, "")
    reg = _reg(sb.host_workspace)
    reg["c"] = _row("c", pid=5)
    _write_reg(sb.host_workspace, reg)
    keep, why = _sandbox_has_live_work(sb)
    assert keep is True and "1 live service" in why


def test_shutdown_counts_an_unanswered_service_as_live(tmp_path):
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {"a": _row("a")})
    sup = S.get_service_supervisor(sb)
    with patch.object(sup, "_pid_state", lambda pid: None):
        assert S.sandbox_has_live_work(sb)[0] is True


def test_maintenance_never_creates_a_container_to_age_rows(tmp_path):
    sb = SB(tmp_path / "ws", container=False)
    made = []
    sb.ensure_running = lambda: made.append(1) or setattr(sb, "container", Ctr())
    _write_reg(sb.host_workspace, {"a": _row("a", gen=OLD_GEN, started=time.time() - 30 * 86400)})
    assert S.age_dead_services(sb) == [] and made == []
    assert set(_reg(sb.host_workspace)) == {"a"}


def _agent(sb, rss=2000):
    from ghost_agent.core.agent import GhostAgent
    ag = GhostAgent.__new__(GhostAgent)
    ag.context = SimpleNamespace(
        llm_client=SimpleNamespace(foreground_requests=0, foreground_tasks=0), sandbox_manager=sb)
    ag._current_rss_mb = lambda: rss
    return ag


@pytest.mark.parametrize("live", [True, False])
def test_memory_watchdog_restart_follows_the_shutdown_rule(tmp_path, live):
    sb = SB(tmp_path / "ws", alive={5} if live else ())
    _write_reg(sb.host_workspace, {"a": _row("a", pid=5)})
    closed = []
    sb.close = lambda remove=True: closed.append(remove)
    with patch.dict("os.environ", {"GHOST_MAX_RSS_MB": "1500"}), \
            patch("os.execv") as execv, patch("sys.stdout.flush"), patch("sys.stderr.flush"):
        _agent(sb)._rss_watchdog_check()
        execv.assert_called_once()
    assert closed == ([] if live else [False])


def test_store_maintenance_runs_the_ageing(tmp_path, monkeypatch):
    from ghost_agent.core import dream as D
    seen = []
    monkeypatch.setattr(S, "age_dead_services", lambda sm, *a: seen.append(sm) or [{"key": "x"}])
    ctx = SimpleNamespace(memory_system=None, sandbox_manager="SBX")
    note = __import__("asyncio").run(D.Dreamer(ctx)._store_maintenance("m"))
    assert seen == ["SBX"] and "1 dead service row(s) removed" in note


def test_boot_line_counts_unknown_apart_from_dead(tmp_path):
    sb = SB(tmp_path / "ws", alive={5})
    _write_reg(sb.host_workspace, {"a": _row("a", pid=5), "b": _row("b", pid=9)})
    sup = ServiceSupervisor(sb)
    assert sup.entry_states() == {"a": True, "b": False}
    r = sup.reconcile()
    assert (r["alive"], r["dead"], r["unknown"]) == (["a"], ["b"], [])
    with patch.object(sup, "_pid_state", lambda pid: None):
        line = sup.reconcile_summary()
    assert line.startswith("Services: 0 running, 0 dead, 2 unanswered")


# =============================================================== r1 M-A: a refusal is never a death

def _refusing(sb, text):
    def ex(cmd, timeout=600, **kw):
        sb.calls.append(cmd)
        return (text, 1)
    sb.execute = ex


@pytest.mark.parametrize("text", ["EGRESS", "[SANDBOX INFRA ERROR — not your code] daemon wedged",
                                  "SYSTEM ERROR: sandbox commands would run as 101:101, refused",
                                  "some text a future refusal prints"])
def test_a_refused_probe_reads_unknown_everywhere(tmp_path, text):
    from ghost_agent.sandbox.egress_gate import EGRESS_UNAVAILABLE_MSG
    text = EGRESS_UNAVAILABLE_MSG if text == "EGRESS" else text
    sb = SB(tmp_path / "ws", alive={4242})
    _refusing(sb, text)
    _write_reg(sb.host_workspace, {"web": _row("web", token="w" * 32, started=time.time() - 30 * 86400)})
    sup = S.get_service_supervisor(sb)
    assert sup.entry_states() == {"web": None}
    assert S.sandbox_has_live_work(sb)[0] is True                   # shutdown / watchdog keep the container
    assert sup.age_dead_entries() == [] and sup.forget("web") is False
    assert "dead_since" not in _reg(sb.host_workspace)["web"]
    assert valid_service_token(sb, "w" * 32) is True
    jid = "job-" + "6" * 8
    _write_jobs(sb, {jid: _job(jid, gen=NEW_GEN)})
    assert _jobs_sup(sb).reap() == [] and _jobs(sb)[jid]["state"] == "running"


def test_a_silent_failed_probe_is_still_a_death():
    from ghost_agent.sandbox import registry_guard as RG
    assert RG.probe_inconclusive("", 1) is False
    assert RG.probe_inconclusive("[SYSTEM ERROR]: Process failed (Exit 1) with no output.", 1) is False
    for code in (124, 126, 127, 128, 137, 143):
        assert RG.probe_inconclusive("", code) is True


def test_a_kill_the_sandbox_refused_is_not_a_stop():
    from ghost_agent.sandbox import registry_guard as RG
    from ghost_agent.sandbox.egress_gate import EGRESS_UNAVAILABLE_MSG
    assert RG.kill_tree(lambda c, timeout=30: (EGRESS_UNAVAILABLE_MSG, 1), 4242) is False
    # the container died under the kill: exit 137 + the infra marker, no verdict printed — not a stop
    died = "[SANDBOX INFRA ERROR] the sandbox container stopped or restarted while this command ran\n"
    assert RG.kill_tree(lambda c, timeout=30: (died, 137), 4242) is False


def _execute_path_texts(docker_tree: ast.AST, gate_tree: ast.AST) -> list:
    """Every text the sandbox's execute path can hand back instead of (or as) a command's output:
    string returns of `_execute_impl`, strings assigned to `output` there and in `_settle_readiness_after_exec`,
    and every refusal text of the egress gate. f-string holes become "X"."""
    def text(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return "".join(v.value if isinstance(v, ast.Constant) else "1" for v in node.values)
        if isinstance(node, ast.BinOp):
            return text(node.left)
        return None
    out = []
    for fn in ast.walk(docker_tree):
        if not (isinstance(fn, ast.FunctionDef) and fn.name in ("_execute_impl", "_settle_readiness_after_exec")):
            continue
        for n in ast.walk(fn):
            if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple):
                first = n.value.elts[0]
                if isinstance(first, ast.Name) and first.id == "output":
                    continue
                if isinstance(first, ast.Call) and getattr(first.func, "id", "") == "SandboxFault":
                    first = first.args[0]                            # §5AZ: the text, typed as the sandbox's fault
                if isinstance(first, ast.Call) and getattr(first.func, "id", "") == "_refusal_text":
                    continue                                         # the gate's texts, collected below
                out.append(text(first))
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "output" for t in n.targets):
                t = text(n.value)
                if t:
                    out.append(t)
    for n in ast.walk(gate_tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("[SANDBOX"):
            out.append(n.value)
    return out


#: the texts that are a command's OWN (silent) answer, not a refusal
_RAN_SILENT = ("[SYSTEM ERROR]: Process failed (Exit 1) with no output.",)
#: texts only a PROMOTED job's first answer carries — a probe is never promotable
_PROMOTED_ONLY = ("(no output yet)",)


def _unclassified(texts) -> list:
    from ghost_agent.sandbox import registry_guard as RG
    bad = []
    for t in texts:
        if t is None:
            bad.append("<unresolvable return>")
        elif t in _PROMOTED_ONLY:
            continue
        elif t in _RAN_SILENT or t == "":
            if RG.probe_inconclusive(t, 1):
                bad.append(t)
        elif not (RG.probe_inconclusive(t, 1) and RG.sandbox_refused(t)):
            bad.append(t)
    return bad


def _tree(fname: str) -> ast.AST:
    """The PARSED module (an AST enumeration, never a text pin)."""
    return ast.parse((SRC / fname).read_text())


def test_every_refusal_text_of_the_execute_path_is_classified():
    texts = _execute_path_texts(_tree("docker.py"), _tree("egress_gate.py"))
    assert len(texts) >= 5 and any("EGRESS" in t for t in texts if t)
    assert _unclassified(texts) == [], _unclassified(texts)


def test_the_refusal_enumeration_fires_on_a_new_marker():
    docker = _tree("docker.py")
    impl = next(n for n in ast.walk(docker) if isinstance(n, ast.FunctionDef) and n.name == "_execute_impl")
    impl.body.extend(ast.parse('if False:\n    return "[SANDBOX QUOTA EXCEEDED] no room", 1, None').body)
    assert _unclassified(_execute_path_texts(docker, _tree("egress_gate.py"))) == [
        "[SANDBOX QUOTA EXCEEDED] no room"]


# =============================================================== r1 m-3 / m-4 / shutdown bound

def test_stop_with_an_unreadable_identity_says_unknown_and_keeps_the_row(tmp_path):
    sb = SB(tmp_path / "ws", container=False, alive={4242}, listening=True)

    def broken():
        raise RuntimeError("docker daemon not answering")
    sb.ensure_running = broken
    _write_reg(sb.host_workspace, {"web": _row("web", token="w" * 32)})
    sup = ServiceSupervisor(sb)
    out = sup.stop("web")
    assert "UNKNOWN" in str(out) and "already dead" not in str(out)
    assert set(_reg(sb.host_workspace)) == {"web"} and sb.signals() == []
    out = sup.restart("web")
    assert str(out).startswith("Error: cannot restart") and not any("nohup" in c for c in sb.calls)
    out = sup.stop_all(all_projects=True)
    assert "UNKNOWN" in str(out) and set(_reg(sb.host_workspace)) == {"web"}


def test_ageing_never_wakes_a_stopped_container(tmp_path):
    sb = SB(tmp_path / "ws")
    sb.container.status = "exited"
    _write_reg(sb.host_workspace, {"a": _row("a", gen=OLD_GEN, started=time.time() - 30 * 86400)})
    assert S.age_dead_services(sb) == [] and sb.calls == []
    assert S.get_service_supervisor(sb).record_liveness() == {} and sb.calls == []


def test_the_shutdown_reading_is_bounded(tmp_path, monkeypatch):
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {f"s{i}": _row(f"s{i}", pid=4300 + i, port=8100 + i) for i in range(6)})
    sup = S.get_service_supervisor(sb)

    import threading

    def slow(pid):
        threading.Event().wait(0.2)
        return False
    monkeypatch.setattr(sup, "_pid_state", slow)
    t0 = time.monotonic()
    n = sup.live_count(budget_s=0.3)
    assert time.monotonic() - t0 < 1.0 and n >= 3                  # rows not read in time count as live


def test_forget_with_a_token_refuses_another_rows(tmp_path):
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {"web": _row("web", gen=OLD_GEN, token="w" * 32)})
    sup = ServiceSupervisor(sb)
    assert sup.forget("web", token="z" * 32) is False
    assert sup.forget("web", token="w" * 32) is True


# =============================================================== M5: a dead row holds no lease

def test_a_dead_rows_port_is_granted_to_a_new_start(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_SANDBOX_SERVICE_PORTS", "8100-8102")
    sb = SB(tmp_path / "ws", alive={12345})
    _write_reg(sb.host_workspace, {"old": _row("old", gen=OLD_GEN, port=8100)})
    sup = ServiceSupervisor(sb)
    port, notes = sup._allocate_port(sup._load(), None, "fresh")
    assert port == 8100, notes                       # not "deferred" behind the dead row
    assert not any("reserved" in n for n in notes)
    assert "8100: free (last used by dead 'old')" in sup._port_map_text()


def test_no_two_live_rows_share_a_port_when_dead_rows_fill_the_range(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_SANDBOX_SERVICE_PORTS", "8100-8102")
    sb = SB(tmp_path / "ws", alive=set(range(500, 600)))
    _write_reg(sb.host_workspace, {f"d{i}": _row(f"d{i}", gen=OLD_GEN, port=p)
                                   for i, p in enumerate([8100, 8101, 8101, 8102])})
    sup = ServiceSupervisor(sb)
    granted = []
    for i in range(3):
        reg = sup._load()
        port, _ = sup._allocate_port(reg, None, f"n{i}")
        reg[f"n{i}"] = _row(f"n{i}", pid=500 + i, port=port)
        sup._save(reg)
        granted.append(port)
    assert sorted(granted) == [8100, 8101, 8102]
    assert sup._allocate_port(sup._load(), None, "n9")[0] is None      # the range is full of LIVE rows only


# =============================================================== M3: identity read after the container exists

def test_stamped_pid_from_an_old_container_is_dead_when_the_probe_creates_the_container(tmp_path):
    sb = SB(tmp_path / "ws", container=False, create_on_exec=True, alive={57})
    sup = ServiceSupervisor(sb)
    entry = {"pid": 57, "container_id": OLD_GEN}
    assert sup._entry_state(entry) is False
    assert not any("kill -0" in c for c in sb.calls)            # never a bare-pid probe for a stamped row


def test_ensure_running_is_used_before_the_identity_is_read(tmp_path):
    sb = SB(tmp_path / "ws", container=False, alive={57})
    sb.ensure_running = lambda: setattr(sb, "container", Ctr())
    assert ServiceSupervisor(sb)._entry_state({"pid": 57, "container_id": OLD_GEN}) is False


def test_identity_unreadable_is_unknown_and_nothing_is_signalled(tmp_path):
    sb = SB(tmp_path / "ws", container=False, alive={57}, listening=True)
    _write_reg(sb.host_workspace, {"web": _row("web", pid=57, port=8100)})
    sup = ServiceSupervisor(sb)
    assert sup._entry_state(_reg(sb.host_workspace)["web"]) is None
    out = sup.stop("web")
    assert sb.signals() == []
    assert not any("ss -H" in c for c in sb.calls)               # no port-holder reclaim either
    assert "web" in str(out)


def test_container_recreated_during_the_pid_probe_reads_dead(tmp_path):
    sb = SB(tmp_path / "ws", alive={57})
    orig = sb.execute

    def ex(cmd, timeout=600, **kw):
        out = orig(cmd, timeout, **kw)
        if "kill -0" in cmd:
            sb.container = Ctr("newer", "2026-12-09T11:00:00Z")
        return out
    sb.execute = ex
    assert ServiceSupervisor(sb)._entry_state({"pid": 57, "container_id": NEW_GEN}) is False


def test_stop_of_a_row_from_an_old_container_signals_nothing(tmp_path):
    sb = SB(tmp_path / "ws", container=False, create_on_exec=True, alive={57}, listening=True)
    _write_reg(sb.host_workspace, {"web": _row("web", pid=57, gen=OLD_GEN, port=8100)})
    out = ServiceSupervisor(sb).stop("web")
    assert sb.signals() == [] and "already dead" in str(out)


def _jobs_sup(sb):
    sup = J.SandboxJobSupervisor(sb)
    (sb.host_workspace / ".jobs").mkdir(parents=True, exist_ok=True)
    return sup


def _job(jid, *, gen=OLD_GEN, pid=4242, deadline=None, **kw):
    r = {"id": jid, "state": "running", "pid": pid, "command": "pytest -x",
         "started_at": time.time() - 60, "promoted_at": time.time() - 30,
         "deadline_at": time.time() + 3000 if deadline is None else deadline,
         "container_id": gen, "workdir": "/workspace"}
    r.update(kw)
    return r


def _write_jobs(sb, rows):
    (sb.host_workspace / ".jobs").mkdir(parents=True, exist_ok=True)
    (sb.host_workspace / ".jobs" / "registry.json").write_text(json.dumps(rows))


def _jobs(sb):
    return json.loads((sb.host_workspace / ".jobs" / "registry.json").read_text())


def test_jobs_expired_row_from_old_container_is_lost_and_never_signalled(tmp_path):
    sb = SB(tmp_path / "ws", container=False, create_on_exec=True, alive={4242})
    jid = "job-" + "a" * 8
    _write_jobs(sb, {jid: _job(jid, deadline=1)})
    changed = _jobs_sup(sb).reap()
    assert [e["state"] for e in changed] == ["lost"]
    assert sb.signals() == [] and not any("kill -0" in c for c in sb.calls)


def test_jobs_unknown_identity_neither_lands_nor_signals(tmp_path):
    sb = SB(tmp_path / "ws", container=False, alive={4242})
    jid = "job-" + "b" * 8
    _write_jobs(sb, {jid: _job(jid, gen=NEW_GEN, deadline=1)})
    sup = _jobs_sup(sb)
    assert sup._generation_verdict(_jobs(sb)[jid]) is None        # unknown, never "same container"
    assert sup.reap() == []
    ok, msg = sup.cancel(jid)
    assert ok is False and "nothing was signalled" in msg
    assert sb.signals() == [] and _jobs(sb)[jid]["state"] == "running"


def _flip_during_probe(sb):
    orig = sb.execute

    def ex(cmd, timeout=600, **kw):
        out = orig(cmd, timeout, **kw)
        if "kill -0" in cmd:
            sb.container = Ctr("newer", "2026-12-09T11:00:00Z")
        return out
    sb.execute = ex


def test_jobs_container_recreated_during_the_probe_is_lost_never_signalled(tmp_path):
    sb = SB(tmp_path / "ws", alive={4242})
    _flip_during_probe(sb)
    jid = "job-" + "9" * 8
    _write_jobs(sb, {jid: _job(jid, gen=NEW_GEN, deadline=1)})
    sup = _jobs_sup(sb)
    assert sup._stamped_state(_jobs(sb)[jid]) == (False, False)
    sb.container = Ctr()
    changed, seen = _hooked(sup.reap)
    assert [e["state"] for e in changed] == ["lost"] and len(seen) == 1
    assert sb.signals() == []


def test_jobs_cancel_of_old_container_row_never_signals(tmp_path):
    sb = SB(tmp_path / "ws", container=False, create_on_exec=True, alive={4242})
    jid = "job-" + "c" * 8
    _write_jobs(sb, {jid: _job(jid)})
    ok, msg = _jobs_sup(sb).cancel(jid)
    assert ok is False and "Marked lost" in msg and sb.signals() == []


# --------------------------------------------------------------- M3 enumeration

#: raw pid primitives — a call to one of these probes or signals a pid number
_PID_SINKS = {"_pid_state", "_pid_alive", "pid_state", "kill_tree", "_kill_pgroup", "_probe", "_kill_port_holder",
              "_row_pid_state"}
#: the stamp checks themselves
_GATES = {"_entry_verdict", "_stamped_state", "_generation_verdict"}
#: the primitives' own bodies
_PRIMITIVES = {"_pid_state", "_pid_alive", "_kill_pgroup", "_probe", "_row_pid_state"}
#: functions whose pid is one THEY just launched (never a registry row's), or an `ss` holder checked for ownership
_FRESH = {
    ("services.py", "_start_impl"): "the pid its own launch just reported",
    ("services.py", "_kill_port_holder"): "the ss holder, checked against the owner's process tree; reached only "
                                           "from _kill_service after the stamp check",
    ("jobs.py", "_supervise"): "the pid of the command it is running in this call",
    ("jobs.py", "run"): "the pid of the command it launched in this call",
    ("jobs.py", "start_detached"): "the pid of the command it launched in this call",
    ("jobs.py", "_kill_and_return"): "called from _supervise with the pid it runs",
}


def _row_derived(node) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and n.value == "pid":
            return True
        if isinstance(n, ast.Name) and n.id in ("entry", "e", "e2", "row"):
            return True
    return False


def enumerate_pid_sites(fname: str, tree: ast.AST) -> list:
    """Every pid probe/signal call site → (function, sink, line, verdict); verdict None = OK."""
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        gate_lines = [n.lineno for n in calls
                      if (getattr(n.func, "attr", None) or getattr(n.func, "id", None)) in _GATES]
        for n in calls:
            sink = getattr(n.func, "attr", None) or getattr(n.func, "id", None)
            if sink not in _PID_SINKS:
                continue
            if fn.name in _PRIMITIVES or fn.name in _GATES:
                why = None
            elif (fname, fn.name) in _FRESH:
                why = ("a FRESH-pid function passes a registry row's pid"
                       if any(_row_derived(a) for a in n.args) else None)
            elif any(g < n.lineno for g in gate_lines):
                why = None
            else:
                why = "pid probed/signalled without the stamp check first"
            out.append((fn.name, sink, n.lineno, why))
    return out


@pytest.mark.parametrize("fname", ["services.py", "jobs.py"])
def test_every_pid_check_and_signal_goes_through_the_stamp_check(fname):
    sites = enumerate_pid_sites(fname, _tree(fname))
    assert len(sites) >= 8
    bad = [s for s in sites if s[3]]
    assert bad == [], bad
    # every gated function really calls the gate (not merely named in the allowlist)
    gated = {s[0] for s in sites} - _PRIMITIVES - _GATES - {f for (m, f) in _FRESH if m == fname}
    assert gated, sites


def test_the_pid_enumeration_fires_on_a_bare_pid_check():
    tree = _tree("services.py")
    tree.body.extend(ast.parse(
        "class _Planted:\n"
        "    def sneaky(self, entry):\n"
        "        return self._pid_state(entry.get('pid'))\n"
        "    def _start_impl(self, entry):\n"
        "        self._kill_pgroup(entry['pid'])\n").body)
    bad = [s for s in enumerate_pid_sites("services.py", tree) if s[3]]
    assert [(b[0], b[1]) for b in bad] == [("sneaky", "_pid_state"), ("_start_impl", "_kill_pgroup")]


# =============================================================== M4: one landing function, hook fired once

def _terminal_writes(tree: ast.AST) -> list:
    """(function, line, what) for every job-state write that is not RUNNING, and every _fire_finish call."""
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if (isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant)
                            and t.slice.value == "state"
                            and not (isinstance(n.value, ast.Name) and n.value.id == "STATE_RUNNING")):
                        out.append((fn.name, n.lineno, "state write"))
            if isinstance(n, ast.Dict):
                for k, v in zip(n.keys, n.values):
                    if (isinstance(k, ast.Constant) and k.value == "state"
                            and not (isinstance(v, ast.Name) and v.id == "STATE_RUNNING")
                            and not (isinstance(v, ast.Constant) and v.value == "running")):
                        out.append((fn.name, n.lineno, "state literal"))
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_fire_finish":
                out.append((fn.name, n.lineno, "_fire_finish"))
    return out


def test_every_terminal_job_state_write_is_in_land():
    sites = _terminal_writes(_tree("jobs.py"))
    assert {s[2] for s in sites} == {"state write", "state literal", "_fire_finish"}   # literal: the host's own record (§5AZ)
    assert {s[0] for s in sites} == {"_land"}, sites


def test_the_terminal_enumeration_fires_on_a_bypass():
    tree = _tree("jobs.py")
    tree.body.extend(ast.parse("def _bypass(entry):\n    entry['state'] = STATE_LOST\n    return {'state': STATE_DONE}\n").body)
    assert {s[0] for s in _terminal_writes(tree)} == {"_land", "_bypass"}


def _hooked(sup_fn):
    seen = []
    J._FINISH_HOOKS.append(seen.append)
    try:
        res = sup_fn()
    finally:
        J._FINISH_HOOKS.remove(seen.append)
    return res, seen


def _sentinel(sb, sup, jid, rc=0):
    sup._nonces[jid] = "n" * 16
    (sb.host_workspace / ".jobs" / f"{jid}.exit").write_text(f"{'n' * 16} {rc}")


@pytest.mark.parametrize("case", ["done", "lost_recreate", "log_cap", "deadline", "pid_gone", "late_sentinel"])
def test_each_reap_landing_fires_the_finish_hook_exactly_once(tmp_path, monkeypatch, case):
    sb = SB(tmp_path / "ws", alive={4242} if case in ("log_cap", "deadline") else ())
    jid = "job-" + "d" * 8
    gen = OLD_GEN if case == "lost_recreate" else NEW_GEN
    _write_jobs(sb, {jid: _job(jid, gen=gen, deadline=1 if case == "deadline" else None)})
    sup = _jobs_sup(sb)
    if case == "done":
        _sentinel(sb, sup, jid, 3)
    if case == "log_cap":
        monkeypatch.setattr(J, "job_max_log_bytes", lambda: 10)
        monkeypatch.setattr(sup, "_log_size", lambda j: 100)
    if case == "late_sentinel":
        calls = {"n": 0}
        real = sup._read_exit

        def late(j):
            calls["n"] += 1
            return 7 if calls["n"] > 1 else real(j)
        monkeypatch.setattr(sup, "_read_exit", late)
    changed, seen = _hooked(sup.reap)
    want = {"done": "done", "lost_recreate": "lost", "log_cap": "expired", "deadline": "expired",
            "pid_gone": "lost", "late_sentinel": "done"}[case]
    assert [e["state"] for e in changed] == [want]
    assert [e["state"] for e in seen] == [want] and seen[0]["id"] == jid
    row = _jobs(sb)[jid]
    assert row["state"] == want and row["reported_at"] is None and row["woken_at"] is None
    _again, seen2 = _hooked(sup.reap)
    assert _again == [] and seen2 == []


@pytest.mark.parametrize("case", ["cancelled", "lost_recreate"])
def test_each_cancel_landing_fires_the_finish_hook_exactly_once(tmp_path, case):
    sb = SB(tmp_path / "ws", alive={4242})
    jid = "job-" + "e" * 8
    _write_jobs(sb, {jid: _job(jid, gen=OLD_GEN if case == "lost_recreate" else NEW_GEN)})
    sup = _jobs_sup(sb)
    if case == "cancelled":
        sup._probe = lambda pid: (False, None)
    (ok, _msg), seen = _hooked(lambda: sup.cancel(jid))
    want = "cancelled" if case == "cancelled" else "lost"
    assert ok is (case == "cancelled")
    assert [e["state"] for e in seen] == [want]
    assert _jobs(sb)[jid]["state"] == want
    (_ok2, _m2), seen2 = _hooked(lambda: sup.cancel(jid))
    assert seen2 == []


def test_land_refuses_a_row_that_already_landed(tmp_path):
    sb = SB(tmp_path / "ws")
    sup = _jobs_sup(sb)
    e = _job("job-" + "f" * 8, state="done")
    _r, seen = _hooked(lambda: sup._land(e["id"], e, {e["id"]: e}, J.STATE_LOST))
    assert _r is False and seen == [] and e["state"] == "done"
    with pytest.raises(ValueError):
        r2 = {**e, "state": "running"}
        sup._land(e["id"], r2, {e["id"]: r2}, J.STATE_RUNNING)


def test_a_landing_whose_save_fails_fires_nothing_then_fires_once(tmp_path, monkeypatch):
    """r1: the landing is on disk BEFORE the hook fires — a failed save fires nothing and leaves the row running;
    the next sweep lands it and fires once."""
    sb = SB(tmp_path / "ws")
    jid = "job-" + "7" * 8
    _write_jobs(sb, {jid: _job(jid, gen=OLD_GEN)})
    sup = _jobs_sup(sb)
    real = sup._save

    def boom(reg):
        raise OSError("disk full")
    monkeypatch.setattr(sup, "_save", boom)
    with pytest.raises(OSError):
        _hooked(sup.reap)
    assert _jobs(sb)[jid]["state"] == "running"
    seen_all = []
    J._FINISH_HOOKS.append(seen_all.append)
    try:
        with pytest.raises(OSError):
            sup.reap()
        assert seen_all == []
        monkeypatch.setattr(sup, "_save", real)
        sup.reap()
        sup.reap()
    finally:
        J._FINISH_HOOKS.remove(seen_all.append)
    assert [e["state"] for e in seen_all] == ["lost"]
    assert _jobs(sb)[jid]["state"] == "lost"
    # the row handed to _land is put back as it was: a retry on the same row lands it, once
    row = _job("job-" + "8" * 8, gen=OLD_GEN)
    monkeypatch.setattr(sup, "_save", boom)
    with pytest.raises(OSError):
        sup._land(row["id"], row, {row["id"]: row}, J.STATE_LOST)
    assert row["state"] == "running" and "finished_at" not in row
    monkeypatch.setattr(sup, "_save", real)
    J._FINISH_HOOKS.append(seen_all.append)
    try:
        assert sup._land(row["id"], row, {row["id"]: row}, J.STATE_LOST) is True
    finally:
        J._FINISH_HOOKS.remove(seen_all.append)
    assert [e["state"] for e in seen_all] == ["lost", "lost"]


# =============================================================== minor: port rewrite only on port tokens

@pytest.mark.parametrize("cmd,want", [
    ("python3 -m http.server 8101 --directory build-8101", "python3 -m http.server 8102 --directory build-8101"),
    ("python3 -m http.server --directory build-8101 8101", "python3 -m http.server --directory build-8101 8102"),
    ("python3 -m http.server -b 127.0.0.1 8101", "python3 -m http.server -b 127.0.0.1 8102"),
    ("uvicorn app:app --port 8101", "uvicorn app:app --port 8102"),
    ("uvicorn app:app --port=8101 --root-path /v8101", "uvicorn app:app --port=8102 --root-path /v8101"),
    ("flask run -p 8101", "flask run -p 8102"),
    ("PORT=8101 node s.js data-8101.json", "PORT=8102 node s.js data-8101.json"),
    ("php -S 0.0.0.0:8101 -t out8101", "php -S 0.0.0.0:8102 -t out8101"),
    ("node s.js localhost:8101", "node s.js localhost:8102"),
    ("python3 app.py 81011", "python3 app.py 81011"),
    ("cp a-8101 b && python3 -m http.server 8101", "cp a-8101 b && python3 -m http.server 8102"),
    # r1 M-C: the reviewer's misses
    ("python app.py 8101", "python app.py 8102"),
    ("node server.js 8101", "node server.js 8102"),
    ("hypercorn app:app --bind :8101", "hypercorn app:app --bind :8102"),
    ("streamlit run app.py --server.port 8101", "streamlit run app.py --server.port 8102"),
    ("java -Dserver.port=8101 -jar app.jar", "java -Dserver.port=8102 -jar app.jar"),
    ("APP_PORT=8101 node server.js", "APP_PORT=8102 node server.js"),
    ("python3 -m http.server --directory 'my site' 8101", "python3 -m http.server --directory 'my site' 8102"),
    ("uvicorn app:app --port= 8101", "uvicorn app:app --port= 8102"),
    ("npx serve -l 8101", "npx serve -l 8102"),
    ("jekyll serve -P 8101", "jekyll serve -P 8102"),
    # never digits inside a word; quotes and trailing punctuation kept
    ("node s.js v8101x --out=build-8101", "node s.js v8101x --out=build-8101"),
    ("echo 'a 8101 b'", "echo 'a 8101 b'"),
    ("uvicorn a:b --port=\"8101\"", "uvicorn a:b --port=\"8102\""),
    ("(python3 -m http.server 8101); echo up", "(python3 -m http.server 8102); echo up"),
    ("python app.py '8101'", "python app.py '8102'"),
])
def test_port_rewrite_touches_port_tokens_only(cmd, want):
    assert S.substitute_command_port(cmd, 8101, 8102) == want


def test_a_moved_port_the_command_does_not_name_is_not_reported_rewritten(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_SANDBOX_SERVICE_PORTS", "8101-8102")
    sb = SB(tmp_path / "ws", alive={4242, 77}, listening=True)

    def ex(cmd, timeout=600, **kw):
        sb.calls.append(cmd)
        if "nohup" in cmd:
            return ("4242\n", 0)
        m = re.search(r"kill -0 (\d+)", cmd)
        if m:
            return ("", 0 if int(m.group(1)) in sb.alive else 1)
        return ("", 0)
    sb.execute = ex
    _write_reg(sb.host_workspace, {"other": _row("other", pid=77, port=8101)})
    out = ServiceSupervisor(sb).start("site", "node serve.js --dir out-8101", port=8101)
    assert "rewrote" not in str(out)
    assert _reg(sb.host_workspace)["site"]["command"] == "node serve.js --dir out-8101"


def test_the_rewrite_never_backtracks():
    t0 = time.monotonic()
    S.substitute_command_port("python3 -m http.server " + "-d -d " * 3000 + "--x", 8100, 8101)
    assert time.monotonic() - t0 < 0.5


def test_a_moved_port_named_only_inside_a_word_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_SANDBOX_SERVICE_PORTS", "8101-8102")
    sb = SB(tmp_path / "ws", alive={4242, 77}, listening=True)

    def ex(cmd, timeout=600, **kw):
        sb.calls.append(cmd)
        if "nohup" in cmd:
            return ("4242\n", 0)
        m = re.search(r"kill -0 (\d+)", cmd)
        if m:
            return ("", 0 if int(m.group(1)) in sb.alive else 1)
        return ("", 0)
    sb.execute = ex
    _write_reg(sb.host_workspace, {"other": _row("other", pid=77, port=8101)})
    out = ServiceSupervisor(sb).start("site", "node serve.js --dir=out-8101", port=8101)
    assert "still contains 8101 in `--dir=out-8101` — left as written" in str(out)


def test_start_on_a_moved_port_keeps_the_directory_name(tmp_path, monkeypatch):
    """The reviewer's case end to end: the asked port is held by a LIVE row, the start moves to the next one and
    the `build-8101` directory survives."""
    monkeypatch.setenv("GHOST_SANDBOX_SERVICE_PORTS", "8101-8102")
    sb = SB(tmp_path / "ws", alive={4242, 77}, listening=True)

    def ex(cmd, timeout=600, **kw):
        sb.calls.append(cmd)
        if "nohup" in cmd:
            return ("4242\n", 0)
        m = re.search(r"kill -0 (\d+)", cmd)
        if m:
            return ("", 0 if int(m.group(1)) in sb.alive else 1)
        return ("", 0)
    sb.execute = ex
    _write_reg(sb.host_workspace, {"other": _row("other", pid=77, port=8101)})
    out = ServiceSupervisor(sb).start("site", "python3 -m http.server 8101 --directory build-8101")
    assert "8102" in str(out)
    assert _reg(sb.host_workspace)["site"]["command"].endswith("http.server 8102 --directory build-8101")


# =============================================================== round 2

def test_a_failed_landing_write_keeps_the_jobs_nonce_and_its_exit_code(tmp_path, monkeypatch):
    """r2 M-1: the REGISTRY WRITE fails (not `_save` patched whole) — the rollback must not have dropped the
    running job's nonce, or the next sweep refuses its genuine exit file and an exit-0 job lands LOST."""
    import ghost_agent.utils.host_paths as HP
    sb = SB(tmp_path / "ws", alive=())
    jid = "job-" + "f" * 8
    _write_jobs(sb, {jid: _job(jid, gen=NEW_GEN)})
    sup = _jobs_sup(sb)
    _sentinel(sb, sup, jid, rc=0)
    real_w = HP.write_text_atomic_under
    fail = {"on": True}

    def flaky(root, path, text):
        if fail["on"] and path.name == "registry.json" and ".jobs" in str(path):
            raise OSError("ENOSPC")
        return real_w(root, path, text)
    monkeypatch.setattr(HP, "write_text_atomic_under", flaky)
    with pytest.raises(OSError):
        sup.reap()
    assert _jobs(sb)[jid]["state"] == "running" and jid in sup._nonces
    fail["on"] = False
    sup._nonces["job-" + "e" * 8] = "x" * 16                       # no row: dropped once a write lands
    _r, seen = _hooked(sup.reap)
    st = _jobs(sb)[jid]
    assert (st["state"], st.get("exit_code")) == ("done", 0)
    assert "job-" + "e" * 8 not in sup._nonces
    assert [e["state"] for e in seen] == ["done"]


def test_the_shutdown_count_never_resumes_or_creates_the_container(tmp_path):
    """r2 M-2: container None or not running → rows unknown → kept; ensure_running never called, nothing run."""
    sb = SB(tmp_path / "ws", container=False)
    made = []
    sb.ensure_running = lambda: made.append(1) or setattr(sb, "container", Ctr(cid="fresh"))
    _write_reg(sb.host_workspace, {"a": _row("a", gen=OLD_GEN), "b": _row("b", pid=9, port=8101)})
    keep, _why = S.sandbox_has_live_work(sb)
    assert made == [] and sb.calls == [] and keep is True
    sb2 = SB(tmp_path / "ws2")
    sb2.container.status = "exited"
    sb2.ensure_running = lambda: made.append(2)
    _write_reg(sb2.host_workspace, {"a": _row("a")})
    assert S.sandbox_has_live_work(sb2)[0] is True and made == [] and sb2.calls == []


def test_one_slow_probe_cannot_outlast_the_shutdown_budget(tmp_path, monkeypatch):
    """r2 M-2: the budget is a HARD bound — a probe that hangs is not waited for."""
    import threading
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {"a": _row("a")})
    sup = S.get_service_supervisor(sb)
    monkeypatch.setattr(sup, "_pid_state", lambda pid: (threading.Event().wait(1.5), False)[1])
    t0 = time.monotonic()
    assert sup.live_count(budget_s=0.2) == 1                       # not read in time: kept
    assert time.monotonic() - t0 < 0.8


def test_shutdown_counts_live_work_off_the_event_loop():
    """r2 M-2: main's shutdown runs the count in a thread (AST: the call is the target of asyncio.to_thread)."""
    tree = ast.parse((SRC.parent / "main.py").read_text())
    direct, threaded = [], []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id == "_sandbox_has_live_work":
                direct.append(n.lineno)
            if (isinstance(f, ast.Attribute) and f.attr == "to_thread" and n.args
                    and isinstance(n.args[0], ast.Name) and n.args[0].id == "_sandbox_has_live_work"):
                threaded.append(n.lineno)
    assert threaded and direct == []


def _moving_sb(tmp_path, other_port=8100):
    sb = SB(tmp_path / "ws", alive={4242, 77}, listening=True)

    def ex(cmd, timeout=600, **kw):
        sb.calls.append(cmd)
        if "nohup" in cmd:
            return ("4242\n", 0)
        m = re.search(r"kill -0 (\d+)", cmd)
        if m:
            return ("", 0 if int(m.group(1)) in sb.alive else 1)
        return ("", 0)
    sb.execute = ex
    _write_reg(sb.host_workspace, {"other": _row("other", pid=77, port=other_port)})
    return sb


def test_a_wrapped_command_on_a_moved_port_is_rewritten(tmp_path, monkeypatch):
    """r2 M-3 (reviewer test E): the port inside `bash -c "…"` is rewritten when the lease moves."""
    monkeypatch.setenv("GHOST_SANDBOX_SERVICE_PORTS", "8100-8102")
    sb = _moving_sb(tmp_path)
    cmd = 'bash -c "source .venv/bin/activate && uvicorn main:app --port 8100"'
    out = str(ServiceSupervisor(sb).start("api", cmd))
    row = _reg(sb.host_workspace)["api"]
    assert row["port"] != 8100 and "8100" not in row["command"]
    assert row["command"] == f'bash -c "source .venv/bin/activate && uvicorn main:app --port {row["port"]}"'
    assert "`8100` → " in out


def test_a_partial_rewrite_names_what_was_left(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_SANDBOX_SERVICE_PORTS", "8100-8102")
    sb = _moving_sb(tmp_path)
    out = str(ServiceSupervisor(sb).start(
        "web", "node s.js --port 8100 --upstream http://other:8100 --out build-8100"))
    assert "rewrote the hardcoded 8100" in out
    assert "still contains 8100 in `http://other:8100`, `build-8100`" in out


@pytest.mark.parametrize("cmd,want", [
    ('bash -c "source .venv/bin/activate && uvicorn main:app --host 0.0.0.0 --port 8100"',
     'bash -c "source .venv/bin/activate && uvicorn main:app --host 0.0.0.0 --port 8103"'),
    ("bash -lc 'cd web && npm run dev -- --port 8100'", "bash -lc 'cd web && npm run dev -- --port 8103'"),
    ('sh -c "python -m http.server 8100"', 'sh -c "python -m http.server 8103"'),
    ("zsh -c 'exec python app.py --port=8100'", "zsh -c 'exec python app.py --port=8103'"),
    ("/bin/sh -c 'python app.py 8100'", "/bin/sh -c 'python app.py 8103'"),
    ("uvicorn app:app --port 8100||true", "uvicorn app:app --port 8103||true"),
    ("python app.py --port=8100;", "python app.py --port=8103;"),
    ("python -m http.server 8100 & sleep 1; curl -s http://127.0.0.1:8100/health",
     "python -m http.server 8103 & sleep 1; curl -s http://127.0.0.1:8103/health"),
    ("node server.js --port=8100 --api http://localhost:8100/api",
     "node server.js --port=8103 --api http://localhost:8103/api"),
    ("hypercorn a:b --bind [::]:8100", "hypercorn a:b --bind [::]:8103"),
    ("node proxy.js --listen 9000 --upstream http://other:8100", "node proxy.js --listen 9000 --upstream http://other:8100"),
    ("node w.js --redis redis://10.0.0.5:8100", "node w.js --redis redis://10.0.0.5:8100"),
    ("python -c 'import x; x.run(port=8100)'", "python -c 'import x; x.run(port=8100)'"),
    ("echo 'bash -c 8100'", "echo 'bash -c 8100'"),
    ("PYTHONUNBUFFERED=1 exec bash -c 'python app.py 8100'", "PYTHONUNBUFFERED=1 exec bash -c 'python app.py 8103'"),
    ("sh -c true; python -c 'run(8100)'", "sh -c true; python -c 'run(8100)'"),
])
def test_r2_port_rewrite_cases(cmd, want):
    assert S.substitute_command_port(cmd, 8100, 8103) == want


def test_r2_rewrite_reports_every_word():
    out, rw, left = S.rewrite_command_port("sleep 8100; python app.py --port 8100 --peer http://x:8100", 8100, 8103)
    assert out == "sleep 8103; python app.py --port 8103 --peer http://x:8100"
    assert rw == [("8100", "8103"), ("8100", "8103")] and left == ["http://x:8100"]


def test_replace_on_start_refuses_over_an_unknown_instance(tmp_path, monkeypatch):
    """r2 m-1 (reviewer test C): like restart — nothing signalled, nothing launched, the row kept."""
    monkeypatch.setenv("GHOST_SANDBOX_SERVICE_PORTS", "8100-8102")
    sb = _moving_sb(tmp_path, other_port=8102)
    _write_reg(sb.host_workspace, {"web": _row("web", pid=77, port=8100, command="python3 -m http.server 8100")})
    sup = ServiceSupervisor(sb)
    real_kill, real_verdict = sup._kill_service, sup._entry_verdict
    inside = {"on": False}

    def verdict(e, **kw):
        return (None, None) if inside["on"] else real_verdict(e, **kw)

    def kill(entry, others=()):
        inside["on"] = True
        try:
            return real_kill(entry, others)
        finally:
            inside["on"] = False
    monkeypatch.setattr(sup, "_entry_verdict", verdict)
    monkeypatch.setattr(sup, "_kill_service", kill)
    out = str(sup.start("web", "python3 -m http.server 8100 --directory site", port=8100))
    assert "UNKNOWN" in out
    assert sb.signals() == [] and not [c for c in sb.calls if "nohup" in c]
    assert _reg(sb.host_workspace)["web"]["pid"] == 77


def test_the_stale_reclaim_keeps_an_unknown_instance(tmp_path, monkeypatch):
    sb = SB(tmp_path / "ws", alive={4242})
    _write_reg(sb.host_workspace, {"old": _row("old", started=time.time() - 30 * 86400)})
    sup = ServiceSupervisor(sb)
    monkeypatch.setattr(sup, "_entry_alive", lambda e: True)
    monkeypatch.setattr(sup, "_entry_verdict", lambda e, **kw: (None, None))
    from ghost_agent.core import request_scope as RS
    monkeypatch.setattr(RS, "current_scope", lambda: SimpleNamespace(origin=RS.ORIGIN_OWNER))
    reg = sup._load()
    assert sup._reclaim_stale(reg, "new") == ""
    assert "old" in reg and sb.signals() == []


def test_a_launching_rows_token_lasts_the_launch_window_only(tmp_path):
    """r2 m-2 (reviewer test D)."""
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {
        "a": _row("a", pid=None, token="p" * 32, started=time.time() - 6 * 86400, dead_since=time.time() - 5 * 86400),
        "b": _row("b", pid=None, token="q" * 32, started=time.time() - 30),
        "c": _row("c", pid=None, token="r" * 32, started=time.time() - S.LAUNCH_TOKEN_WINDOW_S - 60)})
    assert valid_service_token(sb, "p" * 32) is False
    assert valid_service_token(sb, "q" * 32) is True
    assert valid_service_token(sb, "r" * 32) is True               # window ended 60 s ago: inside the grace
    reg = _reg(sb.host_workspace)
    reg["c"]["started_at"] = time.time() - S.LAUNCH_TOKEN_WINDOW_S - S.DEAD_TOKEN_GRACE_S - 60
    _write_reg(sb.host_workspace, reg)
    assert valid_service_token(sb, "r" * 32) is False


def test_the_liveness_sweep_runs_without_jobs_and_logs_one_line_per_change(tmp_path, monkeypatch):
    """r2 m-3: its own loop (no jobs supervisor needed); quiet probes; one summary line only when a row changed."""
    import asyncio
    import ghost_agent.main as main_mod
    import ghost_agent.sandbox.jobs as sbx
    lines = []
    monkeypatch.setattr(S, "pretty_log", lambda title, msg="", **kw: lines.append((title, msg)))
    monkeypatch.setattr(sbx, "get_job_supervisor", lambda mgr: None)
    sb = SB(tmp_path / "ws", alive={5})
    _write_reg(sb.host_workspace, {"game": _row("game", pid=9), "live": _row("live", pid=5, port=8101)})

    class Ctx:
        sandbox_manager = sb
        _reaper_stop = None

    async def run():
        task = asyncio.ensure_future(main_mod._sweep_service_liveness(Ctx(), every_s=0.01))
        for _ in range(100):
            await asyncio.sleep(0.02)
            if _reg(sb.host_workspace)["game"].get("dead_since") and len(sb.calls) > 6:
                break
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    asyncio.run(run())
    assert _reg(sb.host_workspace)["game"].get("dead_since")
    assert [t for t, _m in lines if t == "Sandbox Exec"] == []
    assert [m for t, m in lines if t == "Service Liveness"] == ["read dead: game"]


def test_an_unstamped_job_with_no_container_yet_is_unknown(tmp_path):
    """r2 m-4: probing its bare pid would create the container and read whatever has that number now."""
    sb = SB(tmp_path / "ws", container=False, create_on_exec=True, alive={4242})
    sb.ensure_running = lambda: None                              # a real manager: it provisions
    jid = "job-" + "9" * 8
    _write_jobs(sb, {jid: _job(jid, gen=None, deadline=1)})
    sup = _jobs_sup(sb)
    assert sup._stamped_state(_jobs(sb)[jid]) == (None, None)
    sup.reap()
    assert _jobs(sb)[jid]["state"] == "running" and sb.signals() == []


def test_ageing_probes_outside_the_lock_and_rechecks_the_row(tmp_path, monkeypatch):
    """r2 m-4: a launch (holding the lock) is not blocked by ageing's probes; a row restarted between the probe
    and the removal is not removed."""
    import threading
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {"a": _row("a", pid=9, started=time.time() - 30 * 86400)})
    sup = S.get_service_supervisor(sb)
    got = []

    def probe(pid):
        t = threading.Thread(target=lambda: got.append(sup._lock.acquire(timeout=0.5) and (sup._lock.release() or 1)))
        t.start()
        t.join()
        reg = _reg(sb.host_workspace)                              # restarted meanwhile: new pid, same key
        reg["a"] = _row("a", pid=4242, token="z" * 32, started=time.time() - 30 * 86400)
        _write_reg(sb.host_workspace, reg)
        return False
    monkeypatch.setattr(sup, "_pid_state", probe)
    assert sup.age_dead_entries() == []
    assert got == [1] and _reg(sb.host_workspace)["a"]["pid"] == 4242


# =============================================================== round 3

@pytest.mark.parametrize("cmd,want", [
    ("timeout 3600 sh -c 'python app.py --port 8100'", "timeout 3600 sh -c 'python app.py --port 8105'"),
    ("setsid bash -c 'python -m http.server 8100'", "setsid bash -c 'python -m http.server 8105'"),
    ('nice -n 5 bash -c "python app.py 8100"', 'nice -n 5 bash -c "python app.py 8105"'),
    ('env -u X A=1 sh -c "python app.py 8100"', 'env -u X A=1 sh -c "python app.py 8105"'),
    ('stdbuf -oL bash -c "python app.py 8100"', 'stdbuf -oL bash -c "python app.py 8105"'),
    ('timeout -k 5 60 nohup sh -c "python app.py 8100"', 'timeout -k 5 60 nohup sh -c "python app.py 8105"'),
    ('sh -c "uvicorn app:app --port \\"8100\\""', 'sh -c "uvicorn app:app --port \\"8105\\""'),
    ('bash -c "python app.py --port=\\"8100\\""', 'bash -c "python app.py --port=\\"8105\\""'),
    ("cat > app.py <<'EOF'\n# it's a server\nprint(8100)\nEOF\npython app.py --port 8100",
     "cat > app.py <<'EOF'\n# it's a server\nprint(8100)\nEOF\npython app.py --port 8105"),
    ("cat <<-EOT > cfg && python app.py --port 8100\n\tport: 8100\n\tEOT\necho 8100",
     "cat <<-EOT > cfg && python app.py --port 8105\n\tport: 8100\n\tEOT\necho 8105"),
    ("cat << EOF > a\nx 8100\nEOF\npython app.py 8100", "cat << EOF > a\nx 8100\nEOF\npython app.py 8105"),
    ("python app.py --url http://0.0.0.0:8100?x=1", "python app.py --url http://0.0.0.0:8105?x=1"),
    ("timeout 8100 python app.py", "timeout 8105 python app.py"),            # a bare number word: rewritten, noted
])
def test_r3_port_rewrite_cases(cmd, want):
    assert S.substitute_command_port(cmd, 8100, 8105) == want


def test_r3_heredoc_body_is_reported_as_left():
    _o, _rw, left = S.rewrite_command_port("cat > a <<'EOF'\nport 8100\nEOF\npython a 8100", 8100, 8105)
    assert left == ["8100"]


def test_a_new_lifespan_rearms_the_reaper_stop():
    """r3 m-3: the boot arms a FRESH event before the loops start (AST: one unconditional `_arm_reaper_stop`
    at the lifespan level, not guarded by `is None`)."""
    import asyncio
    import ghost_agent.main as main_mod
    ctx = SimpleNamespace(_reaper_stop=asyncio.Event())
    ctx._reaper_stop.set()                                         # left set by the previous lifespan's shutdown
    old = ctx._reaper_stop
    main_mod._arm_reaper_stop(ctx)
    assert ctx._reaper_stop is not old and not ctx._reaper_stop.is_set()
    tree = ast.parse((SRC.parent / "main.py").read_text())
    guarded = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.If) and "_reaper_stop" in ast.unparse(n.test)
               and any(isinstance(c, ast.Call) and getattr(c.func, "id", "") == "_arm_reaper_stop"
                       for b in n.body for c in ast.walk(b))]
    calls = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "_arm_reaper_stop"]
    assert len(calls) == 1 and guarded == []


def test_the_sweep_does_not_report_a_launching_row_dead(tmp_path, monkeypatch):
    lines = []
    monkeypatch.setattr(S, "pretty_log", lambda title, msg="", **kw: lines.append((title, msg)))
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {"new": _row("new", pid=None), "gone": _row("gone", pid=9, port=8101)})
    S.get_service_supervisor(sb).record_liveness()
    assert [m for t, m in lines if t == "Service Liveness"] == ["read dead: gone"]


def test_the_sweep_says_once_per_outage_that_egress_is_down(tmp_path, monkeypatch):
    """r3 m-5: no probe (each would be an ERROR line from the sandbox) — one line per outage."""
    lines = []
    monkeypatch.setattr(S, "pretty_log", lambda title, msg="", **kw: lines.append((title, msg)))
    sb = SB(tmp_path / "ws", alive={4242})
    sb.tor_proxy = "socks5://tor:9050"
    sb.egress_ok = False
    sb.egress_is_enforced_or_blocked = lambda: sb.egress_ok
    _write_reg(sb.host_workspace, {"web": _row("web"), "b": _row("b", pid=9, port=8101)})
    sup = S.get_service_supervisor(sb)
    assert sup.record_liveness() == {"web": None, "b": None}
    sup.record_liveness()
    assert sb.calls == []
    assert [m for t, m in lines if t == "Service Liveness"] == [
        "2 row(s) unknown: sandbox egress unavailable — not probed until it is back"]
    sb.egress_ok = True
    assert sup.record_liveness() == {"web": True, "b": False}
    sb.egress_ok = False
    sup.record_liveness()
    assert len([m for t, m in lines if "egress unavailable" in m]) == 2      # a second outage: said again


def test_a_container_dying_during_the_kill_is_unknown_not_survived(tmp_path):
    """r3 m-6: exit 137 + the infra marker on the kill."""
    sb = SB(tmp_path / "ws", alive={4242})
    real = sb.execute

    def ex(cmd, timeout=600, **kw):
        if "TERM" in cmd:
            sb.calls.append(cmd)
            return ("[SANDBOX INFRA ERROR] the sandbox container stopped or restarted while this command ran\n", 137)
        return real(cmd, timeout, **kw)
    sb.execute = ex
    _write_reg(sb.host_workspace, {"web": _row("web")})
    pidfile = sb.host_workspace / ".services" / "web.pid"
    pidfile.write_text("4242")
    out = str(ServiceSupervisor(sb).stop("web"))
    assert "UNKNOWN" in out and "stopped during the kill" in out and "survived" not in out
    assert set(_reg(sb.host_workspace)) == {"web"} and pidfile.exists()


def test_a_look_at_a_dead_row_does_not_push_back_its_removal(tmp_path):
    """r3 m-7: status / logs by name of a DEAD row is no sign of life."""
    sb = SB(tmp_path / "ws")
    _write_reg(sb.host_workspace, {"a": _row("a", pid=9, started=time.time() - 30 * 86400)})
    sup = ServiceSupervisor(sb)
    sup.status("a")
    sup.logs("a")
    sup.status("a")
    assert _reg(sb.host_workspace)["a"].get("used_at") is None
    assert [r["key"] for r in sup.age_dead_entries()] == ["a"]
    _write_reg(sb.host_workspace, {"live": _row("live", pid=5, port=8101)})
    sb.alive.add(5)
    sup.status("live")                                             # a look at a LIVE row is still a use
    assert _reg(sb.host_workspace)["live"].get("used_at")
    reg = {"b": _row("b", pid=9, started=time.time() - 30 * 86400,
                     dead_since=time.time() - 20 * 86400, used_at=time.time())}
    assert time.time() - sup._died_at("b", reg["b"]) > 7 * 86400   # a use stamped after the death is no life


@pytest.mark.parametrize("cmd,want", [
    # r4: a shift inside arithmetic is not a here-document
    ("echo $(( x << 2 ))\npython app.py 8100\necho 8100", "echo $(( x << 2 ))\npython app.py 8105\necho 8105"),
    ("(( y = 1 << 3 )); python app.py 8100", "(( y = 1 << 3 )); python app.py 8105"),
    # r4: the redirection glued to the word before it, and a redirection glued after the terminator
    ("cat<<EOF > a\nport 8100\nEOF\npython app.py 8100", "cat<<EOF > a\nport 8100\nEOF\npython app.py 8105"),
    ("cat<<'EOF'>a\nit's 8100\nEOF\npython app.py 8100", "cat<<'EOF'>a\nit's 8100\nEOF\npython app.py 8105"),
    ('cat <<"END" > x\n8100\nEND\npython a.py 8100', 'cat <<"END" > x\n8100\nEND\npython a.py 8105'),
    ("cat <<< 8100; python app.py 8100", "cat <<< 8105; python app.py 8105"),       # a here-string: no body
    ("cat<<EOF>a\n8100\nEOF\npython a.py 8100", "cat<<EOF>a\n8100\nEOF\npython a.py 8105"),
    ("echo $(( 1 << 2 )); cat <<EOF > a\n8100\nEOF\npython app.py 8100",            # the arithmetic CLOSES
     "echo $(( 1 << 2 )); cat <<EOF > a\n8100\nEOF\npython app.py 8105"),
])
def test_r4_heredoc_detection(cmd, want):
    assert S.substitute_command_port(cmd, 8100, 8105) == want
