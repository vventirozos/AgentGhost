"""§4XC round 2, stage G — the stage-F reader's findings.

MAJOR   one shared budget over hash-seed-ordered words: a glob matching nothing on a big `vendor/` could spend it
        before a literal `app.py` was looked at (the answer changed with PYTHONHASHSEED).
MINOR-1 the off-loop touches check ran BEFORE `note()`: under parallel calls a check was booked after a later
        write (`verified` for a check of old code).
MINOR-2 a cancel during that check skipped `note()` (the command's writes went unbooked).
MINOR-3 `stat_agent_path` refused a HOST link pointing into a sandbox (the leaf was followed).
MINOR-4 the alias check cost ~31 ms with 50 roots.
MINOR-5 `skip_links` dropped an in-project link to an in-project file.
And the fork root is unregistered before any await of the cleanup.
"""
import ast
import asyncio
import inspect
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

PID = "0123456789ab"
OK = "--- EXECUTION RESULT ---\nEXIT CODE: 0\nSTDOUT:\n1\n"


@pytest.fixture(autouse=True)
def _no_registered_roots(monkeypatch):
    from ghost_agent.utils import host_paths as HP
    monkeypatch.setattr(HP, "_KNOWN_ROOTS", [], raising=False)


def _project(tmp_path):
    from ghost_agent.utils import host_paths as HP
    sb = tmp_path.resolve() / "sandbox"
    ws = sb / "projects" / PID
    ws.mkdir(parents=True)
    HP.register_sandbox_root(sb)
    return sb, ws


# ── MAJOR ──────────────────────────────────────────────────────────────────────────────────────────────────
_SEED_SCRIPT = r"""
import sys
from pathlib import Path
from ghost_agent.utils.host_paths import WalkBudget, register_sandbox_root
from ghost_agent.core.project_turns import run_touches_project
ws = Path(sys.argv[1]); register_sandbox_root(ws.parent.parent)
cmd = "python3 app.py --skip 'vendor/**/*.cfg' 'vendor/*/zz' lib/x*.cfg"
print(run_touches_project("execute", {"command": cmd}, "", ws, "p1", budget=WalkBudget(max_entries=40, max_seconds=60)))
"""


def test_G1_a_literal_file_counts_whatever_the_hash_seed_and_however_the_globs_spend(tmp_path):
    _sb, ws = _project(tmp_path)
    (ws / "app.py").write_text("print(1)\n")
    for d in range(5):
        (ws / "vendor" / f"v{d}").mkdir(parents=True)
        for f in range(40):
            (ws / "vendor" / f"v{d}" / f"f{f}").touch()
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for seed in ("0", "1", "3", "7", "11", "42"):
        env["PYTHONHASHSEED"] = seed
        out = subprocess.run([sys.executable, "-c", _SEED_SCRIPT, str(ws)], env=env, capture_output=True,
                             text=True, timeout=120)
        assert out.stdout.strip().splitlines()[-1:] == ["True"], (seed, out.stdout, out.stderr[-2000:])


def test_G1_globs_are_tried_in_a_fixed_order_and_skipped_once_spent(tmp_path, monkeypatch):
    from ghost_agent.core import project_turns as pt
    from ghost_agent.utils import host_paths as HP
    _sb, ws = _project(tmp_path)
    seen = []
    real = HP.glob_in_sandbox

    def spy(sd, root, rel, **kw):
        seen.append(rel)
        return real(sd, root, rel, **kw)
    monkeypatch.setattr(HP, "glob_in_sandbox", spy)
    b = HP.WalkBudget(max_entries=10_000, max_seconds=60)
    assert pt.run_touches_project("execute", {"command": "ls zz/* aa/* mm/*"}, "", ws, PID, budget=b) is False
    assert seen == ["aa/*", "mm/*", "zz/*"]
    seen.clear()
    b.exhausted = True
    assert pt.run_touches_project("execute", {"command": "ls zz/* aa/*"}, "", ws, PID, budget=b) is False
    assert seen == []


# ── MINOR-1 / MINOR-2 ──────────────────────────────────────────────────────────────────────────────────────
def _slow_touches(monkeypatch, gate):
    from ghost_agent.core import project_turns as pt
    real = pt.run_touches_project

    def slow(*a, **k):
        gate["started"].set()
        gate["release"].wait(10)
        return real(*a, **k)
    monkeypatch.setattr(pt, "run_touches_project", slow)


def test_G2_a_write_that_lands_during_the_check_still_voids_it(tmp_path, monkeypatch):
    from ghost_agent.core import project_turns as pt
    _sb, ws = _project(tmp_path)
    (ws / "app.py").write_text("print(1)\n")
    w = pt._TurnWatch(PID, "t1", unattended=True, root=ws)
    gate = {"started": threading.Event(), "release": threading.Event()}
    _slow_touches(monkeypatch, gate)

    async def fake_execute(**kw):
        return OK

    async def fake_fs(**kw):
        return "Successfully wrote app.py"
    tools = pt._wrap_tools({"execute": fake_execute, "file_system": fake_fs}, w)

    async def main():
        run = asyncio.create_task(tools["execute"](command="python3 app.py"))
        await asyncio.to_thread(gate["started"].wait, 10)
        await tools["file_system"](operation="write", path="app.py", content="print(2)\n")
        gate["release"].set()
        await run
    asyncio.run(main())
    assert w.last_write > -1 and w.last_check > -1        # both booked …
    assert not w.verified                                 # … the check BEFORE the write that came during it


def test_G2_a_cancel_during_the_check_still_books_the_commands_write(tmp_path, monkeypatch):
    from ghost_agent.core import project_turns as pt
    _sb, ws = _project(tmp_path)
    w = pt._TurnWatch(PID, "t1", unattended=True, root=ws)
    gate = {"started": threading.Event(), "release": threading.Event()}
    _slow_touches(monkeypatch, gate)

    async def fake_execute(**kw):
        return OK
    tools = pt._wrap_tools({"execute": fake_execute}, w)

    async def main():
        run = asyncio.create_task(tools["execute"](command="echo x > a.py && python3 a.py"))
        await asyncio.to_thread(gate["started"].wait, 10)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        gate["release"].set()
    asyncio.run(main())
    assert w.last_write > -1 and "a.py" in w.files        # the command ran: its write is booked
    assert w.last_check == -1                             # the unfinished check is not


# ── MINOR-3 / MINOR-4 ──────────────────────────────────────────────────────────────────────────────────────
def test_G3_a_host_link_into_a_sandbox_is_lstated_as_a_link_but_never_walked_through(tmp_path):
    from ghost_agent.utils import host_paths as HP
    sb, ws = _project(tmp_path)
    (ws / "f.txt").write_text("sandbox")
    host = tmp_path.resolve() / "host"
    host.mkdir()
    (host / "ws").symlink_to(ws)
    st = HP.stat_agent_path(host / "ws")
    assert stat.S_ISLNK(st.st_mode)                       # the link itself: nothing of the sandbox
    with pytest.raises(OSError):
        HP.stat_agent_path(host / "ws" / "f.txt")         # through it: refused
    with pytest.raises(OSError):
        HP.read_agent_path(host / "ws" / "f.txt", 100)


def test_G4_the_alias_check_is_cheap_with_fifty_roots(tmp_path):
    from ghost_agent.utils import host_paths as HP
    base = tmp_path.resolve()
    for i in range(50):
        d = base / f"r{i}"
        d.mkdir()
        HP.register_sandbox_root(d)
    deep = base.joinpath("h", *[f"d{i}" for i in range(20)])
    deep.mkdir(parents=True)
    (deep / "f").write_text("z")
    HP.stat_agent_path(deep / "f")
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        HP.stat_agent_path(deep / "f")
    per = (time.perf_counter() - t0) / n
    assert per < 0.002, per                               # measured ~0.1 ms; was ~31 ms (bound loose: -n 5)


# ── MINOR-5 ────────────────────────────────────────────────────────────────────────────────────────────────
def test_G5_an_in_project_link_to_an_in_project_file_is_a_hit_a_host_link_is_not(tmp_path):
    from ghost_agent.core.project_turns import run_touches_project
    from ghost_agent.utils import host_paths as HP
    _sb, ws = _project(tmp_path)
    (ws / "src").mkdir()
    (ws / "src" / "tool.py").write_text("print(1)\n")
    (ws / "bin").mkdir()
    (ws / "bin" / "tool").symlink_to("../src/tool.py")
    host = tmp_path.resolve() / "host"
    host.mkdir()
    (host / "evil.py").write_text("x")
    (ws / "bin" / "evil").symlink_to(host / "evil.py")
    got = sorted(p.name for p in HP.glob_in_sandbox(ws, ws, "bin/*", skip_links=True))
    assert got == ["tool"]
    assert run_touches_project("execute", {"command": "bin/t*"}, "", ws, PID) is True
    assert run_touches_project("execute", {"command": "bin/e*"}, "", ws, PID) is False


# ── fork root ──────────────────────────────────────────────────────────────────────────────────────────────
def test_G6_the_fork_root_is_forgotten_before_any_await_of_the_cleanup():
    from ghost_agent.core import isolation as iso
    fn = next(n for n in ast.walk(ast.parse(inspect.getsource(iso)))
              if isinstance(n, ast.AsyncFunctionDef) and n.name == "isolated_replay_context")
    tries = [t for t in ast.walk(fn) if isinstance(t, ast.Try) and t.finalbody
             and any(isinstance(c, ast.Call) and getattr(c.func, "id", "") == "unregister_sandbox_root"
                     for s in t.finalbody for c in ast.walk(s))]
    assert tries
    for t in tries:
        order = []
        for s in t.finalbody:
            for c in ast.walk(s):
                if isinstance(c, ast.Await):
                    order.append("await")
                elif isinstance(c, ast.Call) and getattr(c.func, "id", "") == "unregister_sandbox_root":
                    order.append("unregister")
        assert order.index("unregister") < order.index("await"), order


def test_G4_root_identities_are_taken_once_not_per_call(tmp_path, monkeypatch):
    """With no link on the way the alias check stats NO root: each root's (dev, ino) is cached at registration."""
    from ghost_agent.utils import host_paths as HP
    base = tmp_path.resolve()
    for i in range(50):
        d = base / f"r{i}"
        d.mkdir()
        HP.register_sandbox_root(d)
    deep = base.joinpath("h", *[f"d{i}" for i in range(10)])
    deep.mkdir(parents=True)
    (deep / "f").write_text("z")
    HP.stat_agent_path(deep / "f")
    calls = []
    real = os.stat

    def counting(p, *a, **k):
        calls.append(str(p))
        return real(p, *a, **k)
    monkeypatch.setattr(HP.os, "stat", counting)
    for _ in range(5):
        HP.stat_agent_path(deep / "f")
    monkeypatch.setattr(HP.os, "stat", real)
    assert not any(c.startswith(str(base / "r")) for c in calls), calls[:5]
