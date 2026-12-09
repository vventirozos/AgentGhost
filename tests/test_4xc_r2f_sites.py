"""§4XC round 2, stage F — the stage-E review's findings, each pinned deterministically.

MAJOR   `run_touches_project` spent a FRESH glob budget per word, synchronously inside the async tool wrapper
        (200 glob words on a 25k-file project blocked the event loop 16 s); `_walk_fd_from` listed a whole
        folder before looking at the budget.
MINOR-1 `stat_agent_path` lacked `read_agent_path`'s "reaches a sandbox through an alias" refusal, and both
        compared realpath STRINGS (the firmlink spelling `/System/Volumes/Data/<sandbox>/…` escaped).
MINOR-3 the walks matched the root exactly (an NFD spelling → []); `_KNOWN_ROOTS` grew by 2 per fork.
M6 M7   the stage-E battery's survivors.
"""
import asyncio
import os
import sys
import time
import unicodedata
from pathlib import Path

import pytest

PID = "0123456789ab"


@pytest.fixture(autouse=True)
def _no_registered_roots(monkeypatch):
    from ghost_agent.utils import host_paths as HP
    monkeypatch.setattr(HP, "_KNOWN_ROOTS", [], raising=False)


def _big_project(tmp_path, dirs=100, files=250):
    from ghost_agent.utils import host_paths as HP
    sb = tmp_path.resolve() / "sandbox"
    ws = sb / "projects" / PID
    ws.mkdir(parents=True)
    HP.register_sandbox_root(sb)
    for d in range(dirs):
        dd = ws / f"d{d}"
        dd.mkdir()
        for f in range(files):
            (dd / f"f{f}").touch()
    return sb, ws


def _alias_world(tmp_path):
    from ghost_agent.utils import host_paths as HP
    t = tmp_path.resolve()
    host = t / "host"
    host.mkdir()
    (host / "secret.txt").write_text("HOST-SECRET")
    sb = t / "sandbox"
    (sb / "projects" / PID).mkdir(parents=True)
    HP.register_sandbox_root(sb)
    os.symlink(host, sb / "L")                       # a link planted inside the sandbox
    return t, host, sb


# ── MAJOR: one budget per call, off the loop ───────────────────────────────────────────────────────────────
def test_F1_two_hundred_glob_words_on_a_25k_file_project_share_one_budget(tmp_path):
    from ghost_agent.core.project_turns import run_touches_project
    _sb, ws = _big_project(tmp_path)
    cmd = "ls " + " ".join(f"**/*/**/z{i}" for i in range(200))
    t0 = time.monotonic()
    assert run_touches_project("execute", {"command": cmd}, "", ws, PID) is False
    assert time.monotonic() - t0 < 1.5
    # a real file of the project, named by an anchored glob, still counts on the same tree
    assert run_touches_project("execute", {"command": "python3 d7/f1*"}, "", ws, PID) is True


def test_F1_every_glob_word_spends_the_one_budget_of_the_call(tmp_path):
    """The budget handed to (or made by) `run_touches_project` is the one every glob word lists from — not a
    fresh one per word (the clock check per word alone let each word overshoot by a whole glob)."""
    from ghost_agent.core.project_turns import run_touches_project
    from ghost_agent.utils.host_paths import WalkBudget
    _sb, ws = _big_project(tmp_path, dirs=4, files=50)          # 204 entries per full walk
    b = WalkBudget(max_entries=1000, max_seconds=60)
    cmd = "ls " + " ".join(f"**/z{i}" for i in range(20))       # 20 full walks would list 4080
    assert run_touches_project("execute", {"command": cmd}, "", ws, PID, budget=b) is False
    assert b.exhausted and b.left < 0


def test_F1_an_anchored_glob_lists_only_the_folders_it_names(tmp_path):
    from ghost_agent.core.project_turns import run_touches_project
    from ghost_agent.utils.host_paths import WalkBudget, glob_in_sandbox
    _sb, ws = _big_project(tmp_path, dirs=100, files=250)
    b = WalkBudget(max_entries=10_000, max_seconds=60)
    assert run_touches_project("execute", {"command": "python3 d7/f1*"}, "", ws, PID, budget=b) is True
    assert 10_000 - b.left <= 100 + 250                           # the top folder and d7, nothing else
    b2 = WalkBudget(max_entries=10_000, max_seconds=60)
    got = glob_in_sandbox(ws, ws, "d7/f24*", budget=b2)
    assert sorted(p.name for p in got) == ["f24"] + [f"f24{i}" for i in range(10)]
    assert 10_000 - b2.left <= 100 + 250


def test_F1_the_task_turn_wrapper_keeps_the_event_loop_responsive(tmp_path):
    from ghost_agent.core import project_turns as pt
    _sb, ws = _big_project(tmp_path)
    w = pt._TurnWatch(PID, "t1", unattended=True, root=ws)

    async def fake_execute(**kw):
        return "--- EXECUTION RESULT ---\nEXIT CODE: 0\nSTDOUT:\n1\n"
    tools = pt._wrap_tools({"execute": fake_execute}, w)
    cmd = "python3 -c 'print(1)' " + " ".join(f"**/*/**/z{i}" for i in range(200))

    async def main():
        ticks = []

        async def ticker():
            while True:
                ticks.append(time.monotonic())
                await asyncio.sleep(0.02)
        tk = asyncio.create_task(ticker())
        await asyncio.sleep(0.1)
        t0 = time.monotonic()
        await tools["execute"](command=cmd)
        el = time.monotonic() - t0
        await asyncio.sleep(0.1)
        tk.cancel()
        return el, max(b - a for a, b in zip(ticks, ticks[1:]))
    el, gap = asyncio.run(main())
    assert el < 1.5 and gap < 0.5, (el, gap)
    assert w.last_check == -1.0                     # nothing of the project was named: no check booked


def test_F1_the_check_runs_off_the_event_loop(tmp_path, monkeypatch):
    from ghost_agent.core import project_turns as pt
    _sb, ws = _big_project(tmp_path, dirs=1, files=1)
    (ws / "main.py").write_text("print(1)\n")
    w = pt._TurnWatch(PID, "t1", unattended=True, root=ws)
    where = []
    real = pt.run_touches_project

    def spy(*a, **k):
        try:
            asyncio.get_running_loop()
            where.append("loop")
        except RuntimeError:
            where.append("thread")
        return real(*a, **k)
    monkeypatch.setattr(pt, "run_touches_project", spy)

    async def fake_execute(**kw):
        return "--- EXECUTION RESULT ---\nEXIT CODE: 0\nSTDOUT:\n1\n"
    tools = pt._wrap_tools({"execute": fake_execute}, w)
    asyncio.run(tools["execute"](command="python3 main.py"))
    assert where == ["thread"] and w.last_check > w.last_write


def test_F1_a_walk_stops_while_listing_a_huge_folder_not_after(tmp_path):
    from ghost_agent.utils import host_paths as HP
    d = tmp_path / "big"
    d.mkdir()
    for i in range(2000):
        (d / f"f{i}").touch()
    b = HP.WalkBudget(max_entries=10, max_seconds=60)
    fd = os.open(str(d), os.O_RDONLY)
    try:
        rows = list(HP.walk_fd(".", fd, budget=b))
    finally:
        os.close(fd)
    assert rows == [] and b.exhausted and b.left >= -1


# ── MINOR-1: the pinned stat refuses aliases into a sandbox, by identity ───────────────────────────────────
def test_F2_stat_through_a_host_alias_into_the_sandbox_is_refused(tmp_path):
    from ghost_agent.utils import host_paths as HP
    t, _host, sb = _alias_world(tmp_path)
    os.symlink(sb, t / "alias")
    p = t / "alias" / "L" / "secret.txt"
    with pytest.raises(OSError):
        HP.stat_agent_path(p, sb)
    with pytest.raises(OSError):
        HP.stat_agent_path(p)
    assert HP.is_regular_agent_path(p) is False and HP.is_dir_agent_path(t / "alias" / "L") is False
    with pytest.raises(OSError):
        HP.read_agent_path(p, 100, sandbox_dir=sb)


@pytest.mark.skipif(sys.platform != "darwin" or not os.path.isdir("/System/Volumes/Data"),
                    reason="the firmlink spelling exists on macOS only")
def test_F2_the_firmlink_spelling_of_the_sandbox_is_refused(tmp_path):
    from ghost_agent.utils import host_paths as HP
    _t, _host, sb = _alias_world(tmp_path)
    fw = Path("/System/Volumes/Data" + str(sb / "L" / "secret.txt"))
    if not fw.exists():
        pytest.skip("tmp is not on the data volume")
    for fn in (lambda: HP.stat_agent_path(fw, sb), lambda: HP.stat_agent_path(fw),
               lambda: HP.read_agent_path(fw, 100), lambda: HP.read_agent_path(fw, 100, sandbox_dir=sb)):
        with pytest.raises(OSError):
            fn()
    assert HP.is_regular_agent_path(fw) is False


def test_F2_a_host_file_outside_every_sandbox_still_stats(tmp_path):
    from ghost_agent.utils import host_paths as HP
    _t, host, _sb = _alias_world(tmp_path)
    assert HP.stat_agent_path(host / "secret.txt").st_size == 11


def test_M6_the_pinned_stat_refuses_a_folder_swapped_for_a_link(tmp_path):
    from ghost_agent.utils import host_paths as HP
    _t, host, sb = _alias_world(tmp_path)
    ws = sb / "projects" / PID
    os.symlink(host, ws / "d")                       # `d` was a folder; now a link to the host
    p = ws / "d" / "secret.txt"
    with pytest.raises(OSError):
        HP.stat_agent_path(p, ws)
    assert HP.is_regular_agent_path(p, ws) is False


# ── MINOR-3: one root selector for the walks; forks unregister ─────────────────────────────────────────────
def test_F3_a_glob_under_an_nfd_spelling_of_the_root_still_lists(tmp_path):
    from ghost_agent.utils import host_paths as HP
    nfc = unicodedata.normalize("NFC", "café")
    sb = tmp_path.resolve() / nfc
    ws = sb / "projects" / PID
    ws.mkdir(parents=True)
    (ws / "a.py").write_text("x")
    HP.register_sandbox_root(sb)
    nfd_ws = Path(str(tmp_path.resolve() / unicodedata.normalize("NFD", "café")) + f"/projects/{PID}")
    if not nfd_ws.exists():
        pytest.skip("this filesystem is normalisation-sensitive")
    got = HP.glob_in_sandbox(ws, nfd_ws, "*.py")
    assert [p.name for p in got] == ["a.py"]
    assert [n for _d, _ds, fs in HP.walk_in_sandbox(ws, nfd_ws) for n in fs] == ["a.py"]


def test_F3_a_fork_root_is_forgotten_at_cleanup(tmp_path):
    from ghost_agent.utils import host_paths as HP
    fork = tmp_path / "fork"
    fork.mkdir()
    for _ in range(3):
        HP.register_sandbox_root(fork)
        assert len(HP._KNOWN_ROOTS) in (1, 2)
        HP.unregister_sandbox_root(fork)
        assert HP._KNOWN_ROOTS == []


def test_F3_isolation_cleanup_unregisters_the_fork_root(tmp_path, monkeypatch):
    """The cleanup coroutine of a fork calls `unregister_sandbox_root` with the workspace it removed."""
    import ast
    import inspect
    from ghost_agent.core import isolation as iso
    tree = ast.parse(inspect.getsource(iso))
    calls = {}
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = [c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "")
                     for c in ast.walk(fn) if isinstance(c, ast.Call)]
            calls[fn.name] = names
    removers = [n for n, cs in calls.items() if "to_thread" in cs and "register_sandbox_root" in cs]
    assert removers, "the fork's root is registered and never forgotten"
    assert all("unregister_sandbox_root" in calls[n] for n in removers)


# ── M7: a link is listed among the files, never the folders ────────────────────────────────────────────────
def test_M7_a_link_to_a_host_folder_is_a_file_in_every_listing(tmp_path):
    from ghost_agent.utils import host_paths as HP
    _t, _host, sb = _alias_world(tmp_path)
    ws = sb / "projects" / PID
    os.symlink(_host, ws / "lnk")
    (ws / "real").mkdir()
    top = next(iter(HP.walk_in_sandbox(ws, ws)))
    assert "lnk" in top[2] and "lnk" not in top[1] and "real" in top[1]
    assert sorted(p.name for p in HP.glob_in_sandbox(ws, ws, "*", skip_links=True)) == ["real"]
