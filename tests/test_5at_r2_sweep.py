"""§5AT round 2, sweep slice — defects found INSIDE round 1's fixes (R2-W1 … R2-W7).

* R2-W1: the "is this check file in use" rule read the whole project tree once per check file, at the end
  of every turn, on the event loop. Now the end of a turn reads nothing; the rule is asked once per sweep
  for all due files, bounded, outside the pending-list lock, and the sweep runs in a thread.
* R2-W2: a mention inside a dependency folder kept a check file for good; so did "too many files" at the
  sandbox root.
* R2-W3 (decision): the literal debris list is deleted, only a screenshot goes to the trash; `cleanup` and
  `release` run their tidy in a thread.
* R2-W4: a screenshot record that does not parse was replaced by one row; every write shared one temp name;
  an erase that keeps the files erased the record.
* R2-W5: what the owner can learn — `system/…` in the briefing, an activity record for the DONE sweep and
  the turn's check files, a status that is not `ok` when the trash took nothing.
* R2-W6: old trash days are purged on every real pass. R2-W7: a linked project folder says what it is.

Costs are measured by COUNTING folder listings, files opened and bytes asked for — never by wall time.
"""

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import pytest

from ghost_agent.core import workspace_cleanup as WC
from ghost_agent.memory.projects import ProjectStore
from ghost_agent.tools import file_system as FS
from ghost_agent.tools import turn_scratch as TS


@pytest.fixture
def store(tmp_path):
    sb = tmp_path / "sandbox"
    sb.mkdir()
    return ProjectStore(tmp_path / "system" / "memory", sandbox_root=sb)


def _project(store):
    pid = store.create_project("Kos web shop", goal="Build a shop for Kos")
    tid = store.add_task(pid, "Write the shop page")
    ws = store.sandbox_root / "projects" / pid
    ws.mkdir(parents=True, exist_ok=True)
    return pid, tid, ws


def _w(p, body=b"x", age_h=48.0):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    old = time.time() - age_h * 3600
    os.utime(p, (old, old))
    return p


def _shot(p, body=b"PNG of the agent", age_h=48.0):
    p = _w(p, body, age_h)
    TS.note_agent_screenshot(p, t=os.stat(p).st_mtime)
    return p


class Cost:
    """Counts what a call costs: folder listings started, source files opened, bytes asked for — and
    whether the pending-list lock was held while a file was read."""

    def __init__(self, monkeypatch):
        self.walks, self.files, self.bytes, self.locked = [], [], 0, False
        real_walk, real_scan, real_read = WC._walk, WC._scan_for_basenames, FS.read_text_nofollow

        def walk(root, **k):
            self.walks.append(str(root))
            return real_walk(root, **k)

        def scan(fpath, *a, **k):
            self.files.append(str(fpath))
            self.locked = self.locked or TS._LOCK.locked()
            return real_scan(fpath, *a, **k)

        def read(name, *a, **k):
            out = real_read(name, *a, **k)
            self.bytes += len(out.encode("utf-8", "replace"))
            return out
        monkeypatch.setattr(WC, "_walk", walk)
        monkeypatch.setattr(WC, "_scan_for_basenames", scan)
        monkeypatch.setattr(FS, "read_text_nofollow", read)


def _node_project(store, packages=30, per=20):
    """A project the way a web build leaves it: its own few sources, a big data file, and dependency and
    cache folders full of other people's files."""
    pid, tid, ws = _project(store)
    for i in range(packages):
        for j in range(per):
            _w(ws / "node_modules" / f"pkg{i}" / f"f{j}.js", b"module.exports = 1 // screenshot.png\n")
    _w(ws / ".venv" / "lib" / "site-packages" / "req" / "__init__.py", b"# verify_0.png\n")
    _w(ws / ".git" / "COMMIT_EDITMSG.txt", b"verify_1.png\n")
    _w(ws / ".cache" / "notes.md", b"verify_2.png\n")
    _w(ws / "__pycache__" / "x.txt", b"verify_3.png\n")
    _w(ws / "data" / "orders.csv", b"1,2,3,kos,elena\n" * 200_000)               # 3.2 MB
    _w(ws / "index.html", b"<html>the shop</html>")
    _w(ws / "README.md", b"# Shop\n\n![the page](verify_5.png)\n")
    store.register_file_artifact(tid, "index.html")
    return pid, tid, ws


def _turn(store, sysdir, where, n, rid="r1", t0=None, stem="verify"):
    shots = []
    for i in range(n):
        p = where / f"{stem}_{i}.png"
        TS.note_created(p, "screenshot", rid)
        p.write_bytes(b"PNG")
        shots.append(p)
    out = TS.finish_turn(rid, "Done, the page works.", "build it", store.sandbox_root, sysdir, now=t0, store=store)
    return shots, out


# ───────────────────────────── R2-W1: what ending a turn and the sweep cost ─────────────────────────────

def test_ending_a_turn_lists_no_folder_and_opens_no_file(store, tmp_path, monkeypatch):
    """World where it fails: the end of a turn asks "is it in use" (round 1) — one full read of the project
    tree per check file, on the event loop: 13.8 s for six screenshots beside a node_modules (harness h4).
    On `main` it listed nothing and opened nothing."""
    pid, _tid, ws = _node_project(store)
    cost = Cost(monkeypatch)
    shots, out = _turn(store, tmp_path / "system", ws, 6)
    assert len(out["queued"]) == 6
    assert (cost.walks, cost.files, cost.bytes) == ([], [], 0)


def test_the_due_check_is_one_bounded_pass_for_all_files_outside_the_lock(store, tmp_path, monkeypatch):
    """World where it fails: one walk per check file; dependency or cache folders are read; a 3 MB data
    file is read whole; the pending-list lock (taken by every turn that ends) is held while files are read."""
    pid, _tid, ws = _node_project(store)
    sysdir = tmp_path / "system"
    t0 = time.time()
    shots, _out = _turn(store, sysdir, ws, 6, t0=t0)
    cost = Cost(monkeypatch)
    moved = TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store)
    assert len(cost.walks) == 1                                        # ONE listing of the project, for all six
    rels = sorted(Path(f).relative_to(ws.resolve()).as_posix() for f in cost.files)
    assert rels == ["README.md", "data/orders.csv", "index.html"]     # nothing of node_modules, venv, .git, caches
    assert cost.bytes <= WC.MENTION_FILE_HEAD_BYTES + 200               # the csv: its head only
    assert not cost.locked
    # the README's picture stays; the mentions in dependency and cache folders keep nothing (R2-W2)
    assert sorted(moved) == [f"projects/{pid}/verify_{i}.png" for i in (0, 1, 2, 3, 4)]
    assert shots[5].exists()


@pytest.mark.parametrize("knob,value", [("MENTION_MAX_FILES", 3), ("MENTION_MAX_ENTRIES", 10),
                                        ("MENTION_MAX_BYTES", 2000)])
def test_over_budget_a_project_file_stays_and_the_reading_stops(store, tmp_path, monkeypatch, knob, value):
    """World where it fails: a budget is not enforced (the pass reads on), or "ran out of budget" is taken
    as "nothing mentions it" and a project's file is moved on an answer the pass did not give."""
    pid, _tid, ws = _project(store)
    for i in range(40):
        _w(ws / "src" / f"m{i:02d}.py", b"# a module of the shop, nothing about pictures\n" * 20)
    sysdir = tmp_path / "system"
    t0 = time.time()
    shots, _out = _turn(store, sysdir, ws, 2, t0=t0)
    monkeypatch.setattr(WC, knob, value)
    cost = Cost(monkeypatch)
    assert TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store) == []
    assert all(p.exists() for p in shots)
    assert len(cost.files) <= 3 and cost.bytes <= 3 * 1000
    # with the budget back, the same folder gives an answer: nothing mentions them
    monkeypatch.undo()
    _shots2, _ = _turn(store, sysdir, ws, 2, rid="r2", t0=t0, stem="again")
    assert len(TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store)) == 2


def test_only_the_head_of_a_file_is_read(store, tmp_path, monkeypatch):
    """World where it fails: the per-file cap is not applied and one data file costs its whole size."""
    pid, _tid, ws = _project(store)
    monkeypatch.setattr(WC, "MENTION_FILE_HEAD_BYTES", 4096)
    _w(ws / "near.md", b"x" * 1000 + b" verify_0.png ")
    _w(ws / "far.csv", b"y" * 50_000 + b" verify_1.png ")
    sysdir = tmp_path / "system"
    t0 = time.time()
    shots, _out = _turn(store, sysdir, ws, 2, t0=t0)
    cost = Cost(monkeypatch)
    assert TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store) == [f"projects/{pid}/verify_1.png"]
    assert shots[0].exists() and cost.bytes <= 4096 + 1014


def test_a_row_a_turn_released_during_the_check_is_not_moved(store, tmp_path, monkeypatch):
    """World where it fails: the sweep moves from the list it read BEFORE the check — a turn that ended
    meanwhile and named the file (the lock is free during the check, so it can) loses it anyway."""
    pid, _tid, ws = _project(store)
    sysdir = tmp_path / "system"
    t0 = time.time()
    shots, _out = _turn(store, sysdir, ws, 2, t0=t0)
    real = TS.files_in_use

    def meanwhile(files, root, st=None):
        assert not TS._LOCK.locked()
        TS.finish_turn("r9", "Here is the page: verify_0.png", "show me", store.sandbox_root, sysdir, store=store)
        return real(files, root, st)
    monkeypatch.setattr(TS, "files_in_use", meanwhile)
    assert TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store) == [f"projects/{pid}/verify_1.png"]
    assert shots[0].exists()
    assert TS._load(sysdir / TS.LEDGER_NAME) == []


def _tick_agent(store, tmp_path):
    from tests.test_biological_watchdog import _make_agent
    agent = _make_agent(idle_seconds=10, memory_ids=0)
    agent.context.project_store = store
    agent.context.sandbox_dir = store.sandbox_root
    agent.context.memory_dir = tmp_path / "system" / "memory"
    recorded = []
    agent._record_autonomous_activity = lambda phase, summary, **k: recorded.append((phase, summary, k))
    return agent, recorded


def test_the_idle_tick_runs_the_sweep_in_a_thread_and_records_what_it_moved(store, tmp_path):
    """Through ``_biological_tick``. World where it fails: the sweep (which reads project files) runs on
    the event loop; or files leave a folder and no activity record says so (R2-W5)."""
    pid, _tid, ws = _project(store)
    sysdir = tmp_path / "system"
    shots, _out = _turn(store, sysdir, ws, 1, t0=time.time() - 3600)
    agent, recorded = _tick_agent(store, tmp_path)
    seen = {}
    real = TS.sweep_due

    def spy(*a, **k):
        seen["thread"] = threading.current_thread()
        try:
            asyncio.get_running_loop()
            seen["on_loop"] = True
        except RuntimeError:
            seen["on_loop"] = False
        return real(*a, **k)
    with patch("ghost_agent.core.dream.Dreamer"), patch.object(TS, "sweep_due", spy), \
         patch("ghost_agent.core.agent.random.random", return_value=0.99):
        asyncio.run(agent._biological_tick())
    assert seen and seen["thread"] is not threading.main_thread() and seen["on_loop"] is False
    assert not shots[0].exists()
    notes = [(s, k) for p, s, k in recorded if p == "workspace_tidy"]
    assert len(notes) == 1
    assert f"moved 1 file(s) the agent made only to check its work to system/scratch_trash/ (kept 7 days): " \
           f"projects/{pid}/verify_0.png" in notes[0][0]
    # by construction only a file the agent itself noted as a check file is on that list: a digest line,
    # never a banner
    assert notes[0][1].get("severity", "info") == "info"


def test_a_tick_that_moves_nothing_records_nothing(store, tmp_path):
    """World where it fails: every idle tick writes a "moved 0 file(s)" record."""
    agent, recorded = _tick_agent(store, tmp_path)
    with patch("ghost_agent.core.dream.Dreamer"), patch("ghost_agent.core.agent.random.random", return_value=0.99):
        asyncio.run(agent._biological_tick())
    assert [r for r in recorded if r[0] == "workspace_tidy"] == []


# ───────────────────────────── R2-W2: what counts as a mention ─────────────────────────────

@pytest.mark.parametrize("folder", ["node_modules/playwright", ".venv/lib/python3.13/site-packages/pw", "venv/x",
                                    ".git", ".tox/py313", ".cache/x", "__pycache__", ".pytest_cache"])
def test_a_mention_in_a_dependency_or_cache_folder_keeps_nothing(store, tmp_path, folder):
    """World where it fails: a package's README that shows the default name `screenshot.png` keeps every
    screenshot of that name for good (harness h7) — in the turn's move and in the tidy alike."""
    pid, _tid, ws = _project(store)
    _w(ws / folder / "README.md", b"await page.screenshot({ path: 'screenshot.png' }); see old.png")
    sysdir = tmp_path / "system"
    t0 = time.time()
    p = ws / "screenshot.png"
    TS.note_created(p, "screenshot", "r1")
    p.write_bytes(b"PNG")
    TS.finish_turn("r1", "Done.", "check the page", store.sandbox_root, sysdir, now=t0, store=store)
    assert TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store) == [f"projects/{pid}/screenshot.png"]
    _shot(ws / "old.png")
    res = WC.tidy_project_workspace(store, pid)
    assert res["moved"] == ["old.png"] and res["kept_referenced"] == []


def test_a_mention_in_the_projects_own_file_still_keeps(store, tmp_path):
    """The other way. World where it fails: pruning is too wide and the project's own `docs/` or `src/`
    stops counting."""
    pid, _tid, ws = _project(store)
    _w(ws / "docs" / "guide" / "README.md", b"![x](screenshot.png) ![y](old.png)")
    sysdir = tmp_path / "system"
    t0 = time.time()
    p = ws / "screenshot.png"
    TS.note_created(p, "screenshot", "r1")
    p.write_bytes(b"PNG")
    TS.finish_turn("r1", "Done.", "check the page", store.sandbox_root, sysdir, now=t0, store=store)
    assert TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store) == []
    _shot(ws / "old.png")
    res = WC.tidy_project_workspace(store, pid)
    assert res["moved"] == [] and res["kept_referenced"] == ["old.png"] and p.exists()


def test_a_crowded_sandbox_root_does_not_keep_every_check_file_for_good(store, tmp_path):
    """World where it fails: "more than 400 files beside it, too many to read" is taken as "in use" —
    every check file at a busy sandbox root stayed for ever (harness h7). Chosen: outside a project "no
    answer" is `main`'s behaviour — the file goes to the 7-day scratch trash."""
    sb = store.sandbox_root
    for i in range(WC.MENTION_MAX_FILES + 50):
        (sb / f"note_{i:03d}.txt").write_text("kos")
    sysdir = tmp_path / "system"
    t0 = time.time()
    for n, k in (("screenshot.png", "screenshot"), ("test_probe.py", "test")):
        TS.note_created(sb / n, k, "r1")
        (sb / n).write_bytes(b"PNG")
    TS.finish_turn("r1", "Done.", "check the page", sb, sysdir, now=t0, store=store)
    assert sorted(TS.sweep_due(sb, sysdir, now=t0 + 31 * 60, store=store)) == ["screenshot.png", "test_probe.py"]
    assert (sysdir / TS.TRASH_DIRNAME / time.strftime("%Y%m%d", time.localtime()) / "r1" / "screenshot.png").is_file()


def test_check_files_are_not_evidence_for_one_another(store, tmp_path):
    """World where it fails: a throwaway test script that names the throwaway screenshot keeps it (and is
    itself moved), so the pair never leaves."""
    sb = store.sandbox_root
    sysdir = tmp_path / "system"
    t0 = time.time()
    TS.note_created(sb / "shot.png", "screenshot", "r1")
    (sb / "shot.png").write_bytes(b"PNG")
    TS.note_created(sb / "test_probe.py", "test", "r1")
    (sb / "test_probe.py").write_text("open('shot.png')\n")
    TS.finish_turn("r1", "Done.", "check the page", sb, sysdir, now=t0, store=store)
    assert sorted(TS.sweep_due(sb, sysdir, now=t0 + 31 * 60, store=store)) == ["shot.png", "test_probe.py"]


# ───────────────────────────── R2-W3: debris is deleted; heavy work is off the loop ─────────────────────────────

def test_a_cache_and_a_browser_profile_are_never_copied_to_the_trash(store):
    """World where it fails: the tidy COPIES the debris list to the 30-day trash — a browser profile with
    its cookies kept a month, a model cache stored twice (313 MB a month in harness h5)."""
    pid, _tid, ws = _project(store)
    _w(ws / ".browser_profile" / "Default" / "Cookies", b"session=elena")
    _w(ws / ".cache" / "huggingface" / "model.safetensors", b"\0" * 200_000)
    _w(ws / "__pycache__" / "m.pyc", b"\0" * 100)
    _shot(ws / "shot.png", b"PNG")
    res = WC.tidy_project_workspace(store, pid)
    assert res["moved"] == ["shot.png"] and len(res["deleted"]) == 4
    home = WC.project_trash_dir(store).parent
    kept = sorted(p.name for p in home.rglob("*") if p.is_file() and "project_trash" in p.parts)
    assert kept == ["shot.png"]
    assert not (ws / ".browser_profile").exists() and not (ws / ".cache").exists()


def _tool_ctx(store, pid, tmp_path):
    from ghost_agent.memory.scratchpad import Scratchpad
    return SimpleNamespace(project_store=store, scratchpad=Scratchpad(persist_path=tmp_path / "sp.db"),
                           graph_memory=None, contradiction_log=None, current_project_id=pid, llm_client=None)


class _Stop(BaseException):
    """Ends a tool call right after the tidy (nothing in the tool catches it)."""


def _thread_spy(seen, stop=False):
    real = WC.tidy_project_workspace

    def spy(*a, **k):
        seen["thread"], seen["kwargs"] = threading.current_thread(), k
        out = real(*a, **k)
        if stop:
            raise _Stop()
        return out
    return spy


def test_the_cleanup_action_tidies_in_a_thread_and_says_what_was_deleted(store, tmp_path):
    """World where it fails: `cleanup` walks the folder and copies files on the event loop (every other
    request waits); or the result calls deleted cache files "moved"."""
    from ghost_agent.tools.projects import tool_manage_projects
    pid, _tid, ws = _project(store)
    _shot(ws / "a.png", age_h=0.0)
    _w(ws / "__pycache__" / "m.pyc", age_h=0.0)
    seen = {}
    with patch.object(WC, "tidy_project_workspace", _thread_spy(seen)):
        out = json.loads(asyncio.run(tool_manage_projects(_tool_ctx(store, pid, tmp_path), action="cleanup")))
    assert seen["thread"] is not threading.main_thread() and seen["kwargs"] == {"min_age_hours": 0.0}
    assert out["moved_to_trash"] == ["a.png"] and out["deleted_cache_and_temp_files"] == ["__pycache__/m.pyc"]
    assert out["trash"] == f"system/project_trash/{time.strftime('%Y%m%d')}/{pid}/ (kept 30 days)"
    assert (WC.project_trash_dir(store).parent.parent / out["trash"].split(" ")[0] / "a.png").is_file()


def test_the_release_action_tidies_in_a_thread(store, tmp_path):
    """World where it fails: `release` runs its tidy inline on the event loop."""
    from ghost_agent.tools.projects import tool_manage_projects
    pid, tid, ws = _project(store)
    _w(ws / "index.html", b"<html></html>")
    store.register_file_artifact(tid, "index.html")
    store.update_task(tid, status="DONE", result_summary="Wrote index.html")
    _shot(ws / "a.png", age_h=0.0)
    seen = {}
    with patch.object(WC, "tidy_project_workspace", _thread_spy(seen, stop=True)):
        with pytest.raises(_Stop):
            asyncio.run(tool_manage_projects(
                _tool_ctx(store, pid, tmp_path), action="release",
                directions="Open index.html in a browser; it shows the shop page of Kos."))
    assert seen["thread"] is not threading.main_thread() and not (ws / "a.png").exists()


# ───────────────────────────── R2-W4: the screenshot record ─────────────────────────────

def test_a_record_that_does_not_parse_is_set_aside_not_replaced_by_one_row(store, tmp_path):
    """World where it fails: one screenshot is taken after a half-written record and the record becomes
    that one row — every earlier screenshot silently stops being the agent's."""
    ledger = TS._shots_ledger()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    for garbage in ('{"a": 1, "b"', "[1, 2]"):
        ledger.write_text(garbage)
        assert TS.agent_screenshot_times() == {} and ledger.read_text() == garbage      # a READER changes nothing
        TS.note_agent_screenshot(tmp_path / "new.png", t=5.0)
        aside = [p for p in ledger.parent.iterdir() if p.name.startswith(ledger.name + ".corrupt-")]
        assert any(p.read_text() == garbage for p in aside)
        assert list(TS._load_shots().values()) == [5.0]
        for p in aside:
            p.unlink()


def test_a_record_that_cannot_be_read_is_not_overwritten(store, tmp_path):
    """World where it fails: "could not read it" is taken as "it is empty" and the next note replaces it."""
    if os.geteuid() == 0:
        pytest.skip("root reads anything")
    TS.note_agent_screenshot(tmp_path / "a.png", t=1.0)
    TS.note_agent_screenshot(tmp_path / "b.png", t=2.0)
    ledger = TS._shots_ledger()
    os.chmod(ledger, 0o000)
    try:
        TS.note_agent_screenshot(tmp_path / "c.png", t=3.0)
        TS.forget_agent_screenshot(tmp_path / "a.png")
    finally:
        os.chmod(ledger, 0o600)
    assert sorted(TS._load_shots().values()) == [1.0, 2.0]


def test_every_write_has_a_temp_name_of_its_own_and_leaves_none_behind(tmp_path, monkeypatch):
    """World where it fails: two writers share `<name>.tmp` — one replaces the other's half-written file
    into place (or fails on a temp file that is already gone)."""
    ledger = tmp_path / "sys" / "rows.json"
    temps = []
    real = os.replace

    def spy(src, dst, **k):
        temps.append(str(src))
        return real(src, dst, **k)
    monkeypatch.setattr(TS.os, "replace", spy)
    TS._save(ledger, [1])
    TS._save(ledger, [2])
    assert len(set(temps)) == 2 and json.loads(ledger.read_text()) == [2]
    assert os.listdir(ledger.parent) == ["rows.json"]

    def boom(src, dst, **k):
        raise OSError("disk full")
    monkeypatch.setattr(TS.os, "replace", boom)
    with pytest.raises(OSError):
        TS._save(ledger, [3])
    assert os.listdir(ledger.parent) == ["rows.json"] and json.loads(ledger.read_text()) == [2]


def test_two_threads_noting_screenshots_lose_no_row(store, tmp_path):
    """World where it fails: the writes are not serialised, or share a temp file."""
    def note(i):
        for j in range(25):
            TS.note_agent_screenshot(tmp_path / f"s_{i}_{j}.png", t=float(j))
    ts = [threading.Thread(target=note, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(TS._load_shots()) == 100


def test_an_erase_that_keeps_the_files_keeps_the_records_about_them(tmp_path):
    """World where it fails: the owner erases the agent's memory and keeps their files — and every
    screenshot the agent took before stays for ever (the record of which pictures are the agent's went)."""
    from ghost_agent.core import erase_all as EA
    keeps_files, takes_files = EA._Eraser(tmp_path, False), EA._Eraser(tmp_path, True)
    for rel in (TS.SHOTS_LEDGER_REL.as_posix(), f"system/{TS.LEDGER_NAME}"):
        assert keeps_files.kept(rel) and not takes_files.kept(rel)


# ───────────────────────────── R2-W5: the owner can learn of it ─────────────────────────────

def test_the_done_sweep_has_an_activity_line_like_the_tidy(store):
    """World where it fails: the DONE sweep moves screenshots and nothing but a project event says so —
    or a sweep that did nothing writes a record."""
    pid, tid, ws = _project(store)
    _w(ws / "app.py", b"print(1)\n")
    store.register_file_artifact(tid, "app.py")
    assert WC.cleanup_activity_line(WC.sweep_project_workspace(store, pid)) == ""
    _shot(ws / "a.png", b"P" * 2048)
    _w(ws / "__pycache__" / "m.pyc", b"")
    line = WC.cleanup_activity_line(WC.sweep_project_workspace(store, pid))
    assert line == (f"moved 1 screenshot(s) to the trash system/project_trash/{time.strftime('%Y%m%d')}/ "
                    "(kept 30 days) and deleted 1 cache or temp file(s), 2 KB")


def test_a_trash_that_took_nothing_is_not_ok_and_is_on_the_record(store, tmp_path):
    """World where it fails: every file the trash refused is still in the folder, the status says `ok`
    and no event exists (round 1)."""
    pid, _tid, ws = _project(store)
    _shot(ws / "a.png")
    _shot(ws / "b.png")
    (tmp_path / "elsewhere").mkdir()
    os.symlink(tmp_path / "elsewhere", WC.project_trash_dir(store))        # a linked trash takes nothing
    res = WC.tidy_project_workspace(store, pid)
    assert res["status"] == "trash refused: 2 file(s) left in place" and res["moved"] == []
    ev = store.list_events(pid, event_type="workspace_tidy")
    assert len(ev) == 1 and sorted(ev[0]["payload"]["not_moved"]) == ["a.png", "b.png"]
    from ghost_agent.core.prompts import build_project_briefing
    assert "workspace_tidy  moved_to_trash=0, left_in_place=2" in build_project_briefing(store, pid, max_events=6)
    assert WC.cleanup_activity_line(res) == "moved nothing; 2 could not be moved and were left in place"
    assert WC.tidy_project_workspace(store, pid, dry_run=True)["status"] == "ok"      # a dry run asked no trash


# ───────────────────────────── R2-W6: the purge ─────────────────────────────

@pytest.mark.parametrize("cleaner", ["tidy", "sweep"])
def test_old_trash_days_go_on_every_real_pass_even_one_that_moves_nothing(store, cleaner):
    """World where it fails: the purge runs only after a pass that moved something — a quiet month and
    the "30 days" trash is kept for good."""
    pid, tid, ws = _project(store)
    _w(ws / "app.py", b"print(1)\n")
    store.register_file_artifact(tid, "app.py")
    trash = WC.project_trash_dir(store)
    old = trash / time.strftime("%Y%m%d", time.localtime(time.time() - 40 * 86400)) / pid
    young = trash / time.strftime("%Y%m%d", time.localtime(time.time() - 5 * 86400)) / pid
    for d in (old, young):
        _w(d / "shot.png")
    run = WC.tidy_project_workspace if cleaner == "tidy" else WC.sweep_project_workspace
    assert run(store, pid, dry_run=True)["deleted"] == [] and old.exists()          # a dry run purges nothing
    assert run(store, pid)["deleted"] == []
    assert not old.parent.exists() and (young / "shot.png").exists()


# ───────────────────────────── R2-W7 ─────────────────────────────

def test_a_linked_project_folder_says_what_it_is(store, tmp_path):
    """World where it fails: the status of a project whose folder is a link reads "no sandbox_root"."""
    pid, _tid, ws = _project(store)
    other = tmp_path / "other"
    ws.rename(other)
    _shot(other / "a.png")
    os.symlink(other, ws)
    for run in (WC.tidy_project_workspace, WC.sweep_project_workspace):
        assert run(store, pid)["status"] == "skipped: the project folder is a link"
    assert (other / "a.png").exists()
    assert WC.tidy_project_workspace(SimpleNamespace(sandbox_root=None), pid)["status"] == "skipped: no sandbox_root"


def test_a_failed_move_leaves_no_empty_folders_in_the_trash(store, monkeypatch):
    """World where it fails: every failed copy leaves `<day>/<project>/<folders>` behind, empty."""
    pid, _tid, ws = _project(store)
    _shot(ws / "shots" / "deep" / "a.png")

    def boom(*_a, **_k):
        raise OSError("disk full")
    monkeypatch.setattr(WC.shutil, "copyfileobj", boom)
    res = WC.tidy_project_workspace(store, pid)
    assert res["not_moved"] == ["shots/deep/a.png"] and (ws / "shots" / "deep" / "a.png").exists()
    trash = WC.project_trash_dir(store)
    assert not trash.exists() or list(trash.rglob("*")) == []


def test_the_note_counts_screenshots_and_cache_files_apart(store, tmp_path):
    """World where it fails: links and cache files are counted as "file(s) moved to the trash"."""
    pid, _tid, ws = _project(store)
    host = tmp_path / "host.txt"
    host.write_text("HOST")
    (ws / "__pycache__").mkdir()
    os.symlink(host, ws / "__pycache__" / "m.pyc")
    _w(ws / ".DS_Store")
    res = WC.tidy_project_workspace(store, pid)
    assert WC.cleanup_activity_line(res) == "deleted 2 cache or temp file(s)" and host.read_text() == "HOST"


def test_the_idle_line_counts_screenshots_and_cache_files_apart(store, tmp_path):
    """Through ``_biological_tick``. World where it fails: the idle line and the activity record say
    "moved 2 … to the trash" for one screenshot and one deleted cache file."""
    from tests.test_biological_watchdog import _make_agent
    pid, _tid, ws = _project(store)
    _shot(ws / "a.png")
    _w(ws / "__pycache__" / "m.pyc")
    agent = _make_agent(idle_seconds=1200, memory_ids=0)
    agent.context.project_store = store
    recorded = []
    agent._record_autonomous_activity = lambda phase, summary, **k: recorded.append((phase, summary))
    with patch("ghost_agent.core.dream.Dreamer"), patch("ghost_agent.core.agent.random.random", return_value=0.99):
        asyncio.run(agent._biological_tick())
    want = (f"moved 1 screenshot(s) to the trash system/project_trash/{time.strftime('%Y%m%d')}/ (kept 30 days) "
            "and deleted 1 cache or temp file(s)")
    assert [s for p, s in recorded if p == "workspace_tidy" and s.startswith(want)], recorded


def test_outside_a_project_only_the_files_own_folder_is_read(store, tmp_path, monkeypatch):
    """World where it fails: a check file at the sandbox root makes the pass read the whole sandbox —
    every project, every folder — and a mention anywhere below keeps it."""
    sb = store.sandbox_root
    pid, _tid, ws = _project(store)
    _w(ws / "README.md", b"see screenshot.png")
    _w(sb / "old_site" / "notes.md", b"see screenshot.png")
    _w(sb / "plan.md", b"nothing about pictures")
    sysdir = tmp_path / "system"
    t0 = time.time()
    TS.note_created(sb / "screenshot.png", "screenshot", "r1")
    (sb / "screenshot.png").write_bytes(b"PNG")
    TS.finish_turn("r1", "Done.", "check the page", sb, sysdir, now=t0, store=store)
    cost = Cost(monkeypatch)
    assert TS.sweep_due(sb, sysdir, now=t0 + 31 * 60, store=store) == ["screenshot.png"]
    assert [Path(f).name for f in cost.files] == ["plan.md"]


def test_a_project_source_that_cannot_be_read_keeps_the_check_file(store, tmp_path):
    """World where it fails: a source file the pass could not open is skipped as if it said nothing, and
    the picture it embeds is moved."""
    if os.geteuid() == 0:
        pytest.skip("root reads anything")
    pid, _tid, ws = _project(store)
    page = _w(ws / "index.html", b'<img src="verify_0.png">')
    sysdir = tmp_path / "system"
    t0 = time.time()
    shots, _out = _turn(store, sysdir, ws, 1, t0=t0)
    os.chmod(page, 0o000)
    try:
        assert TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store) == []
    finally:
        os.chmod(page, 0o600)
    assert shots[0].exists()
