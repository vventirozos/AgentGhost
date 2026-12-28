"""§5AT sweep slice — what the automatic cleaners may take out of a project folder.

Two decisions (operator, 2026-12-28):

* the idle tidy and every other automatic cleaner MOVES files to the 30-day host trash the DONE sweep
  uses; it never unlinks an owner-visible file, and it does not touch uploads nor anything a task, a
  task result or a change entry names;
* the DONE sweep is INVERTED: it removes only known debris (caches, the agent's own runner/temp files,
  screenshots the agent took that nothing references) and keeps everything else.

Findings pinned here: W-M1 (the tidy unlinked uploads, `temp_*.xlsx`, `*.bak`, dotfiles, logs), W-M2 (the
sweep moved away every suffix its allow-list did not know), m1 (the turn's check-file move took a
registered, README-embedded screenshot and an imported test file), m2 (the file map went on listing
moved files), m5 (an unwritable trash turned the move into a permanent delete), m6 (one source-shaped
link switched the screenshot tidy off).
"""

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import pytest

from ghost_agent.core import workspace_cleanup as WC
from ghost_agent.memory.projects import ProjectStore
from ghost_agent.tools import turn_scratch as TS


# ───────────────────────────── fixtures ─────────────────────────────

@pytest.fixture
def store(tmp_path):
    sb = tmp_path / "sandbox"
    sb.mkdir()
    return ProjectStore(tmp_path / "system" / "memory", sandbox_root=sb)


def _project(store, registered=()):
    pid = store.create_project("Kos tide report", goal="Build a tide dashboard for Kos")
    tid = store.add_task(pid, "Write the dashboard")
    ws = store.sandbox_root / "projects" / pid
    ws.mkdir(parents=True, exist_ok=True)
    for rel in registered:
        _w(ws, rel)
        store.register_file_artifact(tid, rel)
    return pid, tid, ws


def _w(ws, rel, body=b"owner bytes", age_h=48.0):
    p = ws / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    old = time.time() - age_h * 3600
    os.utime(p, (old, old))
    return p


def _shot(ws, rel, body=b"PNG of the agent", age_h=48.0):
    """A screenshot the agent's browser took: noted when it was written."""
    p = _w(ws, rel, body, age_h)
    TS.note_agent_screenshot(p, t=os.stat(p).st_mtime)
    return p


def _tree(ws):
    out = set()
    for d, dirs, files in os.walk(ws):
        for f in files + [x for x in dirs if os.path.islink(os.path.join(d, x))]:
            out.add(os.path.relpath(os.path.join(d, f), ws))
    return out


def _trash_files(store):
    tr = WC.project_trash_dir(store)
    return sorted(p for p in tr.rglob("*") if p.is_file()) if tr and tr.exists() else []


#: files of an owner's project that NO automatic cleaner may take — every one of them was taken by the
#: tidy or by the DONE sweep before §5AT (harnesses h1/h2/h3). None is registered, none is referenced.
OWNER_FILES = (
    "elena_passport_scan.jpg", "uploads/Markos scan.PNG", "portrait_final.webp", "generated_30d.png",
    "photo.heic", "raw.tiff", "Draft.PNG", "tmp_photo.jpg", "survey.gif",
    "temp_budget.xlsx", "contract.pdf.bak", ".secrets", "job_out/run.log", "train.log", "debug_notes.md",
    "temp_utils.py", "scratch_ideas.txt", "export.tmp", "core.py.swp",
    ".env", ".env.production", ".gitignore", ".htaccess", ".npmrc", ".hidden_state",
    "Procfile", "Gemfile", "Pipfile", "go.mod", "go.sum", "Cargo.lock", "yarn.lock", "CNAME", "robots",
    "App.vue", "Page.svelte", "index.php", "Main.kt", "App.swift", "analysis.ipynb", "paper.tex",
    "paper.bib", "schema.proto", "query.graphql", "main.tf", "script.lua", "model.R", "build.gradle",
    "icon.ico", "font.woff2", "font.ttf", "data.jsonl", "dump.sql.gz", "backup.tar.gz", "export.zip",
    "audio.wav", "voice_memo.mp3", "clip.mp4", "notes.org", "key.pem", "app.exe", "lib.so",
    "module.wasm", "app.jar", "data.bin", "notes", "site.webmanifest",
)

#: what a cleaner DOES take (all older than the tidy's age gate)
DEBRIS_FILES = (
    "__pycache__/app.cpython-313.pyc", "pkg/__pycache__/m.pyc", ".pytest_cache/v/cache/lastfailed",
    ".mypy_cache/3.13/x.json", ".ruff_cache/0.1/y", ".ipynb_checkpoints/a-checkpoint.ipynb",
    ".browser_profile/Default/Cookies", ".cache/pip/z", ".browser_runner.py", ".jupyter_runner.py",
    ".DS_Store", "sub/Thumbs.db", "stale.pyc", "old.pyo", ".FINDINGS.md.tmp", ".notes.txt.swp",
)


def _run_sweep_empty(store, pid, ctx):
    return WC.sweep_project_workspace(store, pid)


def _run_sweep_partial(store, pid, ctx):
    tid = store.list_tasks(pid)[0]["id"]
    ws = store.sandbox_root / "projects" / pid
    _w(ws, "app.py", b"print(1)\n")
    store.register_file_artifact(tid, "app.py")
    return WC.sweep_project_workspace(store, pid)


def _run_tidy_idle(store, pid, ctx):
    return WC.tidy_project_workspace(store, pid)


def _run_tidy_now(store, pid, ctx):
    return WC.tidy_project_workspace(store, pid, min_age_hours=0.0)


def _run_cleanup_action(store, pid, ctx):
    import asyncio
    from ghost_agent.memory.scratchpad import Scratchpad
    from ghost_agent.tools.projects import tool_manage_projects
    context = SimpleNamespace(project_store=store, scratchpad=Scratchpad(persist_path=ctx / "sp.db"),
                              graph_memory=None, contradiction_log=None, current_project_id=pid,
                              llm_client=None)
    out = json.loads(asyncio.run(tool_manage_projects(context, action="cleanup")))
    assert out["status"] == "ok", out
    return {"deleted": (out.get("moved_to_trash") or []) + (out.get("deleted_cache_and_temp_files") or [])}


#: EVERY automatic cleaner of a project folder — a new one that brings its own list fails the tables below
#: once it is added here (the DONE sweep in both registration states, the idle tidy, `cleanup`, and the
#: no-age-gate call `release` makes).
CLEANERS = {
    "done-sweep, nothing registered": _run_sweep_empty,
    "done-sweep, one file registered": _run_sweep_partial,
    "idle tidy (24 h gate)": _run_tidy_idle,
    "tidy without the age gate (release)": _run_tidy_now,
    "manage_projects action=cleanup": _run_cleanup_action,
}


# ───────────────────────────── W-M1 / W-M2: one rule, every cleaner ─────────────────────────────

@pytest.mark.parametrize("cleaner", sorted(CLEANERS))
def test_no_cleaner_takes_a_file_the_agent_did_not_make(store, tmp_path, cleaner):
    """World where it fails: a cleaner removes by suffix, by name prefix, by "unregistered picture" or by
    "not on the source allow-list" — the tidy unlinked the passport scan, `temp_budget.xlsx`, `.secrets`
    and the job's `run.log`; the DONE sweep moved `index.php`, `go.mod`, `.env`, `key.pem` … away."""
    pid, _tid, ws = _project(store)
    for rel in OWNER_FILES:
        _w(ws, rel)
    (ws / "empty_folder_of_the_owner").mkdir()
    out = tmp_path / "OUTSIDE"
    out.mkdir()
    (out / "pic.png").write_bytes(b"host")
    os.symlink(out / "pic.png", ws / "linkpic.png")
    os.symlink(out, ws / "linkdir")
    before = _tree(ws)

    res = CLEANERS[cleaner](store, pid, tmp_path)

    assert res["deleted"] == []
    assert before - _tree(ws) == set()
    assert (ws / "empty_folder_of_the_owner").is_dir()          # an empty folder of the owner's is not pruned
    assert _trash_files(store) == []
    assert sorted(os.listdir(out)) == ["pic.png"]


@pytest.mark.parametrize("cleaner", sorted(CLEANERS))
def test_every_cleaner_takes_the_same_list_and_only_the_screenshot_is_in_the_trash(store, tmp_path, cleaner):
    """World where it fails: a cleaner has a list of its own (a cache one cleaner takes and another
    leaves), or prunes nothing behind it, or unlinks the screenshot (the tidy did) — or (round 2, R2-W3)
    COPIES the debris list to the trash: a browser profile with its cookies kept 30 days, a cache twice."""
    pid, _tid, ws = _project(store)
    for rel in DEBRIS_FILES:
        _w(ws, rel, body=rel.encode())
    _shot(ws, "shots/check_1.png", b"agent screenshot")
    _w(ws, "index.html", b"<html>tides</html>")

    res = CLEANERS[cleaner](store, pid, tmp_path)

    want = set(DEBRIS_FILES) | {"shots/check_1.png"}
    assert set(res["deleted"]) == want
    assert _tree(ws) & want == set()
    assert (ws / "index.html").exists()
    assert not (ws / "__pycache__").exists() and not (ws / "shots").exists()    # emptied folders are pruned
    day = WC.project_trash_dir(store) / time.strftime("%Y%m%d") / pid
    assert [p.relative_to(day).as_posix() for p in _trash_files(store)] == ["shots/check_1.png"]
    assert (day / "shots/check_1.png").read_bytes() == b"agent screenshot"     # MOVED: the bytes are in the trash


KNOWN_DEBRIS = (
    "__pycache__/m.pyc", "a/b/__pycache__/x.cpython-313.pyc", ".pytest_cache/README.md", ".mypy_cache/x.json",
    ".ruff_cache/CACHEDIR.TAG", ".ipynb_checkpoints/n-checkpoint.ipynb", ".browser_profile/Local State",
    ".cache/hf/blob", ".browser_runner.py", "sub/.browser_runner.py", ".jupyter_runner.py", ".DS_Store",
    "assets/.DS_Store", "Thumbs.db", "m.pyc", "m.pyo", ".PROJECT_CHANGES.md.4f2a.tmp", ".report.md.tmp",
    ".app.py.swp", ".app.py.swo",
)
NOT_KNOWN_DEBRIS = (
    "temp_budget.xlsx", "tmp_photo.jpg", "scratch_notes.py", "debug_utils.py", "contract.pdf.bak", "run.log",
    "train.log", ".secrets", ".env", ".hidden.js", ".gitignore", "export.tmp", "core.py.swp", "notes.swo",
    "browser_runner.py", "jupyter_runner.py", "cache/data.bin", "pycache/m.py", "screenshot.png", "shot.jpg",
    ".git/config", ".github/workflows/ci.yml", "node_modules/x/index.js", "venv/bin/python", "data.tmp.csv",
    "Thumbs.db.txt", "ds_store", ".tmp", "my.pycx", "a.pyc.txt",
)


def test_the_known_debris_list_both_ways():
    """World where it fails: the list grows a guess (a name prefix, `.log`, `.bak`, "any dotfile") or
    loses one of the generated things it is for."""
    for rel in KNOWN_DEBRIS:
        assert WC._is_known_debris(rel) is True, rel
    for rel in NOT_KNOWN_DEBRIS:
        if rel == ".tmp":
            continue                      # a file named exactly ".tmp" IS a hidden temp file
        assert WC._is_known_debris(rel) is False, rel


def test_known_debris_is_never_registered_or_rescued_by_a_name():
    """Everything removable is also `_is_debris`: the recoveries never register it as a deliverable and a
    task that names it does not keep it. World where it fails: a removable path the recovery registers —
    the sweep would then keep a cache file as a "deliverable"."""
    for rel in KNOWN_DEBRIS:
        assert WC._is_debris(rel) is True, rel


# ───────────────────────────── the agent's screenshots ─────────────────────────────

def test_the_browser_note_is_what_makes_a_picture_the_agents(store):
    """World where it fails: the browser tool's note no longer reaches the record (nothing is ever cleaned),
    or a picture is taken without it (uploads are cleaned again)."""
    from ghost_agent.tools import browser_support as BS
    pid, _tid, ws = _project(store)
    p = ws / "verify.png"
    BS._note_shot(p)                                   # what tools/browser.py calls before the write
    p.write_bytes(b"PNG")
    assert TS.is_agent_screenshot(p, os.stat(p).st_mtime)
    assert TS.is_agent_screenshot(ws / "VERIFY.png", os.stat(p).st_mtime)        # one file on a Mac volume
    q = _w(ws, "elena.png", age_h=0)
    assert not TS.is_agent_screenshot(q, os.stat(q).st_mtime)
    res = WC.tidy_project_workspace(store, pid, min_age_hours=0.0)
    assert res["deleted"] == ["verify.png"] and q.exists()


def test_a_file_written_later_at_a_screenshots_path_is_not_the_screenshot(store):
    """World where it fails: the record is the path alone — an upload (or the owner's own picture) that
    replaced `shot.png` days later is cleaned as "the agent's screenshot"."""
    pid, _tid, ws = _project(store)
    p = _shot(ws, "shot.png", age_h=24 * 9)
    upload_t = time.time() - 24 * 3 * 3600             # replaced three days ago: far outside the write window
    p.write_bytes(b"the owner's own picture")
    os.utime(p, (upload_t, upload_t))
    older = _shot(ws, "older.png", age_h=24 * 9)
    old_t = os.stat(older).st_mtime - 3600             # a file that was ALREADY there before the note
    os.utime(older, (old_t, old_t))
    control = _shot(ws, "control.png", age_h=24 * 9)

    for run in (WC.tidy_project_workspace, WC.sweep_project_workspace):
        res = run(store, pid)
        assert "shot.png" not in res["deleted"] and "older.png" not in res["deleted"]
    assert p.read_bytes() == b"the owner's own picture" and older.exists()
    assert not control.exists()


def test_a_screenshot_the_owner_asked_for_is_the_owners(store, tmp_path):
    """The turn keeps a screenshot the reply shows or the user asked for; a day later the tidy must not take
    it. World where it fails: the kept screenshot stays on the agent's list and goes to the trash."""
    pid, _tid, ws = _project(store)
    sysdir = tmp_path / "system"
    shown, spare = ws / "tides_page.png", ws / "probe_view.png"
    for p in (shown, spare):
        TS.note_created(p, "screenshot", "req1")
        p.write_bytes(b"PNG")
    out = TS.finish_turn("req1", f"Here is the page: ![page](/api/download/projects/{pid}/tides_page.png)",
                         "show me the tide page", store.sandbox_root, sysdir, store=store)
    assert out["kept"] == [f"projects/{pid}/tides_page.png"] and out["queued"] == [f"projects/{pid}/probe_view.png"]
    res = WC.tidy_project_workspace(store, pid, min_age_hours=0.0)
    assert res["deleted"] == ["probe_view.png"] and shown.exists()


def test_a_later_turn_that_names_a_queued_screenshot_makes_it_the_owners(store, tmp_path):
    """World where it fails: the release of the queued row forgets to take the picture off the agent's list."""
    pid, _tid, ws = _project(store)
    sysdir = tmp_path / "system"
    p = ws / "probe_view.png"
    TS.note_created(p, "screenshot", "req1")
    p.write_bytes(b"PNG")
    TS.finish_turn("req1", "Done.", "check the page", store.sandbox_root, sysdir, store=store)
    TS.finish_turn("req2", "", "keep probe_view.png, I want it", store.sandbox_root, sysdir, store=store)
    assert WC.tidy_project_workspace(store, pid, min_age_hours=0.0)["deleted"] == []
    assert TS.sweep_due(store.sandbox_root, sysdir, now=time.time() + 3600, store=store) == []
    assert p.exists()


def test_a_screenshot_a_task_a_change_or_a_source_file_names_stays(store, monkeypatch):
    """"…nor anything a task, a task result or a change entry names." World where it fails: the agent's own
    screenshot goes although the work points at it."""
    pid, tid, ws = _project(store)
    _shot(ws, "results/plot.png")                      # a task result names it by path
    _shot(ws, "hero.png")                              # index.html shows it
    _shot(ws, "changed/banner.png")                    # a change entry added it
    _shot(ws, "registered.png")
    _shot(ws, "stray.png")
    _w(ws, "index.html", b'<img src="hero.png">')
    store.update_task(tid, result_summary="Rendered the chart to results/plot.png")
    store.register_file_artifact(tid, "registered.png")
    store.add_change(pid, kind="change", ask="add a banner", summary="banner added", added=["changed/banner.png"])

    for run in (lambda: WC.tidy_project_workspace(store, pid), lambda: WC.sweep_project_workspace(store, pid)):
        res = run()
        assert set(res["deleted"]) <= {"stray.png"}
    assert _tree(ws) >= {"results/plot.png", "hero.png", "changed/banner.png", "registered.png"}
    assert not (ws / "stray.png").exists()


def test_the_tidy_waits_a_day_and_the_explicit_cleanup_does_not(store):
    """World where it fails: the age gate is lost (an in-flight check picture or a live cache vanishes
    under the build) or applied to the explicit call (the owner asked NOW)."""
    pid, _tid, ws = _project(store)
    _shot(ws, "fresh.png", age_h=1)
    _w(ws, "__pycache__/m.pyc", age_h=1)
    assert WC.tidy_project_workspace(store, pid)["deleted"] == []
    assert set(WC.tidy_project_workspace(store, pid, min_age_hours=0.0)["deleted"]) == {"fresh.png", "__pycache__/m.pyc"}


# ───────────────────────────── m5: the trash is the only way out ─────────────────────────────

def test_a_file_the_trash_cannot_take_stays_where_it_is(store):
    """World where it fails: "could not move it, so delete it" — a full disk or an unwritable trash turned
    the sweep into a permanent delete (harness h5)."""
    if os.geteuid() == 0:
        pytest.skip("root writes into a read-only folder")
    pid, _tid, ws = _project(store, registered=("main.py",))
    a, b = _shot(ws, "a.png", b"AAA"), _w(ws, "__pycache__/m.pyc", b"BBB")
    tr = WC.project_trash_dir(store)
    tr.mkdir(parents=True)
    os.chmod(tr, 0o500)
    try:
        for run in (WC.sweep_project_workspace, lambda s, p: WC.tidy_project_workspace(s, p, min_age_hours=0.0)):
            res = run(store, pid)
            assert "a.png" not in res["deleted"] and res["not_moved"] == ["a.png"]
            # round 2 (R2-W5): this pinned `status == "ok"` and NO event — the owner could not learn of it
            assert res["status"] == "trash refused: 1 file(s) left in place" and res["trash"] == ""
    finally:
        os.chmod(tr, 0o700)
    assert a.read_bytes() == b"AAA" and not b.exists()            # round 2: debris needs no trash, it is deleted
    evs = [e for e in store.list_events(pid) if e["type"] in ("workspace_sweep", "workspace_tidy")]
    assert len(evs) == 2
    for e in evs:
        assert list(e["payload"])[:2] == ["moved_to_trash", "left_in_place"]
        assert e["payload"]["moved_to_trash"] == 0 and e["payload"]["left_in_place"] == 1
    marks = getattr(store, "recent_workspace_removals", None) or {}
    assert all("a.png" not in (m[1] or []) for m in marks.values())     # no "the cleanup removed it" mark


def test_a_trash_that_is_a_link_takes_nothing(store, tmp_path):
    """World where it fails: the move refuses a linked trash and the caller deletes instead."""
    pid, _tid, ws = _project(store)
    a = _shot(ws, "a.png", b"AAA")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    os.symlink(elsewhere, WC.project_trash_dir(store))
    res = WC.sweep_project_workspace(store, pid)
    assert res["not_moved"] == ["a.png"] and a.read_bytes() == b"AAA" and os.listdir(elsewhere) == []


def test_a_move_that_fails_at_the_last_step_leaves_one_copy_in_the_folder(store, monkeypatch):
    """World where it fails: the copy lands in the trash, removing the original fails, and the file is
    then both "moved" and still there — or the caller deletes the original by another route."""
    from ghost_agent.utils import host_paths as HP
    pid, _tid, ws = _project(store)
    a = _shot(ws, "a.png", b"AAA")

    def _no(*_a, **_k):
        raise PermissionError("the folder went read-only")
    monkeypatch.setattr(HP, "unlink_under", _no)
    res = WC.sweep_project_workspace(store, pid)
    assert res["not_moved"] == ["a.png"] and res["deleted"] == [] and a.read_bytes() == b"AAA"
    assert _trash_files(store) == []


def test_only_a_link_on_the_debris_list_is_unlinked_and_never_followed(store, tmp_path):
    """World where it fails: a link is followed into the trash move (a host file copied or removed), or a
    link outside the debris list is removed."""
    pid, _tid, ws = _project(store)
    host = tmp_path / "host.txt"
    host.write_bytes(b"HOST")
    (ws / "__pycache__").mkdir()
    os.symlink(host, ws / "__pycache__" / "m.pyc")
    os.symlink(host, ws / "notes.txt")
    os.symlink(host, ws / "shot.png")                  # a link now sits where the agent once took a screenshot
    TS.note_agent_screenshot(ws / "shot.png", t=os.lstat(ws / "shot.png").st_mtime)
    res = WC.sweep_project_workspace(store, pid)
    assert res["deleted"] == ["__pycache__/m.pyc"] and res["moved"] == []
    assert host.read_bytes() == b"HOST" and (ws / "notes.txt").is_symlink() and (ws / "shot.png").is_symlink()
    assert _trash_files(store) == []


# ───────────────────────────── m6: a link is not a source file ─────────────────────────────

def test_a_source_shaped_link_does_not_switch_the_screenshot_tidy_off(store):
    """World where it fails: `hosts.txt -> /etc/hosts` is refused by the no-follow read, the scan calls
    itself incomplete, and every screenshot of that project is kept on every pass, for good (harness h3 C)."""
    pid, _tid, ws = _project(store)
    _shot(ws, "old_shot.png", age_h=24 * 90)
    os.symlink("/etc/hosts", ws / "hosts.txt")
    res = WC.tidy_project_workspace(store, pid)
    assert res["deleted"] == ["old_shot.png"] and (ws / "hosts.txt").is_symlink()


def test_a_source_file_that_cannot_be_read_still_keeps_the_screenshots(store):
    """The other side of m6. World where it fails: "unreadable" is skipped like a link — the screenshot an
    unreadable index.html points at is moved away on an answer the scan could not give."""
    if os.geteuid() == 0:
        pytest.skip("root reads a mode-000 file")
    pid, _tid, ws = _project(store)
    _shot(ws, "hero.png")
    page = _w(ws, "index.html", b'<img src="hero.png">')
    os.chmod(page, 0o000)
    try:
        res = WC.tidy_project_workspace(store, pid)
    finally:
        os.chmod(page, 0o600)
    assert res["deleted"] == [] and (ws / "hero.png").exists()


# ───────────────────────────── m1: the turn's check files ─────────────────────────────

def test_a_registered_screenshot_the_readme_embeds_is_not_moved(store, tmp_path):
    """World where it fails: the turn's move goes by "the reply did not name it" alone — the project's
    registered preview picture went to a 7-day trash and the deliverable read "not on disk" (harness h3 B)."""
    pid, tid, ws = _project(store)
    sysdir = tmp_path / "system"
    registered, embedded, spare = ws / "preview.png", ws / "docs" / "flow.png", ws / "spare.png"
    (ws / "docs").mkdir()
    for p in (registered, embedded, spare):
        TS.note_created(p, "screenshot", "abcd1234")
        p.write_bytes(b"PNG")
    (ws / "README.md").write_text("# Shop\n\n![flow](docs/flow.png)\n")
    store.register_file_artifact(tid, "preview.png")
    t0 = time.time()
    out = TS.finish_turn("abcd1234", "Done, the shop page is built.", "build the shop page", store.sandbox_root,
                         sysdir, now=t0, store=store)
    # round 2 (R2-W1): the end of the turn reads no project tree — all three are queued, and the rule is
    # asked once, when the move is due
    assert len(out["queued"]) == 3 and out["kept"] == []
    moved = TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store)
    assert moved == [f"projects/{pid}/spare.png"]
    assert registered.exists() and embedded.exists() and store.missing_deliverables(pid) == set()


def test_a_check_file_that_became_part_of_the_work_is_not_moved_when_due(store, tmp_path):
    """The 30 minutes between the turn and the move. World where it fails: the rule is asked only at the
    end of the turn — a picture registered (or a script imported) afterwards is still moved."""
    pid, tid, ws = _project(store)
    sysdir = tmp_path / "system"
    late_reg, late_ref, never = ws / "late_reg.png", ws / "late_ref.png", ws / "never.png"
    late_named = ws / "results" / "plot.png"
    late_named.parent.mkdir()
    script, lonely = store.sandbox_root / "test_orders.py", store.sandbox_root / "test_lonely.py"
    for p in (late_reg, late_ref, never, late_named):
        TS.note_created(p, "screenshot", "r1")
        p.write_bytes(b"PNG")
    for p in (script, lonely):
        TS.note_created(p, "test", "r1")
        p.write_text("def test_it():\n    pass\n")
    t0 = time.time()
    out = TS.finish_turn("r1", "Done.", "check the order code", store.sandbox_root, sysdir, now=t0, store=store)
    assert len(out["queued"]) == 6
    store.update_task(tid, result_summary="Rendered the tide chart to results/plot.png")
    store.register_file_artifact(tid, "late_reg.png")
    (ws / "index.html").write_text('<img src="late_ref.png">')
    (store.sandbox_root / "orders.py").write_text("import test_orders\n")
    moved = TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store)
    assert sorted(moved) == [f"projects/{pid}/never.png", "test_lonely.py"]
    assert late_reg.exists() and late_ref.exists() and late_named.exists() and script.exists()


def test_a_check_file_stays_when_the_project_record_cannot_be_read(store, tmp_path):
    """World where it fails: "could not read what is registered" is taken as "nothing is registered" and
    the move goes ahead (every cleaner's fail-safe is the other way: unreadable ⇒ touch nothing)."""
    pid, _tid, ws = _project(store)
    sysdir = tmp_path / "system"
    p = ws / "probe_view.png"
    TS.note_created(p, "screenshot", "r1")
    p.write_bytes(b"PNG")
    t0 = time.time()
    assert TS.finish_turn("r1", "Done.", "check the page", store.sandbox_root, sysdir, now=t0,
                          store=store)["queued"] == [f"projects/{pid}/probe_view.png"]

    def boom(*_a, **_k):
        raise RuntimeError("database is locked")
    store.list_artifacts = boom
    assert TS.sweep_due(store.sandbox_root, sysdir, now=t0 + 31 * 60, store=store) == []
    assert p.exists()


def test_an_imported_root_test_file_is_kept_and_a_link_beside_it_changes_nothing(store, tmp_path):
    """World where it fails: outside a project nothing asks whether the file is used (harness h3 B moved
    `test_orders.py` out from under `orders.py`) — or a source-shaped link in the folder keeps every check
    file there for good."""
    sysdir = tmp_path / "system"
    sb = store.sandbox_root
    used, unused = sb / "test_orders.py", sb / "test_probe.py"
    for p in (used, unused):
        TS.note_created(p, "test", "r1")
        p.write_text("def test_it():\n    pass\n")
    (sb / "orders.py").write_text("import test_orders\n")
    os.symlink("/etc/hosts", sb / "hosts.txt")
    t0 = time.time()
    out = TS.finish_turn("r1", "The order checks pass.", "check the order code", sb, sysdir, now=t0, store=store)
    assert out == {"kept": [], "queued": ["test_orders.py", "test_probe.py"]}     # round 2: asked when due
    assert TS.sweep_due(sb, sysdir, now=t0 + 31 * 60, store=store) == ["test_probe.py"]
    assert used.exists() and not unused.exists()


# ───────────────────────────── m2: the file map ─────────────────────────────

def test_the_file_map_stops_listing_what_a_cleaner_moved(store):
    """World where it fails: the map and every briefing go on naming a file that is in the trash.
    (A described SCREENSHOT is never moved: PROJECT_MAP.md names it, and a file a source file names stays —
    second half of the test.)"""
    pid, _tid, ws = _project(store, registered=("app.py",))
    _w(ws, ".report.md.tmp")
    _w(ws, "tides.csv")
    _shot(ws, "check.png")
    store.describe_file(pid, ".report.md.tmp", "the report, half written")
    store.describe_file(pid, "tides.csv", "the tide table")
    store.describe_file(pid, "app.py", "the dashboard")
    store.describe_file(pid, "check.png", "what the page looked like")
    res = WC.sweep_project_workspace(store, pid)
    assert res["deleted"] == [".report.md.tmp"]
    assert sorted(store.get_file_manifest(pid)) == ["app.py", "check.png", "tides.csv"]
    on_disk = (ws / "PROJECT_MAP.md").read_text()                # the map file itself, as the sweep left it
    assert ".report.md.tmp" not in on_disk and "tides.csv" in on_disk
    assert (ws / "check.png").exists() and res["kept_referenced"] == ["check.png"]


def test_a_dry_run_changes_nothing_at_all(store):
    """World where it fails: a dry run moves, records, marks or drops a map row."""
    pid, _tid, ws = _project(store, registered=("app.py",))
    _shot(ws, "check.png")
    _w(ws, ".report.md.tmp")
    store.describe_file(pid, ".report.md.tmp", "the report, half written")
    for run in (WC.sweep_project_workspace, WC.tidy_project_workspace):
        res = run(store, pid, dry_run=True)
        assert sorted(res["deleted"]) == [".report.md.tmp", "check.png"] and res["moved"] == []
    assert (ws / "check.png").exists() and ".report.md.tmp" in store.get_file_manifest(pid)
    assert _trash_files(store) == []
    assert [e for e in store.list_events(pid) if e["type"] in ("workspace_sweep", "workspace_tidy")] == []
    assert getattr(store, "recent_workspace_removals", None) in (None, {})


# ───────────────────────────── the owner can learn what was moved ─────────────────────────────

@pytest.mark.parametrize("which", ["workspace_sweep", "workspace_tidy"])
def test_the_briefing_names_the_trash_folder_and_the_count(store, which):
    """World where it fails: the event has no reader (it had none), or its first two fields are not the
    count and the folder — the briefing shows the first two fields of an event, each cut at 40 characters."""
    from ghost_agent.core.prompts import build_project_briefing
    pid, _tid, ws = _project(store, registered=("app.py",))
    _shot(ws, "a.png")
    _shot(ws, "b.png")
    (WC.sweep_project_workspace if which == "workspace_sweep" else WC.tidy_project_workspace)(store, pid)
    # round 2 (R2-W5): as the owner finds it under the agent's data folder — `system/…`; the briefing cuts a
    # field at 40 characters, so it shows the day folder (the project's files are in `<that>/<project id>/`)
    folder = f"system/project_trash/{time.strftime('%Y%m%d')}"
    assert (WC.project_trash_dir(store).parent.parent / folder / pid / "a.png").is_file()   # the folder is real
    assert len(folder) <= 40
    ev = store.list_events(pid, event_type=which)
    assert len(ev) == 1 and list(ev[0]["payload"])[:2] == ["moved_to_trash", "trash"]
    assert ev[0]["payload"]["moved_to_trash"] == 2 and ev[0]["payload"]["trash"] == folder
    assert ev[0]["payload"]["trash_folder"] == f"{folder}/{pid}"
    assert sorted(ev[0]["payload"]["moved"]) == ["a.png", "b.png"]
    brief = build_project_briefing(store, pid, max_events=6)
    assert f"{which}  moved_to_trash=2, trash={folder}" in brief


def test_the_cleanup_action_says_where_the_files_went(store, tmp_path):
    """World where it fails: the tool result says "deleted" for files that are in the trash, or gives no
    folder."""
    import asyncio
    from ghost_agent.memory.scratchpad import Scratchpad
    from ghost_agent.tools.projects import tool_manage_projects
    pid, _tid, ws = _project(store)
    _shot(ws, "a.png")
    context = SimpleNamespace(project_store=store, scratchpad=Scratchpad(persist_path=tmp_path / "sp.db"),
                              graph_memory=None, contradiction_log=None, current_project_id=pid, llm_client=None)
    out = json.loads(asyncio.run(tool_manage_projects(context, action="cleanup")))
    assert out["moved_to_trash"] == ["a.png"] and "deleted" not in out
    assert out["trash"] == f"system/project_trash/{time.strftime('%Y%m%d')}/{pid}/ (kept 30 days)"


def test_the_idle_line_and_the_activity_record_name_the_trash_and_the_count(store):
    """Through ``_biological_tick`` with a real store. World where it fails: the idle line goes back to
    "removed N file(s)" with no folder, or the activity record (the next turn's digest) does."""
    import asyncio
    from tests.test_biological_watchdog import _make_agent
    pid, _tid, ws = _project(store)
    _shot(ws, "a.png")
    _shot(ws, "b.png")
    _w(ws, "elena_passport_scan.jpg")
    agent = _make_agent(idle_seconds=1200, memory_ids=0)
    agent.context.project_store = store
    lines, recorded = [], []
    agent._record_autonomous_activity = lambda phase, summary, **k: recorded.append((phase, summary))

    def cap(*a, **k):
        if len(a) >= 2:
            lines.append((a[0], str(a[1])))
    with patch("ghost_agent.core.dream.Dreamer"), \
         patch("ghost_agent.core.agent.pretty_log", side_effect=cap), \
         patch("ghost_agent.core.agent.random.random", return_value=0.99):
        asyncio.run(agent._biological_tick())
    want = f"moved 2 screenshot(s) to the trash system/project_trash/{time.strftime('%Y%m%d')}/ (kept 30 days)"
    idle = [c for t, c in lines if t == "Idle Cycle"]
    assert idle and want in idle[0], lines
    assert [s for p, s in recorded if p == "workspace_tidy" and want in s], recorded
    assert (ws / "elena_passport_scan.jpg").exists() and not (ws / "a.png").exists()


def test_the_idle_line_says_what_could_not_be_moved(store):
    """World where it fails: files the trash refused vanish from the idle line ("nothing to remove")."""
    if os.geteuid() == 0:
        pytest.skip("root writes into a read-only folder")
    import asyncio
    from tests.test_biological_watchdog import _make_agent
    pid, _tid, ws = _project(store)
    _shot(ws, "a.png")
    tr = WC.project_trash_dir(store)
    tr.mkdir(parents=True)
    os.chmod(tr, 0o500)
    agent = _make_agent(idle_seconds=1200, memory_ids=0)
    agent.context.project_store = store
    lines = []

    def cap(*a, **k):
        if len(a) >= 2:
            lines.append((a[0], str(a[1])))
    try:
        with patch("ghost_agent.core.dream.Dreamer"), \
             patch("ghost_agent.core.agent.pretty_log", side_effect=cap), \
             patch("ghost_agent.core.agent.random.random", return_value=0.99):
            asyncio.run(agent._biological_tick())
    finally:
        os.chmod(tr, 0o700)
    idle = [c for t, c in lines if t == "Idle Cycle"]
    assert idle and "moved nothing; 1 could not be moved and were left in place" in idle[0], lines
    assert (ws / "a.png").exists()


def test_the_note_says_what_stayed_behind():
    """World where it fails: files the trash refused are reported as moved, or not reported."""
    assert WC.tidy_note(0, [], 0, 0) == "moved nothing"
    assert WC.tidy_note(0, [], 0, 3) == "moved nothing; 3 could not be moved and were left in place"
    # round 2 (R2-W7): links and cache files are not "file(s) moved to the trash"
    assert WC.tidy_note(0, [], 0, 0, 2) == "deleted 2 cache or temp file(s)"
    assert WC.tidy_note(3, ["system/project_trash/20261228"], 2048, 1) == (
        "moved 3 screenshot(s) to the trash system/project_trash/20261228/ (kept 30 days), 2 KB; "
        "1 could not be moved and were left in place")
    assert WC.tidy_note(1, ["system/project_trash/20261228"], 0, 0, 4) == (
        "moved 1 screenshot(s) to the trash system/project_trash/20261228/ (kept 30 days) and "
        "deleted 4 cache or temp file(s)")


def test_the_reply_notice_says_moved_not_deleted(store):
    """World where it fails: a reply whose link points at a swept file tells the owner the cleanup
    "deleted" it — it is in the trash for 30 days."""
    from ghost_agent.core.agent import _drop_missing_download_links, _fresh_removal_marks
    pid, _tid, ws = _project(store)
    _shot(ws, "a.png")
    WC.sweep_project_workspace(store, pid)
    out, _ = _drop_missing_download_links(f"![s](/api/download/projects/{pid}/a.png)", store.sandbox_root,
                                          swept=_fresh_removal_marks(SimpleNamespace(project_store=store)))
    assert "moved it to the trash" in out and "deleted" not in out
