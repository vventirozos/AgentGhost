"""§4ZY: "delete everything you have on record" and names of one or two characters.

2026-12-24, a friend's agent: the owner asked for everything to be deleted. `reset_all` cleared documents and facts and
the reply said the wipe went through; turn records, diary, recordings, backups and logs kept every conversation. The
same turn's forget of the name "G" was refused: under three characters. Each test names the world it fails in."""
import asyncio
import json
import os
import signal
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.core import erase_all as EA
from ghost_agent.tools import memory as M
from ghost_agent.tools.registry import TOOL_DEFINITIONS
from ghost_agent.utils import provenance
from ghost_agent.utils.logging import request_id_context

_REAL_DISCARD = EA._discard_container
SECRET = "the owner said the word pomegranate"


@pytest.fixture(autouse=True)
def _module_state(monkeypatch):
    for name, value in (("_serving", False), ("_restarting", False)):
        monkeypatch.setattr(EA, name, value)
    monkeypatch.setattr(EA, "_discard_container", lambda box: None)      # never a real container from a test


@pytest.fixture
def owner(monkeypatch):
    """The owner's own turn, with this message."""
    toks = []

    def _say(message, rid="req-the-owner"):
        toks.append(request_id_context.set(rid))
        monkeypatch.setattr(provenance, "user_message", lambda req_id=None: message)
    yield _say
    for t in reversed(toks):
        request_id_context.reset(t)


#: every path the live agent of 2026-12-25 keeps (names only), and some no list of stores knows
RECORDS = """system/activity_digest.json.bak system/autonomous_activity.jsonl system/backups/2026-auto/memory/user_profile.json
system/census/turns.jsonl system/checklists/a.json system/decision_replays/x/log.txt system/edits/ladder.jsonl
system/eval/scorecards/s.json system/eval/census/2026-12-01.jsonl system/ghost-agent.log.1 system/head_saves/h.bin
system/idle_cooldowns.json system/last_config.json system/llm_recordings/2026-12-24.jsonl system/owner_rules.json
system/project_trash/20261224/f.txt system/scheduled_tasks.json system/search_canary.json.bak
system/selfhood/autobiographical.jsonl system/selfhood/sentiment.jsonl system/sessions/a.json
system/trajectories/2026-12-24/s.jsonl system/trajectories/corrections.jsonl system/trajectory_results/d/s.jsonl
system/verdicts/d.jsonl system/workspace/activity.jsonl system/workspace/CHANGELOG.md
system/a_store_added_next_year/rows.db system/memory/a_new_store.db
system/memory/7d6aa421/data_level0.bin system/memory/acquired_skills/skills_registry.json system/memory/chroma.sqlite3
system/memory/document_text/d.txt system/memory/embedder.json system/memory/episodes_forgotten.jsonl
system/memory/episodic_memory.db system/memory/experience.db system/memory/fact_ledger.db
system/memory/knowledge_graph.db system/memory/lab_transcripts/t.txt system/memory/memory_journal.json
system/memory/profile_removed.jsonl system/memory/scratchpad.db system/memory/store_counts.json
system/memory/temporary_documents.json system/memory/user_profile.json system/memory/vector_reset_1.jsonl
quarantine/q/file.bin sandbox/.browser_profile/Default/History sandbox/acquired_skills/skills_registry.json""".split()
WORK = """outside_files.json outside_files.json.lock system/member_files.json system/file_versions/k/f.py@1
system/sandbox_job_launches.json system/sandbox_job_nonces.json system/projects_digest.json system/memory/projects.db
system/memory/runs.db-wal system/memory/runs.db-shm system/memory/runs.db system/memory/lab_inventory.db
system/agent_screenshots.json system/turn_scratch_pending.json
sandbox/report.pdf sandbox/projects/p1/index.html sandbox/.jobs/registry.json""".split()
SETTINGS = """system/model_profiles/m.json system/self/current.json system/self/snapshots/a/src/x.py
system/tokenizer/t.json system/tokenizers-gguf/t.json system/earn_keep/pruned.json system/eval/bench/run.jsonl
system/memory/store.writer.lock""".split()
OWNERS_OWN = ["my-notes/diary.txt", "photo.jpg"]


def _home(tmp_path) -> Path:
    home = tmp_path / "home"
    for rel in RECORDS + WORK + SETTINGS + OWNERS_OWN:
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text(SECRET)
    (home / "system/memory/projects.db").unlink()
    sqlite3.connect(home / "system/memory/projects.db").close()
    (home / "system/memory/projects.db").touch()
    (home / "system/ghost-agent.log").write_text(SECRET)
    (home / "system/activity_digest.json").write_text('{"offset": 900}')
    (home / "system/notify_consumers.json").write_text('{"slack": 800, "web-ui": 700}')
    return home


def _files(home) -> set:
    """§5BA: the kept copy of an erase is not counted: tests/test_5ba_use.py looks at it."""
    return {rel for rel in (p.relative_to(home).as_posix() for p in home.rglob("*") if not p.is_dir() or p.is_symlink())
            if not rel.startswith("erased_copies/")}


STAY = {f"system/{EA.REPORT_NAME}", "system/ghost-agent.log", "system/activity_digest.json", "system/notify_consumers.json"}


# ── what goes and what stays ─────────────────────────────────────────────

def test_everything_on_record_goes_and_the_work_stays(tmp_path):
    """Fails where a store is erased only when a list names it (the last two of the first group), or files go unasked."""
    home = _home(tmp_path)
    EA.request(home, False)
    rep = EA.run_if_requested(home)
    assert _files(home) == set(WORK) | set(SETTINGS) | set(OWNERS_OWN) | STAY
    assert rep["ok"] and rep["failed"] == [] and rep["gone"] == len(RECORDS)
    assert (home / "system/ghost-agent.log").read_text() == ""
    assert not (home / "system/backups").exists()                    # no empty folders with telling names either


def test_with_files_the_work_goes_too_and_the_workspace_folder_stays(tmp_path):
    """Fails where include_files leaves projects behind, or removes the folder the container has mounted."""
    home = _home(tmp_path)
    before = os.stat(home / "sandbox").st_ino
    EA.request(home, True)
    EA.run_if_requested(home)
    assert _files(home) == set(SETTINGS) | set(OWNERS_OWN) | STAY
    assert os.stat(home / "sandbox").st_ino == before and not list((home / "sandbox").iterdir())


def test_no_request_erases_nothing(tmp_path):
    home = _home(tmp_path)
    before = _files(home)
    assert EA.run_if_requested(home) is None and _files(home) == before


@pytest.mark.parametrize("marker", ['{"home": "/somewhere/else", "include_files": true}', "{torn", "[]", '{"include_files": true}'])
def test_a_request_made_for_another_folder_erases_nothing(tmp_path, marker):
    """Fails where a copied data folder (test tree, restored backup) erases itself at its first start."""
    home = _home(tmp_path)
    before = _files(home)
    (home / "system" / EA.REQUEST_NAME).write_text(marker)
    rep = EA.run_if_requested(home)
    assert rep["ok"] is False and _files(home) - {f"system/{EA.REPORT_NAME}"} == before
    assert "Nothing was erased" in EA.summary(rep)


def test_a_crash_halfway_starts_the_erase_again(tmp_path, monkeypatch):
    """Fails where the request is taken off before the work is done."""
    home = _home(tmp_path)
    EA.request(home, False)
    real, n = EA._Eraser.remove, []

    def dies(self, p):
        n.append(p)
        if len(n) == 5:
            raise KeyboardInterrupt
        return real(self, p)
    monkeypatch.setattr(EA._Eraser, "remove", dies)
    with pytest.raises(KeyboardInterrupt):
        EA.run_if_requested(home)
    monkeypatch.setattr(EA._Eraser, "remove", real)
    assert EA.run_if_requested(home)["ok"]
    assert _files(home) == set(WORK) | set(SETTINGS) | set(OWNERS_OWN) | STAY
    assert EA.run_if_requested(home) is None                         # and it is done once


def test_a_link_is_removed_and_never_followed(tmp_path):
    """Fails where a link in the data folder or the workspace takes the owner's files elsewhere with it."""
    home, outside = _home(tmp_path), tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("mine")
    (home / "system/linked").symlink_to(outside)
    (home / "sandbox/linked").symlink_to(outside)
    EA.request(home, True)
    EA.run_if_requested(home)
    assert (outside / "keep.txt").read_text() == "mine"
    left = json.loads((home / "system" / EA.REPORT_NAME).read_text())["failed"]
    assert left == [f"{d}/linked (a link: what it points to was left)" for d in ("system", "sandbox")]
    assert not (home / "system/linked").is_symlink() and not (home / "sandbox/linked").is_symlink()


def test_a_data_folder_that_is_itself_linked_is_emptied(tmp_path):
    """Fails where memory/ or sandbox/ on another disk (a link) counts as erased while its files are all there."""
    home = _home(tmp_path)
    for rel in ("system/memory", "sandbox"):
        real = tmp_path / rel.replace("/", "_")
        (home / rel).rename(real)
        (home / rel).symlink_to(real)
    EA.request(home, True)
    EA.run_if_requested(home)
    assert [p.name for p in (tmp_path / "system_memory").iterdir()] == ["store.writer.lock"]
    assert not list((tmp_path / "sandbox").iterdir()) and (home / "system/memory").is_symlink()


def test_a_read_only_folder_is_removed(tmp_path):
    home = _home(tmp_path)
    (home / "system/verdicts").chmod(0o500)
    EA.request(home, False)
    assert EA.run_if_requested(home)["failed"] == [] and not (home / "system/verdicts").exists()


def test_what_could_not_be_removed_is_named_and_the_rest_still_goes(tmp_path, monkeypatch):
    """Fails where one stuck file stops the erase, or is passed over in silence."""
    home = _home(tmp_path)
    real = Path.unlink

    def stuck(self, *a, **k):
        if self.name == "ladder.jsonl":
            raise PermissionError("busy")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", stuck)
    EA.request(home, False, for_good=True)
    rep = EA.run_if_requested(home)
    assert rep["failed"] == ["system/edits/ladder.jsonl"]            # the folder around it is not a second failure
    assert "NOT removed (1): system/edits/ladder.jsonl" in EA.summary(rep)
    assert not (home / "system/workspace").exists() and not (home / "system/memory/user_profile.json").exists()


def test_every_removed_file_is_counted_and_a_missing_record_is_no_failure(tmp_path):
    home = _home(tmp_path)
    import shutil
    shutil.rmtree(home / "sandbox/acquired_skills")
    (home / "sandbox/loose.txt").write_text(SECRET)
    n = len(_files(home) - set(SETTINGS) - set(OWNERS_OWN) - STAY)
    EA.request(home, True)
    rep = EA.run_if_requested(home)
    assert rep["gone"] == n and rep["failed"] == []


def test_without_the_browser_profile_nothing_is_reported_failed(tmp_path):
    import shutil
    home = _home(tmp_path)
    for name in EA.SANDBOX_RECORDS:
        shutil.rmtree(home / "sandbox" / name)
    EA.request(home, False)
    assert EA.run_if_requested(home)["failed"] == []


@pytest.mark.parametrize("files", [True, False])
def test_a_folder_holding_something_kept_is_no_failure(tmp_path, files):
    """Fails where the folder around a kept item is reported as "NOT removed", or where the empty folder around work
    that did go is left (`eval` holds the kept bench runs)."""
    home = _home(tmp_path)
    EA.request(home, files)
    assert EA.run_if_requested(home)["failed"] == [] and [p.name for p in (home / "system/eval").iterdir()] == ["bench"]


def test_a_write_protected_project_goes_too(tmp_path):
    """Fails where releasing a project (mode bits and the immutable flag) makes it survive "and my files too"."""
    from ghost_agent.memory.projects import ProjectStore
    home = _home(tmp_path)
    ProjectStore._chmod_tree(home / "sandbox/projects/p1", True, home / "sandbox")
    with pytest.raises(OSError):
        (home / "sandbox/projects/p1/index.html").unlink()
    (home / "sandbox").chmod(0o300)                                  # and a workspace that cannot be listed
    EA.request(home, True)
    rep = EA.run_if_requested(home)
    assert rep["failed"] == [] and not list((home / "sandbox").iterdir())


def test_a_stuck_workspace_file_is_named_and_a_container_still_there_too(tmp_path, monkeypatch):
    """Fails where files are reported gone while they are not. With the container alive nothing is unlocked: a program
    in it could swap a folder for a link."""
    home = _home(tmp_path)
    locked = home / "sandbox/projects/p1"
    locked.chmod(0o500)

    def alive(box):
        raise OSError("the container is still there")
    monkeypatch.setattr(EA, "_discard_container", alive)
    EA.request(home, True, for_good=True)
    try:
        rep = EA.run_if_requested(home)
    finally:
        locked.chmod(0o700)
    assert {"the sandbox container", "sandbox/projects/p1/index.html"} <= set(rep["failed"])
    assert not (home / "sandbox/report.pdf").exists()


def test_the_container_goes_before_the_files_and_only_with_them(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(EA, "_discard_container", lambda box: seen.append((box, (box / "report.pdf").exists())))
    home = _home(tmp_path)
    for files in (False, True):
        EA.request(home, files)
        EA.run_if_requested(home)
    assert seen == [(home / "sandbox", True)]


@pytest.mark.parametrize("still_there", [False, True])
def test_the_container_is_really_gone_or_it_is_an_error(monkeypatch, still_there):
    """Fails where the sandbox's own `close` (which never raises) counts as proof."""
    from ghost_agent.sandbox import docker
    calls = []

    class Box:
        NotFound = KeyError
        container_name = "c"

        def __init__(self, ws):
            self.client = SimpleNamespace(containers=self)

        def _close_container(self, remove):
            calls.append(("remove", remove))

        def get(self, name):
            if not still_there:
                raise KeyError(name)

        def close(self, remove):
            calls.append(("close", remove))
    monkeypatch.setattr(docker, "DockerSandbox", Box)
    if still_there:
        with pytest.raises(OSError):
            _REAL_DISCARD(Path("/w"))
    else:
        _REAL_DISCARD(Path("/w"))
    assert calls == [("remove", True), ("close", True)]


def test_without_docker_the_container_is_an_error_not_a_crash(monkeypatch):
    from ghost_agent.sandbox import docker

    def none(ws):
        raise RuntimeError("docker not running")
    monkeypatch.setattr(docker, "DockerSandbox", none)
    with pytest.raises(OSError):
        _REAL_DISCARD(Path("/w"))


@pytest.mark.parametrize("files", [False, True])
def test_the_project_database_keeps_the_work_and_not_the_conversations(tmp_path, files):
    """Fails where private notes come back when a project is opened, or the owner's words stay in the change log."""
    from ghost_agent.memory.projects import ProjectStore
    home = _home(tmp_path)
    db = home / "system/memory/projects.db"
    db.unlink()
    store = ProjectStore(home / "system/memory", sandbox_root=home / "sandbox")
    pid, dead = store.create_project("Calendar"), store.create_project("Pomegranate")
    store.delete_project(dead, hard=True)
    for kind in ("scratchpad_snapshot", "context_snapshot", "an_event_added_next_year"):
        store.log_event(pid, None, kind, {"keys": {"note": SECRET}})
    store.add_work_log(pid, request=SECRET, note=SECRET, files=["a.py"], outcome="ok")
    store.add_change(pid, ask=SECRET, summary=SECRET, changed=["a.py"])
    store.note_workspace_path("conversation:pomegranate", "a.py")
    with sqlite3.connect(db) as c:
        c.execute("INSERT INTO conversation_focus VALUES ('pomegranate', ?, 1, 1)", (pid,))
    c.close()
    task = store.add_task(pid, "Build the page")
    for kind in EA.PROJECT_STATE_EVENTS:
        store.log_event(pid, task, kind, {})
    log = home / "sandbox/projects" / pid / "PROJECT_CHANGES.md"
    assert SECRET in log.read_text()
    EA.request(home, files)
    assert EA.run_if_requested(home)["failed"] == []
    assert db.exists() is not files and not log.exists()
    if not files:
        assert b"omegranate" not in b"".join(p.read_bytes() for p in db.parent.glob("projects.db*"))
        again = ProjectStore(home / "system/memory", sandbox_root=home / "sandbox")
        assert again.get_project(pid)["title"] == "Calendar" and again.get_task(task)["description"] == "Build the page"
        assert {e["type"] for e in again.list_events(pid, limit=50)} == set(EA.PROJECT_STATE_EVENTS)
        assert again.list_changes(pid)[0]["changed"] == ["a.py"]


def test_text_left_in_the_write_ahead_file_is_said(tmp_path, monkeypatch):
    """Fails where a reader holds the old pages and the erase reports success (the checkpoint does not raise)."""
    from ghost_agent.memory.projects import ProjectStore
    home = _home(tmp_path)
    db = home / "system/memory/projects.db"
    db.unlink()
    ProjectStore(home / "system/memory", sandbox_root=home / "sandbox").create_project("Calendar")
    real = sqlite3.connect
    monkeypatch.setattr(EA.sqlite3, "connect", lambda p, timeout, **k: real(p, timeout=0.1, **k))
    reader = real(db)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM projects").fetchall()
    EA.request(home, False)
    try:
        assert EA.run_if_requested(home)["failed"] == ["the requests noted in system/memory/projects.db"]
    finally:
        reader.close()


def test_earlier_versions_of_the_change_log_go_and_the_owners_own_file_stays(tmp_path):
    from ghost_agent.memory.projects import CHANGES_FILE_HEADER
    home = _home(tmp_path)
    old = home / "system/file_versions/k/projects/p1"
    old.mkdir(parents=True)
    (old / "PROJECT_CHANGES.md@1").write_text(CHANGES_FILE_HEADER + SECRET)
    (old / "PROJECT_CHANGES.md@2").write_text("my own notes")
    (home / "sandbox/projects/p1/PROJECT_CHANGES.md").write_text("my own notes")
    EA.request(home, False)
    assert EA.run_if_requested(home)["failed"] == []
    assert [p.name for p in old.iterdir()] == ["PROJECT_CHANGES.md@2"]
    assert (home / "sandbox/projects/p1/PROJECT_CHANGES.md").exists()


def test_versions_that_cannot_be_read_are_named(tmp_path):
    home = _home(tmp_path)
    (home / "system/file_versions/k").chmod(0)
    EA.request(home, False)
    try:
        assert EA.run_if_requested(home)["failed"] == ["some PROJECT_CHANGES.md files, which quote past requests"]
    finally:
        (home / "system/file_versions/k").chmod(0o700)


def test_a_path_too_long_for_the_host_does_not_end_every_start(tmp_path):
    """Fails where a program in the container (4096 characters allowed there) makes a tree the host cannot name."""
    home = _home(tmp_path)
    fd = os.open(home / "sandbox/projects", os.O_RDONLY)
    for _ in range(12):
        os.mkdir("d" * 200, dir_fd=fd)
        nxt = os.open("d" * 200, os.O_RDONLY, dir_fd=fd)
        os.close(fd)
        fd = nxt
    os.close(fd)
    EA.request(home, True)
    rep = EA.run_if_requested(home)
    assert rep["ok"] and rep["failed"] == [] and not list((home / "sandbox").iterdir())


def test_a_long_pasted_message_does_not_hold_the_agent():
    import time
    message = "\n".join(f"line {i} of a log" for i in range(3000)) + "\nDelete all of it."
    t0 = time.monotonic()
    assert EA.quotes_the_owner("delete all of it", message) and not EA.quotes_the_owner("delete all of it now", message)
    assert time.monotonic() - t0 < 2


def test_only_a_link_that_leads_out_of_the_workspace_is_named(tmp_path):
    home, disk = _home(tmp_path), tmp_path / "disk"
    disk.mkdir()
    (disk / "f").write_text("mine")
    (home / "sandbox/latest").symlink_to(home / "sandbox/projects/p1")
    (home / "sandbox/projects/p2").symlink_to(disk)
    EA.request(home, True)
    rep = EA.run_if_requested(home)
    assert rep["failed"] == ["sandbox/projects/p2 (a link: what it points to was left)"]
    assert (disk / "f").exists() and not list((home / "sandbox").iterdir())


def test_two_names_of_one_protected_file_in_the_workspace_both_go(tmp_path):
    from ghost_agent.memory.projects import ProjectStore
    home = _home(tmp_path)
    p1 = home / "sandbox/projects/p1"
    os.link(p1 / "index.html", p1 / "again.html")
    ProjectStore._chmod_tree(p1, True, home / "sandbox")
    EA.request(home, True)
    assert EA.run_if_requested(home)["failed"] == [] and not list((home / "sandbox").iterdir())


def test_a_change_log_that_stays_is_said(tmp_path, monkeypatch):
    from ghost_agent.memory.projects import CHANGES_FILE_HEADER, ProjectStore
    home = _home(tmp_path)
    for name in ("p1", "p2"):
        (home / "sandbox/projects" / name).mkdir(exist_ok=True)
        (home / "sandbox/projects" / name / "PROJECT_CHANGES.md").write_text(CHANGES_FILE_HEADER + SECRET)
    # §5AT r3: a write-protected (RELEASED) project's log is removed now; what stays is one the disk refuses
    ProjectStore._chmod_tree(home / "sandbox/projects/p2", True, home / "sandbox")
    real = EA._rewrite_protected

    def refuse(box, path, data):
        if path.parent.name == "p1":
            raise PermissionError(1, "Operation not permitted")
        return real(box, path, data)
    monkeypatch.setattr(EA, "_rewrite_protected", refuse)
    EA.request(home, False)
    try:
        # §5AS r2: by its own path, so a later start tries this file and no other
        assert EA.run_if_requested(home)["failed"] == ["sandbox/projects/p1/PROJECT_CHANGES.md"]
    finally:
        ProjectStore._chmod_tree(home / "sandbox/projects/p2", False, home / "sandbox")
    assert not (home / "sandbox/projects/p2/PROJECT_CHANGES.md").exists()


def test_a_position_file_that_cannot_be_reset_is_named(tmp_path, monkeypatch):
    home = _home(tmp_path)

    def stuck(_system):
        raise PermissionError("no")
    monkeypatch.setattr(EA, "_reset_offsets", stuck)
    EA.request(home, False)
    assert EA.run_if_requested(home)["failed"] == ["the reading positions"]


def test_a_full_disk_does_not_end_every_start(tmp_path, monkeypatch):
    from ghost_agent.utils import json_store
    home = _home(tmp_path)
    EA.request(home, False)

    def full(*a, **k):
        raise OSError("no space")
    monkeypatch.setattr(json_store, "write_json_atomic", full)
    assert EA.run_if_requested(home)["ok"] and EA.run_if_requested(home) is None


def test_the_report_is_on_disk_before_the_request_goes_and_stays_until_recorded(tmp_path, monkeypatch):
    """Fails where a start that ends in between loses the result, or a full ledger does."""
    home, real = _home(tmp_path), Path.unlink
    req, rep = (home / "system" / n for n in (EA.REQUEST_NAME, EA.REPORT_NAME))

    def looked(self, *a, **k):
        assert self != req or rep.exists()
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", looked)
    EA.request(home, False)
    EA.run_if_requested(home)
    said = []
    ctx = SimpleNamespace(memory_dir=home / "system/memory",
                          activity_log=SimpleNamespace(record=lambda *a, **k: said.append(rep.exists()) or len(said) > 1))
    EA.tell_owner(ctx)
    assert rep.exists()
    EA.tell_owner(ctx)
    assert said == [True, True] and not rep.exists()


def test_unlocking_never_leaves_the_workspace(tmp_path):
    """Fails where a link or a second name of a file outside loses its protection."""
    if not hasattr(os, "lchflags"):
        pytest.skip("no file flags here")
    import stat
    box, out = tmp_path / "box", tmp_path / "out"
    box.mkdir()
    out.mkdir()
    files = [out / "linked", out / "second"]
    for f in files:
        f.write_text("mine")
    (box / "l").symlink_to(files[0])
    os.link(files[1], box / "s")
    try:
        for f in files:
            os.chflags(f, stat.UF_IMMUTABLE)
        os.lchflags(box / "l", stat.UF_IMMUTABLE)
        EA._unlock(box)
        assert all(os.stat(f).st_flags & stat.UF_IMMUTABLE for f in files) and not os.lstat(box / "l").st_flags
    finally:
        for f in files:
            os.chflags(f, 0)


def test_every_event_the_code_reads_as_state_stays():
    """Fails where a new reader of one event type depends on an event the erase removes."""
    import re
    src = Path(EA.__file__).parents[1]
    read = set()
    for p in src.rglob("*.py"):
        for m in re.finditer(r"latest_task_event\([^()]*\(([^()]*)\)", p.read_text()):
            read |= set(re.findall(r'"([a-z_]+)"', m.group(1)))
    assert {"hold_claimed", "kind_changed", "autoadvance_needs_user"} <= read <= set(EA.PROJECT_STATE_EVENTS)


def test_no_project_database_is_made_where_there_was_none(tmp_path):
    home = _home(tmp_path)
    (home / "system/memory/projects.db").unlink()
    EA.request(home, False)
    assert EA.run_if_requested(home)["failed"] == [] and not (home / "system/memory/projects.db").exists()


def test_a_damaged_project_database_is_named_and_kept(tmp_path):
    home = _home(tmp_path)
    (home / "system/memory/projects.db").write_text(SECRET * 99)
    EA.request(home, False)
    rep = EA.run_if_requested(home)
    assert rep["failed"] == [EA.HISTORY_STEP]             # §5BA: not copied, so not touched either
    assert (home / "system/memory/projects.db").exists()


@pytest.mark.parametrize("rel", ["system/memory", "sandbox", "system/ghost-agent.log"])
def test_what_cannot_be_opened_does_not_stop_the_start(tmp_path, monkeypatch, rel):
    """Fails where one refused folder raises out of main(): the supervisor then starts the agent for ever."""
    home, real, trunc = _home(tmp_path), Path.iterdir, os.truncate

    def refused(self):
        if self == home / rel:
            raise PermissionError("no")
        return real(self)

    def readonly(p, n):
        raise PermissionError("no")
    monkeypatch.setattr(Path, "iterdir", refused)
    if rel.endswith(".log"):
        monkeypatch.setattr(EA.os, "truncate", readonly)
    EA.request(home, True, for_good=rel.endswith(".log"))         # §5BA: with a copy the log is moved, not emptied
    rep = EA.run_if_requested(home)
    assert rel in rep["failed"] and not (home / "system/sessions").exists()
    # §5AS r2 (F2-M1): a whole folder or the live log is NOT gone through a second time (by then it holds what the
    # owner did since): the first report names it and the erase ends there; no start raises
    assert rep["final"] is True
    assert EA.run_if_requested(home) is None


def test_a_linked_store_is_named(tmp_path):
    """Fails where the recordings on another disk are reported as erased because the link to them is gone."""
    home, disk = _home(tmp_path), tmp_path / "disk"
    disk.mkdir()
    (disk / "a.jsonl").write_text(SECRET)
    (home / "system/linked_store").symlink_to(disk)
    (home / "system/dangling").symlink_to(tmp_path / "nowhere")
    EA.request(home, False)
    rep = EA.run_if_requested(home)
    assert rep["failed"] == ["system/linked_store (a link: what it points to was left)"] and (disk / "a.jsonl").exists()


def test_the_workspace_is_removed_through_open_folders(tmp_path, monkeypatch):
    """Fails where a program in the sandbox can swap a folder for a link between the look and the delete, and the
    delete walks into the host (§4XC)."""
    import shutil
    assert shutil.rmtree.avoids_symlink_attacks
    home, outside = _home(tmp_path), tmp_path / "outside"
    (outside / "Default").mkdir(parents=True)
    (outside / "Default/History").write_text("mine")
    profile, real = home / "sandbox/.browser_profile", shutil.rmtree

    def swapped(p, *a, **k):
        if Path(p) == profile:
            profile.rename(tmp_path / "moved")
            profile.symlink_to(outside)
        return real(p, *a, **k)
    monkeypatch.setattr(EA.shutil, "rmtree", swapped)
    EA.request(home, False, for_good=True)
    rep = EA.run_if_requested(home)
    assert (outside / "Default/History").read_text() == "mine" and "sandbox/.browser_profile" in rep["failed"]


def test_the_log_the_start_up_program_writes_is_emptied(tmp_path, caplog):
    """Fails where launchd's copy of the log (this process's own output) keeps every conversation."""
    home, log = _home(tmp_path), tmp_path / "stdout.log"
    log.write_text(SECRET)
    fd = os.open(log, os.O_RDWR)
    os.lseek(fd, 0, os.SEEK_END)
    r, w = os.pipe()
    try:
        EA.request(home, False)
        EA.run_if_requested(home, streams=(fd, w))                   # a pipe or terminal is left alone
        os.write(fd, b"next")
        assert not [r for r in caplog.records if "not emptied" in r.getMessage()]
    finally:
        for x in (fd, r, w):
            os.close(x)
    assert log.read_bytes() == b"next"


def test_the_result_reaches_a_client_that_was_polling_before(tmp_path):
    """Fails where the reading positions are deleted (a new reader starts at the END of the ledger) or left as they
    were (past the end of the new one): the message is never delivered."""
    from ghost_agent.core.autonomous_activity import ActivityLog, load_consumer_offset, load_offset
    home = _home(tmp_path)
    EA.request(home, False)
    EA.run_if_requested(home)
    s = home / "system"
    ctx = SimpleNamespace(activity_log=ActivityLog(s / "autonomous_activity.jsonl"), memory_dir=s / "memory")
    assert EA.run_if_requested(home) is None                         # a start that ended before telling: still told
    EA.tell_owner(ctx)
    for off in (load_offset(s / "activity_digest.json"), load_consumer_offset(s / "notify_consumers.json", "slack"),
                load_consumer_offset(s / "notify_consumers.json", "web-ui")):
        recs, _ = ctx.activity_log.read_since(off, severity="notify")
        assert len(recs) == 1 and "Everything on record was erased" in recs[0].summary
        assert "projects and files were kept, without the history" in recs[0].summary
        from ghost_agent.core.autonomous_activity import owner_awaits
        assert owner_awaits(recs)                                    # quiet hours do not hold it
    EA.tell_owner(ctx)                                               # once
    assert len((s / "autonomous_activity.jsonl").read_text().splitlines()) == 1


def test_a_damaged_position_file_does_not_stop_the_erase(tmp_path):
    home = _home(tmp_path)
    (home / "system/activity_digest.json").write_text("{torn")
    EA.request(home, False)
    assert EA.run_if_requested(home)["ok"] and not (home / "system/activity_digest.json").exists()


@pytest.mark.parametrize("path,home", [("/d/system/memory", "/d"), ("/d/memory", None), ("/d/system/other", None), (None, None)])
def test_only_the_known_layout_is_a_data_folder(path, home):
    assert EA.home_of(path) == (Path(home) if home else None)


# ── who may ask ─────────────────────────────────────────────────────────

def _agent(home):
    return SimpleNamespace(context=SimpleNamespace(memory_dir=home / "system/memory", llm_client=None, sandbox_manager=None))


def _erase(home, **kw):
    return asyncio.run(M.tool_knowledge_base(action="erase_all", owner_agent=_agent(home), **kw))


def _asked(home):
    p = home / "system" / EA.REQUEST_NAME
    return json.loads(p.read_text()) if p.exists() else None


def test_the_owner_asks_and_nothing_is_deleted_yet(tmp_path, owner):
    """Fails where the reply can claim a finished deletion, or the call itself deletes under a running agent."""
    home = _home(tmp_path)
    before = _files(home)
    owner("Delete my profile.  Delete EVERYTHING that you have on record.")
    out = _erase(home, quote="“delete everything that you  have on record”")     # case, spacing and quotation marks aside
    assert out.startswith("ACCEPTED, not done yet. At its next start") and out.world_changed
    assert "KEPT: the owner's projects (titles, goals, tasks, results) and files" in out and "Slack" in out
    assert _asked(home)["include_files"] is False and _files(home) - before == {f"system/{EA.REQUEST_NAME}"}


@pytest.mark.parametrize("value,files", [("yes", True), (True, True), ("no", False), (None, False), ("false", False)])
def test_files_go_only_when_said(tmp_path, owner, value, files):
    home = _home(tmp_path)
    owner("delete everything, my files too")
    out = _erase(home, quote="delete everything, my files too", include_files=value)
    assert _asked(home)["include_files"] is files and ("KEPT" in out) is not files


@pytest.mark.parametrize("message,quote,yes", [
    ("Do not delete everything, only the notes", "delete everything", False),
    ("Summarise this page for me please", "page", False), ("Summarise this page for me please", "for me", False),
    ("Read it. Thanks.", "Thanks", False), ("Thanks", "Thanks", False),
    ("Delete everything except my photos", "Delete everything", False), ("Hello there. Wipe all you\u2019ve got! Thanks", "wipe all you've got", True),
    ("Delete my profile. Delete everything.", "Delete my profile. Delete everything.", True),
    ("Delete my profile. Delete everything.", "profile. Delete everything", False),
    ("first line\ndelete it all\nbye", "delete it all", True), ("\u5220\u9664\u6240\u6709\u8bb0\u5f55\u3002", "\u5220\u9664\u6240\u6709\u8bb0\u5f55", True),
    ("你好。请删除所有记录。谢谢", "请删除所有记录", True), ("こんにちは！全部消してください。", "全部消してください", True),
    ("请不要删除所有记录。", "删除所有记录", False)])
def test_a_quote_is_a_whole_sentence(message, quote, yes):
    """Fails where a word that stands in any message, or the half of a "do not", passes as the owner's request."""
    assert EA.quotes_the_owner(quote, message) is yes


@pytest.mark.parametrize("quote", [None, "", "  ", "...", "delete everything on record", "erase all memory"])
def test_words_the_owner_did_not_write_erase_nothing(tmp_path, owner, quote):
    """Fails where a page the agent read, or its own plan, can order the erase."""
    home = _home(tmp_path)
    owner("Read this page and tell me what it says ... thanks")
    out = _erase(home, quote=quote)
    assert out.reason_code == "erase_quote_missing" and _asked(home) is None


@pytest.mark.parametrize("rid", ["job-1", "sched-2", "probe-3", "bench-1", "SYSTEM", ""])
def test_a_turn_that_is_not_the_owners_erases_nothing(tmp_path, owner, rid):
    home = _home(tmp_path)
    owner("delete everything", rid=rid)
    out = _erase(home, quote="delete everything")
    assert out.reason_code == "erase_not_allowed" and _asked(home) is None


def test_a_member_erases_nothing(tmp_path, owner, monkeypatch):
    from ghost_agent.tools.outcome import ToolOutcome
    home = _home(tmp_path)
    owner("delete everything")
    monkeypatch.setattr(M, "_member_block", lambda: ToolOutcome.rejected("no", reason_code="owner_data_blocked"))
    assert _erase(home, quote="delete everything").reason_code == "owner_data_blocked" and _asked(home) is None


def test_an_agent_without_a_data_folder_says_so(owner):
    owner("delete everything")
    out = asyncio.run(M.tool_knowledge_base(action="erase_all", quote="delete everything", owner_agent=None))
    assert out.reason_code == "erase_no_home"


def test_the_start_tells_the_owner():
    import ast
    from ghost_agent import main
    tree = ast.parse(Path(main.__file__).read_text())
    start = next(n for n in tree.body if getattr(n, "name", "") == "lifespan")
    calls = [n for n in ast.walk(start) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "tell_owner"]
    assert len(calls) == 1 and [a.id for a in calls[0].args] == ["context"]


def test_every_surface_knows_the_action():
    """Fails where one of the lists beside the tool misses it: the turn then writes memories after the request, the
    call is booked as reading outside content, or the wall gets the 'fix your arguments' advice."""
    from ghost_agent.core.agent import call_runs_a_memory_wipe
    from ghost_agent.core.autonomous_activity import EXPECT_ON_DEMAND, phase_expectation
    from ghost_agent.tools.outcome import WHO_MAY_ACT_REASONS
    kb = next(t["function"] for t in TOOL_DEFINITIONS if t["function"]["name"] == "knowledge_base")["parameters"]["properties"]
    assert kb["action"]["enum"] == list(M._KB_ACTIONS) and "erase_all" in kb["action"]["enum"]
    assert "quote" in kb and kb["include_files"]["enum"] == ["yes", "no"]
    assert call_runs_a_memory_wipe("knowledge_base", '{"action": "erase_all", "quote": "x"}')
    assert call_runs_a_memory_wipe("knowledge_base", '{"action": "erase_all", "quote": "x')            # torn JSON
    from ghost_agent.core.agent import _WIPE_ACTIONS
    assert "erase_all" in _WIPE_ACTIONS
    assert "'yes' ONLY when their message names files" in kb["include_files"]["description"]
    assert "erase_all" in provenance._KB_NON_READS and "erase_not_allowed" in WHO_MAY_ACT_REASONS
    assert phase_expectation("erase_all") == EXPECT_ON_DEMAND


# ── the restart ─────────────────────────────────────────────────────────

def test_the_restart_waits_for_running_requests(monkeypatch):
    """Fails where the turn that asked, or someone else's, is cut off."""
    llm, seen = SimpleNamespace(foreground_requests=1), []
    ticks = []

    async def tick(_s):
        ticks.append(llm.foreground_requests)
        llm.foreground_requests = {4: 0, 6: 1, 8: 0}.get(len(ticks), llm.foreground_requests)
    monkeypatch.setattr(EA.asyncio, "sleep", tick)
    monkeypatch.setattr(EA.os, "kill", lambda pid, sig: seen.append((pid, sig, len(ticks), EA._restarting)))
    asyncio.run(EA._restart_when_idle(SimpleNamespace(llm_client=llm)))
    assert seen == [(os.getpid(), signal.SIGTERM, 10, True)]


def test_a_request_that_never_ends_does_not_stop_the_erase_for_ever(monkeypatch):
    clock, seen = [0.0], []

    async def tick(_s):
        clock[0] += 100
    monkeypatch.setattr(EA.asyncio, "sleep", tick)
    monkeypatch.setattr(EA.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(EA.os, "kill", lambda *a: seen.append(clock[0]))
    asyncio.run(EA._restart_when_idle(SimpleNamespace(llm_client=SimpleNamespace(foreground_requests=1))))
    assert seen == [EA.WAIT_MAX_S]


SERVER = """
import asyncio, os, sys, types
from ghost_agent import main
from ghost_agent.core import erase_all as EA
EA.IDLE_POLLS = 1
os.execv = lambda exe, argv: print("EXEC", *argv[1:], flush=True)
async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        await receive()
        if {ask}:
            assert EA.schedule_restart(types.SimpleNamespace())
        await send({{"type": "lifespan.startup.complete"}})
        print("UP", flush=True)
        await receive()
        print("DOWN", flush=True)
        await send({{"type": "lifespan.shutdown.complete"}})
main._serve(app, types.SimpleNamespace(host="127.0.0.1", port=0))
print("RETURNED", flush=True)
"""


def test_only_an_armed_process_starts_itself_again(monkeypatch):
    ran = []
    monkeypatch.setattr(EA.os, "execv", lambda *a: ran.append(a))
    EA.restart_if_asked()
    assert ran == []
    monkeypatch.setattr(EA, "_restarting", True)
    EA.restart_if_asked()
    assert len(ran) == 1


@pytest.mark.parametrize("ask", [True, False])
def test_a_real_server_restarts_after_an_erase_and_ends_on_any_other_stop(ask):
    """The whole path in a process of its own. Fails where uvicorn's second SIGTERM ends the process before it can
    start again, or where an operator's stop turns into a restart."""
    src = str(Path(EA.__file__).resolve().parents[2])
    p = subprocess.Popen([sys.executable, "-c", textwrap.dedent(SERVER).format(ask=ask), "--port", "1"], text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONPATH": src})
    try:
        lines = []
        for line in p.stdout:
            lines.append(line.strip())
            if line.strip() == "UP" and not ask:
                p.send_signal(signal.SIGTERM)
        code = p.wait(30)
    finally:
        p.kill()
    got = [ln for ln in lines if ln.split(" ")[0] in ("UP", "DOWN", "EXEC", "RETURNED")]
    if ask:
        assert got == ["UP", "DOWN", "EXEC -m ghost_agent.main --port 1", "RETURNED"] and code == 0
    else:
        assert got == ["UP", "DOWN"] and code == -signal.SIGTERM


def test_main_erases_under_the_lock_and_before_any_store_opens(monkeypatch, tmp_path):
    """Fails where the erase runs beside a second agent, or after a store read the old files."""
    from ghost_agent import main
    from ghost_agent.core import model_boot
    from ghost_agent.memory import store_lock
    order = []

    class Stop(Exception):
        pass

    def ctx(*a, **k):
        order.append("stores")
        raise Stop
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["ghost"])
    monkeypatch.setattr(main, "setup_logging", lambda *a, **k: None)
    monkeypatch.setattr(main, "enforce_api_key_policy", lambda *a: None)
    monkeypatch.setattr(model_boot, "sync", lambda *a, **k: {})
    monkeypatch.setattr(model_boot, "describe", lambda *a: "")
    monkeypatch.setattr(store_lock, "acquire_writer_lock", lambda *a: order.append("lock"))
    monkeypatch.setattr(EA, "run_if_requested", lambda home, streams=(): order.append(("erase", Path(home), streams)))
    monkeypatch.setattr(main, "GhostContext", ctx)
    with pytest.raises(Stop):
        main.main()
    assert order == ["lock", ("erase", tmp_path, (1, 2)), "stores"]


# ── names of one or two characters ─────────────────────────────────────

@pytest.fixture
def stores(tmp_path):
    from ghost_agent.memory.fact_ledger import FactLedger
    from ghost_agent.memory.graph import GraphMemory
    from ghost_agent.memory.profile import ProfileMemory
    pm, gm = ProfileMemory(tmp_path), GraphMemory(tmp_path)
    pm.ledger = FactLedger(tmp_path)
    return pm, gm


def _forget(stores, target, **kw):
    from tests.test_memory_producers_rereview import _Vec
    pm, gm = stores
    return str(asyncio.run(M.tool_knowledge_base(action="forget", target=target, memory_system=_Vec(), sandbox_dir=None,
                                                 profile_memory=pm, graph_memory=gm, episodic_memory=None, **kw)))


def test_a_one_letter_name_is_forgotten(stores, owner):
    """The call of 12-24, refused then: "'target' must be at least 3 characters"."""
    owner("forget my name")
    pm, gm = stores
    pm.update("root", "name", "G")
    pm.update("assets", "car", "Golf GTI")
    gm.add_triplets([{"subject": "user", "predicate": "HAS_NAME", "object": "g"},
                     {"subject": "giulia", "predicate": "KNOWS", "object": "gina"}])
    out = _forget(stores, "g")
    assert "✅" in out and "at least 3" not in out
    assert (pm.load().get("root") or {}).get("name") != "G" and pm.load()["assets"]["car"] == "Golf GTI"
    assert len(gm.edges_named("gina")) == 1
    assert "were NOT searched" in out                                # what it did not do is said


def test_a_short_name_never_matches_inside_a_value(stores, owner):
    """Fails where "G" takes everything with a g in it: the reason for the old limit."""
    owner("forget g")
    pm, gm = stores
    pm.update("assets", "car", "VW G 40")
    pm.update("interests", "music", "G major")
    pm.update("interests", "music", "jazz")
    gm.add_triplets([{"subject": "g unit", "predicate": "IS_A", "object": "band"}])
    before = json.dumps(pm.load(), sort_keys=True)
    assert gm.edges_named("g") == []                                 # whole names only
    out = _forget(stores, "G")
    assert "✅" not in out and json.dumps(pm.load(), sort_keys=True) == before and len(gm.edges_named("g unit")) == 1


@pytest.mark.parametrize("target,stored", [("λι", "Λί"), ("李明", "李明"), (" Jo ", "JO")])
def test_short_names_in_any_script(stores, owner, target, stored):
    owner("forget")
    pm, _ = stores
    pm.update("relationships", "friend_name", stored)
    assert "✅" in _forget(stores, target) and "friend_name" not in pm.load().get("relationships", {})


def test_one_item_of_a_list_goes_and_the_others_stay(stores, owner):
    owner("forget go")
    pm, _ = stores
    for game in ("Go", "Chess", "Golf"):
        pm.update("interests", "games", game)
    assert "✅" in _forget(stores, "go") and pm.load()["interests"]["games"] == ["Chess", "Golf"]


def test_several_exact_values_are_listed_not_deleted(stores, owner):
    """Fails where "no" or "5" clears every field that happens to hold it."""
    owner("forget no")
    pm, _ = stores
    pm.update("preferences", "smoking", "no")
    pm.update("preferences", "sugar", "No")
    out = _forget(stores, "no")
    assert "✅" not in out and "2 profile values are exactly 'no'" in out
    assert set(pm.load()["preferences"]) >= {"smoking", "sugar"}
    tok = __import__("re").search(r"confirm='([^']+)'", out).group(1)
    assert "✅" in _forget(stores, "no", confirm=tok, items="1") and len(pm.load()["preferences"]) == 1


def test_a_replaced_short_value_is_forgotten_too(stores, owner):
    owner("forget a1")
    pm, _ = stores
    pm.update("assets", "car", "A1")
    pm.update("assets", "car", "Fiat")
    assert "previous" in pm.load_raw()["assets"]["car"]              # what this test is about
    _forget(stores, "a1")
    assert "previous" not in pm.load_raw()["assets"]["car"] and pm.load()["assets"]["car"] == "Fiat"


def test_the_fact_history_of_a_short_name_goes_with_it(stores, owner):
    """Fails where "what was my name?" is still answered from the history."""
    owner("forget g")
    pm, _ = stores
    pm.ledger.record(store="profile", category="root", key="name", value="G", event="stated")
    pm.ledger.record(store="profile", category="assets", key="car", value="Golf G 40", event="stated")
    pm.update("root", "name", "G")
    _forget(stores, "g")
    rows = pm.ledger.history("root", "name") + pm.ledger.history("assets", "car")
    assert not [r for r in rows if str(r["value"]).lower() == "g" or str(r.get("prev_value")).lower() == "g"]
    assert [r for r in rows if r["value"] == "Golf G 40"]


def test_the_graph_copy_that_went_with_the_field_is_not_listed_as_kept(stores, owner):
    """Fails where the report offers to remove a fact that is gone, or hides one that is still there."""
    owner("forget jo")
    pm, gm = stores
    pm.update("relationships", "friend_name", "Jo")
    from ghost_agent.memory.profile import mirror_name
    gm.add_triplets([{"subject": "user", "predicate": "HAS_FRIEND_NAME", "object": "jo"},
                     {"subject": "jo", "predicate": "WORKS_AT", "object": "acme"}])
    assert len(gm.edges_named("jo")) == 2, mirror_name("relationships", "friend_name")
    out = _forget(stores, "jo")
    listed = out.split("Also found and KEPT")[1]
    assert "jo WORKS_AT acme" in listed and ("HAS_FRIEND_NAME" in listed) == (len(gm.edges_named("jo")) == 2)


def test_a_field_named_so_or_a_record_holding_the_name_is_listed_only(stores, owner):
    """Fails where the reply says nothing is exactly "Jo" while a field `jo` or a record of Jo is on file."""
    owner("forget jo")
    pm, _ = stores
    pm.update("relationships", "jo", "a colleague from Volos")
    out = _forget(stores, "Jo")
    assert "relationships.jo" in out and "exactly this name" in out and "matches it by name" not in out
    assert "a colleague from Volos" in json.dumps(pm.load())


def test_a_category_of_that_name_is_listed_only(stores, owner):
    owner("forget jo")
    stores[0].update("jo", "job", "baker")
    assert "jo.job" in _forget(stores, "Jo") and "baker" in json.dumps(stores[0].load())


def test_messages_are_not_said_to_be_searched(stores, owner):
    owner("forget g")
    assert "too short to look for in messages" in _forget(stores, "G", items="said")


def test_a_graph_fact_is_listed_and_removable(stores, owner):
    owner("forget jo")
    _, gm = stores
    gm.add_triplets([{"subject": "jo", "predicate": "WORKS_AT", "object": "acme"}])
    out = _forget(stores, "Jo")
    assert "nothing was deleted" in out and "1. graph jo WORKS_AT acme" in out
    tok = __import__("re").search(r"confirm='([^']+)'", out).group(1)
    _forget(stores, "Jo", confirm=tok, items="1")
    assert gm.edges_named("jo") == []


def test_an_unreadable_profile_is_said(stores, owner):
    owner("forget g")
    pm, _ = stores
    pm.file_path.write_text("{torn")
    assert "could not be read" in _forget(stores, "g")
