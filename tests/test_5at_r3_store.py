"""§5AT round 3, store slice: a retried change entry is what its first try found, and the erase reaches a released
project's change log and a data folder behind a link."""
import os
import time

import pytest

from ghost_agent.core import erase_all as EA
from ghost_agent.memory import projects as P
from ghost_agent.memory.projects import ProjectStore
from tests import test_5at_r2_store as R2
from tests import test_5at_store as T
from tests.test_5at_r2_store import SECRET, env  # noqa: F401 — the fixture


def _site(env):
    s = env.store
    a = s.create_project("Site")
    ws = env.sb / "projects" / a
    for n in ("old1.txt", "old2.txt"):
        (ws / n).write_text(n)
        os.utime(ws / n, (time.time() - 9000,) * 2)
    T._ready(s, a)
    return s, a, ws


def _busy(s):
    real = s.add_change

    def locked(*_a, **_k):
        raise OSError("database is locked")
    s.add_change = locked
    return real


def _rows(s, a):
    return {c["req_id"]: (c["added"], c["changed"], c["removed"]) for c in s.list_changes(a, kind="change")}


@pytest.mark.parametrize("noted", [True, False])
@pytest.mark.parametrize("restart", [True, False])
def test_a_retried_entry_holds_its_own_files_only(env, noted, restart):
    """World where it fails: the retry compares the folder again — the next request's deleted and edited files
    are written under the first request too; and a change made by a shell command alone is gone after a restart."""
    s, a, ws = _site(env)
    real = _busy(s)

    def first():
        (ws / "a.txt").write_text("a")
        if noted:
            P.note_change_write(s, a, "a.txt")
    assert T._owner_request(s, a, "r3-one", first) == 0
    if restart:
        P._PENDING_CHANGES.clear()                      # the process ends; the next one still cannot write
        s = ProjectStore(env.mem, sandbox_root=env.sb)
        real = _busy(s)
        P.recover_pending_changes(s)

    def second():
        (ws / "old1.txt").unlink()
        (ws / "old2.txt").write_text("edited")
    s.add_change = real
    assert T._owner_request(s, a, "r3-two", second) >= 1
    P.flush_change_log("r3-three")
    for b in P._PENDING_CHANGES.values():
        for e in b.values():
            e["tried_at"] = 0.0
    P.flush_change_log("r3-four")
    assert _rows(s, a) == {"r3-one": (["a.txt"], [], []), "r3-two": ([], ["old2.txt"], ["old1.txt"])}
    assert not P._PENDING_CHANGES


def test_a_request_that_goes_on_after_a_failed_flush_logs_the_rest_too(env):
    """World where it fails: the first try's list is kept although the same request wrote more afterwards."""
    s, a, ws = _site(env)
    real = _busy(s)

    def write(name):
        def f():
            (ws / name).write_text(name)
            P.note_change_write(s, a, name)
        return f
    assert T._owner_request(s, a, "r3-one", write("a.txt")) == 0
    s.add_change = real
    assert T._owner_request(s, a, "r3-one", write("b.txt")) == 1
    assert _rows(s, a) == {"r3-one": (["a.txt", "b.txt"], [], [])}


def test_a_project_released_before_the_retry_still_gets_the_entry(env):
    """World where it fails: the change came before the release, its write failed, and the retry drops it."""
    s, a, ws = _site(env)
    real = _busy(s)

    def first():
        (ws / "a.txt").write_text("a")
        P.note_change_write(s, a, "a.txt")
    T._owner_request(s, a, "r3-one", first)
    s.update_project(a, status="RELEASED")
    s.add_change = real
    P.flush_change_log("r3-two")
    assert _rows(s, a) == {"r3-one": (["a.txt"], [], [])}


def test_a_change_to_a_released_project_is_still_no_entry(env):
    """World where it fails: the rule for a released project goes with the retry's exception."""
    s, a, ws = _site(env)
    s.update_project(a, status="RELEASED")

    def first():
        (ws / "a.txt").write_text("a")
        P.note_change_write(s, a, "a.txt")
    T._owner_request(s, a, "r3-one", first)
    P.flush_change_log("r3-two")
    assert _rows(s, a) == {} and not P._PENDING_CHANGES


def _log_of(ws):
    return ws / "PROJECT_CHANGES.md"


def test_the_change_log_of_a_released_project_goes_and_the_protection_stays(env):
    """World where it fails: the log is write-protected, so the erase leaves the owner's request in it."""
    a, ws = R2._released_with_a_quoting_map(env)
    try:
        env.store.set_workspace_readonly(a, False)
        _log_of(ws).write_text(f"{P.CHANGES_FILE_HEADER}\n# Changes\n{SECRET}\n")
        env.store.set_workspace_readonly(a, True)
        prot = R2._protection(ws)
        assert not prot["PROJECT_CHANGES.md"][0] & 0o222
        failed = []
        EA._remove_change_logs(env.home, failed)
        assert failed == [] and not _log_of(ws).exists()
        prot.pop("PROJECT_CHANGES.md")
        assert R2._protection(ws) == prot
    finally:
        env.store.set_workspace_readonly(a, False)


def test_a_log_that_cannot_be_removed_keeps_its_protection_and_is_named(env, monkeypatch):
    """World where it fails: the removal raises and the released project stays writable, or nothing is reported."""
    a, ws = R2._released_with_a_quoting_map(env)
    try:
        env.store.set_workspace_readonly(a, False)
        _log_of(ws).write_text(f"{P.CHANGES_FILE_HEADER}\n{SECRET}\n")
        env.store.set_workspace_readonly(a, True)
        prot, failed = R2._protection(ws), []

        def refuse(*_a, **_k):
            raise PermissionError(1, "Operation not permitted")
        monkeypatch.setattr(EA.os, "unlink", refuse)
        EA._remove_change_logs(env.home, failed)
        monkeypatch.undo()
        assert failed == [f"sandbox/projects/{a}/PROJECT_CHANGES.md"] and R2._protection(ws) == prot
    finally:
        monkeypatch.undo()
        env.store.set_workspace_readonly(a, False)


def test_an_owners_own_change_log_stays(env):
    """World where it fails: the protected removal skips the check that the file is the agent's."""
    a, ws = R2._plain_project_with_a_quoting_map(env)
    _log_of(ws).write_text("my own notes\n")
    EA._remove_change_logs(env.home, [])
    assert _log_of(ws).read_text() == "my own notes\n"


def test_the_maps_of_a_data_folder_behind_a_link_are_cleaned(env):
    """World where it fails: GHOST_HOME is a link — the step lists nothing, reports success, and the text stays."""
    _a, ws = R2._plain_project_with_a_quoting_map(env)
    link = env.tmp / "link_home"
    link.symlink_to(env.home)
    EA._strip_project_maps(link)
    assert "Markos" not in (ws / "PROJECT_MAP.md").read_text()


def test_maps_that_cannot_be_listed_are_reported(env):
    """World where it fails: `sandbox/projects` is a link, nothing is listed, and the erase says all is done."""
    R2._plain_project_with_a_quoting_map(env)
    (env.sb / "projects").rename(env.tmp / "elsewhere")
    (env.sb / "projects").symlink_to(env.tmp / "elsewhere")
    with pytest.raises(OSError, match="could not be listed"):
        EA._strip_project_maps(env.home)


def test_an_empty_or_missing_projects_folder_is_nothing_to_do(env):
    """World where it fails: a fresh install's erase reports a failure for a folder that is simply empty."""
    EA._strip_project_maps(env.home)
    (env.sb / "projects").mkdir(exist_ok=True)
    EA._strip_project_maps(env.home)
