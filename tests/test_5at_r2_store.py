"""§5AT round 2, store slice: defects found INSIDE round 1's fixes.

Every test names the world in which it fails. Nothing here reads source text: each one runs the store, the tool
or the erase on a real folder and a real database and looks at what is on disk and in the rows afterwards.
"""
import gc
import json
import logging
import os
import shutil
import sqlite3
import stat
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.core import erase_all as EA
from ghost_agent.memory import projects as P
from ghost_agent.memory.projects import ProjectStore
from ghost_agent.tools import turn_scratch as TS
from ghost_agent.tools.projects import tool_manage_projects
from tests import test_5at_store as T

SECRET = "Markos owes Elena 4000 euro so add a debts page"


@pytest.fixture
def env(tmp_path):
    tmp_path = tmp_path.resolve()
    home = tmp_path / "home"
    mem, sb = home / "system" / "memory", home / "sandbox"
    sb.mkdir(parents=True)
    P._PENDING_CHANGES.clear()
    P._MOVED_SAID.clear()
    store = ProjectStore(mem, sandbox_root=sb)
    ns = SimpleNamespace(home=home, mem=mem, sb=sb, store=store, tmp=tmp_path)
    yield ns
    P._PENDING_CHANGES.clear()
    ns.__dict__.pop("store", None)              # a store a test patched holds itself: gone before the next test
    del store
    gc.collect()


def _start(env):
    """What main.py does once at start, on a new store object."""
    s = ProjectStore(env.mem, sandbox_root=env.sb)
    P.recover_pending_changes(s)
    return s


def _warnings(caplog, part):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and part in r.getMessage()]


# --------------------------------------------------------------------------- R2-S1: a start moves nothing


def test_S1_a_folder_put_back_from_the_trash_is_left_at_every_start(env, caplog, monkeypatch):
    """World where it fails: the start "finishes" the delete — a folder the operator restored by hand from the
    trash to projects/<id> goes back to the trash at every start, and is removed for good when the trash
    cannot take it."""
    s, sb = env.store, env.sb
    a = s.create_project("Thesis", goal="g")
    (sb / "projects" / a / "thesis.md").write_text("v1")
    assert s.delete_project(a, hard=True) and not (sb / "projects" / a).exists()
    trashed = T._trash(env.home)
    assert len(trashed) == 1
    shutil.copytree(trashed[0], sb / "projects" / a)
    (sb / "projects" / a / "thesis.md").write_text("v2, edited after the restore")
    before = T._tree(sb / "projects" / a)
    with caplog.at_level(logging.WARNING):
        s2 = _start(env)
    assert T._tree(sb / "projects" / a) == before and T._trash(env.home) == trashed
    said = _warnings(caplog, f"projects/{a} ")
    assert len(said) == 1, said
    assert "1 file, 0.0 MB" in said[0] and str(sb / "projects" / a) in said[0]
    assert "not listed by any project; move it to the trash or delete it yourself" in said[0]
    assert s2.finish_deleted_folders() == [a]
    # the trash refuses, and so would a removal: still nothing happens at a start
    monkeypatch.setattr(ProjectStore, "_trash_workspace", lambda self, pid, p: None)
    _start(env)
    _start(env)
    assert T._tree(sb / "projects" / a) == before and T._trash(env.home) == trashed


def test_S1_files_written_after_the_delete_are_left_and_named(env, caplog):
    """World where it fails: a job that was still running wrote its result under projects/<id> after the
    delete — the next start takes the result away."""
    s, sb = env.store, env.sb
    a, keep = s.create_project("Run"), s.create_project("Keep")
    (sb / "projects" / keep / "k.txt").write_text("k")
    s.delete_project(a, hard=True)
    n_trash = len(T._trash(env.home))
    (sb / "projects" / a / "out").mkdir(parents=True)
    (sb / "projects" / a / "out" / "result.csv").write_bytes(b"x" * (3 * 1024 * 1024))
    (sb / "projects" / a / "log.txt").write_text("three hours of work")
    (sb / "projects" / "0123456789ab").mkdir()                  # never a project of the store: not named
    with caplog.at_level(logging.WARNING):
        _start(env)
    assert (sb / "projects" / a / "out" / "result.csv").stat().st_size == 3 * 1024 * 1024
    assert (sb / "projects" / a / "log.txt").read_text() == "three hours of work"
    assert len(T._trash(env.home)) == n_trash
    assert len(_warnings(caplog, f"projects/{a} (2 files, 3.0 MB)")) == 1
    assert not _warnings(caplog, "projects/0123456789ab") and not _warnings(caplog, f"projects/{keep}")


def test_S1_a_deleted_id_that_has_a_project_again_is_not_named_and_a_link_is_left(env, caplog):
    """World where it fails: the start names (or takes) the folder of a LIVE project whose id also has a
    deleted-record; or it removes a link that sits at a deleted id's name."""
    s, sb = env.store, env.sb
    live, gone = s.create_project("Live"), s.create_project("Gone")
    (sb / "projects" / live / "k.txt").write_text("k")
    s.delete_project(gone, hard=True)
    with sqlite3.connect(env.mem / "projects.db") as c:
        c.execute("insert into deleted_projects(id, title, created_at, deleted_at) values (?, 'x', 1, 2)", (live,))
    os.symlink(live, sb / "projects" / gone)
    with caplog.at_level(logging.WARNING):
        s2 = _start(env)
    assert len(_warnings(caplog, f"projects/{gone} (a link)")) == 1 and not _warnings(caplog, f"projects/{live} ")
    assert s2.finish_deleted_folders() == [gone]
    assert (sb / "projects" / gone).is_symlink() and (sb / "projects" / live / "k.txt").read_text() == "k"


def test_S1_the_size_count_stops_at_its_limit(env, monkeypatch):
    """World where it fails: a start walks every file of a huge forgotten folder before it serves."""
    s, sb = env.store, env.sb
    a = s.create_project("Big")
    for i in range(7):
        (sb / "projects" / a / f"f{i}.txt").write_text("x")
    monkeypatch.setattr(ProjectStore, "ORPHAN_COUNT_MAX", 5)
    assert s._folder_size_text(sb / "projects" / a).startswith("more than 5 files")


def test_S1_the_owners_delete_still_takes_the_folder(env):
    """World where it fails: with the start step gone, a delete asked for again (the repair of a delete that
    was killed between the row and the folder) no longer moves the folder to the trash."""
    s, sb = env.store, env.sb
    a = s.create_project("A")
    (sb / "projects" / a / "f.txt").write_text("x")
    s._remove_project_folder = lambda *a_, **k: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        s.delete_project(a, hard=True)
    s2 = _start(env)
    assert (sb / "projects" / a / "f.txt").exists()             # the start left it
    s2.delete_project(a, hard=True)                             # the owner's own delete
    assert not (sb / "projects" / a).exists() and s2.deleted_folder(a) == "trash"
    assert [p for t in T._trash(env.home) for p in t.rglob("f.txt")]


# --------------------------------------------------------------------------- R2-S2: spellings of the folder


def _copy_data_folder(src, dst):
    """A copy of a whole data folder. The database is written out first and its side files are not copied: they
    vanish when a store object is collected, in the middle of the copy (this made these tests fail now and then)."""
    for db in Path(src).rglob("projects.db"):
        with sqlite3.connect(db) as c:
            assert c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        c.close()
    shutil.copytree(str(src), str(dst), symlinks=True, ignore=shutil.ignore_patterns("*.db-wal", "*.db-shm"))


def _mk(root, mem):
    return ProjectStore(Path(mem), sandbox_root=Path(root))


def _record(store, pid, rec):
    with sqlite3.connect(store.db_path) as c:
        c.execute("UPDATE projects SET workspace_dir = ? WHERE id = ?", (str(rec), pid))


def _base(tmp):
    real = tmp / "RealHome" / "Data"
    (real / "sandbox").mkdir(parents=True)
    st = _mk(real / "sandbox", real / "mem")
    pid = st.create_project("T", goal="g")
    (real / "sandbox" / "projects" / pid / "a.py").write_text("x")
    return real, st, pid


# each case: (store to ask, project id, the folder expected or None)
def _c_plain(tmp, ci):
    real, st, pid = _base(tmp)
    return st, pid, real / "sandbox" / "projects" / pid


def _c_trailing_slash(tmp, ci):
    real, st, pid = _base(tmp)
    _record(st, pid, str(real / "sandbox" / "projects" / pid) + "/")
    return st, pid, real / "sandbox" / "projects" / pid


def _c_case_in_a_parent(tmp, ci):
    # a disk that ignores case: the same folder. A disk that does not: `…/projects/<id>` of another place.
    real, st, pid = _base(tmp)
    _record(st, pid, str(real / "sandbox" / "projects" / pid).replace("RealHome", "realhome"))
    return st, pid, real / "sandbox" / "projects" / pid


def _c_root_in_other_case(tmp, ci):
    if not ci:
        pytest.skip("the other spelling of the root is another folder on this disk")
    real, st, pid = _base(tmp)
    other = Path(str(real / "sandbox").replace("RealHome", "realhome"))
    return _mk(other, real / "mem"), pid, other / "projects" / pid


def _linked(tmp):
    real = tmp / "RealHome" / "Data"
    (real / "sandbox").mkdir(parents=True)
    link = tmp / "LinkData"
    os.symlink(real, link)
    st = _mk(link / "sandbox", real / "mem")
    pid = st.create_project("T", goal="g")
    return real, link, st, pid


def _c_root_via_link_row_via_link(tmp, ci):
    real, link, st, pid = _linked(tmp)
    return st, pid, link / "sandbox" / "projects" / pid


def _c_root_real_row_via_link(tmp, ci):
    real, link, st, pid = _linked(tmp)
    return _mk(real / "sandbox", real / "mem"), pid, real / "sandbox" / "projects" / pid


def _c_root_via_link_row_real(tmp, ci):
    real, link, st, pid = _linked(tmp)
    _record(st, pid, real / "sandbox" / "projects" / pid)
    return st, pid, link / "sandbox" / "projects" / pid


def _c_moved_old_place_gone(tmp, ci):
    real, st, pid = _base(tmp)
    new = tmp / "NewHome" / "Data"
    new.parent.mkdir()
    shutil.move(str(real), str(new))
    return _mk(new / "sandbox", new / "mem"), pid, new / "sandbox" / "projects" / pid


def _c_copied_old_place_still_there(tmp, ci):
    real, st, pid = _base(tmp)
    new = tmp / "NewHome" / "Data"
    new.parent.mkdir()
    _copy_data_folder(real, new)
    return _mk(new / "sandbox", new / "mem"), pid, new / "sandbox" / "projects" / pid


def _c_upper_case_name(tmp, ci):
    real, st, pid = _base(tmp)
    if pid.upper() == pid:
        pytest.skip("an id without letters")
    _record(st, pid, real / "sandbox" / "projects" / pid.upper())
    return st, pid, (real / "sandbox" / "projects" / pid) if ci else None


def _c_custom_folder_in_the_sandbox(tmp, ci):
    real = tmp / "RealHome" / "Data"
    (real / "sandbox" / "myapp").mkdir(parents=True)
    st = _mk(real / "sandbox", real / "mem")
    return st, st.create_project("T", goal="g", workspace_dir=str(real / "sandbox" / "myapp")), None


def _c_relative_root_and_row(tmp, ci):
    real = tmp / "RealHome" / "Data"
    (real / "sandbox").mkdir(parents=True)
    os.chdir(real)
    st = _mk("sandbox", "mem")
    pid = st.create_project("T", goal="g")
    return st, pid, Path("sandbox") / "projects" / pid


def _c_root_absolute_row_relative(tmp, ci):
    st, pid, _ = _c_relative_root_and_row(tmp, ci)
    real = tmp / "RealHome" / "Data"
    return _mk(real / "sandbox", real / "mem"), pid, real / "sandbox" / "projects" / pid


def _c_projects_is_a_link(tmp, ci):
    real = tmp / "RealHome" / "Data"
    (real / "sandbox").mkdir(parents=True)
    other = tmp / "Vol2" / "projects"
    other.mkdir(parents=True)
    os.symlink(other, real / "sandbox" / "projects")
    st = _mk(real / "sandbox", real / "mem")
    return st, st.create_project("T", goal="g"), None


def _c_another_folder_of_this_sandbox_that_ends_alike(tmp, ci):
    real, st, pid = _base(tmp)
    (real / "sandbox" / "old" / "projects" / pid).mkdir(parents=True)
    _record(st, pid, real / "sandbox" / "old" / "projects" / pid)
    return st, pid, None


def _c_another_id_in_another_home(tmp, ci):
    real, st, pid = _base(tmp)
    _record(st, pid, tmp / "OtherHome" / "sandbox" / "projects" / "0123456789ab")
    return st, pid, None


def _c_somewhere_outside(tmp, ci):
    real, st, pid = _base(tmp)
    (tmp / "elsewhere").mkdir()
    _record(st, pid, tmp / "elsewhere")
    return st, pid, None


def _c_a_folder_named_like_the_id_elsewhere_not_under_projects(tmp, ci):
    real, st, pid = _base(tmp)
    _record(st, pid, tmp / "OtherHome" / "work" / pid)
    return st, pid, None


SPELLINGS = {f.__name__[3:]: f for f in (
    _c_plain, _c_trailing_slash, _c_case_in_a_parent, _c_root_in_other_case, _c_root_via_link_row_via_link,
    _c_root_real_row_via_link, _c_root_via_link_row_real, _c_moved_old_place_gone, _c_copied_old_place_still_there,
    _c_upper_case_name, _c_custom_folder_in_the_sandbox, _c_relative_root_and_row, _c_root_absolute_row_relative,
    _c_projects_is_a_link, _c_another_folder_of_this_sandbox_that_ends_alike, _c_another_id_in_another_home,
    _c_somewhere_outside, _c_a_folder_named_like_the_id_elsewhere_not_under_projects)}


@pytest.mark.parametrize("case", sorted(SPELLINGS))
def test_S2_every_spelling_of_the_recorded_folder(tmp_path, monkeypatch, case):
    """World where it fails: a row that spells the project's own folder another way (case in a parent, a link
    on the way, a trailing slash, a relative path) or spells it in the data folder's OLD place loses its
    workspace; or a row that names a different folder is used as the project's."""
    tmp = tmp_path.resolve()
    monkeypatch.chdir(tmp)
    P._MOVED_SAID.clear()
    (tmp / "probe").mkdir()
    ci = P._disk_ignores_case(tmp / "probe")
    assert ci == os.path.exists(tmp / "PROBE")
    st, pid, want = SPELLINGS[case](tmp, ci)
    rec = st.get_project(pid)["workspace_dir"]
    assert st.project_folder(pid, recorded=rec) == want
    assert st.ensure_workspace(pid) == want
    st.describe_file(pid, "a.py", "the thing")
    wrote = st.render_project_map(pid)
    if want is None:
        assert wrote is None
        assert not [p for p in tmp.rglob("PROJECT_MAP.md")], "a map was written for a project without a folder"
    else:
        assert Path(wrote) == want / "PROJECT_MAP.md" and (want / "PROJECT_MAP.md").is_file()
        assert st.add_change(pid, ask="x", added=["a.py"]) and (want / "PROJECT_CHANGES.md").is_file()


def test_S2_under_var_and_private_var(tmp_path):
    """World where it fails: `/var/…` and `/private/var/…` (one folder on macOS) are read as two places."""
    import tempfile
    if os.path.realpath("/var/tmp") == "/var/tmp":
        pytest.skip("/var is not a link here")
    b = Path(tempfile.mkdtemp(dir="/var/tmp"))
    try:
        (b / "sandbox").mkdir()
        st = _mk(b / "sandbox", b / "mem")
        pid = st.create_project("T", goal="g")
        assert st.ensure_workspace(pid) == b / "sandbox" / "projects" / pid
        _record(st, pid, (b / "sandbox" / "projects" / pid).resolve())
        assert st.ensure_workspace(pid) == b / "sandbox" / "projects" / pid
        st2 = _mk((b / "sandbox").resolve(), b / "mem")
        _record(st, pid, b / "sandbox" / "projects" / pid)
        assert st2.ensure_workspace(pid) == (b / "sandbox").resolve() / "projects" / pid
    finally:
        shutil.rmtree(b, ignore_errors=True)


def test_S2_a_copied_data_folder_never_touches_the_old_place_and_says_it_once(tmp_path, caplog):
    """World where it fails: after the data folder was copied to a new home the rows still spell the old one
    — the store works in the OLD home's folders (or in none), or it warns at every call."""
    tmp = tmp_path.resolve()
    P._MOVED_SAID.clear()
    real, st, pid = _base(tmp)
    pid2 = st.create_project("Second")
    new = tmp / "NewHome" / "Data"
    new.parent.mkdir()
    _copy_data_folder(real, new)
    (real / "sandbox" / "projects" / pid / "a.py").write_text("the OLD home's file")
    old = T._tree(real / "sandbox")
    s2 = _mk(new / "sandbox", new / "mem")
    with caplog.at_level(logging.WARNING):
        for p in (pid, pid2, pid, pid2):
            assert s2.ensure_workspace(p) == new / "sandbox" / "projects" / p
            assert s2.describe_file(p, "a.py", "x") and s2.add_change(p, ask="q", changed=["a.py"])
        t = s2.add_task(pid, "build")
        s2.register_file_artifact(t, "a.py", "the app")
        s2.update_task(t, status="DONE")
        s2.update_project(pid, status="RELEASED")
        assert s2.set_workspace_readonly(pid, True) > 0         # the NEW folder is the one protected
    try:
        assert not os.access(new / "sandbox" / "projects" / pid / "a.py", os.W_OK)
        assert T._tree(real / "sandbox") == old, "the old home was written to"
        assert len(_warnings(caplog, "the data folder was moved or copied")) == 1
    finally:
        s2.set_workspace_readonly(pid, False)


def test_S2_another_case_in_a_parent_is_the_folder_also_before_it_exists(tmp_path):
    """World where it fails: with the folder not made yet the disk cannot be asked, and the spellings are
    compared as plain text — on a disk that ignores case the row's `data/…` is not the root's `Data/…`."""
    tmp = tmp_path.resolve()
    real, st, pid = _base(tmp)
    if not P._disk_ignores_case(real / "sandbox"):
        pytest.skip("this disk tells the two spellings apart")
    want = real / "sandbox" / "projects" / pid
    shutil.rmtree(want)
    _record(st, pid, str(want).replace("RealHome", "realhome"))
    assert st.project_folder(pid, recorded=st.get_project(pid)["workspace_dir"]) == want
    assert st.ensure_workspace(pid) == want and want.is_dir()
    # and a folder of THIS sandbox that only ends alike stays another folder, whatever the case it is spelled in
    _record(st, pid, str(real / "sandbox" / "old" / "projects" / pid).replace("RealHome", "realhome"))
    assert st.ensure_workspace(pid) is None


def test_S2_a_link_on_the_way_is_resolved_also_before_the_folder_exists(tmp_path):
    """World where it fails: with the folder not made yet the two spellings are compared unresolved — a root
    spelled through a link and a row spelled by the real path read as two folders of one sandbox."""
    tmp = tmp_path.resolve()
    real, link, st, pid = _linked(tmp)
    want = link / "sandbox" / "projects" / pid
    shutil.rmtree(want)
    _record(st, pid, real / "sandbox" / "projects" / pid)
    assert st.project_folder(pid, recorded=st.get_project(pid)["workspace_dir"]) == want
    assert st.ensure_workspace(pid) == want and want.is_dir()


def test_S2_two_names_the_disk_gives_one_folder_are_not_a_moved_data_folder(tmp_path, caplog):
    """World where it fails: the disk is not asked — a row that spells the folder by another name of the same
    disk (macOS shows every folder under /System/Volumes/Data too) is taken for the folder of ANOTHER data
    folder, and the log says the data folder was moved."""
    tmp = tmp_path.resolve()
    P._MOVED_SAID.clear()
    real, st, pid = _base(tmp)
    want = real / "sandbox" / "projects" / pid
    other = Path("/System/Volumes/Data" + str(want))
    if not (other.is_dir() and os.path.samefile(other, want) and os.path.realpath(other) != os.path.realpath(want)):
        pytest.skip("no second name for the same folder on this disk")
    _record(st, pid, other)
    with caplog.at_level(logging.WARNING):
        assert st.ensure_workspace(pid) == want
    assert not _warnings(caplog, "the data folder was moved or copied")


def test_S2_on_a_disk_that_tells_case_apart(tmp_path, monkeypatch):
    """World where it fails: case is folded on every disk — on Linux `projects/ABC…` is another folder than
    `projects/abc…`, and a row that names it would open this one."""
    tmp = tmp_path.resolve()
    real, st, pid = _base(tmp)
    root = real / "sandbox"
    # the question itself, with the answers such a disk gives: the other spelling of the root is not there
    P._CASE_BLIND.clear()
    real_exists = os.path.exists
    monkeypatch.setattr(os.path, "exists", lambda p: False if str(p) == str(root).swapcase() else real_exists(p))
    assert P._disk_ignores_case(root) is False
    monkeypatch.undo()
    P._CASE_BLIND.clear()
    assert P._disk_ignores_case(tmp / "not-there") is False and not P._CASE_BLIND      # nothing learnt from no folder
    # and what follows from the answer "no"
    monkeypatch.setattr(P, "_disk_ignores_case", lambda r: False)
    want = root / "projects" / pid
    if pid.upper() != pid:
        shutil.rmtree(want)                                     # absent, as the upper-case folder would be there
        _record(st, pid, root / "projects" / pid.upper())
        assert st.project_folder(pid, recorded=st.get_project(pid)["workspace_dir"]) is None
    _record(st, pid, str(root / "old" / "projects" / pid).replace("RealHome", "REALHOME"))
    assert st.project_folder(pid, recorded=st.get_project(pid)["workspace_dir"]) == want   # another home there


async def test_S2_a_clone_copies_from_the_folder_here_not_from_the_old_home(tmp_path):
    """World where it fails: as the new version below, for `clone`."""
    tmp = tmp_path.resolve()
    home = tmp / "home"
    (home / "sandbox").mkdir(parents=True)
    s = ProjectStore(home / "system" / "memory", sandbox_root=home / "sandbox")
    a = s.create_project("Shop")
    (home / "sandbox" / "projects" / a / "app.py").write_text("print('the old home')")
    new = tmp / "newhome"
    _copy_data_folder(home, new)
    (new / "sandbox" / "projects" / a / "app.py").write_text("print('the new home')")
    s2 = ProjectStore(new / "system" / "memory", sandbox_root=new / "sandbox")
    out = json.loads(await tool_manage_projects(T._ctx(s2, tmp), action="clone", project_id=a,
                                                title="A copy of the site"))
    cid = (out.get("project") or {}).get("id")
    assert cid and cid != a, out
    assert (new / "sandbox" / "projects" / cid / "app.py").read_text() == "print('the new home')"


async def test_S2_a_new_version_copies_from_the_folder_here_not_from_the_old_home(tmp_path):
    """World where it fails: create_version reads the row's spelled folder — after a copy of the data folder
    the new version is filled from the OLD home's files."""
    tmp = tmp_path.resolve()
    home = tmp / "home"
    env = SimpleNamespace(home=home, mem=home / "system" / "memory", sb=home / "sandbox")
    env.sb.mkdir(parents=True)
    env.store = ProjectStore(env.mem, sandbox_root=env.sb)
    a, ws = await T._released(env, tmp)
    new = tmp / "newhome"
    _copy_data_folder(home, new)
    (new / "sandbox" / "projects" / a / "app.py").write_text("print('the new home')")
    s2 = ProjectStore(new / "system" / "memory", sandbox_root=new / "sandbox")
    out = json.loads(await tool_manage_projects(T._ctx(s2, tmp), action="create_version", project_id=a,
                                                description="next"))
    fork = new / "sandbox" / "projects" / out["project"]["id"]
    assert (fork / "app.py").read_text() == "print('the new home')"


def _copied_home(tmp, old_text, new_text, name):
    """A data folder copied to a new home, the old one still there: (store of the new one, id, old store)."""
    home = tmp / "home"
    (home / "sandbox").mkdir(parents=True)
    s = ProjectStore(home / "system" / "memory", sandbox_root=home / "sandbox")
    a = s.create_project("Shop", goal="g")
    (home / "sandbox" / "projects" / a / name).write_text(old_text)
    s.register_file_artifact(s.add_task(a, "build"), name, "")
    new = tmp / "newhome"
    _copy_data_folder(home, new)
    (new / "sandbox" / "projects" / a / name).write_text(new_text)
    return ProjectStore(new / "system" / "memory", sandbox_root=new / "sandbox"), a, home


async def test_S2_the_idle_file_descriptions_read_the_folder_here(tmp_path):
    """World where it fails: the idle pass that describes undescribed files reads them in the OLD home."""
    from ghost_agent.core.dream import Dreamer
    s, a, _home = _copied_home(tmp_path.resolve(), "the OLD text", "the NEW text", "notes.txt")
    seen = []

    class LLM:
        async def chat_completion(self, payload, **k):
            seen.append(json.dumps(payload))
            return {"choices": [{"message": {"content": '{"descriptions": ["a note"]}'}}]}
    d = Dreamer.__new__(Dreamer)
    d.context = SimpleNamespace(project_store=s, llm_client=LLM())
    await d._backfill_file_manifests("m")
    assert len(seen) == 1 and "the NEW text" in seen[0] and "the OLD text" not in seen[0]


def test_S2_the_project_concepts_read_the_folder_here(tmp_path):
    """World where it fails: the libraries linked to the project come from the OLD home's requirements.txt."""
    from ghost_agent.tools import projects as TP
    s, a, _home = _copied_home(tmp_path.resolve(), "flask\n", "numpy\n", "requirements.txt")
    got = []
    graph = SimpleNamespace(add_triplets=lambda t, *a_, **k: got.extend(t))
    TP._link_concepts_in_graph(SimpleNamespace(graph_memory=graph, project_store=s), a)
    libs = {t["object"] for t in got if t["predicate"] == "USES_LIBRARY"}
    assert "library:numpy" in libs and "library:flask" not in libs


def test_S2_the_release_check_looks_at_the_folder_here(tmp_path):
    """World where it fails: the old home is gone and the release check says the workspace does not exist,
    with every deliverable in place."""
    from ghost_agent.tools import projects as TP
    s, a, home = _copied_home(tmp_path.resolve(), "x", "x", "app.py")
    shutil.rmtree(home)
    ok, checks = TP._deliverables_check(s, a)
    assert not [c for c in checks if "does not exist" in c] and any("present" in c for c in checks), checks


def test_S2_a_record_never_opens_another_projects_folder(env):
    """World where it fails: the looser comparison lets a recorded path choose the folder — a row that records
    B's folder (or a link to it) makes A work in B's."""
    s, sb = env.store, env.sb
    a, b = s.create_project("A"), s.create_project("B")
    (sb / "projects" / b / "thesis.md").write_text("Elena's thesis")
    assert s.project_folder(a, recorded=str(sb / "projects" / b)) is None
    os.symlink(sb / "projects" / b, env.tmp / "alias")
    assert s.project_folder(a, recorded=str(env.tmp / "alias")) is None
    # a link that names A's OWN folder is A's folder, and the answer is the plain spelling
    os.symlink(sb / "projects" / a, env.tmp / "mine")
    assert s.project_folder(a, recorded=str(env.tmp / "mine")) == sb / "projects" / a
    # A's place is a link to B: the old-home rule does not open it
    shutil.rmtree(sb / "projects" / a)
    os.symlink(b, sb / "projects" / a)
    assert s.project_folder(a, recorded=str(env.tmp / "OldHome" / "sandbox" / "projects" / a)) is None
    _record(s, a, env.tmp / "OldHome" / "sandbox" / "projects" / a)
    assert s.ensure_workspace(a) is None and s.render_project_map(a) is None
    assert sorted(p.name for p in (sb / "projects" / b).iterdir()) == ["thesis.md"]


# --------------------------------------------------------------------------- R2-S3: the copy under a link


async def test_S3_a_new_version_under_a_linked_path_does_not_start_with_its_parents_log(tmp_path):
    """World where it fails: the copy names its folders by their REAL path and the rule that leaves the
    parent's change log out compares with the SPELLED one — under a link on the way (`/var` on macOS) the
    new version starts with the parent's numbered changes and its kept map."""
    tmp = tmp_path.resolve()
    (tmp / "disk" / "home" / "sandbox").mkdir(parents=True)
    os.symlink(tmp / "disk", tmp / "via")
    home = tmp / "via" / "home"
    env = SimpleNamespace(home=home, mem=home / "system" / "memory", sb=home / "sandbox")
    env.store = ProjectStore(env.mem, sandbox_root=env.sb)
    a, ws = await T._released(env, tmp)
    out = json.loads(await tool_manage_projects(T._ctx(env.store, tmp), action="create_version", project_id=a,
                                                description="next"))
    fork = env.sb / "projects" / out["project"]["id"]
    try:
        assert (fork / "app.py").read_text() == "print(1)"
        assert not (fork / "PROJECT_CHANGES.md").exists() or "basket blue" not in (fork / "PROJECT_CHANGES.md").read_text()
        assert not (fork / P.MAP_FOREIGN_NAME).exists()
        assert (fork / "PROJECT_MAP.md").read_text().startswith(f"{P.MAP_FILE_HEADER}Shop v2")
        assert (fork / "docs" / "PROJECT_MAP.md").is_file()
    finally:
        env.store.set_workspace_readonly(a, False)


# --------------------------------------------------------------------------- R2-S4 / S5: a failed entry

#: this file's own request id: `set_change_summary` looks in every store of the process that is still alive
RID = "req-r2-store-1"


def _pending_with_a_busy_store(env):
    s = env.store
    a = s.create_project("Site")
    ws = env.sb / "projects" / a
    T._ready(s, a)
    real, calls = s.add_change, {"n": 0}

    def locked(*a_, **k):
        calls["n"] += 1
        raise sqlite3.OperationalError("database is locked")
    s.add_change = locked

    def _write():
        (ws / "x.txt").write_text("x")
        P.note_change_write(s, a, "x.txt")
    assert T._owner_request(s, a, RID, _write) == 0
    return s, a, real, calls


def _on_disk(env):
    f = env.mem / P.PENDING_FILE
    return [(r["pid"], r["rid"], sorted(r["files"])) for r in json.loads(f.read_text())] if f.exists() else []


def test_S4_an_entry_that_keeps_failing_is_never_dropped(env):
    """World where it fails: after three failed writes the entry is dropped — with a busy store three other
    requests end within seconds, and the change is in no log and in no pending file."""
    s, a, real, calls = _pending_with_a_busy_store(env)
    for i in range(2, 9):
        assert P.flush_change_log(f"r{i}", "ok") == 0
        assert [e["pid"] for b in P._PENDING_CHANGES.values() for e in b.values()] == [a]
        assert _on_disk(env) == [(a, RID, ["x.txt"])]
    # the quick retries are FLUSH_MAX_ATTEMPTS in all; after that the busy store is not asked at every flush
    assert calls["n"] == P.FLUSH_MAX_ATTEMPTS
    s.add_change = real
    assert P.flush_change_log("r20", "ok") == 0 and not s.list_changes(a, kind="change")
    for b in P._PENDING_CHANGES.values():                       # an hour later
        for e in b.values():
            e["tried_at"] -= P.DEFERRED_SWEEP_MAX_AGE_S + 1
    assert P.flush_change_log("r21", "ok") == 1
    got = s.list_changes(a, kind="change")
    assert [(c["req_id"], c["added"]) for c in got] == [(RID, ["x.txt"])]
    assert not P._PENDING_CHANGES and _on_disk(env) == []


def test_S4_an_hourly_retry_that_fails_again_waits_another_hour(env):
    """World where it fails: once an entry is past the quick retries it is tried at EVERY flush (a write that
    fails and a warning with each request), or it is dropped at the first hourly failure."""
    s, a, real, calls = _pending_with_a_busy_store(env)
    for i in range(2, 6):
        P.flush_change_log(f"r{i}", "ok")
    n = calls["n"]
    for b in P._PENDING_CHANGES.values():
        for e in b.values():
            e["tried_at"] -= P.DEFERRED_SWEEP_MAX_AGE_S + 1
    P.flush_change_log("r6", "ok")
    P.flush_change_log("r7", "ok")
    assert calls["n"] == n + 1 and _on_disk(env) == [(a, RID, ["x.txt"])]


def test_S4_the_entry_is_written_at_the_next_start(env):
    """World where it fails: the kept entry lives in memory only — a restart loses it."""
    s, a, real, calls = _pending_with_a_busy_store(env)
    for i in range(2, 7):
        P.flush_change_log(f"r{i}", "ok")
    P._PENDING_CHANGES.clear()                                  # the process ends
    s2 = ProjectStore(env.mem, sandbox_root=env.sb)
    assert P.recover_pending_changes(s2) == 1
    got = s2.list_changes(a, kind="change")
    assert [(c["req_id"], c["added"]) for c in got] == [(RID, ["x.txt"])] and _on_disk(env) == []


def test_S4_a_first_failure_is_still_retried_at_the_very_next_flush(env):
    """World where it fails: the retry rule waits an hour from the first failure on (round 1's m3 undone)."""
    s, a, real, calls = _pending_with_a_busy_store(env)
    s.add_change = real
    assert P.flush_change_log("r2", "ok") == 1
    assert [c["req_id"] for c in s.list_changes(a, kind="change")] == [RID] and not P._PENDING_CHANGES


def test_S5_a_row_that_was_committed_before_the_failure_is_not_written_twice(env):
    """World where it fails: the row is in the database and writing the FILE raised — the retry adds the same
    change a second time under the next number."""
    s = env.store
    a = s.create_project("Site")
    ws = env.sb / "projects" / a
    T._ready(s, a)
    real, calls = s.render_changelog, {"n": 0}

    def flaky(*a_, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("disk full")
        return real(*a_, **k)
    s.render_changelog = flaky

    def _write():
        (ws / "x.txt").write_text("x")
        P.note_change_write(s, a, "x.txt")
    assert T._owner_request(s, a, RID, _write) == 0
    T._owner_request(s, a, "r2", lambda: None)
    got = s.list_changes(a, kind="change")
    assert [(c["num"], c["req_id"], c["added"]) for c in got] == [(1, RID, ["x.txt"])]
    assert "x.txt" in (ws / "PROJECT_CHANGES.md").read_text()   # and the file was rendered by the retry
    assert not P._PENDING_CHANGES


@pytest.mark.parametrize("restart", [False, True])
def test_S5_a_second_failed_entry_of_one_request_is_not_taken_for_the_first(env, restart):
    """World where it fails: a request whose first change is in the log writes again and that write fails — the
    retry (at a flush, or after a restart) sees a row of the same request, and drops the second change."""
    s = env.store
    a = s.create_project("Site")
    ws = env.sb / "projects" / a
    T._ready(s, a)

    def _write(name):
        (ws / name).write_text("x")
        P.note_change_write(s, a, name)
    assert T._owner_request(s, a, RID, lambda: _write("x.txt")) == 1
    real, calls = s.add_change, {"n": 0}

    def locked(*a_, **k):
        calls["n"] += 1
        raise sqlite3.OperationalError("database is locked")
    s.add_change = locked
    assert T._owner_request(s, a, RID, lambda: _write("y.txt")) == 0 and calls["n"] == 1
    s.add_change = real
    if restart:
        P._PENDING_CHANGES.clear()
        s = ProjectStore(env.mem, sandbox_root=env.sb)
        assert P.recover_pending_changes(s) == 1
    else:
        assert P.flush_change_log("r2", "ok") == 1
    assert [c["added"] for c in s.list_changes(a, kind="change")] == [["y.txt"], ["x.txt"]]
    assert not P._PENDING_CHANGES and _on_disk(env) == []


# --------------------------------------------------------------------------- R2-S6: the kept foreign map


def _foreign(ws, text):
    (ws / "PROJECT_MAP.md").write_text(text)


def test_S6_the_same_foreign_map_is_kept_once(env):
    """World where it fails: a program of the project writes its own PROJECT_MAP.md at every run — the kept
    file grows by one more copy at every render of the agent's map."""
    s = env.store
    a = s.create_project("Site")
    ws = env.sb / "projects" / a
    own = ws / P.MAP_FOREIGN_NAME
    for i in range(4):
        _foreign(ws, "# my own sitemap\n/index\n/about\n")
        assert s.describe_file(a, f"f{i}.py", f"file {i}")
        assert (ws / "PROJECT_MAP.md").read_text().startswith(P.MAP_FILE_HEADER)
    assert own.read_text() == "# my own sitemap\n/index\n/about\n"
    # another text is kept too, once; and the first one coming back adds nothing
    for text in ("# sitemap v2\n/shop\n", "# my own sitemap\n/index\n/about\n", "# sitemap v2\n/shop\n"):
        _foreign(ws, text)
        s.render_project_map(a)
    kept = P._MAP_KEPT_SEP.split(own.read_text())
    assert kept == ["# my own sitemap\n/index\n/about\n", "# sitemap v2\n/shop\n"]


def test_S6_the_kept_file_has_a_limit_and_nothing_is_lost_at_it(env, monkeypatch, caplog):
    """World where it fails: a program that writes a DIFFERENT map at every run grows the kept file without
    end; or the limit is kept by throwing a text of the project away."""
    s = env.store
    a = s.create_project("Site")
    ws = env.sb / "projects" / a
    own = ws / P.MAP_FOREIGN_NAME
    monkeypatch.setattr(P, "MAP_KEEP_MAX_BYTES", 300)
    with caplog.at_level(logging.WARNING):
        for i in range(12):
            _foreign(ws, f"# sitemap of run {i}\n" + "x" * 60 + "\n")
            s.render_project_map(a)
            if not (ws / "PROJECT_MAP.md").read_text().startswith(P.MAP_FILE_HEADER):
                break
        else:
            raise AssertionError("the kept file never reached its limit")
        assert 1 <= i < 11 and own.stat().st_size <= 300
        size = own.stat().st_size
        assert s.render_project_map(a) is None                  # asked again: still not written, still not kept
        assert (ws / "PROJECT_MAP.md").read_text().startswith(f"# sitemap of run {i}\n")
        assert own.stat().st_size == size and f"run {i - 1}" in own.read_text() and "run 0" in own.read_text()
    assert len(_warnings(caplog, "is full")) == 1


# --------------------------------------------------------------------------- R2-S7: the erase and the maps


def _released_with_a_quoting_map(env):
    s = env.store
    a = s.create_project("Budget", goal="g")
    ws = env.sb / "projects" / a
    t = s.add_task(a, "build")
    (ws / "debts.html").write_text("<p>page</p>")
    (ws / "sub").mkdir()
    (ws / "sub" / "x.py").write_text("x")
    s.register_file_artifact(t, "debts.html", "the page")
    s.update_task(t, status="DONE")
    s.describe_file(a, "debts.html", f"added in change #1: {SECRET}", role="added")
    assert SECRET in (ws / "PROJECT_MAP.md").read_text()
    s.update_project(a, status="RELEASED")
    assert s.set_workspace_readonly(a, True) > 0
    return a, ws


def _protection(ws):
    out = {}
    for p in [ws] + sorted(ws.rglob("*")):
        st = os.lstat(p)
        out[p.relative_to(ws).as_posix()] = (stat.S_IMODE(st.st_mode), getattr(st, "st_flags", 0))
    return out


def test_S7_the_map_of_a_released_project_is_rewritten_and_protected_again(env):
    """World where it fails: the map of a RELEASED project is write-protected — the erase cannot rewrite it
    and the owner's request stays quoted in it; or the rewrite leaves the project writable."""
    a, ws = _released_with_a_quoting_map(env)
    try:
        prot, files = _protection(ws), {k: v for k, v in T._tree(ws).items() if k != "PROJECT_MAP.md"}
        assert not prot["PROJECT_MAP.md"][0] & 0o222 and not prot["."][0] & 0o222
        EA._strip_project_maps(env.home)
        text = (ws / "PROJECT_MAP.md").read_text()
        assert "Markos" not in text and "- `debts.html` [added] — added in change #1\n" in text
        assert _protection(ws) == prot, "the write protection was not put back as it was"
        assert {k: v for k, v in T._tree(ws).items() if k != "PROJECT_MAP.md"} == files
        assert sorted(p.name for p in ws.iterdir()) == sorted(["PROJECT_MAP.md", "PROJECT_CHANGES.md", "debts.html",
                                                               "sub"]) or "PROJECT_CHANGES.md" not in os.listdir(ws)
        with pytest.raises(OSError):
            (ws / "new.txt").write_text("still immutable")
    finally:
        env.store.set_workspace_readonly(a, False)


def test_S7_a_write_that_fails_leaves_the_protection_as_it_was(env, monkeypatch):
    """World where it fails: the protection is lifted, the write raises, and the released project stays
    writable."""
    from ghost_agent.utils import host_paths
    a, ws = _released_with_a_quoting_map(env)
    try:
        prot = _protection(ws)

        def full(*a_, **k):
            raise OSError(28, "No space left on device")
        monkeypatch.setattr(host_paths, "write_bytes_atomic_under", full)
        with pytest.raises(OSError):
            EA._strip_project_maps(env.home)
        assert _protection(ws) == prot and SECRET in (ws / "PROJECT_MAP.md").read_text()
    finally:
        monkeypatch.undo()
        env.store.set_workspace_readonly(a, False)


def _plain_project_with_a_quoting_map(env, title="Budget"):
    s = env.store
    a = s.create_project(title, goal="g")
    s.describe_file(a, "debts.html", f"added in change #1: {SECRET}", role="added")
    return a, env.sb / "projects" / a


def test_S7_maps_that_could_not_be_written_are_tried_again_under_their_own_name(env, monkeypatch):
    """World where it fails: a map that could not be rewritten is reported as "some PROJECT_CHANGES.md files"
    (a step that is never run again) — the request stays quoted in the map for good and the report names the
    wrong file."""
    a, ws = _plain_project_with_a_quoting_map(env)
    b, ws_b = _plain_project_with_a_quoting_map(env, "Later")
    del env.store
    gc.collect()
    real = EA._rewrite_protected

    def stuck(box, path, data):
        if path.parent.name == a:
            raise PermissionError(1, "Operation not permitted")
        return real(box, path, data)
    monkeypatch.setattr(EA, "_rewrite_protected", stuck)
    EA.request(env.home, False)
    rep = EA.run_if_requested(env.home)
    assert rep["failed"] == [EA.MAPS_STEP] and rep["final"] is False
    assert EA.CHANGE_LOGS_STEP not in rep["failed"] and EA.MAPS_STEP not in EA.NOT_AGAIN
    assert SECRET in (ws / "PROJECT_MAP.md").read_text() and "Markos" not in (ws_b / "PROJECT_MAP.md").read_text()
    assert json.loads((env.home / "system" / EA.REQUEST_NAME).read_text())["retry"] == [EA.MAPS_STEP]
    # the owner works before the next start: a map written since is left as it is
    time.sleep(0.05)
    later = (ws_b / "PROJECT_MAP.md").read_text() + "- `new.html` [added] — added in change #2: Added the new page.\n"
    (ws_b / "PROJECT_MAP.md").write_text(later)
    monkeypatch.setattr(EA, "_rewrite_protected", real)
    rep = EA.run_if_requested(env.home)
    assert rep["failed"] == [] and rep["final"] is True
    assert "Markos" not in (ws / "PROJECT_MAP.md").read_text()
    assert "- `debts.html` [added] — added in change #1\n" in (ws / "PROJECT_MAP.md").read_text()
    assert (ws_b / "PROJECT_MAP.md").read_text() == later
    assert not (env.home / "system" / EA.REQUEST_NAME).exists()


def test_S7_the_change_log_step_alone_does_not_touch_the_maps(env):
    """World where it fails: the maps are still rewritten inside the change-log step — a failure there is
    named as that step again."""
    a, ws = _plain_project_with_a_quoting_map(env)
    EA._remove_change_logs(env.home)
    assert SECRET in (ws / "PROJECT_MAP.md").read_text()


# --------------------------------------------------------------------------- the erase keeps the file records


@pytest.mark.parametrize("files", [False, True])
def test_the_erase_keeps_the_records_about_kept_files(env, files):
    """World where it fails: an erase that keeps the owner's files removes the list of pictures the agent took
    (no cleaner ever takes one of them away again: the cleaners remove only recorded pictures) and the list
    of check files an unfinished turn left to clean."""
    system = env.home / "system"
    shots, pending = env.home / TS.SHOTS_LEDGER_REL, system / TS.LEDGER_NAME
    assert TS.SHOTS_LEDGER_REL.as_posix() == "system/agent_screenshots.json"
    for f in (shots, pending, system / "sessions" / "s1.json"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('{"rows": []}')
    (env.sb / "shot.png").write_bytes(b"png")
    del env.store
    gc.collect()
    EA.request(env.home, files)
    rep = EA.run_if_requested(env.home)
    assert rep["ok"] and not (system / "sessions").exists()
    if files:                                                   # the files go, and their records with them
        assert not shots.exists() and not pending.exists()
    else:
        assert shots.read_text() == '{"rows": []}' and pending.read_text() == '{"rows": []}'
        assert (env.sb / "shot.png").exists()
