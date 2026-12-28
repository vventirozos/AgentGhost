"""§4XC round 2, stage C — the 62 sites the enumeration still listed OPEN.

Each destructive / writing site gets a deterministic interleave: a hook the
code under test calls BETWEEN its last check and its use swaps a sandbox
folder for a link to a HOST folder; the test asserts the host is untouched.
On the stage-B tree (before stage C) each of these left a host effect: a
host folder moved into the trash or deleted, a host file written or replaced,
a host file's bytes copied into the version store.

P*  memory/projects     trash move, delete fallback, PROJECT_MAP write
R*  api/routes          workspace LOAD member restore
V*  tools/file_versions keep (source read) and restore (write)
G*  core/experiment_gate quarantine move
E*  tools/execute       the script write / cleanup unlink
"""
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest


def _swap_for_link(folder: Path, target: Path) -> None:
    shutil.rmtree(folder)
    os.symlink(target, folder)


def _store(tmp_path):
    from ghost_agent.memory.projects import ProjectStore
    sb = tmp_path / "sandbox"
    sb.mkdir()
    return ProjectStore(tmp_path / "mem", sandbox_root=sb), sb


def _host_twin(tmp_path, pid):
    """A HOST folder shaped like `projects/`: `<pid>/secret.txt` inside."""
    h = tmp_path / "host_projects"
    (h / pid).mkdir(parents=True)
    (h / pid / "secret.txt").write_text("host data\n")
    return h


# ── P: memory/projects ──────────────────────────────────────────────────────────────────────────────────────
def test_P1_the_trash_move_never_moves_a_folder_reached_through_a_swapped_parent(tmp_path, monkeypatch):
    store, sb = _store(tmp_path)
    pid = store.create_project("T")
    ws = Path(store.get_project(pid)["workspace_dir"])
    assert ws.is_dir()
    host = _host_twin(tmp_path, ws.name)
    import ghost_agent.core.workspace_cleanup as WC
    real = WC.project_trash_dir

    def swap_then(store_):
        _swap_for_link(sb / "projects", host)          # after every check, before the move
        return real(store_)
    monkeypatch.setattr(WC, "project_trash_dir", swap_then)
    store.delete_project(pid, hard=True)
    assert (host / ws.name / "secret.txt").read_text() == "host data\n", (
        "the deleted project's folder was reached THROUGH a link: a host folder was moved/removed")


def test_P2_the_delete_fallback_never_removes_through_a_swapped_parent(tmp_path, monkeypatch):
    store, sb = _store(tmp_path)
    pid = store.create_project("T")
    ws = Path(store.get_project(pid)["workspace_dir"])
    host = _host_twin(tmp_path, ws.name)
    import ghost_agent.core.workspace_cleanup as WC

    def swap_no_trash(store_):
        _swap_for_link(sb / "projects", host)
        return None                                     # no trash: the fallback removes the folder
    monkeypatch.setattr(WC, "project_trash_dir", swap_no_trash)
    store.delete_project(pid, hard=True)
    assert (host / ws.name / "secret.txt").read_text() == "host data\n", (
        "the delete fallback removed a HOST folder through a swapped parent")


def test_P3_the_project_map_is_never_written_through_a_swapped_workspace(tmp_path, monkeypatch):
    store, sb = _store(tmp_path)
    pid = store.create_project("T")
    ws = Path(store.get_project(pid)["workspace_dir"])
    host = _host_twin(tmp_path, ws.name)
    import ghost_agent.memory.projects as MP
    real = MP.project_folder                            # §5AT: the one answer to "the folder of project X"

    answers = []

    def checked_then_swap(st, p, **kw):                 # the workspace's last check, then the swap
        out = real(st, p, **kw)
        answers.append(out)
        if len(answers) == 1:
            _swap_for_link(sb / "projects", host)
        return out
    monkeypatch.setattr(MP, "project_folder", checked_then_swap)
    try:
        store.render_project_map(pid)
    except Exception:  # noqa: BLE001 — a refusal may surface; the host is what is judged
        pass
    # §5AT r2: judged OUTSIDE the try (inside the hook it sat under this test's own `except Exception` and
    # could never fail): the render asked for the folder, got it, and the swap happened after that answer
    assert answers and answers[0] is not None, "the render never reached the folder check: nothing was swapped"
    assert (sb / "projects").is_symlink()
    assert not (host / ws.name / "PROJECT_MAP.md").exists(), "PROJECT_MAP.md written into a HOST folder"


def test_P4_trash_delete_and_restore_still_work(tmp_path):
    """Normal behaviour kept: a delete puts the folder in the trash, its files intact."""
    store, sb = _store(tmp_path)
    pid = store.create_project("T")
    ws = Path(store.get_project(pid)["workspace_dir"])
    (ws / "a.txt").write_text("A")
    dest = store._trash_workspace(pid, ws)
    assert dest is not None and (Path(dest) / "a.txt").read_text() == "A"
    assert not ws.exists()


# ── R: api/routes workspace LOAD ────────────────────────────────────────────────────────────────────────────
async def test_R1_a_member_is_never_restored_through_a_folder_swapped_after_its_mkdir(tmp_path, monkeypatch):
    from ghost_agent.api import routes as R
    from tests.test_4gm_round7_routes import _load, _save_bytes   # the round-7 drivers
    src = tmp_path / "src"
    (src / "a" / "b").mkdir(parents=True)
    (src / "a" / "b" / "c.txt").write_text("payload")
    archive = await _save_bytes(src)
    live = tmp_path / "live"
    live.mkdir()
    host = tmp_path / "hostdir"
    (host / "b").mkdir(parents=True)
    (host / "b" / "c.txt").write_text("host original\n")
    real = Path.is_symlink
    done = []

    def checked_then_swap(self):
        out = real(self)
        # the member's last check (`extracted_path.parent.is_symlink()`), then the GRANDPARENT is swapped:
        # `a/b` is still a real directory (inside the host now), so a check of the parent alone cannot see it
        if not done and self.name == "b" and self.parent.name == "a" and self.parent.parent == live.resolve():
            done.append(1)
            _swap_for_link(self.parent, host)
        return out
    monkeypatch.setattr(Path, "is_symlink", checked_then_swap)
    await _load(live, archive)
    assert (host / "b" / "c.txt").read_text() == "host original\n", "the restore wrote a HOST file"


# ── V: tools/file_versions ──────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    w = tmp_path / "workspace"
    w.mkdir()
    return w


def test_V1_a_kept_version_is_never_read_through_a_folder_swapped_after_the_check(ws, tmp_path, monkeypatch):
    from ghost_agent.tools import file_versions as FV
    (ws / "src").mkdir()
    (ws / "src" / "a.py").write_text("sandbox\n")
    host = tmp_path / "hostsrc"
    host.mkdir()
    (host / "a.py").write_text("HOST SECRET\n")
    real = FV._safe_dir

    def swap_then(store, rel_parent):
        if (ws / "src").is_dir() and not (ws / "src").is_symlink():
            _swap_for_link(ws / "src", host)
        return real(store, rel_parent)
    monkeypatch.setattr(FV, "_safe_dir", swap_then)
    FV.keep_previous([ws / "src" / "a.py"], ws)
    for d, _dirs, names in os.walk(FV.store_root()):
        for n in names:
            p = Path(d) / n
            assert p.is_symlink() or "HOST SECRET" not in p.read_text(), "a HOST file's bytes were kept"


def test_V2_a_restore_never_writes_through_a_folder_swapped_after_the_keep(ws, tmp_path, monkeypatch):
    from ghost_agent.tools import file_versions as FV
    (ws / "src").mkdir()
    (ws / "src" / "a.py").write_text("v1\n")
    FV.keep_previous([ws / "src" / "a.py"], ws)
    (ws / "src" / "a.py").write_text("v2\n")
    host = tmp_path / "hostsrc"
    host.mkdir()
    (host / "a.py").write_text("host original\n")
    real = FV.keep_previous

    def keep_then_swap(paths, root):
        out = real(paths, root)
        _swap_for_link(ws / "src", host)
        return out
    monkeypatch.setattr(FV, "keep_previous", keep_then_swap)
    FV.restore_version(ws / "src" / "a.py", ws)
    assert (host / "a.py").read_text() == "host original\n", "the restore replaced a HOST file"
    assert not [n for n in os.listdir(host) if "restore" in n], "a restore temp landed in a HOST folder"


def test_V3_keep_and_restore_round_trip(ws):
    from ghost_agent.tools import file_versions as FV
    (ws / "d").mkdir()
    (ws / "d" / "x.txt").write_text("one\n")
    os.symlink("x.txt", ws / "d" / "l")
    kept, _ = FV.keep_previous([ws / "d"], ws)
    assert len(kept) == 2
    (ws / "d" / "x.txt").write_text("two\n")
    ok, msg = FV.restore_version(ws / "d" / "x.txt", ws)
    assert ok, msg
    assert (ws / "d" / "x.txt").read_text() == "one\n"


# ── G: core/experiment_gate quarantine ──────────────────────────────────────────────────────────────────────
def test_G1_quarantine_never_moves_a_file_through_a_folder_swapped_after_the_check(tmp_path, monkeypatch):
    from ghost_agent.core import experiment_gate as EG
    from ghost_agent.utils import host_paths as HP
    ws = tmp_path / "sandbox" / "projects" / "a1b2c3d4e5f6"
    (ws / "results").mkdir(parents=True)
    (ws / "results" / "run.txt").write_text("fake transcript\n")
    host = tmp_path / "hostres"
    host.mkdir()
    (host / "run.txt").write_text("HOST FILE\n")
    swapped = []

    def swap():
        if not swapped:
            swapped.append(1)
            _swap_for_link(ws / "results", host)
    real_rp = os.path.realpath
    real_lst = HP.lstat_in_sandbox

    def rp(p, *a, **k):                               # the round-1 tree's last check on the source
        out = real_rp(p, *a, **k)
        if str(p).endswith("results/run.txt"):
            swap()
        return out

    def lst(sb, p):                                   # this tree's last check on the source
        out = real_lst(sb, p)
        if str(p).endswith("results/run.txt"):
            swap()
        return out
    monkeypatch.setattr(EG.os.path, "realpath", rp)
    monkeypatch.setattr(HP, "lstat_in_sandbox", lst)
    store = type("S", (), {"unregister_file": lambda self, *a: None,
                           "ensure_workspace": lambda self, pid: str(ws)})()
    EG.quarantine(store, "a1b2c3d4e5f6", ["results/run.txt"])           # never raises
    assert (host / "run.txt").read_text() == "HOST FILE\n", "a HOST file was moved into the quarantine"


# ── E: tools/execute script IO ──────────────────────────────────────────────────────────────────────────────
def test_E1_the_script_write_never_goes_through_a_link(tmp_path):
    from ghost_agent.tools import execute as X
    sb = tmp_path / "sandbox"
    sb.mkdir()
    host = tmp_path / "hostdir"
    host.mkdir()
    os.symlink(host, sb / "sub")
    with pytest.raises(OSError):
        X._ws_write(sb, sb / "sub" / "s.py", "print(1)\n")
    assert not (host / "s.py").exists()
    (host / "keep.py").write_text("host\n")
    with pytest.raises(OSError):
        X._ws_unlink(sb, sb / "sub" / "keep.py")
    assert (host / "keep.py").exists()
    X._ws_write(sb, sb / "new" / "deep" / "s.py", "print(2)\n")
    assert (sb / "new" / "deep" / "s.py").read_text() == "print(2)\n"
    X._ws_unlink(sb, sb / "new" / "deep" / "s.py")
    X._ws_unlink(sb, sb / "new" / "deep" / "s.py")      # missing_ok
    assert not (sb / "new" / "deep" / "s.py").exists()


# ── S / A / W: services pid unlink, skill test unlink, the continued file's read-back ─────────────────────
def test_S1_a_pid_file_is_never_unlinked_through_a_swapped_services_folder(tmp_path):
    from types import SimpleNamespace
    from ghost_agent.sandbox.services import ServiceSupervisor, SERVICES_DIRNAME
    ws = tmp_path / "ws"
    (ws / SERVICES_DIRNAME).mkdir(parents=True)
    (ws / SERVICES_DIRNAME / "web.pid").write_text("1\n")
    sup = ServiceSupervisor.__new__(ServiceSupervisor)
    sup.sandbox = SimpleNamespace(host_workspace=str(ws))
    host = tmp_path / "hostsvc"
    host.mkdir()
    (host / "web.pid").write_text("host\n")
    real_hd = ws / SERVICES_DIRNAME
    from unittest.mock import PropertyMock
    with patch.object(ServiceSupervisor, "host_dir", new_callable=PropertyMock) as hd:
        def checked_then_swap():
            _swap_for_link(real_hd, host)                # after `host_dir` checked it
            return real_hd
        hd.side_effect = checked_then_swap
        sup._unlink_pidfile("web")
    assert (host / "web.pid").read_text() == "host\n", "a HOST file was unlinked"
    os.unlink(ws / SERVICES_DIRNAME)
    (ws / SERVICES_DIRNAME).mkdir()
    (ws / SERVICES_DIRNAME / "web.pid").write_text("1\n")
    sup._unlink_pidfile("web")
    assert not (ws / SERVICES_DIRNAME / "web.pid").exists(), "the normal unlink still works"


def test_A1_the_skill_test_file_is_never_unlinked_through_a_swapped_scope(tmp_path):
    from ghost_agent.tools.acquired_skills import _rm_test_file
    sb = tmp_path / "sandbox"
    scope = sb / "projects" / "a1b2c3d4e5f6"
    scope.mkdir(parents=True)
    host = tmp_path / "hostp"
    (host / "a1b2c3d4e5f6").mkdir(parents=True)
    (host / "a1b2c3d4e5f6" / "test_skill.py").write_text("host\n")
    _swap_for_link(sb / "projects", host)
    _rm_test_file(scope, scope / "test_skill.py")
    assert (host / "a1b2c3d4e5f6" / "test_skill.py").exists(), "a HOST file was unlinked"
    os.unlink(sb / "projects")
    scope.mkdir(parents=True)
    (scope / "test_skill.py").write_text("x")
    _rm_test_file(scope, scope / "test_skill.py")
    assert not (scope / "test_skill.py").exists()


def test_W1_the_continued_file_is_never_read_back_through_a_link(tmp_path):
    from ghost_agent.core.write_continuation import _hp_text
    sb = tmp_path / "sandbox"
    sb.mkdir()
    host = tmp_path / "hostw"
    host.mkdir()
    (host / "page.html").write_text("HOST SECRET")
    os.symlink(host, sb / "site")
    with pytest.raises(OSError):
        _hp_text(sb, sb / "site" / "page.html")
    os.mkfifo(sb / "fifo.html")
    with pytest.raises(OSError):
        _hp_text(sb, sb / "fifo.html")                  # refused, never waited on
    (sb / "ok.html").write_text("<p>ok</p>")
    assert _hp_text(sb, sb / "ok.html") == "<p>ok</p>"


def test_a_relative_sandbox_root_is_refused_never_created_under_the_cwd(tmp_path, monkeypatch):
    """Stage C found `<MagicMock id=…>` folders in the repo root: a mocked sandbox dir reached
    `write_into_sandbox`, whose missing-root creation made it relative to the cwd."""
    from ghost_agent.utils.host_paths import makedirs_in_sandbox, write_into_sandbox
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        write_into_sandbox("rel_root", "rel_root/a.txt", b"x")
    with pytest.raises(ValueError):
        makedirs_in_sandbox("rel_root", "rel_root/d")
    assert not (tmp_path / "rel_root").exists()
