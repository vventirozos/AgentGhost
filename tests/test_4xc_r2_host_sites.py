"""§4XC round 2 — host-side sites the round-1 conversion never reached.

Each test interleaves deterministically: a hook the code under test calls
BETWEEN its check and its use swaps a sandbox folder for a link to a HOST
folder (or plants a link/FIFO at the name), then asserts the host is untouched.
On the round-1 tree each of these failed (host file deleted / overwritten /
served / read, or the call hung on a FIFO).

C1  core/workspace_cleanup   sweep + tidy delete / trash-move / empty-dir prune
C2  tools/report_pdf         render written by path; source read by path
M1  tools/projects           _files_for_task read by path, uncapped, on the loop
M2  host_paths.rmtree_under  quadratic re-listing; unbounded
M3  host_paths.iter_regular_files   fd per sibling → EMFILE → files silently dropped
M4  core/task_state          _open_part_line plain open()
M5  api/routes               download FileResponse(path); upload open(path, "wb")
"""
import asyncio
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

PID = "a1b2c3d4e5f6"


def _host(tmp_path, name="host"):
    h = tmp_path / name
    h.mkdir()
    return h


def _swap_for_link(folder: Path, target: Path) -> None:
    """Replace ``folder`` (inside the sandbox) with a link to ``target``."""
    import shutil
    shutil.rmtree(folder)
    folder.symlink_to(target, target_is_directory=True)


class _Store:
    def __init__(self, sb, memory_dir):
        self.sandbox_root = str(sb)
        self.memory_dir = str(memory_dir)

    def list_artifacts(self, project_id=None, task_id=None):
        return []

    def get_project(self, pid):
        return {"goal": ""}

    def list_tasks(self, pid):
        return []

    def log_event(self, *a, **k):
        pass


# ---------------------------------------------------------------- C1
@pytest.mark.parametrize("which", ["sweep", "tidy"])
def test_C1_cleanup_never_deletes_through_a_folder_swapped_after_the_listing(tmp_path, monkeypatch, which):
    from ghost_agent.core import workspace_cleanup as wc
    sb = tmp_path / "sandbox"
    proj = sb / "projects" / PID
    (proj / "shots").mkdir(parents=True)
    (proj / "shots" / "a.png").write_bytes(b"x")
    os.utime(proj / "shots" / "a.png", (1, 1))
    from ghost_agent.tools.turn_scratch import note_agent_screenshot
    note_agent_screenshot(proj / "shots" / "a.png", t=1)     # §5AT: only the agent's own screenshot is removable
    host = _host(tmp_path)
    (host / "a.png").write_bytes(b"HOST")
    swapped = []

    def _hook(fpath):                       # called right before each removal (check → use window)
        if not swapped:
            swapped.append(1)
            _swap_for_link(proj / "shots", host)
    monkeypatch.setattr(wc, "_note_swept", _hook)
    store = _Store(sb, tmp_path / "sys" / "memory")
    if which == "sweep":                    # (the reviewer's sweep_swap.py shape: one registered deliverable)
        (proj / "index.html").write_text("<html></html>")
        store.list_artifacts = lambda project_id=None, task_id=None: [{"kind": "file", "payload": "index.html"}]
        wc.sweep_project_workspace(store, PID)
    else:
        wc.tidy_project_workspace(store, PID, min_age_hours=0.0)
    assert swapped, "the hook never ran — the test did not reach the delete"
    assert (host / "a.png").read_bytes() == b"HOST"           # the host file is untouched
    assert sorted(p.name for p in host.iterdir()) == ["a.png"]


def test_C1_a_refused_trash_move_never_becomes_a_path_delete(tmp_path):
    """`_to_project_trash` opens the source through the pinned walk: through a swapped parent it refuses; the
    caller's fallback delete is pinned too, so it refuses as well."""
    from ghost_agent.core import workspace_cleanup as wc
    sb = tmp_path / "sandbox"
    proj = sb / "projects" / PID
    (proj / "d").mkdir(parents=True)
    host = _host(tmp_path)
    (host / "f.txt").write_bytes(b"HOST")
    _swap_for_link(proj / "d", host)
    store = _Store(sb, tmp_path / "sys" / "memory")
    assert wc._to_project_trash(store, PID, proj, proj / "d" / "f.txt", "d/f.txt", "20261209") is False
    with pytest.raises(OSError):
        wc._rm_file(proj, proj / "d" / "f.txt")
    assert (host / "f.txt").read_bytes() == b"HOST"
    assert not (tmp_path / "sys" / "project_trash").exists() or not any(
        p.is_file() for p in (tmp_path / "sys" / "project_trash").rglob("*"))


def test_C1_empty_folder_prune_is_relative_to_a_pinned_parent(tmp_path):
    from ghost_agent.core import workspace_cleanup as wc
    sb = tmp_path / "sandbox"
    proj = sb / "projects" / PID
    (proj / "a").mkdir(parents=True)
    host = _host(tmp_path)
    (host / "empty").mkdir()
    _swap_for_link(proj / "a", host)
    with pytest.raises(OSError):
        wc._rmdir_if_empty(proj, proj / "a" / "empty")
    assert (host / "empty").is_dir()
    (proj / "b" / "e").mkdir(parents=True)
    assert wc._rmdir_if_empty(proj, proj / "b" / "e") and not (proj / "b" / "e").exists()


# ---------------------------------------------------------------- C2
@pytest.mark.asyncio
async def test_C2_the_pdf_never_writes_through_a_link_planted_at_its_name(tmp_path, monkeypatch):
    pytest.importorskip("pymupdf")
    from ghost_agent.tools import report_pdf
    sb = tmp_path / "sandbox"
    sb.mkdir()
    host = _host(tmp_path)
    (host / "taxes.pdf").write_bytes(b"HOST TAXES")
    (sb / "out.pdf").symlink_to(host / "taxes.pdf")
    r = await report_pdf.tool_generate_pdf(title="T", sections=[{"heading": "H", "body": "b"}],
                                           filename="out.pdf", sandbox_dir=sb)
    assert "SYSTEM ERROR" not in str(r), r
    assert (host / "taxes.pdf").read_bytes() == b"HOST TAXES"
    assert not (sb / "out.pdf").is_symlink() and (sb / "out.pdf").read_bytes().startswith(b"%PDF")
    assert sorted(p.name for p in host.iterdir()) == ["taxes.pdf"]


def test_C2_a_source_file_is_never_read_through_a_folder_swapped_after_the_check(tmp_path, monkeypatch):
    from ghost_agent.tools import report_pdf, file_system
    sb = tmp_path / "sandbox"
    (sb / "notes").mkdir(parents=True)
    (sb / "notes" / "a.md").write_text("# Mine\nsandbox text\n")
    host = _host(tmp_path)
    (host / "a.md").write_text("# Host\nHOST SECRET\n")
    real = file_system._get_safe_path

    def _checked_then_swapped(base, p):
        out = real(base, p)
        _swap_for_link(sb / "notes", host)
        return out
    monkeypatch.setattr(file_system, "_get_safe_path", _checked_then_swapped)
    secs, missing = report_pdf._sections_from_files(sb, ["notes/a.md"])
    assert "HOST SECRET" not in repr(secs)
    assert missing == ["notes/a.md"]


def test_C2_a_fifo_source_is_refused_not_waited_on(tmp_path):
    from ghost_agent.tools import report_pdf
    sb = tmp_path / "sandbox"
    sb.mkdir()
    os.mkfifo(sb / "pipe.md")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", report_pdf._sections_from_files(sb, ["pipe.md"])),
                         daemon=True)
    t.start()
    t.join(10)
    assert not t.is_alive(), "the source read blocked on a FIFO"
    assert out["r"][1] == ["pipe.md"]


# ---------------------------------------------------------------- M1
def test_M1_task_files_never_read_through_a_folder_swapped_after_the_check(tmp_path, monkeypatch):
    import pathlib
    from ghost_agent.tools import projects as P
    sb = tmp_path / "sandbox"
    proj = sb / "projects" / PID
    (proj / "src").mkdir(parents=True)
    (proj / "src" / "app.py").write_text("print('mine')\n")
    host = _host(tmp_path)
    (host / "app.py").write_text("HOST SECRET\n")
    real_is_file = pathlib.Path.is_file
    swapped = []

    def _is_file(self):                      # the round-1 check — the swap lands right after it
        r = real_is_file(self)
        if self.name == "app.py" and not swapped:
            swapped.append(1)
            _swap_for_link(proj / "src", host)
        return r
    monkeypatch.setattr(pathlib.Path, "is_file", _is_file)
    store = SimpleNamespace(sandbox_root=str(sb), list_artifacts=lambda **k: [])
    monkeypatch.setattr("ghost_agent.core.experiment_gate.intact_transcript_paths", lambda *a: [], raising=False)
    if not swapped:                          # the pinned read has no check to race: swap before the call
        _swap_for_link(proj / "src", host)
        swapped.append(1)
    got = P._files_for_task(store, PID, "t1", ["src/app.py"])
    assert "HOST SECRET" not in repr(got)


def test_M1_task_files_refuse_a_fifo_and_cap_the_read(tmp_path, monkeypatch):
    from ghost_agent.tools import projects as P
    sb = tmp_path / "sandbox"
    proj = sb / "projects" / PID
    proj.mkdir(parents=True)
    os.mkfifo(proj / "pipe.txt")
    (proj / "big.txt").write_bytes(b"a" * (P._TASK_FILE_READ_CAP * 4))
    store = SimpleNamespace(sandbox_root=str(sb), list_artifacts=lambda **k: [])
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", P._files_for_task(
        store, PID, "t1", ["pipe.txt", "big.txt", "../../etc/hosts"])), daemon=True)
    t.start()
    t.join(10)
    assert not t.is_alive(), "blocked on a FIFO"
    assert set(out["r"]) == {"big.txt"} and len(out["r"]["big.txt"]) == P._TASK_FILE_MAX_CHARS


# ---------------------------------------------------------------- M2 / M3
def test_M2_rmtree_under_is_linear_30k_empty_folders(tmp_path):
    from ghost_agent.utils import host_paths as hp
    root = tmp_path / "sb"
    top = root / "big"
    top.mkdir(parents=True)
    for i in range(30_000):
        os.mkdir(top / f"d{i:05d}")
    t0 = time.monotonic()
    assert hp.rmtree_under(root, top) is True
    took = time.monotonic() - t0
    assert not top.exists()
    assert took < 5, f"rmtree_under took {took:.1f}s for 30k empty folders"


def test_M2_rmtree_under_refuses_a_tree_past_the_entry_bound(tmp_path, monkeypatch):
    from ghost_agent.utils import host_paths as hp
    monkeypatch.setattr(hp, "MAX_TREE_ENTRIES", 50)
    root = tmp_path / "sb"
    top = root / "t"
    (top / "a").mkdir(parents=True)
    for i in range(60):
        (top / "a" / f"f{i}").write_bytes(b"")
    with pytest.raises(OSError) as e:
        hp.rmtree_under(root, top)
    assert "entries" in str(e.value)


_M3_CHILD = r"""
import os, resource, sys
sys.path.insert(0, sys.argv[2])
from ghost_agent.utils.host_paths import iter_regular_files
resource.setrlimit(resource.RLIMIT_NOFILE, (256, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
fd = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECTORY)
skips = []
got = dict(iter_regular_files(fd, max_files=10_000, on_skip=lambda r, w: skips.append((r, w))))
print(len(got), "d0000/target.txt" in got, len(skips))
"""


def test_M3_400_siblings_under_an_fd_limit_of_256_still_finds_the_file(tmp_path):
    top = tmp_path / "t"
    for i in range(400):
        (top / f"d{i:04d}").mkdir(parents=True)
    (top / "d0000" / "target.txt").write_text("found")
    import ghost_agent
    src = str(Path(ghost_agent.__file__).resolve().parents[1])          # the tree under test
    out = subprocess.run([sys.executable, "-c", _M3_CHILD, str(top), src], capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0, out.stderr
    n, found, skips = out.stdout.split()
    assert found == "True" and n == "1" and skips == "0"


def test_M3_a_skipped_entry_is_reported_never_silently_dropped(tmp_path):
    from ghost_agent.utils.host_paths import iter_regular_files
    top = tmp_path / "t"
    top.mkdir()
    (top / "ok.txt").write_text("x")
    (top / "link.txt").symlink_to(tmp_path)          # not a regular file: not listed as one
    (top / "sub").mkdir()
    (top / "sub" / "f.txt").write_text("y")
    seen = []
    fd = os.open(str(top), os.O_RDONLY | os.O_DIRECTORY)
    real_open = os.open
    try:
        def _flaky(name, flags, *a, dir_fd=None, **k):     # the folder swapped/gone between listing and open
            if name == "sub" and dir_fd is not None:
                raise FileNotFoundError(2, "gone")
            return real_open(name, flags, *a, dir_fd=dir_fd, **k) if dir_fd is not None else real_open(
                name, flags, *a, **k)
        os.open = _flaky
        got = dict(iter_regular_files(fd, on_skip=lambda r, w: seen.append(r)))
    finally:
        os.open = real_open
        os.close(fd)
    assert set(got) == {"ok.txt"} and seen == ["sub"]


def test_M3_a_host_resource_error_raises(tmp_path, monkeypatch):
    import errno
    from ghost_agent.utils import host_paths as hp
    top = tmp_path / "t"
    (top / "sub").mkdir(parents=True)
    (top / "sub" / "f.txt").write_text("y")
    fd = os.open(str(top), os.O_RDONLY | os.O_DIRECTORY)
    real_open = os.open

    def _emfile(name, flags, *a, dir_fd=None, **k):
        if name == "sub":
            raise OSError(errno.EMFILE, "Too many open files")
        return real_open(name, flags, *a, dir_fd=dir_fd, **k)
    monkeypatch.setattr(hp.os, "open", _emfile)
    try:
        with pytest.raises(OSError):
            list(hp.iter_regular_files(fd))
    finally:
        monkeypatch.undo()
        os.close(fd)


# ---------------------------------------------------------------- M4
def test_M4_open_part_line_refuses_a_fifo_and_a_link(tmp_path):
    from ghost_agent.core.task_state import _open_part_line
    os.mkfifo(tmp_path / "pipe.html")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", _open_part_line(str(tmp_path / "pipe.html"))),
                         daemon=True)
    t.start()
    t.join(10)
    assert not t.is_alive(), "blocked on a FIFO"
    assert out["r"] == "`pipe.html`"
    host = _host(tmp_path)
    (host / "secret.txt").write_text("HOST SECRET TAIL")
    (tmp_path / "page.html").symlink_to(host / "secret.txt")
    assert "HOST SECRET" not in _open_part_line(str(tmp_path / "page.html"))
    (tmp_path / "real.html").write_text("x" * 500 + "</html>")
    line = _open_part_line(str((tmp_path / "real.html").resolve()))
    assert "507 bytes" in line and "</html>" in line


# ---------------------------------------------------------------- M5
def _route_request(sb):
    ctx = SimpleNamespace(sandbox_dir=sb, project_store=None, args=SimpleNamespace(api_key=None))
    agent = SimpleNamespace(context=ctx)
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(agent=agent)), headers={},
                           query_params={})


@pytest.mark.asyncio
async def test_M5_download_never_serves_through_a_folder_swapped_after_the_check(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from ghost_agent.api import routes
    sb = (tmp_path / "sandbox")
    (sb / "out").mkdir(parents=True)
    (sb / "out" / "r.txt").write_text("mine")
    host = _host(tmp_path)
    (host / "r.txt").write_text("HOST SECRET")
    real = routes._is_within
    swapped = []

    def _within_then_swap(base, cand):
        r = real(base, cand)
        if not swapped:
            swapped.append(1)
            _swap_for_link(sb / "out", host)
        return r
    monkeypatch.setattr(routes, "_is_within", _within_then_swap)
    body = b""
    try:
        resp = await routes.download_file(_route_request(sb.resolve()), "out/r.txt")
        async for chunk in resp.body_iterator:
            body += chunk if isinstance(chunk, bytes) else chunk.encode()
    except HTTPException as e:
        assert e.status_code == 404
    assert swapped and b"HOST SECRET" not in body


@pytest.mark.asyncio
async def test_M5_download_streams_a_regular_file_with_its_headers(tmp_path):
    from ghost_agent.api import routes
    sb = (tmp_path / "sandbox")
    sb.mkdir()
    (sb / "report.pdf").write_bytes(b"%PDF-1.7 body")
    resp = await routes.download_file(_route_request(sb.resolve()), "report.pdf")
    body = b""
    async for chunk in resp.body_iterator:
        body += chunk
    assert body == b"%PDF-1.7 body"
    assert resp.headers["content-length"] == str(len(body))
    assert resp.headers["content-disposition"] == 'attachment; filename="report.pdf"'
    assert resp.media_type == "application/pdf"


@pytest.mark.asyncio
async def test_M5_upload_never_writes_through_a_link_planted_at_the_name(tmp_path, monkeypatch):
    from ghost_agent.api import routes
    sb = (tmp_path / "sandbox")
    sb.mkdir()
    host = _host(tmp_path)
    (host / "bashrc").write_text("HOST")
    # a link planted BEFORE the call is already refused by the route's resolve-and-check (400); the hole was
    # the window after it: the link lands while the body is read

    async def _body(_f):
        (sb / "notes.txt").symlink_to(host / "bashrc")
        return b"uploaded"
    monkeypatch.setattr(routes, "_read_capped", _body)
    up = SimpleNamespace(filename="notes.txt")
    r = await routes.upload_file(_route_request(sb.resolve()), up)
    assert r["status"] == "success"
    assert (host / "bashrc").read_text() == "HOST"
    assert not (sb / "notes.txt").is_symlink() and (sb / "notes.txt").read_bytes() == b"uploaded"


@pytest.mark.asyncio
async def test_C2_a_project_folder_that_is_a_link_gets_no_pdf(tmp_path):
    """The reviewer's pdf_link.py shape: `projects/<id>` is a link to a host folder — the render is refused,
    the host file keeps its bytes (round 1: overwritten)."""
    pytest.importorskip("pymupdf")
    from ghost_agent.tools import report_pdf
    sb = tmp_path / "sandbox"
    (sb / "projects").mkdir(parents=True)
    host = _host(tmp_path)
    (host / "taxes.pdf").write_bytes(b"%PDF HOST ORIGINAL")
    (sb / "projects" / PID).symlink_to(host, target_is_directory=True)
    r = await report_pdf.tool_generate_pdf(title="t", sections=[{"heading": "h", "body": "ATTACKER"}],
                                           filename="taxes.pdf", sandbox_dir=sb / "projects" / PID)
    assert "SYSTEM ERROR" in str(r)
    assert (host / "taxes.pdf").read_bytes() == b"%PDF HOST ORIGINAL"
    assert sorted(p.name for p in host.iterdir()) == ["taxes.pdf"]


def test_M1_a_file_swapped_for_a_fifo_after_the_check_cannot_wedge_the_read(tmp_path, monkeypatch):
    """The reviewer's task_files.py shape (round 1: blocked for good)."""
    import pathlib
    from ghost_agent.tools import projects as P
    sb = tmp_path / "sandbox"
    proj = sb / "projects" / PID
    proj.mkdir(parents=True)
    (proj / "out.txt").write_text("x")
    real = pathlib.Path.is_file

    def _is_file_then_fifo(self):
        r = real(self)
        if self.name == "out.txt":
            os.unlink(self)
            os.mkfifo(self)
        return r
    monkeypatch.setattr(pathlib.Path, "is_file", _is_file_then_fifo)     # (the pinned read never calls it;
                                                                          # its FIFO case is the test above)
    store = SimpleNamespace(sandbox_root=str(sb), list_artifacts=lambda **k: [])
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", P._files_for_task(store, PID, "t1", ["out.txt"])),
                         daemon=True)
    t.start()
    t.join(10)
    assert not t.is_alive(), "blocked on a FIFO"
    assert out["r"] in ({}, {"out.txt": "x"})


# ---------------------------------------------------------------- minor: execute status prune
def test_status_prune_never_deletes_through_a_folder_swapped_after_the_open(tmp_path, monkeypatch):
    from ghost_agent.tools import execute as ex, file_system as fs
    ws = tmp_path / "ws"
    sd = ws / ex.STATUS_DIRNAME
    sd.mkdir(parents=True)
    mine = sd / ("a" * 32)
    mine.write_text("")
    host = _host(tmp_path)
    old = host / ("b" * 32)
    old.write_text("HOST")
    os.utime(old, (1, 1))
    real = fs._block_if_regular

    def _open_then_swap(fd, *a):
        st = real(fd, *a)
        os.rename(sd, ws / "moved")
        os.symlink(host, sd)
        return st
    monkeypatch.setattr(fs, "_block_if_regular", _open_then_swap)
    ex.read_status_file(mine, delete=True)
    assert old.read_text() == "HOST"


# ---------------------------------------------------------------- host_paths properties the r1 battery left open
def test_atomic_write_keeps_an_existing_files_mode_and_gives_a_new_one_0644(tmp_path):
    from ghost_agent.utils import host_paths as hp
    root = tmp_path / "sb"
    root.mkdir()
    (root / "run.sh").write_text("old")
    os.chmod(root / "run.sh", 0o750)
    hp.write_bytes_atomic_under(root, root / "run.sh", b"new")
    assert (root / "run.sh").stat().st_mode & 0o777 == 0o750 and (root / "run.sh").read_bytes() == b"new"
    hp.write_bytes_atomic_under(root, root / "fresh.txt", b"x")
    assert (root / "fresh.txt").stat().st_mode & 0o777 == 0o644


def test_a_rename_reported_failed_that_did_not_happen_still_raises(tmp_path, monkeypatch):
    """The landed check must not turn a real failure into success (the payload would be lost)."""
    import errno
    from ghost_agent.utils import host_paths as hp
    root = tmp_path / "sb"
    root.mkdir()
    (root / "a.txt").write_text("old")

    def _eagain(*a, **k):
        raise OSError(errno.EAGAIN, "EAGAIN")
    monkeypatch.setattr(hp.os, "replace", _eagain)
    with pytest.raises(OSError):
        hp.write_bytes_atomic_under(root, root / "a.txt", b"new")
    monkeypatch.undo()
    assert (root / "a.txt").read_text() == "old"
    assert [p.name for p in root.iterdir()] == ["a.txt"]                 # the tmp is cleaned up


@pytest.mark.parametrize("fn", ["rename_under", "copy_file_under"])
def test_rename_and_copy_refuse_an_existing_destination_unless_overwrite(tmp_path, fn):
    from ghost_agent.utils import host_paths as hp
    root = tmp_path / "sb"
    root.mkdir()
    (root / "src.txt").write_text("SRC")
    (root / "dst.txt").write_text("KEEP")
    with pytest.raises(FileExistsError):
        getattr(hp, fn)(root, root / "src.txt", root / "dst.txt")
    assert (root / "dst.txt").read_text() == "KEEP"
    getattr(hp, fn)(root, root / "src.txt", root / "dst.txt", overwrite=True)
    assert (root / "dst.txt").read_text() == "SRC"


def test_fold_name_folds_case_and_compatibility_forms():
    """The folded compare is what makes `PROJECTS/ABCDEF012345` (a case-insensitive volume) and a fullwidth
    spelling the same folder as the scope they name."""
    from ghost_agent.utils import host_paths as hp
    assert hp.fold_name("PROJECTS") == "projects"
    assert hp.fold_name("ＡＢＣ") == "abc"                  # fullwidth ABC (NFKC)
    assert hp.is_project_scope(Path("/x/PROJECTS/ABCDEF012345"))
    assert hp.is_project_scope(Path("/x/projects/ａbcdef012345"))   # fullwidth a
    assert not hp.is_project_scope(Path("/x/projects/p1"))


def test_a_regular_files_fd_is_handed_back_blocking(tmp_path):
    from ghost_agent.utils import host_paths as hp
    root = tmp_path / "sb"
    root.mkdir()
    (root / "f.txt").write_text("x")
    fd = hp.open_regular_under(root, root / "f.txt")
    try:
        assert os.get_blocking(fd) is True
    finally:
        os.close(fd)
    size, tail = hp.tail_verified(str((root / "f.txt").resolve()), 10)
    assert (size, tail) == (1, b"x")


def test_iter_never_descends_a_folder_swapped_for_a_link_after_the_listing(tmp_path):
    from ghost_agent.utils.host_paths import iter_regular_files
    top = tmp_path / "t"
    (top / "sub").mkdir(parents=True)
    (top / "sub" / "mine.txt").write_text("m")
    host = _host(tmp_path)
    (host / "secret.txt").write_text("HOST")

    def _keep_dir(name):                       # called while the parent is listed: the swap lands right after
        if name == "sub" and not (top / "sub").is_symlink():
            _swap_for_link(top / "sub", host)
        return True
    skipped = []
    fd = os.open(str(top), os.O_RDONLY | os.O_DIRECTORY)
    try:
        got = dict(iter_regular_files(fd, keep_dir=_keep_dir, on_skip=lambda r, w: skipped.append(r)))
    finally:
        os.close(fd)
    assert b"HOST" not in b"".join(got.values()) and skipped == ["sub"]


def test_iter_never_reads_a_file_swapped_for_a_link_after_the_listing(tmp_path):
    """Battery A18: the FILE half — a regular file swapped for a link to a host file between the listing and
    the open is skipped (O_NOFOLLOW), never read."""
    from ghost_agent.utils.host_paths import iter_regular_files
    top = tmp_path / "t"
    top.mkdir()
    (top / "a.txt").write_text("mine")
    host = _host(tmp_path)
    (host / "secret.txt").write_text("HOST")

    def _keep_file(name):                      # called while the folder is listed: the swap lands right after
        if name == "a.txt" and not (top / "a.txt").is_symlink():
            (top / "a.txt").unlink()
            os.symlink(host / "secret.txt", top / "a.txt")
        return True
    skipped = []
    fd = os.open(str(top), os.O_RDONLY | os.O_DIRECTORY)
    try:
        got = dict(iter_regular_files(fd, keep_file=_keep_file, on_skip=lambda r, w: skipped.append(r)))
    finally:
        os.close(fd)
    assert got == {} and skipped == ["a.txt"]


def test_iter_reads_at_most_max_bytes_of_a_file(tmp_path):
    """Battery A19: the per-file read is capped."""
    from ghost_agent.utils.host_paths import iter_regular_files
    top = tmp_path / "t"
    top.mkdir()
    (top / "big.txt").write_bytes(b"x" * 5000)
    fd = os.open(str(top), os.O_RDONLY | os.O_DIRECTORY)
    try:
        got = dict(iter_regular_files(fd, max_bytes=100))
    finally:
        os.close(fd)
    assert got == {"big.txt": b"x" * 100}


def test_chmod_tree_never_chmods_through_a_folder_swapped_after_the_parent_was_pinned(tmp_path, monkeypatch):
    """Battery C6: the release/delete chmod of each entry is relative to its pinned parent's fd — a folder
    swapped for a link after the parent was opened is never chmod'ed through (`p.chmod` followed it)."""
    import stat as _st
    from ghost_agent.memory.projects import ProjectStore
    ws = tmp_path / "sandbox" / "projects" / "a1b2c3d4e5f6"
    (ws / "d").mkdir(parents=True)
    (ws / "d" / "f.txt").write_text("x")
    host = _host(tmp_path)
    (host / "f.txt").write_text("HOST")
    os.chmod(host / "f.txt", 0o444)
    os.chmod(ws / "d" / "f.txt", 0o444)        # the UNFREEZE direction (delete / restore): folders stay writable
    real_stat = os.stat
    done = []

    def stat_then_swap(name, *a, dir_fd=None, **k):
        out = real_stat(name, *a, dir_fd=dir_fd, **k)
        if dir_fd is not None and name == "f.txt" and not done:
            done.append(1)                     # set FIRST: the swap's own rmtree stats `f.txt` too
            os.stat = real_stat                # (and the swap runs with the real stat)
            try:
                _swap_for_link(ws / "d", host)
            finally:
                os.stat = stat_then_swap
        return out
    monkeypatch.setattr(os, "stat", stat_then_swap)
    ProjectStore._chmod_tree(ws, False)
    monkeypatch.setattr(os, "stat", real_stat)
    assert done and (ws / "d").is_symlink(), "the swap never happened: the pin would be vacuous"
    assert _st.S_IMODE(os.stat(host / "f.txt").st_mode) == 0o444, "a HOST file was chmod'ed"


def test_M2_the_entry_bound_counts_the_top_folder_too(tmp_path, monkeypatch):
    """Battery N1: a FLAT tree past the bound is refused before anything is removed."""
    from ghost_agent.utils import host_paths as hp
    monkeypatch.setattr(hp, "MAX_TREE_ENTRIES", 50)
    root = tmp_path / "sb"
    top = root / "t"
    top.mkdir(parents=True)
    for i in range(60):
        (top / f"f{i}").write_bytes(b"")
    with pytest.raises(OSError):
        hp.rmtree_under(root, top)
    assert len(os.listdir(top)) == 60, "entries were removed before the bound refused the tree"


def test_M3_iter_visits_sub_folders_in_name_order(tmp_path):
    """Battery N11: the depth-first walk keeps the documented name order across sibling folders."""
    from ghost_agent.utils.host_paths import iter_regular_files
    top = tmp_path / "t"
    for d in ("c", "a", "b"):
        (top / d).mkdir(parents=True)
        (top / d / "x.txt").write_text(d)
    (top / "z.txt").write_text("z")
    fd = os.open(str(top), os.O_RDONLY | os.O_DIRECTORY)
    try:
        order = [r for r, _b in iter_regular_files(fd)]
    finally:
        os.close(fd)
    assert order == ["z.txt", "a/x.txt", "b/x.txt", "c/x.txt"]
