"""§4XC round 2, stage D — the final review's CRIT + MAJOR classes, each pinned deterministically.

CRIT    dream backfill read a planted LEAF link to a host file into the manifest prompt.
MAJOR-1 `read_capped_verified(realpath(p))` re-resolved at use: verifier / task_deliverable / face_region /
        browser_support / project_concepts / subject_photos followed a link planted after the caller's check.
MAJOR-2 `os.fwalk` opens sub-folders with a plain O_RDONLY: a folder swapped for a link to a FIFO WEDGED
        the thread (load_workspace's unfreeze, cleanup's walk, the version walk).
MAJOR-3 by-path LISTING put HOST file names in the prompt / DB (folder_layout, snapshot_folder, the cleanup
        walk feeding register_file_artifact, _find_elsewhere, _resolve_image_path).
K*      the reviewer's surviving mutants (K1 K3 K13 K14), killed here.

Each swap lands where a by-path implementation would follow it — `os.scandir(<path>)` for a listing, the
consumer's turn for a walk — and the test asserts nothing of the temp "host" comes back, nothing hangs.
"""
import asyncio
import errno
import json
import os
import shutil
import threading
import zipfile
from pathlib import Path

import pytest

PID = "a1b2c3d4e5f6"


def _host(tmp_path, name="host"):
    h = tmp_path / name
    h.mkdir()
    (h / "taxes_2025.pdf").write_text("HOST SECRET")
    (h / "id_ed25519").write_text("HOST KEY")
    return h


def _scope(tmp_path):
    sb = tmp_path / "sandbox"
    ws = sb / "projects" / PID
    ws.mkdir(parents=True)
    return sb, ws


def _swap(folder: Path, target: Path) -> None:
    side = folder.parent / (".swapped_" + folder.name)
    os.rename(folder, side)
    os.symlink(target, folder)


@pytest.fixture
def scandir_swap(monkeypatch):
    """`os.scandir(<a path ending /sub>)` swaps that folder for a link to the host first — the window a
    by-path listing has; a listing through an fd (an int) never triggers it."""
    real = os.scandir
    state = {"host": None, "done": False}

    def hook(p="."):
        if (not state["done"] and isinstance(p, (str, os.PathLike)) and str(p).endswith("/sub")
                and state["host"] is not None):
            state["done"] = True
            _swap(Path(p), state["host"])
        return real(p)
    monkeypatch.setattr(os, "scandir", hook)
    return state


def _no_host_names(items, what):
    blob = json.dumps([str(x) for x in items])
    assert "taxes" not in blob and "id_ed25519" not in blob, f"HOST names reached {what}: {blob[:300]}"


# ── CRIT: dream backfill ────────────────────────────────────────────────────────────────────────────────────
def test_CRIT_dream_backfill_never_reads_a_leaf_link_to_a_host_file(tmp_path):
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.core.dream import Dreamer
    host = _host(tmp_path)
    sb = tmp_path / "sandbox"
    sb.mkdir()
    store = ProjectStore(tmp_path / "mem", sandbox_root=sb)
    pid = store.create_project("demo")
    ws = Path(store.get_project(pid)["workspace_dir"])
    tid = store.add_task(pid, "write notes")
    tid = tid if isinstance(tid, str) else tid.get("id")
    os.symlink(os.path.relpath(host / "id_ed25519", ws), ws / "notes.md")
    store.register_file_artifact(tid, "notes.md")
    (ws / "real.md").write_text("a real sandbox note")
    store.register_file_artifact(tid, "real.md")
    seen = {}

    class LLM:
        async def chat_completion(self, payload, **kw):
            seen["prompt"] = payload["messages"][1]["content"]
            return {"choices": [{"message": {"content": json.dumps({"descriptions": ["x", "y"]})}}]}

    class Ctx:
        pass
    ctx = Ctx()
    ctx.project_store = store
    ctx.llm_client = LLM()
    d = Dreamer.__new__(Dreamer)
    d.context = ctx
    asyncio.run(d._backfill_file_manifests("m"))
    assert "HOST KEY" not in seen.get("prompt", ""), "a HOST file's bytes reached the manifest prompt"
    assert "a real sandbox note" in seen.get("prompt", ""), "the real deliverable is still described"


# ── MAJOR-1: reads at the path AS CHECKED ───────────────────────────────────────────────────────────────────
def test_M1_the_verifier_never_reads_a_leaf_swapped_for_a_link_after_the_check(tmp_path):
    from ghost_agent.core.agent import _resolve_image_path
    from ghost_agent.core.verifier import _read_image_bytes
    host = _host(tmp_path)
    (host / "passport.png").write_bytes(b"\x89PNG\r\n\x1a\nHOST-PIXELS")
    sb, ws = _scope(tmp_path)
    (ws / "out").mkdir()
    img = ws / "out" / "plot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nsandbox pixels")
    checked = _resolve_image_path("out/plot.png", ws)
    assert checked
    os.unlink(img)
    os.symlink(os.path.relpath(host / "passport.png", img.parent), img)
    for sd in (ws, None):                       # with the turn's sandbox, and with none (the path's own scope)
        try:
            data = _read_image_bytes(Path(checked), sd)
        except OSError:
            data = b""
        assert b"HOST-PIXELS" not in data


def test_M1_a_deliverable_head_is_never_read_through_a_folder_swapped_after_the_check(tmp_path):
    from ghost_agent.core import task_deliverable as TD
    host = _host(tmp_path)
    (host / "report.md").write_text("host secret words")
    sb, ws = _scope(tmp_path)
    (ws / "docs").mkdir()
    (ws / "docs" / "report.md").write_text("ok ok ok")
    _swap(ws / "docs", host)                    # after deliverable_problem looked
    for kw in ({"ws": ws}, {}):
        assert TD._read_head(ws / "docs" / "report.md", **kw) is None


def test_M1_face_region_browser_and_concepts_read_the_checked_path(tmp_path):
    from ghost_agent.tools import face_region as FR
    from ghost_agent.tools.browser_support import _overwrite_refusal
    from ghost_agent.core.project_concepts import _read_requirements
    host = _host(tmp_path)
    (host / "requirements.txt").write_text("HOSTPKG==1\n")
    from PIL import Image
    Image.new("RGB", (64, 64), (200, 10, 10)).save(host / "photo.jpg", "JPEG")   # a REAL image: a by-path
    # read would decode it, so only a refused read raises below
    sb, ws = _scope(tmp_path)
    (ws / "pics").mkdir()
    _swap(ws / "pics", host)
    with pytest.raises(OSError):
        FR._open(ws / "pics" / "photo.jpg", sandbox_dir=ws)
    with pytest.raises(OSError):
        FR._open(ws / "pics" / "photo.jpg")     # no sandbox given: the scope the path is spelled in
    # an existing non-PNG reached through a link: the head is never read (refusal stays "")
    assert _overwrite_refusal(ws / "pics" / "photo.jpg", ws) == ""
    os.symlink(host / "requirements.txt", ws / "requirements.txt")
    assert _read_requirements(str(ws)) == ""
    os.unlink(ws / "requirements.txt")
    (ws / "requirements.txt").write_text("flask==3\n")
    assert "flask" in _read_requirements(str(ws))


def test_M1_the_scan_flags_read_capped_verified_of_a_resolve_call():
    """Enumeration: `read_capped_verified(realpath(...))` / `(... .resolve())` is a finding, shown firing."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_4xc_host_paths_enum import scan
    for src in ("import os\nfrom x import read_capped_verified\ndef f(p):\n    read_capped_verified(os.path.realpath(p), 8)\n",
                "from x import read_capped_verified\ndef f(p):\n    read_capped_verified(p.resolve(), 8)\n"):
        assert any("resolved at use" in str(h) for h in scan(src)), src


# ── MAJOR-2: no walk can be wedged by a FIFO ────────────────────────────────────────────────────────────────
def _finishes(fn, seconds=10.0):
    box = {}

    def run():
        try:
            box["out"] = fn()
        except BaseException as e:  # noqa: BLE001
            box["err"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    return not t.is_alive(), box


def _fifo_tree(tmp_path):
    sb, ws = _scope(tmp_path)
    for d in ("a", "b"):
        (ws / d).mkdir()
        (ws / d / "f.txt").write_text(d)
    fifo = tmp_path / "ff"
    os.mkfifo(fifo)
    return sb, ws, fifo


def test_M2_walk_fd_never_opens_a_folder_swapped_for_a_link_to_a_fifo(tmp_path):
    from ghost_agent.utils.host_paths import walk_fd
    sb, ws, fifo = _fifo_tree(tmp_path)

    def go():
        seen = []
        fd = os.open(str(ws), os.O_RDONLY | os.O_DIRECTORY)
        try:
            for dp, dirs, files, _dfd in walk_fd(".", fd):
                if dp == ".":
                    shutil.rmtree(ws / "a")
                    os.symlink(fifo, ws / "a")          # after the listing, before the descent
                seen.append(dp)
        finally:
            os.close(fd)
        return seen
    done, box = _finishes(go)
    assert done, "the walk WEDGED on a link to a FIFO"
    assert box.get("out") == [".", "./b"]


def test_M2_the_load_unfreeze_never_wedges_on_a_fifo(tmp_path, monkeypatch):
    from ghost_agent.api import routes as R
    sb, ws, fifo = _fifo_tree(tmp_path)
    real = R._owner_access_at
    state = {"n": 0}

    def swap_then(pfd, name):                    # the top listed, `a` repaired: `b` swapped before the descent
        if name == "a" and not state["n"]:
            state["n"] = 1
            shutil.rmtree(ws / "b")
            os.symlink(fifo, ws / "b")
        return real(pfd, name)
    monkeypatch.setattr(R, "_owner_access_at", swap_then)
    done, box = _finishes(lambda: R._unfreeze_tree(ws, sb))
    assert state["n"] == 1, "the swap never happened"
    assert done, "_unfreeze_tree WEDGED on a link to a FIFO (and with it the load route)"


def test_M2_the_cleanup_and_version_walks_never_wedge_on_a_fifo(tmp_path, monkeypatch):
    from ghost_agent.core import workspace_cleanup as WC
    sb, ws, fifo = _fifo_tree(tmp_path)

    def cleanup():
        out = []
        for dp, dirs, files in WC._walk(ws):
            if dp == str(ws):
                shutil.rmtree(ws / "a")
                os.symlink(fifo, ws / "a")
            out.append(dp)
        return out
    done, box = _finishes(cleanup)
    assert done, "the cleanup walk WEDGED"
    monkeypatch.setenv("GHOST_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    from ghost_agent.tools import file_versions as FV
    (ws / "c").mkdir()
    (ws / "c" / "x.txt").write_text("x")
    (ws / "c" / "sub").mkdir()
    real = FV._safe_dir

    def swap_then(store, rel_parent):
        if (ws / "c" / "sub").is_dir() and not (ws / "c" / "sub").is_symlink():
            shutil.rmtree(ws / "c" / "sub")
            os.symlink(fifo, ws / "c" / "sub")
        return real(store, rel_parent)
    monkeypatch.setattr(FV, "_safe_dir", swap_then)
    done, box = _finishes(lambda: FV.keep_previous([ws / "c"], ws))
    assert done, "the version walk WEDGED"


async def test_M2_the_load_route_runs_the_wipe_off_the_event_loop(tmp_path, monkeypatch):
    """A slow wipe must not hold the loop: another coroutine keeps running while it works."""
    from ghost_agent.api import routes as R
    from tests.test_4gm_round7_routes import _load, _save_bytes
    src = tmp_path / "src"
    src.mkdir()
    (src / "n.txt").write_text("new")
    archive = await _save_bytes(src)
    live = tmp_path / "live"
    (live / "old").mkdir(parents=True)
    loop_thread = threading.get_ident()
    where = {}
    real = R._unfreeze_tree

    def spy(item, base=None):
        where["thread"] = threading.get_ident()
        return real(item, base)
    monkeypatch.setattr(R, "_unfreeze_tree", spy)
    await _load(live, archive)
    assert where.get("thread") not in (None, loop_thread), "the wipe walked ON the event loop"


# ── MAJOR-3: no listing returns a HOST name ─────────────────────────────────────────────────────────────────
def test_M3_folder_layout_never_lists_a_host_folder(tmp_path, scandir_swap):
    from ghost_agent.memory import projects as P
    host = _host(tmp_path)
    sb, ws = _scope(tmp_path)
    (ws / "sub").mkdir()
    (ws / "sub" / "a.txt").write_text("a")
    (ws / "app.py").write_text("x")

    class S:
        sandbox_root = str(sb)

        def _default_workspace(self, p):
            return str(sb / "projects" / p)
    scandir_swap["host"] = host
    out = P.folder_layout(S(), PID, 40)
    _no_host_names(out, "the briefing layout")
    assert "app.py" in out


def test_M3_snapshot_folder_never_records_a_host_folder(tmp_path, scandir_swap):
    from ghost_agent.memory import projects as P
    host = _host(tmp_path)
    sb, ws = _scope(tmp_path)
    (ws / "sub").mkdir()
    (ws / "sub" / "a.txt").write_text("a")
    (ws / "app.py").write_text("x")
    scandir_swap["host"] = host
    snap = P.snapshot_folder(ws, sandbox_dir=sb)
    _no_host_names(list(snap or {}), "the change snapshot")
    assert "app.py" in (snap or {}), "the snapshot still records the workspace's own files"


def test_M3_the_cleanup_walk_never_yields_host_names_W4(tmp_path, scandir_swap):
    """Battery W4 (a walk BY PATH): the cleanup walk's names feed register_file_artifact (deliverables,
    briefing, owner UI). Two windows: a by-path listing of `sub` (swapped as it is listed), and the descent
    after the top was yielded."""
    from ghost_agent.core import workspace_cleanup as WC
    host = _host(tmp_path)
    sb, ws = _scope(tmp_path)
    (ws / "sub").mkdir()
    (ws / "sub" / "a.txt").write_text("a")
    scandir_swap["host"] = host
    names = [n for _dp, _d, files in WC._walk(ws) for n in files]
    _no_host_names(names, "the cleanup walk (listing window)")
    os.unlink(ws / "sub") if (ws / "sub").is_symlink() else None
    shutil.rmtree(ws / ".swapped_sub", ignore_errors=True)
    (ws / "sub").mkdir(exist_ok=True)
    (ws / "sub" / "a.txt").write_text("a")
    scandir_swap["done"] = True
    names = []
    for dp, _d, files in WC._walk(ws):
        if dp == str(ws):                        # the top listed: `sub` swapped before the descent
            _swap(ws / "sub", host)
        names += files
    assert (ws / "sub").is_symlink()
    _no_host_names(names, "the cleanup walk")


def test_M3_find_elsewhere_and_the_image_resolver_never_list_a_host_folder(tmp_path, scandir_swap):
    from ghost_agent.core.task_deliverable import _find_elsewhere
    from ghost_agent.core.agent import _resolve_image_path
    host = _host(tmp_path)
    (host / "x").mkdir()
    (host / "x" / "taxes_2025.pdf").write_text("s")
    sb, ws = _scope(tmp_path)
    (ws / "sub").mkdir()
    scandir_swap["host"] = host
    assert _find_elsewhere(ws, "taxes_2025.pdf") is None
    os.unlink(ws / "sub") if (ws / "sub").is_symlink() else None
    (ws / "sub").mkdir(exist_ok=True)
    scandir_swap["done"] = False
    got = _resolve_image_path("taxes_2025.pdf", ws)
    _no_host_names([got or ""], "the image resolver")


def test_M3_the_scan_flags_listing_calls():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_4xc_host_paths_enum import scan
    for src in ("import os\ndef f(p):\n    os.walk(p)\n", "import os\ndef f(p):\n    os.listdir(p)\n",
                "import os\ndef f(p):\n    os.scandir(p)\n", "def f(p):\n    p.iterdir()\n",
                "def f(p):\n    p.rglob('*')\n", "def f(p):\n    p.glob('*.py')\n",
                "import glob\ndef f(p):\n    glob.glob(p)\n", "import os\ndef f(p):\n    os.fwalk(p)\n"):
        assert scan(src), src


# ── the reviewer's survivors ────────────────────────────────────────────────────────────────────────────────
def test_K1_pinned_mkdirs_never_creates_through_a_link(tmp_path):
    from ghost_agent.api.routes import _pinned_mkdirs
    host = _host(tmp_path)
    stop = tmp_path / "live"
    stop.mkdir()
    os.symlink(host, stop / "a")
    with pytest.raises(OSError):
        _pinned_mkdirs(stop, stop / "a" / "b")
    assert not (host / "b").exists(), "a folder was created in the HOST through a link"


def test_K3_owner_access_never_chmods_through_a_link(tmp_path):
    from ghost_agent.api.routes import _owner_access_at
    host = _host(tmp_path)
    os.chmod(host, 0o500)
    live = tmp_path / "live"
    live.mkdir()
    os.symlink(host, live / "lnk")
    fd = os.open(str(live), os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert _owner_access_at(fd, "lnk") is False
    finally:
        os.close(fd)
        mode = os.stat(host).st_mode & 0o777
        os.chmod(host, 0o700)
    assert mode == 0o500, "a HOST folder was chmod'ed through a link"


def test_K14_dir_metadata_is_never_applied_through_a_swapped_parent(tmp_path):
    from ghost_agent.api.routes import _restore_dir_metadata
    host = _host(tmp_path)
    (host / "d").mkdir()
    os.chmod(host / "d", 0o755)
    live = tmp_path / "live"
    (live / "a" / "d").mkdir(parents=True)
    _swap(live / "a", host)
    zi = zipfile.ZipInfo("a/d/")
    zi.external_attr = (0o40700 << 16)
    _restore_dir_metadata(live / "a" / "d", zi, live)
    assert os.stat(host / "d").st_mode & 0o777 == 0o755, "a HOST folder's mode was restored through a link"


def test_K13_the_cross_device_trash_copies_then_removes_the_source(tmp_path, monkeypatch):
    from ghost_agent.memory import projects as P
    sb = tmp_path / "sandbox"
    sb.mkdir()
    store = P.ProjectStore(tmp_path / "mem", sandbox_root=sb)
    pid = store.create_project("T")
    ws = Path(store.get_project(pid)["workspace_dir"])
    (ws / "a.txt").write_text("A")
    (ws / "d").mkdir()
    (ws / "d" / "b.txt").write_text("B")
    real = os.rename

    def exdev(src, dst, *a, **k):
        if k.get("src_dir_fd") is not None:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real(src, dst, *a, **k)
    monkeypatch.setattr(P.os, "rename", exdev)
    dest = store._trash_workspace(pid, ws)
    assert dest is not None and (Path(dest) / "d" / "b.txt").read_text() == "B"
    assert not ws.exists(), "the source stayed after the cross-device copy"


# ── MINOR ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_minor_an_atomic_write_never_keeps_setuid_or_setgid(tmp_path):
    from ghost_agent.utils.host_paths import write_bytes_atomic_under
    f = tmp_path / "s.sh"
    f.write_text("x")
    os.chmod(f, 0o4755 | 0o2000)
    write_bytes_atomic_under(tmp_path, f, b"y")
    assert os.stat(f).st_mode & 0o7777 == 0o755


def test_M1_read_agent_path_spelled_through_an_alias_still_walks_pinned(tmp_path):
    """The sandbox spelled /private/var/…, the path spelled /var/… (macOS alias): still the pinned walk —
    a swapped folder is refused, a plain file is read (it used to fall through to a by-path read)."""
    from ghost_agent.utils.host_paths import read_agent_path
    real = Path(os.path.realpath(tmp_path))
    alias = None
    for a, b in (("/private/var/", "/var/"), ("/private/tmp/", "/tmp/")):
        if str(real).startswith(a):
            alias = Path(b + str(real)[len(a):])
    if alias is None or not alias.exists():
        pytest.skip("no /var alias on this host")
    host = _host(real)
    sb, ws = _scope(real)
    (ws / "docs").mkdir()
    (ws / "docs" / "ok.txt").write_text("fine")
    spelled = Path(str(ws).replace(str(real), str(alias)))
    assert read_agent_path(spelled / "docs" / "ok.txt", 100, sandbox_dir=ws) == b"fine"
    _swap(ws / "docs", host)
    with pytest.raises(OSError):
        read_agent_path(spelled / "docs" / "taxes_2025.pdf", 100, sandbox_dir=ws)


def test_D1_walk_in_sandbox_never_lists_a_start_folder_that_is_a_link(tmp_path):
    """The walk's START is opened through the pinned walk too: a start folder (or a parent of it) swapped
    for a link to the host lists nothing."""
    from ghost_agent.utils.host_paths import walk_in_sandbox, listdir_in_sandbox, rglob_in_sandbox
    host = _host(tmp_path)
    sb, ws = _scope(tmp_path)
    (ws / "a" / "sub").mkdir(parents=True)
    (ws / "a" / "sub" / "x.txt").write_text("x")
    assert [f for _d, _ds, fs in walk_in_sandbox(sb, ws / "a" / "sub") for f in fs] == ["x.txt"]
    _swap(ws / "a", host)
    _no_host_names([f for _d, _ds, fs in walk_in_sandbox(sb, ws / "a") for f in fs], "walk_in_sandbox")
    _no_host_names(rglob_in_sandbox(sb, ws / "a", "*"), "rglob_in_sandbox")
    with pytest.raises(OSError):
        listdir_in_sandbox(sb, ws / "a")


def test_CRIT_dream_backfill_never_reads_a_leaf_swapped_after_the_regular_file_check(tmp_path, monkeypatch):
    """The window between the candidate check (a regular file) and the read: the leaf becomes a link."""
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.core.dream import Dreamer
    from ghost_agent.utils import host_paths as HP
    host = _host(tmp_path)
    sb = tmp_path / "sandbox"
    sb.mkdir()
    store = ProjectStore(tmp_path / "mem", sandbox_root=sb)
    pid = store.create_project("demo")
    ws = Path(store.get_project(pid)["workspace_dir"])
    tid = store.add_task(pid, "write notes")
    tid = tid if isinstance(tid, str) else tid.get("id")
    (ws / "notes.md").write_text("plain notes")
    store.register_file_artifact(tid, "notes.md")
    real = HP.lstat_in_sandbox
    done = {}

    def check_then_swap(root, path):
        st = real(root, path)
        if Path(path).name == "notes.md" and not done:
            done["x"] = True
            os.unlink(path)
            os.symlink(host / "id_ed25519", path)
        return st
    monkeypatch.setattr(HP, "lstat_in_sandbox", check_then_swap)
    seen = {}

    class LLM:
        async def chat_completion(self, payload, **kw):
            seen["prompt"] = payload["messages"][1]["content"]
            return {"choices": [{"message": {"content": json.dumps({"descriptions": ["x"]})}}]}

    class Ctx:
        pass
    ctx = Ctx()
    ctx.project_store = store
    ctx.llm_client = LLM()
    d = Dreamer.__new__(Dreamer)
    d.context = ctx
    asyncio.run(d._backfill_file_manifests("m"))
    assert done, "the swap never happened"
    assert "HOST KEY" not in seen.get("prompt", ""), "a HOST file's bytes reached the manifest prompt"


def test_the_load_route_is_still_the_load_handler():
    """Stage D's own slip: the wipe helper was inserted between the route decorator and `load_workspace`,
    so the route served the HELPER. The endpoint behind the path is the handler."""
    from ghost_agent.api import routes as R
    eps = [r.endpoint for r in R.router.routes if getattr(r, "path", "") == "/api/workspace/load"]
    assert eps == [R.load_workspace], eps
