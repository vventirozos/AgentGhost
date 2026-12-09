"""§4XC leftovers — the cross-file hand-offs of workers B, C and D.

Each test names the old behaviour it fails on. Behavioural only: every test
builds a world (planted links, FIFOs, oversize files) and calls the real code.
"""
import asyncio
import os
import threading
import types
from pathlib import Path

import pytest

from ghost_agent.utils import host_paths as hp

PID = "abcdef012345"
SECRET = "SECRET-HOST-FILE"


def _linked_scope(tmp_path):
    """<root>/projects/<PID> is a link to a directory outside the sandbox."""
    root = tmp_path / "sandbox"
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "projects").mkdir(parents=True)
    os.symlink("../../outside", root / "projects" / PID)
    (outside / "victim.txt").write_text(SECRET)
    (outside / "victim.md").write_text(SECRET)
    return root, root / "projects" / PID, outside


def _in_thread(fn, timeout=5.0):
    """Run ``fn`` in a daemon thread; (finished, result). Old code blocked forever on a FIFO."""
    box = {}

    def run():
        box["r"] = fn()
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return (not t.is_alive()), box.get("r")


# ── 1. agent ports: the services mock-server guard (unchanged by §4XC) ──────────────────────────────────
def test_a_service_binding_the_agent_port_is_still_refused(tmp_path):
    """Control: the services mock-server guard stays (a SERVER naming 127.0.0.1:8000 is the stand-in shape)."""
    from ghost_agent.sandbox.services import ServiceSupervisor
    err = ServiceSupervisor._validate_command("python3 -m http.server --bind 127.0.0.1:8000")
    assert err and "8000" in err


# ── 3. host paths ─────────────────────────────────────────────────────────────────────────────────────────
def test_forget_never_unlinks_through_a_planted_project_link(tmp_path):
    """Old: `os.walk(Path(scoped).resolve())` walked the link's target and unlinked the host file."""
    from unittest.mock import MagicMock
    from ghost_agent.tools.memory import tool_unified_forget
    root, scoped, outside = _linked_scope(tmp_path)
    ms = MagicMock()                    # memory on (with it off, forget returns before the disk step)
    ms.collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}
    res = asyncio.run(tool_unified_forget(target="victim.txt", sandbox_dir=scoped, memory_system=ms))
    assert "Deleted" not in str(res), str(res)[:300]
    assert (outside / "victim.txt").read_text() == SECRET, str(res)[:300]


def test_the_report_file_hint_lists_nothing_through_a_planted_project_link(tmp_path):
    """Old: the hint listed `victim.md` from the link's target (host file names to the model)."""
    from ghost_agent.tools.report_pdf import _available_files_hint
    root, scoped, outside = _linked_scope(tmp_path)
    assert "victim" not in _available_files_hint(scoped)


def test_a_fork_of_a_linked_source_copies_nothing(tmp_path):
    """Old: `rsync src/` (and copytree) followed a source that is a link and copied the host files."""
    from ghost_agent.core.isolation import fork_workspace
    root, scoped, outside = _linked_scope(tmp_path)
    res = fork_workspace(scoped, label="t")
    try:
        assert not (Path(res.path) / "victim.txt").exists()
        assert res.complete is False
    finally:
        import shutil
        shutil.rmtree(res.path, ignore_errors=True)


def test_a_fork_of_a_real_folder_still_copies(tmp_path):
    from ghost_agent.core.isolation import fork_workspace
    src = tmp_path / "sandbox" / "projects" / PID
    src.mkdir(parents=True)
    (src / "app.py").write_text("print(1)")
    res = fork_workspace(src, label="t")
    try:
        assert (Path(res.path) / "app.py").read_text() == "print(1)" and res.complete
    finally:
        import shutil
        shutil.rmtree(res.path, ignore_errors=True)


def test_the_screenshot_render_check_never_reads_a_link_or_a_fifo(tmp_path):
    """Old: `Image.open(path)` followed a link to any host image, and blocked forever on a FIFO."""
    from PIL import Image
    from ghost_agent.tools.browser import analyze_screenshot_render
    real = tmp_path / "host.png"
    Image.new("RGB", (40, 40), (255, 0, 0)).save(real)
    assert analyze_screenshot_render(str(real)) is not None                   # control: a real frame is judged
    link = tmp_path / "shot.png"
    os.symlink(real, link)
    assert analyze_screenshot_render(str(link)) is None
    fifo = tmp_path / "fifo.png"
    os.mkfifo(fifo)
    done, r = _in_thread(lambda: analyze_screenshot_render(str(fifo)))
    assert done and r is None


def test_execute_whole_file_reads_never_follow_a_link_or_open_a_fifo(tmp_path):
    """Old `_read_capped`: stat then `path.open` — followed a link to a host file; a FIFO hung the read."""
    from ghost_agent.tools import execute as E
    host = tmp_path / "host_secret.py"
    host.write_text(SECRET)
    link = tmp_path / "app.py"
    os.symlink(host, link)
    with pytest.raises(OSError):
        E._read_capped(link)
    fifo = tmp_path / "pipe.py"
    os.mkfifo(fifo)

    def _try():
        try:
            return E._read_capped(fifo)
        except OSError:
            return "refused"
    done, r = _in_thread(_try)
    assert done and r == "refused"
    big = tmp_path / "big.py"
    big.write_bytes(b"x" * 101)
    assert E._read_capped(big, 100) is None and E._read_capped(big, 101) == "x" * 101


def test_the_container_sweep_registry_read_never_wedges_on_a_fifo(tmp_path):
    """Old: `open(.jobs/registry.json)` on a planted FIFO blocked the sweep forever."""
    from ghost_agent.sandbox.docker import DockerSandbox
    ws = tmp_path / "ws"
    (ws / ".jobs").mkdir(parents=True)
    os.mkfifo(ws / ".jobs" / "registry.json")
    done, r = _in_thread(lambda: DockerSandbox._workspace_has_running_job(None, str(ws)))
    assert done and r is True                                                 # unreadable → assume live, spare
    os.unlink(ws / ".jobs" / "registry.json")
    assert DockerSandbox._workspace_has_running_job(None, str(ws)) is False   # missing → no running job
    (ws / ".jobs" / "registry.json").write_text('{"job-1": {"state": "running"}}')
    assert DockerSandbox._workspace_has_running_job(None, str(ws)) is True


class _Mgr:
    def __init__(self, ws):
        self.host_workspace = str(ws)


def _swap_dir_for_link(ws: Path, name: str, outside: Path):
    """The race: the dir was checked real, then swapped for a link before the write."""
    real = ws / name
    real.mkdir(parents=True, exist_ok=True)
    checked = real                                                            # what `host_dir` returned
    os.rename(real, ws / (name + ".gone"))
    os.symlink(outside, real)
    return checked


@pytest.mark.parametrize("which", ["services", "jobs"])
def test_a_registry_save_never_lands_through_a_dir_swapped_after_the_check(tmp_path, monkeypatch, which):
    """Old: `_write_text_nofollow(tmp)` + `os.replace` walked `.services`/`.jobs` again — a swap after `host_dir`
    checked it put `registry.json` in the link's target (a host directory)."""
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    if which == "services":
        from ghost_agent.sandbox import services as S
        sup = S.ServiceSupervisor(_Mgr(ws))
        name = S.SERVICES_DIRNAME
    else:
        from ghost_agent.sandbox import jobs as J
        sup = J.SandboxJobSupervisor(_Mgr(ws))
        name = J.JOBS_DIRNAME
    checked = _swap_dir_for_link(ws, name, outside)
    monkeypatch.setattr(type(sup), "host_dir", property(lambda self: checked))
    monkeypatch.setattr("ghost_agent.sandbox.registry_guard.refuse_save_if_unreadable", lambda *_: None)
    with pytest.raises((OSError, ValueError)):
        sup._save({})
    assert list(outside.iterdir()) == []


def test_rmtree_under_never_deletes_through_a_swapped_parent(tmp_path):
    """Old `purge_state`: checked, then `shutil.rmtree(p)` — `state/` swapped for a link in between moved the
    delete onto the host. `rmtree_under` walks from the root with O_NOFOLLOW at every step."""
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    (outside / "victim").mkdir(parents=True)
    (outside / "victim" / "f").write_text(SECRET)
    (ws / ".services").mkdir(parents=True)
    os.symlink(outside, ws / ".services" / "state")
    with pytest.raises(OSError):
        hp.rmtree_under(ws, ws / ".services" / "state" / "victim")
    assert (outside / "victim" / "f").read_text() == SECRET
    os.symlink(outside / "victim", ws / ".services" / "linked")
    assert hp.rmtree_under(ws, ws / ".services" / "linked") is False          # a link AT the path: refused
    assert (outside / "victim" / "f").exists()
    real = ws / ".services" / "real" / "a" / "b"
    real.mkdir(parents=True)
    (real / "x").write_text("1")
    os.symlink(outside / "victim" / "f", real / "lnk")                       # a link INSIDE: unlinked, not followed
    assert hp.rmtree_under(ws, ws / ".services" / "real") is True
    assert not (ws / ".services" / "real").exists() and (outside / "victim" / "f").read_text() == SECRET


def test_project_file_reads_are_bounded_by_their_share(tmp_path, monkeypatch):
    """Old: `read_text_nofollow(fn)` with no `max_bytes` pulled a whole multi-GB file into memory."""
    from ghost_agent.core import project_advancer as A
    root = tmp_path / "sandbox"
    base = root / "projects" / PID
    (base / "research").mkdir(parents=True)
    (base / "app.py").write_text("x" * 5000)
    (base / "research" / "brief.md").write_text("y" * 5000)
    seen = []
    real = A.read_text_nofollow

    def spy(name, **kw):
        seen.append((name, kw.get("max_bytes", 0)))
        return real(name, **kw)
    monkeypatch.setattr(A, "read_text_nofollow", spy)
    store = types.SimpleNamespace(sandbox_root=str(root))
    A._gather_project_files(store, PID, per_file_chars=100)
    A._gather_research_briefs(store, PID, per_brief_chars=100)
    assert seen and all(0 < mb <= 4 * 100 + 4 for _, mb in seen), seen


def test_lab_paths_never_go_through_a_planted_project_link(tmp_path):
    """Old `_inside_refusal`: an unresolved path under `projects/<id>` (a link) passed the parents test."""
    from ghost_agent.tools import labs as L
    root, scoped, outside = _linked_scope(tmp_path)
    ctx = types.SimpleNamespace(sandbox_dir=str(root), project_store=None, confine_writes_to_project=False,
                                active_project_id=PID)
    monkey_scope = (str(scoped), PID)
    import ghost_agent.tools.file_system as fs
    orig = fs.project_scoped_sandbox
    fs.project_scoped_sandbox = lambda c: monkey_scope
    try:
        assert L._inside_refusal(ctx, root.resolve() / "projects" / PID / "victim.txt", "victim.txt")
        p, err = L._sandbox_path(ctx, "victim.txt")
        assert p is None and err
    finally:
        fs.project_scoped_sandbox = orig


def test_execute_source_read_never_follows_a_parent_link_from_the_outer_root(tmp_path):
    """§4XC r1 (host-path reviewer C-1, execute's script read): `_get_safe_path` checks a path, then the
    source is read; a parent folder swapped for a link in between must not be followed — the read walks
    from the OUTER sandbox root with O_NOFOLLOW at every folder."""
    from ghost_agent.tools.execute import _read_capped
    sb = tmp_path / "sandbox"; (sb / "d").mkdir(parents=True)
    (sb / "d" / "app.py").write_text("print('mine')\n")
    assert _read_capped(sb / "d" / "app.py", sandbox_dir=sb) == "print('mine')\n"       # control
    host = tmp_path / "host"; host.mkdir(); (host / "app.py").write_text("HOST-SECRET\n")
    import shutil
    shutil.rmtree(sb / "d"); (sb / "d").symlink_to(host)                                  # the swap
    with pytest.raises((OSError, ValueError)):
        _read_capped(sb / "d" / "app.py", sandbox_dir=sb)
    with pytest.raises((OSError, ValueError)):                                            # no root: kernel path check
        _read_capped(sb / "d" / "app.py")
