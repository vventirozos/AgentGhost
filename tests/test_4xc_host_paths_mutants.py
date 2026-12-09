"""§4XC r1 — pins for the mutants the round-1 review left alive, and for the
new chokepoint (`host_paths.pinned_parent` and its users). Each test names
the mutant it kills; all are behavioural (no source text is matched)."""
import asyncio
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ghost_agent.utils import host_paths as hp

PID = "abcdef012345"


def _scope_world(tmp_path):
    top = tmp_path.resolve()
    host = top / "host"
    host.mkdir()
    sb = top / "sb"
    scoped = sb / "projects" / PID
    scoped.mkdir(parents=True)
    return top, host, sb, scoped


# M7 — the temp file of an atomic write created without O_EXCL|O_NOFOLLOW
def test_a_link_planted_at_the_temp_name_is_never_written_through(tmp_path, monkeypatch):
    import secrets
    root = tmp_path.resolve() / "sb"
    root.mkdir()
    host = tmp_path.resolve() / "host.txt"
    host.write_text("HOST")
    monkeypatch.setattr(secrets, "token_hex", lambda n=None: "0" * 12)
    tmp_name = f".out.txt.{os.getpid()}.{'0' * 12}.tmp"
    os.symlink(str(host), root / tmp_name)
    with pytest.raises(OSError):
        hp.write_bytes_atomic_under(root, root / "out.txt", b"ATTACKER")
    assert host.read_text() == "HOST"
    assert not (root / "out.txt").exists()


# M8 — the tail read without its lseek returns the HEAD
def test_a_tail_read_returns_the_end_of_the_file(tmp_path):
    p = tmp_path / "log.txt"
    p.write_bytes(b"A" * 1000 + b"THE-END")
    assert hp.read_capped(p, 7, tail=True) == b"THE-END"
    assert hp.read_capped(p, 7, tail=True, root=tmp_path) == b"THE-END"
    assert hp.read_capped(p, 3) == b"AAA"


# M12 — the forget sweep's outer-root containment (a scope swapped for a
# link AFTER the sweep's own scope check: its resolved root is then the host
# folder, so only the outer-root test can tell)
def test_forget_never_plans_a_host_file_when_the_scope_is_swapped_after_its_check(tmp_path, monkeypatch):
    from ghost_agent.tools import memory as M
    top, host, sb, scoped = _scope_world(tmp_path)
    (host / "notes.md").write_text("HOST")
    (scoped / "other.txt").write_text("x")
    orig = hp.scoped_dir_refusal
    done = []

    def wrapped(sd):
        r = orig(sd)
        if not done and Path(str(sd)).name == PID:
            done.append(1)
            os.rename(scoped, sb / "projects" / "real")
            os.symlink(str(host), scoped)
        return r

    monkeypatch.setattr(hp, "scoped_dir_refusal", wrapped)
    ms = MagicMock()
    ms.get_library.return_value = []
    plan = M._Plan()
    tok = M._FORGET_PLAN.set(plan)
    try:
        out = asyncio.run(M.tool_unified_forget("notes.md", scoped, ms, None, None))
    finally:
        M._FORGET_PLAN.reset(tok)
    assert not [i for i in plan.items if "notes.md" in str(i)], plan.items
    for it in plan.items:                      # and nothing planned can reach it either
        M._execute_item(it, None, None, None, None, None)
    assert (host / "notes.md").read_text() == "HOST"
    assert "outside sandbox" in out


# M13 — the dispatcher's own scope refusal (the symbol index walks the
# folder itself, not a path `_get_safe_path` resolves)
def test_the_symbol_lookup_never_walks_a_project_folder_that_is_a_link(tmp_path):
    from ghost_agent.tools.file_system import tool_file_system
    top = tmp_path.resolve()
    host = top / "host"
    host.mkdir()
    (host / "secret_mod.py").write_text("def HOST_SECRET_FUNCTION():\n    pass\n")
    sb = top / "sb"
    (sb / "projects").mkdir(parents=True)
    scoped = sb / "projects" / PID
    os.symlink(str(host), scoped)
    out = str(asyncio.run(tool_file_system(operation="symbols", sandbox_dir=scoped,
                                           name="HOST_SECRET_FUNCTION")))
    assert "secret_mod.py" not in out


# M16 — the tree delete stats a child WITHOUT following it: a link to a folder
# is removed as a link (its target untouched) and the delete completes
def test_a_tree_delete_removes_a_linked_subfolder_as_a_link(tmp_path):
    root = tmp_path.resolve()
    host = root / "host"
    host.mkdir()
    (host / "keep.txt").write_text("HOST")
    tree = root / "sb" / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "a.txt").write_text("x")
    os.symlink(str(host), tree / "sub" / "link")
    assert hp.rmtree_under(root / "sb", tree) is True
    assert not tree.exists()
    assert (host / "keep.txt").read_text() == "HOST"


# --- the chokepoint ---------------------------------------------------------

def test_every_operation_refuses_a_linked_parent_and_touches_nothing(tmp_path):
    root = tmp_path.resolve() / "sb"
    (root / "real").mkdir(parents=True)
    host = tmp_path.resolve() / "host"
    host.mkdir()
    (host / "f.txt").write_text("HOST")
    (host / "d").mkdir()
    (host / "d" / "x").write_text("HOST")
    os.symlink(str(host), root / "lnk")
    p = root / "lnk"
    ops = [
        lambda: hp.read_capped(p / "f.txt", 100, root=root),
        lambda: hp.write_bytes_atomic_under(root, p / "f.txt", b"X"),
        lambda: hp.append_bytes_under(root, p / "f.txt", b"X"),
        lambda: hp.unlink_under(root, p / "f.txt"),
        lambda: hp.rmtree_under(root, p / "d"),
        lambda: hp.rename_under(root, p / "f.txt", root / "real" / "moved"),
        lambda: hp.copy_file_under(root, p / "f.txt", root / "real" / "copy"),
        lambda: hp.write_bytes_atomic_under(root, p / "new" / "n.txt", b"X", create_dirs=True),
    ]
    for op in ops:
        with pytest.raises((OSError, ValueError)):
            op()
    assert (host / "f.txt").read_text() == "HOST"
    assert (host / "d" / "x").read_text() == "HOST"
    assert sorted(x.name for x in host.iterdir()) == ["d", "f.txt"]
    assert not (root / "real" / "moved").exists() and not (root / "real" / "copy").exists()


def test_the_chokepoint_still_does_its_job_on_real_folders(tmp_path):
    root = tmp_path.resolve() / "sb"
    root.mkdir()
    f = root / "a" / "b" / "f.txt"
    hp.write_bytes_atomic_under(root, f, b"one", create_dirs=True)
    hp.append_bytes_under(root, f, b"+two")
    assert hp.read_capped(f, 100, root=root) == b"one+two"
    hp.copy_file_under(root, f, root / "a" / "c.txt")
    hp.rename_under(root, root / "a" / "c.txt", root / "z" / "d.txt")
    assert (root / "z" / "d.txt").read_bytes() == b"one+two"
    assert hp.unlink_under(root, root / "z" / "d.txt") is True
    assert hp.rmtree_under(root, root / "a") is True
    assert sorted(x.name for x in root.iterdir()) == ["z"]


def test_a_path_outside_the_root_or_with_dotdot_is_refused(tmp_path):
    root = tmp_path.resolve() / "sb"
    root.mkdir()
    (tmp_path / "out.txt").write_text("HOST")
    for p in (tmp_path / "out.txt", root / ".." / "out.txt", root):
        with pytest.raises(ValueError):
            hp.unlink_under(root, p)
    assert (tmp_path / "out.txt").read_text() == "HOST"


def test_a_deep_tree_is_refused_not_exhausting_descriptors(tmp_path):
    root = tmp_path.resolve() / "sb"
    d = root / "t"
    cwd = os.getcwd()
    d.mkdir(parents=True)
    os.chdir(d)
    try:
        for _ in range(hp.MAX_TREE_DEPTH + 5):
            os.mkdir("d")
            os.chdir("d")
    finally:
        os.chdir(cwd)
    with pytest.raises(OSError):
        hp.rmtree_under(root, d)


def test_a_copy_stops_at_the_depth_bound_and_names_what_it_skipped(tmp_path):
    from ghost_agent.tools.file_system import copytree_nofollow
    src = tmp_path / "w"
    (src).mkdir()
    (src / "top.txt").write_text("t")
    cwd = os.getcwd()
    os.chdir(src)
    try:
        for _ in range(hp.MAX_TREE_DEPTH + 3):
            os.mkdir("d")
            os.chdir("d")
    finally:
        os.chdir(cwd)
    skipped = copytree_nofollow(src, tmp_path / "copy", src)
    assert (tmp_path / "copy" / "top.txt").read_text() == "t"
    assert any("deeper than" in s for s in skipped)


def test_sandbox_writes_refuse_a_linked_project_folder(tmp_path):
    top, host, sb, scoped = _scope_world(tmp_path)
    os.rename(scoped, sb / "projects" / "real")
    os.symlink(str(host), scoped)
    with pytest.raises(PermissionError):
        hp.write_into_sandbox(scoped, scoped / "gen.png", b"PNG")
    with pytest.raises(PermissionError):
        hp.makedirs_in_sandbox(scoped, scoped / "sub")
    assert list(host.iterdir()) == []


def test_sandbox_writes_land_in_a_real_project_folder(tmp_path):
    top, host, sb, scoped = _scope_world(tmp_path)
    hp.write_into_sandbox(scoped, scoped / "subject_photos" / "a.png", b"PNG")
    assert (scoped / "subject_photos" / "a.png").read_bytes() == b"PNG"
    hp.makedirs_in_sandbox(scoped, scoped / "x" / "y")
    assert (scoped / "x" / "y").is_dir()


def test_the_download_save_never_lands_through_a_swapped_parent(tmp_path):
    from ghost_agent.tools import file_system as FS
    root = tmp_path.resolve() / "sb"
    (root / "d").mkdir(parents=True)
    host = tmp_path.resolve() / "host"
    host.mkdir()

    async def chunks():
        yield b"first"
        os.rename(root / "d", root / "d_real")
        os.symlink(str(host), root / "d")
        yield b"second"

    asyncio.run(FS._save_download_stream(root / "d" / "f.bin", chunks(), root=root))
    assert list(host.iterdir()) == []                # pinned before the swap: lands in the real folder
    assert (root / "d_real" / "f.bin").read_bytes() == b"firstsecond"


# M11 — the path hint's outer-root test (from the dir AS GIVEN: computed from
# the resolved scope it agreed with the scope test and could never fire)
def test_the_path_hint_never_names_a_host_file_when_the_scope_is_swapped_after_its_check(tmp_path, monkeypatch):
    from ghost_agent.tools import file_system as FS
    top, host, sb, scoped = _scope_world(tmp_path)
    (host / "docs").mkdir()
    (host / "docs" / "secret.txt").write_text("HOST")
    orig = hp.scoped_dir_refusal

    def wrapped(sd):
        r = orig(sd)
        if not os.path.islink(scoped):
            os.rename(scoped, sb / "projects" / "real")
            os.symlink(str(host), scoped)
        return r

    monkeypatch.setattr(hp, "scoped_dir_refusal", wrapped)
    assert FS._suffix_match("/home/someone/docs/secret.txt", scoped) is None


def test_the_path_hint_still_finds_a_sandbox_file(tmp_path):
    from ghost_agent.tools import file_system as FS
    top, host, sb, scoped = _scope_world(tmp_path)
    (scoped / "docs").mkdir()
    (scoped / "docs" / "a.txt").write_text("x")
    assert FS._suffix_match("/home/someone/docs/a.txt", scoped) == "docs/a.txt"


# M10 — the scope check covers `projects/` itself, not only `projects/<id>`
def test_a_projects_folder_that_is_a_link_refuses_the_scope(tmp_path):
    top = tmp_path.resolve()
    host = top / "host"
    (host / PID).mkdir(parents=True)                 # a real <id> folder under a linked projects/
    sb = top / "sb"
    sb.mkdir()
    os.symlink(str(host), sb / "projects")
    assert hp.scoped_dir_refusal(sb / "projects" / PID)
    assert hp.scoped_dir_refusal(top / "sb" / "projects" / PID) is not None


# M14 — the fork refuses a source that is a link (its target is a host folder)
@pytest.mark.parametrize("shape", ["source", "projects"])
def test_a_fork_never_copies_a_linked_source(tmp_path, shape):
    import shutil
    from ghost_agent.core.isolation import fork_workspace
    top = tmp_path.resolve()
    host = top / "host"
    (host / PID).mkdir(parents=True)
    (host / "secret.txt").write_text("HOST")
    (host / PID / "secret.txt").write_text("HOST")
    sb = top / "sb"
    if shape == "source":
        os.symlink(str(host), top / "ws")
        src = top / "ws"
    else:
        sb.mkdir()
        os.symlink(str(host), sb / "projects")
        src = sb / "projects" / PID
    fork = fork_workspace(src)
    try:
        assert fork.complete is False
        assert not (fork.path / "secret.txt").exists()
    finally:
        shutil.rmtree(fork.path, ignore_errors=True)


# C6 — an edit's opened inode must really be inside the outer root
def test_an_edit_target_whose_fd_is_outside_the_sandbox_is_refused(tmp_path):
    from ghost_agent.tools import file_system as FS
    top, host, sb, scoped = _scope_world(tmp_path)
    (host / "victim.py").write_text("x = 1\n")
    (scoped / "inside.py").write_text("x = 1\n")
    fd = os.open(str(host / "victim.py"), os.O_RDONLY)
    try:
        assert FS._inode_write_refusal(fd, "victim.py", scoped, None) is not None
    finally:
        os.close(fd)
    fd = os.open(str(scoped / "inside.py"), os.O_RDONLY)
    try:
        assert FS._inode_write_refusal(fd, "inside.py", scoped, None) is None
    finally:
        os.close(fd)


# C7 — a confirmed forget says WHY it refused (the project folder is a link)
def test_a_confirmed_forget_through_a_linked_project_folder_names_the_link(tmp_path):
    from ghost_agent.tools import memory as M
    top, host, sb, scoped = _scope_world(tmp_path)
    (scoped / "notes.md").write_text("p")
    (host / "notes.md").write_text("HOST")
    item = {"kind": "file", "ref": {"path": str(scoped / "notes.md"), "root": str(scoped)},
            "label": "file notes.md"}
    os.rename(scoped, sb / "projects" / "moved")
    os.symlink(str(host), scoped)
    out = M._execute_item(item, None, None, None, None, None)
    assert "is a link" in out and (host / "notes.md").read_text() == "HOST"


# C8 — an image reference in a linked project folder is refused BY NAME
def test_an_image_reference_in_a_linked_project_folder_names_the_link(tmp_path):
    from ghost_agent.tools import image_gen as ig
    top, host, sb, scoped = _scope_world(tmp_path)
    (host / "p.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    os.rename(scoped, sb / "projects" / "moved")
    os.symlink(str(host), scoped)
    with pytest.raises(ValueError, match="is a link"):
        ig._resolve_reference("p.png", scoped)


# C9 — a cleanup path with '..' is refused, not normalised onto a sibling
def test_job_cleanup_never_normalises_dotdot_onto_another_sandbox_file(tmp_path):
    from types import SimpleNamespace
    from ghost_agent.sandbox import jobs as jobs_mod
    sb = tmp_path.resolve() / "sb"
    (sb / "d").mkdir(parents=True)
    keep = sb / "keep.txt"
    keep.write_text("keep")
    sup = jobs_mod.SandboxJobSupervisor(SimpleNamespace(host_workspace=sb))
    sup._cleanup_files("job-0000abcd", entry={"cleanup_paths": [str(sb) + "/d/../keep.txt"]})
    assert keep.read_text() == "keep"


# C10 — an append onto a FIFO swapped in after the checks names the reason
def test_an_append_onto_a_swapped_in_fifo_says_it_is_not_a_regular_file(tmp_path, monkeypatch):
    from ghost_agent.tools import file_system as FS
    f = tmp_path / "story.md"
    f.write_text("one\n")
    orig = FS._parent_swapped

    def wrapped(sd, p):
        r = orig(sd, p)
        if not os.path.exists(str(f) + ".done"):
            open(str(f) + ".done", "w").close()
            os.unlink(f)
            os.mkfifo(f)
        return r

    monkeypatch.setattr(FS, "_parent_swapped", wrapped)
    out = str(asyncio.run(asyncio.wait_for(FS.tool_append_file("story.md", "two\n", tmp_path), 10)))
    assert "no longer a regular file" in out
