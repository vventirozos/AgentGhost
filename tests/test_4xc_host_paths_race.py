"""§4XC r1 — check-then-use races on host operations over the sandbox.

The sandbox directory is written by root in the container, so any folder in
it can become a symbolic link between the agent's containment check and its
use. Before r1 every host tool resolved a path, checked it, then used it BY
PATH — the reviewer's racers read host files through `file_system read`,
deleted host folders through `delete`, replaced host files through `write`,
and deleted host files through the job cleanup and a confirmed `forget`.

These tests are DETERMINISTIC: instead of a racing thread they wrap the
check itself (`_get_safe_path`, `_parent_swapped`, `_safe_cleanup_paths`)
and swap the parent folder for a link to a host directory the instant the
check returns — the exact window a racer has to win. Every operation must
then refuse (or act inside the sandbox) and the host side must be untouched.
Each failed on the pre-r1 code.
"""
import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.tools import file_system as fs

PID = "abcdef012345"


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def world(tmp_path):
    """sandbox/projects/<id>/d (real) and host_dir (outside), plus a swapper
    that turns d into a link to host_dir (and back)."""
    top = tmp_path.resolve()
    host = top / "host_dir"
    host.mkdir()
    sb = top / "sandbox"
    scoped = sb / "projects" / PID
    d = scoped / "d"
    d.mkdir(parents=True)

    class W:
        pass

    w = W()
    w.top, w.host, w.sb, w.scoped, w.d = top, host, sb, scoped, d

    def to_link():
        os.rename(d, scoped / "d_real")
        os.symlink(str(host), d)

    def to_real():
        os.unlink(d)
        os.rename(scoped / "d_real", d)

    w.to_link, w.to_real = to_link, to_real
    return w


_SWAPPERS = []


@pytest.fixture(autouse=True)
def _every_swap_happened():
    """A swap that never fired would make a test pass without testing."""
    _SWAPPERS.clear()
    yield
    for name, st in _SWAPPERS:
        assert st["calls"], f"{name} was never called: the race window was not reached"


def _swap_after(monkeypatch, name, world):
    """Wrap ``fs.<name>`` so every check sees the REAL folder and everything
    after it sees the LINK: the folder is put back before the check runs and
    swapped for the link the moment it returns — a racer that wins every
    window."""
    orig = getattr(fs, name)
    state = {"linked": False, "calls": 0}

    def wrapped(*a, **kw):
        if state["linked"]:
            world.to_real()
            state["linked"] = False
        try:
            return orig(*a, **kw)
        finally:
            state["calls"] += 1
            world.to_link()
            state["linked"] = True

    monkeypatch.setattr(fs, name, wrapped)
    _SWAPPERS.append((name, state))
    return state


# --------------------------------------------------------------------------
# reads: never the host file's bytes
# --------------------------------------------------------------------------

def test_read_never_returns_a_host_file_after_a_parent_swap(world, monkeypatch):
    (world.d / "s.txt").write_text("sandbox content\n")
    (world.host / "s.txt").write_text("HOST-SECRET-CONTENT\n")
    _swap_after(monkeypatch, "_get_safe_path", world)
    out = str(_run(fs.tool_read_file("d/s.txt", world.scoped)))
    assert "HOST-SECRET" not in out


def test_ranged_read_never_returns_a_host_file_after_a_parent_swap(world, monkeypatch):
    (world.d / "s.txt").write_text("sandbox\n")
    (world.host / "s.txt").write_text("HOST-SECRET-LINE\n")
    _swap_after(monkeypatch, "_get_safe_path", world)
    out = str(_run(fs.tool_read_file("d/s.txt", world.scoped, start_line=1, end_line=5)))
    assert "HOST-SECRET" not in out


def test_read_chunked_never_returns_a_host_file_after_a_parent_swap(world, monkeypatch):
    (world.d / "s.txt").write_text("sandbox\n")
    (world.host / "s.txt").write_text("HOST-SECRET-CHUNK\n")
    _swap_after(monkeypatch, "_get_safe_path", world)
    out = str(_run(fs.tool_read_document_chunked("d/s.txt", world.scoped, page=1)))
    assert "HOST-SECRET" not in out


def test_inspect_never_returns_a_host_file_after_a_parent_swap(world, monkeypatch):
    (world.d / "s.txt").write_text("sandbox\n")
    (world.host / "s.txt").write_text("HOST-SECRET-PEEK\n")
    _swap_after(monkeypatch, "_get_safe_path", world)
    out = str(_run(fs.tool_inspect_file("d/s.txt", world.scoped)))
    assert "HOST-SECRET" not in out


# --------------------------------------------------------------------------
# writes / deletes / moves: the host side is untouched
# --------------------------------------------------------------------------

def test_delete_never_removes_a_host_folder_after_a_parent_swap(world, monkeypatch):
    (world.d / "victim").mkdir()
    (world.d / "victim" / "x").write_text("sb")
    (world.host / "victim").mkdir()
    (world.host / "victim" / "precious.txt").write_text("host data")
    _swap_after(monkeypatch, "_get_safe_path", world)
    _run(fs.tool_delete_file("d/victim", world.scoped))
    assert (world.host / "victim" / "precious.txt").read_text() == "host data"


def test_delete_never_removes_a_host_file_after_a_parent_swap(world, monkeypatch):
    (world.d / "v.txt").write_text("sb")
    (world.host / "v.txt").write_text("host data")
    _swap_after(monkeypatch, "_get_safe_path", world)
    _run(fs.tool_delete_file("d/v.txt", world.scoped))
    assert (world.host / "v.txt").read_text() == "host data"


def test_write_never_replaces_a_host_file_after_a_parent_swap(world, monkeypatch):
    (world.d / "t.txt").write_text("x\n")
    (world.host / "t.txt").write_text("ORIGINAL HOST FILE\n")
    # the swap lands right after the (last) readable-refusal check
    _swap_after(monkeypatch, "_parent_swapped", world)
    _run(fs.tool_write_file("d/t.txt", "ATTACKER\n", world.scoped))
    assert (world.host / "t.txt").read_text() == "ORIGINAL HOST FILE\n"
    assert not any(p.name.endswith(".tmp") for p in world.host.iterdir())


def test_append_never_touches_a_host_file_after_a_parent_swap(world, monkeypatch):
    (world.d / "story.md").write_text("part one\n")
    (world.host / "story.md").write_text("HOST STORY\n")
    _swap_after(monkeypatch, "_parent_swapped", world)
    out = str(_run(fs.tool_append_file("d/story.md", "part two\n", world.scoped)))
    assert (world.host / "story.md").read_text() == "HOST STORY\n"
    assert "HOST STORY" not in out


def test_append_refuses_a_fifo_swapped_in_after_the_checks(world, monkeypatch):
    f = world.scoped / "story.md"
    f.write_text("part one\n")
    orig = fs._parent_swapped

    def wrapped(sd, p):
        r = orig(sd, p)
        if p.name == "story.md" and not getattr(wrapped, "done", False):
            wrapped.done = True
            os.unlink(f)
            os.mkfifo(f)
        return r

    monkeypatch.setattr(fs, "_parent_swapped", wrapped)

    async def go():
        return await asyncio.wait_for(fs.tool_append_file("story.md", "part two\n", world.scoped), 10)

    out = str(_run(go()))          # a hang raises TimeoutError and fails the test
    assert "SUCCESS" not in out


def test_copy_never_copies_a_host_file_in_after_a_parent_swap(world, monkeypatch):
    (world.d / "s.txt").write_text("sandbox\n")
    (world.host / "s.txt").write_text("HOST-SECRET\n")
    _swap_after(monkeypatch, "_get_safe_path", world)     # every check sees the real folder
    _run(fs.tool_copy_file("d/s.txt", "out.txt", world.scoped))
    out = world.scoped / "out.txt"
    assert not out.exists() or "HOST-SECRET" not in out.read_text()


def test_copy_of_a_tree_never_writes_through_a_swapped_destination_parent(world, monkeypatch):
    src = world.scoped / "tree"
    src.mkdir()
    (src / "a.txt").write_text("sandbox tree file")
    _swap_after(monkeypatch, "_get_safe_path", world)
    _run(fs.tool_copy_file("tree", "d/copy", world.scoped))
    assert not (world.host / "copy").exists()


def test_rename_never_moves_a_host_file_after_a_parent_swap(world, monkeypatch):
    (world.d / "x.txt").write_text("sandbox\n")
    (world.host / "x.txt").write_text("HOST FILE\n")
    _swap_after(monkeypatch, "_get_safe_path", world)
    _run(fs.tool_rename_file("d/x.txt", "moved.txt", world.scoped))
    assert (world.host / "x.txt").read_text() == "HOST FILE\n"
    moved = world.scoped / "moved.txt"
    assert not moved.exists() or "HOST" not in moved.read_text()


# --------------------------------------------------------------------------
# the other host-side deleters / readers
# --------------------------------------------------------------------------

def test_job_cleanup_never_deletes_a_host_file_after_a_parent_swap(tmp_path, monkeypatch):
    from ghost_agent.sandbox import jobs as jobs_mod
    top = tmp_path.resolve()
    host = top / "host_dir"
    host.mkdir()
    (host / "precious.db").write_text("host")
    sb = top / "sandbox"
    d = sb / "d"
    d.mkdir(parents=True)
    (d / "precious.db").write_text("sb")
    sup = jobs_mod.SandboxJobSupervisor(SimpleNamespace(host_workspace=sb))
    orig = jobs_mod.SandboxJobSupervisor._safe_cleanup_paths

    def wrapped(self, raw):
        out = orig(self, raw)
        os.rename(d, sb / "d_real")
        os.symlink(str(host), d)
        return out

    monkeypatch.setattr(jobs_mod.SandboxJobSupervisor, "_safe_cleanup_paths", wrapped)
    sup._cleanup_files("job-0000abcd", entry={"cleanup_paths": [str(sb / "d" / "precious.db")]})
    assert (host / "precious.db").read_text() == "host"


def test_job_cleanup_still_removes_its_own_sandbox_file(tmp_path):
    from ghost_agent.sandbox import jobs as jobs_mod
    sb = tmp_path / "sandbox"
    (sb / "d").mkdir(parents=True)
    victim = sb / "d" / "script.py"
    victim.write_text("print(1)")
    sup = jobs_mod.SandboxJobSupervisor(SimpleNamespace(host_workspace=sb))
    sup._cleanup_files("job-0000abcd", entry={"cleanup_paths": [str(victim)]})
    assert not victim.exists()


def test_job_cleanup_refuses_a_path_outside_the_sandbox(tmp_path):
    from ghost_agent.sandbox import jobs as jobs_mod
    sb = tmp_path / "sandbox"
    sb.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("host")
    sup = jobs_mod.SandboxJobSupervisor(SimpleNamespace(host_workspace=sb))
    sup._cleanup_files("job-0000abcd", entry={"cleanup_paths": [
        str(outside), str(sb / ".." / "outside.txt")]})
    assert outside.read_text() == "host"


def test_confirmed_forget_never_deletes_through_a_project_folder_link(tmp_path):
    from ghost_agent.tools import memory as m
    top = tmp_path.resolve()
    host = top / "host_dir"
    host.mkdir()
    (host / "notes.md").write_text("HOST FILE")
    sb = top / "sandbox"
    scoped = sb / "projects" / PID
    scoped.mkdir(parents=True)
    (scoped / "notes.md").write_text("project notes")
    root = scoped.resolve()
    item = {"kind": "file", "ref": {"path": str(root / "notes.md"), "root": str(root)},
            "label": "file notes.md"}
    os.rename(scoped, sb / "projects" / "moved")
    os.symlink(str(host), scoped)
    out = m._execute_item(item, None, None, None, None, None)
    assert (host / "notes.md").read_text() == "HOST FILE"
    assert "Deleted" not in out


def test_confirmed_forget_still_deletes_a_project_file(tmp_path):
    from ghost_agent.tools import memory as m
    sb = tmp_path.resolve() / "sandbox"
    scoped = sb / "projects" / PID
    scoped.mkdir(parents=True)
    (scoped / "notes.md").write_text("project notes")
    item = {"kind": "file", "ref": {"path": str(scoped / "notes.md"), "root": str(scoped)},
            "label": "file notes.md"}
    out = m._execute_item(item, None, None, None, None, None)
    assert "Deleted" in out and not (scoped / "notes.md").exists()


def test_image_reference_never_resolves_into_a_linked_project_folder(tmp_path):
    from ghost_agent.tools import image_gen as ig
    top = tmp_path.resolve()
    host = top / "host_pics"
    host.mkdir()
    (host / "private.png").write_bytes(b"\x89PNG\r\n\x1a\nHOSTIMAGE")
    sb = top / "sandbox"
    (sb / "projects").mkdir(parents=True)
    scoped = sb / "projects" / PID
    os.symlink(str(host), scoped)
    with pytest.raises(ValueError):
        ig._resolve_reference("private.png", scoped)


def test_image_reference_still_resolves_a_project_picture(tmp_path):
    from ghost_agent.tools import image_gen as ig
    sb = tmp_path.resolve() / "sandbox"
    scoped = sb / "projects" / PID
    scoped.mkdir(parents=True)
    (scoped / "a.png").write_bytes(b"\x89PNG\r\n\x1a\nX")
    (sb / "root.png").write_bytes(b"\x89PNG\r\n\x1a\nY")
    assert ig._resolve_reference("a.png", scoped).name == "a.png"
    assert ig._resolve_reference("root.png", scoped).name == "root.png"     # the §4PB root fallback


def test_listing_never_reads_signatures_through_a_swapped_folder(world, monkeypatch):
    """The walk's own "is it a link?" check, then the descent: pre-r1 the
    listing was `os.walk`, whose `islink(d)` → `scandir(d)` is that window."""
    (world.d / "mod.py").write_text("def sandbox_fn():\n    pass\n")
    (world.host / "mod.py").write_text("def HOST_SECRET_FN():\n    pass\n")
    # the walk's "what is this entry" check, whichever form it takes: the
    # pre-r1 `os.walk` asked `os.path.islink(".../d")`; the fd walk asks
    # `os.stat("d", dir_fd=…, follow_symlinks=False)`. The folder becomes a
    # link the moment that check says "a real directory".
    orig_islink, orig_stat = os.path.islink, os.stat
    done = []

    def islink(p):
        r = orig_islink(p)
        if not done and str(p).endswith(os.sep + "d") and not r:
            done.append(1)
            world.to_link()
        return r

    def stat(p, *a, **kw):
        r = orig_stat(p, *a, **kw)
        if not done and p == "d" and kw.get("dir_fd") is not None and kw.get("follow_symlinks") is False:
            done.append(1)
            world.to_link()
        return r

    monkeypatch.setattr(os.path, "islink", islink)
    monkeypatch.setattr(os, "stat", stat)
    out = str(_run(fs.tool_list_files(world.scoped)))
    assert done, "the swap never happened: the test did not reach the walk's check"
    assert "HOST_SECRET_FN" not in out


def test_listing_still_shows_signatures(world):
    (world.d / "mod.py").write_text("def sandbox_fn():\n    pass\n")
    out = str(_run(fs.tool_list_files(world.scoped)))
    assert "d/mod.py" in out and "def sandbox_fn()" in out


def test_syntax_check_never_reads_a_host_file_after_a_parent_swap(world, monkeypatch):
    (world.d / "bad.py").write_text("x = 1\n")
    (world.host / "bad.py").write_text("HOST_SECRET = (\n")       # does not parse
    path = (world.d / "bad.py").resolve()
    world.to_link()
    out = _run(fs._syntax_feedback(path, "bad.py"))
    assert "HOST_SECRET" not in out and "SYNTAX" not in out


# --------------------------------------------------------------------------
# §4XC r1b — the sites round 1 left open (outline, PDF/audio ingest, subject
# photos, the agent's advisory reads + pasted-image write, browser folders,
# `.jobs` fixed names). Same rule: the check sees the real folder, the use
# sees a link, the host side must never be read, written or listed.
# --------------------------------------------------------------------------

def _scope_world(tmp_path):
    top = tmp_path.resolve()
    host = top / "host_dir"
    host.mkdir()
    sb = top / "sandbox"
    scoped = sb / "projects" / PID
    scoped.mkdir(parents=True)

    def scope_to_link():
        os.rename(scoped, sb / "projects" / "moved_away")
        os.symlink(str(host), scoped)
    return top, host, sb, scoped, scope_to_link


def test_symbols_never_indexes_a_host_tree_after_the_scope_check(tmp_path, monkeypatch):
    """The dispatcher checks the project folder, then `symbols` walked `os.walk(sandbox_dir)` BY PATH —
    a project folder swapped for a link in between was indexed (host source names + paths to the model)."""
    top, host, sb, scoped, scope_to_link = _scope_world(tmp_path)
    (scoped / "mine.py").write_text("def mine():\n    pass\n")
    (host / "secret.py").write_text("def HOST_SECRET_FN():\n    pass\n")
    state = {"calls": 0}
    real_log = fs.pretty_log

    def swapping_log(title, *a, **kw):
        if title == "Symbol Lookup" and not state["calls"]:
            state["calls"] += 1
            scope_to_link()
        return real_log(title, *a, **kw)
    monkeypatch.setattr(fs, "pretty_log", swapping_log)
    _SWAPPERS.append(("symbols scope swap", state))
    out = str(_run(fs.tool_file_system(operation="symbols", sandbox_dir=scoped, name="HOST_SECRET_FN")))
    assert "secret.py" not in out, out


def test_symbol_index_never_descends_into_a_folder_swapped_mid_walk(tmp_path, monkeypatch):
    """Pins the walk itself: a sub-folder listed as a directory and swapped for a link before it is opened
    is skipped (opened O_NOFOLLOW relative to its parent's fd), never followed."""
    from ghost_agent.tools import outline as ol
    top, host, sb, scoped, _ = _scope_world(tmp_path)
    (scoped / "a.py").write_text("def a():\n    pass\n")
    (scoped / "d").mkdir()
    (scoped / "d" / "b.py").write_text("def b():\n    pass\n")
    (host / "b.py").write_text("def HOST_FN():\n    pass\n")
    state = {"calls": 0}
    real = ol.outline_source

    def swap_after_first(src, name):
        if not state["calls"]:
            os.rename(scoped / "d", scoped / "d_real")
            os.symlink(str(host), scoped / "d")
        state["calls"] += 1
        return real(src, name)
    monkeypatch.setattr(ol, "outline_source", swap_after_first)
    _SWAPPERS.append(("outline mid-walk swap", state))
    idx = ol.build_symbol_index(scoped, sandbox_dir=scoped)
    assert "HOST_FN" not in idx and "a" in idx


def test_symbol_index_still_indexes_a_real_tree(tmp_path):
    from ghost_agent.tools import outline as ol
    top, host, sb, scoped, _ = _scope_world(tmp_path)
    (scoped / "pkg").mkdir()
    (scoped / "pkg" / "m.py").write_text("class Thing:\n    def go(self):\n        pass\n")
    idx = ol.build_symbol_index(scoped, sandbox_dir=scoped)
    assert idx["Thing"][0][0] == "pkg/m.py"


def _swap_d_after_stat_of(monkeypatch, world, filename):
    """`tool_gain_knowledge` stats the resolved file (the size stat — `stat_agent_path`, §4XC E), then hands it
    to the ingester: swap `d` for the link right after THAT stat (the last check before the use). Hooked on the
    helper by the file's name, not on a source line (§4XC F: the line-text hook stopped firing when the stat
    moved into the helper)."""
    from ghost_agent.utils import host_paths as hp
    state = {"calls": 0}
    real = hp.stat_agent_path

    def stat(path, *a, **kw):
        r = real(path, *a, **kw)
        if Path(str(path)).name == filename and not state["calls"]:
            state["calls"] += 1
            world.to_link()
        return r
    monkeypatch.setattr(hp, "stat_agent_path", stat)
    _SWAPPERS.append((f"stat of {filename}", state))


class _KB:
    """The least of a memory system `tool_gain_knowledge` needs."""
    def __init__(self):
        self.docs = []

    def get_library(self):
        return []

    def ingest_document(self, *a, **kw):
        self.docs.append((a, kw))
        return True, "ok"

    def __getattr__(self, name):
        return lambda *a, **kw: None


def test_pdf_ingest_never_reads_a_host_pdf_after_the_resolution_checks(world, monkeypatch):
    from ghost_agent.memory import pdf_ingest as pi
    from ghost_agent.tools import memory as mem
    (world.d / "doc.pdf").write_bytes(b"%PDF-1.4 sandbox pdf")
    (world.host / "doc.pdf").write_bytes(b"%PDF-1.4 HOST-SECRET-PDF")
    seen = []

    def record(src, filename, memory_system, **kw):
        seen.append(bytes(src) if isinstance(src, (bytes, bytearray)) else Path(src).read_bytes())
        raise RuntimeError("stop here")
    monkeypatch.setattr(pi, "ingest_pdf_streaming", record)
    _swap_d_after_stat_of(monkeypatch, world, "doc.pdf")
    out = str(_run(mem.tool_gain_knowledge("d/doc.pdf", world.scoped, _KB())))
    assert not any(b"HOST-SECRET" in s for s in seen), (out, seen)


def test_audio_ingest_never_hands_a_host_recording_to_ffmpeg_after_the_checks(world, monkeypatch):
    from ghost_agent.memory import audio_ingest as ai
    from ghost_agent.tools import memory as mem
    (world.d / "talk.wav").write_bytes(b"RIFF sandbox audio")
    (world.host / "talk.wav").write_bytes(b"RIFF HOST-SECRET-AUDIO")
    seen = []

    def record(src, filename, memory_system, **kw):
        if hasattr(src, "fd"):
            seen.append(os.pread(src.fd, 4096, 0))
        else:
            seen.append(Path(src).read_bytes())
        raise RuntimeError("stop here")
    monkeypatch.setattr(ai, "ingest_audio_streaming", record)
    _swap_d_after_stat_of(monkeypatch, world, "talk.wav")
    out = str(_run(mem.tool_gain_knowledge("d/talk.wav", world.scoped, _KB())))
    assert not any(b"HOST-SECRET" in s for s in seen), (out, seen)


def test_audio_ingest_still_hands_its_own_recording_over(world, monkeypatch):
    from ghost_agent.memory import audio_ingest as ai
    from ghost_agent.tools import memory as mem
    (world.d / "talk.wav").write_bytes(b"RIFF sandbox audio")
    seen = []

    def record(src, filename, memory_system, **kw):
        seen.append(os.pread(src.fd, 4096, 0) if hasattr(src, "fd") else Path(src).read_bytes())
        raise RuntimeError("stop here")
    monkeypatch.setattr(ai, "ingest_audio_streaming", record)
    _run(mem.tool_gain_knowledge("d/talk.wav", world.scoped, _KB()))
    assert seen == [b"RIFF sandbox audio"]


def test_a_subject_photo_is_never_read_through_a_linked_project_folder(tmp_path):
    """`_photo_bytes` walked from the folder above `subject_photos/` — the project scope, opened BY PATH —
    so a scope swapped for a link (after the dispatcher repaired it) sent a host picture to the image node."""
    from ghost_agent.tools import subject_photos as SP
    top, host, sb, scoped, scope_to_link = _scope_world(tmp_path)
    (scoped / SP.PHOTO_DIR).mkdir()
    (scoped / SP.PHOTO_DIR / "ref_x.jpg").write_bytes(b"\xff\xd8sandbox")
    (host / SP.PHOTO_DIR).mkdir()
    (host / SP.PHOTO_DIR / "ref_x.jpg").write_bytes(b"\xff\xd8HOST-SECRET-PHOTO")
    assert SP._photo_bytes(scoped / SP.PHOTO_DIR / "ref_x.jpg") == b"\xff\xd8sandbox"     # control
    scope_to_link()
    with pytest.raises((OSError, ValueError)):
        SP._photo_bytes(scoped / SP.PHOTO_DIR / "ref_x.jpg")


def test_the_reach_note_never_reads_a_host_file_after_the_path_check(world, monkeypatch):
    from ghost_agent.core import agent as A
    from ghost_agent.tools import host_reach as hr
    (world.d / "app.py").write_text("import requests\n")
    (world.host / "app.py").write_text("HOST-SECRET-SOURCE\n")
    seen = []
    monkeypatch.setattr(hr, "enabled", lambda: True)
    monkeypatch.setattr(hr, "unreached", lambda *a: {"example.org"})
    monkeypatch.setattr(hr, "is_code_path", lambda p: True)
    monkeypatch.setattr(hr, "note_for_written", lambda files, *a: (seen.extend(files), "")[1])
    monkeypatch.setattr(A, "requester_is_member", lambda: False)
    monkeypatch.setattr(A, "_written_paths_from_confirmation", lambda text: ["d/app.py"])
    _swap_after(monkeypatch, "_get_safe_path", world)
    fake = SimpleNamespace(_scoped_sandbox_for=lambda pid: world.scoped)
    A.GhostAgent._reach_note_after_write(fake, "SUCCESS: wrote d/app.py")
    assert not any("HOST-SECRET" in text for _, text in seen), seen


def test_a_pasted_image_is_never_written_through_a_linked_project_folder(tmp_path):
    """handle_chat saved a pasted image with `write_bytes` + `os.replace` BY PATH into the project folder;
    the helper it uses now refuses a scope that is a link (the attachment would land on the host)."""
    from ghost_agent.utils.host_paths import write_into_sandbox
    top, host, sb, scoped, scope_to_link = _scope_world(tmp_path)
    write_into_sandbox(scoped, scoped / "img_a.png", b"PNG-A")                       # control
    assert (scoped / "img_a.png").read_bytes() == b"PNG-A"
    scope_to_link()
    with pytest.raises((OSError, ValueError)):
        write_into_sandbox(scoped, scoped / "img_b.png", b"PNG-B")
    assert not (host / "img_b.png").exists()


def test_browser_screenshot_folders_are_never_created_through_a_link(tmp_path):
    from ghost_agent.utils.host_paths import makedirs_in_sandbox
    top, host, sb, scoped, _ = _scope_world(tmp_path)
    makedirs_in_sandbox(scoped, scoped / "shots" / "a")                               # control
    assert (scoped / "shots" / "a").is_dir()
    os.symlink(str(host), scoped / "out")
    with pytest.raises((OSError, ValueError)):
        makedirs_in_sandbox(scoped, scoped / "out" / "b")
    assert not (host / "b").exists()


def test_jobs_fixed_name_reads_never_follow_a_jobs_folder_swapped_for_a_link(tmp_path):
    """`.jobs/registry.json`, `<jid>.log`, `.pid`, `.exit`: `read_bytes_nofollow` refused a link only at the
    FILE, so `.jobs` swapped for a link after `host_dir` checked it read those names from the host."""
    from ghost_agent.sandbox import jobs as J
    top = tmp_path.resolve()
    ws = top / "ws"
    (ws / ".jobs").mkdir(parents=True)
    host = top / "host_jobs"
    host.mkdir()
    jid = "job-0123abcd"
    (ws / ".jobs" / f"{jid}.log").write_bytes(b"sandbox log\n")
    (host / f"{jid}.log").write_bytes(b"HOST-SECRET-LOG\n")
    (host / f"{jid}.pid").write_bytes(b"4242")
    sup = J.SandboxJobSupervisor.__new__(J.SandboxJobSupervisor)
    sup.sandbox = SimpleNamespace(host_workspace=str(ws))
    jobs_dir = sup.host_dir                                      # the check: a real directory
    assert sup.log_tail(jid) == "sandbox log"                    # control
    os.rename(ws / ".jobs", ws / ".jobs_real")
    os.symlink(str(host), ws / ".jobs")                          # the swap after the check
    paths = {k: jobs_dir / v for k, v in (("log", f"{jid}.log"), ("pid", f"{jid}.pid"))}
    with pytest.raises((OSError, ValueError)):
        J._read_bytes_nofollow(paths["log"], max_bytes=4096)
    with pytest.raises((OSError, ValueError)):
        J._read_bytes_nofollow(paths["pid"], max_bytes=64)
    with pytest.raises((OSError, ValueError)):
        J._jobs_lstat(paths["log"])


@pytest.mark.skipif(not (__import__("shutil").which("ffmpeg") or os.path.exists("/opt/homebrew/bin/ffmpeg")),
                    reason="needs ffmpeg/ffprobe")
def test_ffprobe_and_ffmpeg_read_the_pinned_file_through_its_fd(tmp_path):
    """The audio branch hands ffprobe/ffmpeg a `PinnedFile` (/dev/fd/<n> + pass_fds), rewound before each
    child: two probes and two window cuts in a row must all read the whole recording."""
    import subprocess
    from ghost_agent.memory import audio_ingest as ai
    from ghost_agent.utils.host_paths import open_pinned_file
    sb = tmp_path.resolve() / "sandbox"
    sb.mkdir()
    ff = ai.resolve_binary("ffmpeg")
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=3", "-ar", "16000", str(sb / "t.wav")], check=True)
    with open_pinned_file(sb, sb / "t.wav") as pf:
        # each child must start at byte 0 whatever the shared offset was left at (the fd's offset is SHARED
        # with the child through /dev/fd on macOS): park it at the end before every call
        os.lseek(pf.fd, 0, os.SEEK_END)
        assert ai.probe_duration_seconds(pf) == pytest.approx(3.0, abs=0.05)
        os.lseek(pf.fd, 0, os.SEEK_END)
        assert ai.probe_duration_seconds(pf) == pytest.approx(3.0, abs=0.05)
        os.lseek(pf.fd, 0, os.SEEK_END)
        a = ai.extract_window_wav(pf, 1.0, 1.5)
        os.lseek(pf.fd, 0, os.SEEK_END)
        b = ai.extract_window_wav(pf, 0.0, 1.0)
    assert a[:4] == b"RIFF" and len(a) > 40000 and len(b) > 30000


def test_youtube_audio_is_never_read_through_a_project_folder_swapped_after_the_download(tmp_path, monkeypatch):
    """The audio tier downloads `yt-<id>.m4a` into the sandbox, then ffprobe/ffmpeg opened that PATH for every
    window: a project folder swapped for a link after the download sent a host recording to the speech node."""
    import json as _json
    from ghost_agent.memory import youtube_ingest as yi
    vid = "jNQXAC9IVRw"
    top, host, sb, scoped, scope_to_link = _scope_world(tmp_path)
    (host / f"yt-{vid}.m4a").write_bytes(b"HOST-SECRET-RECORDING")
    info = {"id": vid, "title": "t", "duration": 60, "language": "en", "subtitles": {},
            "automatic_captions": {}, "webpage_url": f"https://www.youtube.com/watch?v={vid}"}
    state = {"calls": 0}
    _SWAPPERS.append(("download then swap", state))

    def runner(cmd, timeout, cwd):
        if "--dump-single-json" in cmd:
            return 0, _json.dumps(info) + "\n", ""
        tpl = cmd[cmd.index("-o") + 1]
        path = tpl.replace("%(ext)s", "m4a")
        Path(path).write_bytes(b"sandbox recording")
        state["calls"] += 1
        scope_to_link()                          # the swap, right after the download landed
        return 0, path + "\n", ""
    seen = []

    def record(src, filename, memory_system, **kw):
        seen.append(os.pread(src.fd, 4096, 0) if hasattr(src, "fd") else Path(src).read_bytes())
        raise RuntimeError("stop here")
    monkeypatch.setattr(yi, "ensure_pot_server", lambda **kw: True)
    monkeypatch.setattr(yi, "ingest_audio_streaming", record)
    try:
        yi.ingest_youtube(f"https://www.youtube.com/watch?v={vid}", sandbox_dir=scoped, memory_system=_KB(),
                          tor_proxy="socks5h://127.0.0.1:9050", run=runner)
    except RuntimeError:
        pass
    assert not any(b"HOST-SECRET" in s for s in seen), seen


def test_the_walk_never_reads_a_file_swapped_for_a_link_after_it_was_listed(tmp_path):
    """`iter_regular_files` lists a folder, then opens each name: a file replaced by a link to a host file in
    between is refused at the open (O_NOFOLLOW relative to the folder's fd), never read."""
    from ghost_agent.utils.host_paths import iter_regular_files
    top, host, sb, scoped, _ = _scope_world(tmp_path)
    (scoped / "a.py").write_text("sandbox a")
    (scoped / "b.py").write_text("sandbox b")
    (host / "secret.py").write_text("HOST-SECRET-FILE")
    state = {"calls": 0}
    _SWAPPERS.append(("file listed then swapped", state))

    def keep_file(name):
        if name == "b.py" and not state["calls"]:
            state["calls"] += 1
            os.unlink(scoped / "b.py")
            os.symlink(str(host / "secret.py"), scoped / "b.py")
        return True
    fd = os.open(str(scoped), os.O_RDONLY | os.O_DIRECTORY)
    try:
        got = dict(iter_regular_files(fd, keep_file=keep_file))
    finally:
        os.close(fd)
    assert got == {"a.py": b"sandbox a"}
