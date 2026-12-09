"""§4XC (reader C, M1–M3 and the MINORs): host reads and writes of files the
sandbox controls never follow a planted link, never read a non-regular file,
and never read more than a cap.

Each world FAILS on the pre-§4XC code (checked by reverting the module named
in the test's docstring).
"""
import asyncio
import io
import json
import os
import types
from pathlib import Path

import pytest

from ghost_agent.utils import host_paths as hp

PNG = None


def _png(w=8, h=8) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


# ── read_capped ───────────────────────────────────────────────────────────
def test_read_capped_refuses_a_link_a_device_and_bounds_the_read(tmp_path):
    (tmp_path / "f").write_bytes(b"x" * 1000)
    assert hp.read_capped(tmp_path / "f", 10) == b"x" * 10
    assert hp.read_capped(tmp_path / "f", 10, tail=True) == b"x" * 10
    os.symlink(tmp_path / "f", tmp_path / "l")
    with pytest.raises(OSError):
        hp.read_capped(tmp_path / "l", 10)
    os.symlink("/dev/zero", tmp_path / "z")
    with pytest.raises(OSError):
        hp.read_capped(tmp_path / "z", 10)
    with pytest.raises(ValueError):
        hp.read_capped(tmp_path / "f", 0)              # an uncapped read is not offered


def test_read_capped_with_a_root_refuses_a_linked_parent(tmp_path):
    root = tmp_path / "root"
    (root / "real").mkdir(parents=True)
    (tmp_path / "host").mkdir()
    (tmp_path / "host" / "secret.txt").write_text("HOST")
    os.symlink(tmp_path / "host", root / "linked")
    # without root only the final component is checked — the linked parent is followed
    assert hp.read_capped(root / "linked" / "secret.txt", 100) == b"HOST"
    with pytest.raises(OSError):
        hp.read_capped(root / "linked" / "secret.txt", 100, root=root)
    with pytest.raises(ValueError):
        hp.read_capped(tmp_path / "host" / "secret.txt", 100, root=root)   # not under root


def test_write_text_atomic_under_never_writes_through_a_linked_parent(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "host").mkdir()
    os.symlink(tmp_path / "host", root / "d")
    with pytest.raises(OSError):
        hp.write_text_atomic_under(root, root / "d" / "x.txt", "owned")
    assert list((tmp_path / "host").iterdir()) == []
    # a link AT the name is replaced (rename never follows the destination)
    (root / "real").mkdir()
    (tmp_path / "host" / "victim").write_text("HOST")
    os.symlink(tmp_path / "host" / "victim", root / "real" / "x.txt")
    hp.write_text_atomic_under(root, root / "real" / "x.txt", "fine")
    assert (tmp_path / "host" / "victim").read_text() == "HOST"
    assert not os.path.islink(root / "real" / "x.txt") and (root / "real" / "x.txt").read_text() == "fine"


# ── M1: subject photos ────────────────────────────────────────────────────
def _photo_world(tmp_path, monkeypatch):
    from ghost_agent.tools import subject_photos as sp
    from ghost_agent.tools import file_system as fs
    sandbox = tmp_path / "sandbox"
    (sandbox / sp.PHOTO_DIR).mkdir(parents=True)
    monkeypatch.setattr(sp, "lookup_photo_url",
                        lambda subject, proxy: ("https://upload.example/p.png", "Some Person",
                                                "https://en.example/wiki/Some_Person"))

    async def _dl(url, sandbox_dir, tor_proxy, filename=None, **kw):
        (Path(sandbox_dir) / filename).write_bytes(_png())
        return f"SUCCESS: downloaded {filename}"
    monkeypatch.setattr(fs, "tool_download_file", _dl)
    return sp, sandbox


def test_the_photo_record_is_never_written_through_a_planted_link(tmp_path, monkeypatch):
    """pre-fix: `_meta_path(final).write_text(...)` truncated the host file."""
    sp, sandbox = _photo_world(tmp_path, monkeypatch)
    victim = tmp_path / "host_config"
    victim.write_text("HOST CONFIG")
    stem = f"ref_{sp.photo_key('Some Person')}"
    os.symlink(victim, sandbox / sp.PHOTO_DIR / f"{stem}.png.json")
    final, page = asyncio.run(sp.fetch_subject_photo("Some Person", sandbox, None,
                                                     is_image=lambda b: b[:4] == b"\x89PNG"))
    assert victim.read_text() == "HOST CONFIG"
    rec = sandbox / sp.PHOTO_DIR / f"{stem}.png.json"
    assert not os.path.islink(rec) and json.loads(rec.read_text())["subject"] == "Some Person"


def test_a_linked_photo_is_not_a_cached_photo(tmp_path, monkeypatch):
    """pre-fix: `_cached` followed a link to a host photo and its planted record."""
    sp, sandbox = _photo_world(tmp_path, monkeypatch)
    host_photo = tmp_path / "host_photo.png"
    host_photo.write_bytes(_png(16, 16))
    stem = f"ref_{sp.photo_key('Some Person')}"
    folder = sandbox / sp.PHOTO_DIR
    os.symlink(host_photo, folder / f"{stem}.png")
    (folder / f"{stem}.png.json").write_text(json.dumps({"subject": "Some Person", "page": "planted"}))
    assert sp._cached(folder, stem, "Some Person") is None


def test_a_linked_record_beside_a_real_photo_is_not_read(tmp_path, monkeypatch):
    sp, sandbox = _photo_world(tmp_path, monkeypatch)
    stem = f"ref_{sp.photo_key('Some Person')}"
    folder = sandbox / sp.PHOTO_DIR
    (folder / f"{stem}.png").write_bytes(_png())
    rec = tmp_path / "planted.json"
    rec.write_text(json.dumps({"subject": "Some Person", "page": "planted"}))
    os.symlink(rec, folder / f"{stem}.png.json")
    assert sp._cached(folder, stem, "Some Person") is None


def test_photo_decodes_refuse_a_link(tmp_path, monkeypatch):
    sp, sandbox = _photo_world(tmp_path, monkeypatch)
    host_photo = tmp_path / "host_photo.png"
    host_photo.write_bytes(_png())
    link = sandbox / sp.PHOTO_DIR / "ref_x.png"
    os.symlink(host_photo, link)
    assert sp.photo_is_complete(host_photo) is True
    assert sp.photo_is_complete(link) is False
    with pytest.raises(Exception):
        sp.pad_photo(link, None)


def test_an_ordinary_fetch_and_cache_still_work(tmp_path, monkeypatch):
    sp, sandbox = _photo_world(tmp_path, monkeypatch)
    final, page = asyncio.run(sp.fetch_subject_photo("Some Person", sandbox, None,
                                                     is_image=lambda b: b[:4] == b"\x89PNG"))
    assert final.is_file() and page.endswith("Some_Person")
    assert sp.photo_title(final) == "Some Person"
    hit = sp._cached(final.parent, final.stem, "Some Person")
    assert hit is not None and hit[0] == final
    assert sp.pad_photo(final, None)[:2] == b"\xff\xd8"          # a JPEG came out


# ── M3: vision ────────────────────────────────────────────────────────────
def _llm():
    from unittest.mock import AsyncMock
    llm = AsyncMock()
    llm.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": "a picture"}}]})
    return llm


def test_vision_never_reads_a_file_swapped_for_a_link_after_the_path_check(tmp_path, monkeypatch):
    """pre-fix: `_get_safe_path` passed a regular file, then `stat()` and
    `read_bytes()` re-walked the path and followed the link the container
    swapped in — the host image went to the vision model."""
    import ghost_agent.tools.vision as V
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    (tmp_path / "host").mkdir()
    host = _png(12, 12)
    (tmp_path / "host" / "secret.png").write_bytes(host)
    (sandbox / "shot.png").write_bytes(_png())
    real = V._get_safe_path

    def _then_swap(sd, target, **kw):
        out = real(sd, target, **kw)
        os.unlink(sandbox / "shot.png")
        os.symlink(tmp_path / "host" / "secret.png", sandbox / "shot.png")
        return out
    monkeypatch.setattr(V, "_get_safe_path", _then_swap)
    llm = _llm()
    res = asyncio.run(V.tool_vision_analysis(action="describe_picture", target="shot.png",
                                             llm_client=llm, sandbox_dir=sandbox, prompt="q"))
    assert "Error" in str(res) and not llm.chat_completion.await_count, str(res)[:200]


def test_vision_refuses_dev_zero(tmp_path):
    from ghost_agent.tools.vision import tool_vision_analysis
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    os.symlink("/dev/zero", sandbox / "z.png")
    llm = _llm()
    res = asyncio.run(tool_vision_analysis(action="describe_picture", target="z.png",
                                           llm_client=llm, sandbox_dir=sandbox, prompt="q"))
    assert "Error" in str(res) and not llm.chat_completion.await_count


def test_vision_still_reads_an_ordinary_image(tmp_path):
    from ghost_agent.tools.vision import tool_vision_analysis
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    (sandbox / "ok.png").write_bytes(_png())
    llm = _llm()
    res = asyncio.run(tool_vision_analysis(action="describe_picture", target="ok.png",
                                           llm_client=llm, sandbox_dir=sandbox, prompt="q"))
    assert "a picture" in str(res) and llm.chat_completion.await_count == 1


# ── M2: bounded reads of sandbox-writable files ───────────────────────────
class _Sup:
    """The minimum of a job supervisor `_deliver_if_seen` touches."""
    def __init__(self, host_dir):
        from types import SimpleNamespace
        self.host_dir = host_dir
        # §4XC r1: the log is walked from the workspace the jobs folder is in
        self.sandbox = SimpleNamespace(host_workspace=host_dir.parent)
        self.woken = []

    def get(self, jid):
        return {"state": "exited"}

    def reap(self):
        pass

    def _load_launches(self):
        return {"j1": {}}

    def mark_woken(self, jid):
        self.woken.append(jid)


def test_runs_job_log_read_refuses_dev_zero(tmp_path, monkeypatch):
    """pre-fix: `open()` followed `<jid>.log` -> /dev/zero, one endless line."""
    from ghost_agent.tools import runs
    from ghost_agent.sandbox import jobs
    sup = _Sup(tmp_path)
    monkeypatch.setattr(jobs, "get_job_supervisor", lambda m: sup)
    monkeypatch.setattr(jobs, "valid_job_id", lambda j: True)
    monkeypatch.setattr(runs, "_delivers", lambda s, j: True)
    os.symlink("/dev/zero", tmp_path / "j1.log")
    import threading
    out = {}
    t = threading.Thread(target=lambda: out.setdefault(
        "r", runs._deliver_if_seen(object(), "j1", lambda lines, last: True, frozenset({"j1"}))), daemon=True)
    t.start()
    t.join(10)
    assert not t.is_alive(), "the read never ended"
    assert out["r"] is None and sup.woken == []


def test_runs_job_log_read_still_delivers_an_ordinary_log(tmp_path, monkeypatch):
    from ghost_agent.tools import runs
    from ghost_agent.sandbox import jobs
    sup = _Sup(tmp_path)
    monkeypatch.setattr(jobs, "get_job_supervisor", lambda m: sup)
    monkeypatch.setattr(jobs, "valid_job_id", lambda j: True)
    monkeypatch.setattr(runs, "_delivers", lambda s, j: True)
    (tmp_path / "j1.log").write_text("line one\r\nline two\n")
    seen = []
    r = runs._deliver_if_seen(object(), "j1", lambda lines, last: seen.append((lines, last)) or True,
                              frozenset({"j1"}))
    assert r == "j1" and sup.woken == ["j1"]
    assert seen[0] == (["line one", "line two"], "line two")       # text-mode numbering kept


def test_jobs_read_log_is_bounded_when_the_file_grows_after_a_stat(tmp_path, monkeypatch):
    """pre-fix: `stat()` <= cap, then an uncapped read of what the file had
    become by then."""
    from ghost_agent.sandbox import jobs
    monkeypatch.setattr(jobs, "_LOG_READ_CAP", 1000)
    log = tmp_path / "j.log"
    log.write_bytes(b"a" * 900)
    real_stat = os.stat
    grown = {"done": False}

    def _stat(p, *a, **k):
        st = real_stat(p, *a, **k)
        if str(p) == str(log) and not grown["done"]:
            grown["done"] = True
            with open(log, "ab") as f:
                f.write(b"b" * 50_000)
        return st
    monkeypatch.setattr(jobs.os, "stat", _stat)
    monkeypatch.setattr(Path, "stat", lambda self, *a, **k: _stat(self, *a, **k))
    sup = jobs.SandboxJobSupervisor.__new__(jobs.SandboxJobSupervisor)
    monkeypatch.setattr(sup, "_paths", lambda jid: {"log": log}, raising=False)
    monkeypatch.setattr(sup, "log_rel_path", lambda jid: ".jobs/j.log", raising=False)
    out = sup._read_log("j")
    assert len(out) < 1000 + 200


def test_services_pid_read_is_bounded(tmp_path, monkeypatch):
    """pre-fix: `_read_bytes_nofollow(pid_path)` with no cap (a 64 GB sparse
    .pid read whole, 20 times)."""
    from ghost_agent.sandbox import services
    calls = []
    real = services._read_bytes_nofollow

    def _spy(path, **kw):
        calls.append(kw)
        return real(path, **kw)
    monkeypatch.setattr(services, "_read_bytes_nofollow", _spy)
    src = (Path(services.__file__)).read_text()
    # drive the one pid-read site through its own code: find the function holding it
    import ast
    tree = ast.parse(src)
    site = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and getattr(n.func, "id", "") == "_read_bytes_nofollow"
            and any(isinstance(a, ast.Name) and a.id == "pid_path" for a in n.args)]
    assert site and all(any(k.arg == "max_bytes" for k in c.keywords) for c in site)


def test_page_check_reads_are_bounded_and_refuse_links(tmp_path):
    from ghost_agent.core import page_check as pc
    root = tmp_path / "ws"
    root.mkdir()
    (tmp_path / "host.js").write_text("// host\n")
    (root / "index.html").write_text('<script src="app.js"></script><script src="linked.js"></script>')
    (root / "app.js").write_text("x" * 10)
    os.symlink(tmp_path / "host.js", root / "linked.js")
    names = pc.loaded_names(root / "index.html", root)
    assert "app.js" in names
    os.symlink("/dev/zero", root / "z.html")
    assert pc.loaded_names(root / "z.html", root) == {"z.html"}        # refused, returned at once


# ── MINOR: the browser runner, scaffold, turn scratch, PIL ────────────────
def test_runner_file_is_never_written_through_a_linked_parent(tmp_path):
    from ghost_agent.tools.browser_support import ensure_runner_file
    root = tmp_path / "sandbox"
    (root / "projects").mkdir(parents=True)
    (tmp_path / "host").mkdir()
    os.symlink(tmp_path / "host", root / "projects" / "abcdef012345")
    with pytest.raises(OSError):
        ensure_runner_file(root / "projects" / "abcdef012345" / ".browser_runner.py", "print(1)\n")
    assert list((tmp_path / "host").iterdir()) == []


def test_runner_file_rewrites_over_a_planted_dev_zero_link(tmp_path):
    from ghost_agent.tools.browser_support import ensure_runner_file
    os.symlink("/dev/zero", tmp_path / ".browser_runner.py")
    assert ensure_runner_file(tmp_path / ".browser_runner.py", "print(1)\n") is True
    assert (tmp_path / ".browser_runner.py").read_text() == "print(1)\n"


def test_scaffold_never_writes_a_template_through_a_link_planted_after_the_check(tmp_path):
    """pre-fix: `safe_path` then `write_text` — a link planted at
    `index.html` (a name known in advance) between them was written through."""
    from ghost_agent.tools import file_system as fs
    from ghost_agent.tools.scaffold import scaffold
    root = tmp_path / "sandbox"
    root.mkdir()
    victim = tmp_path / "victim.html"
    victim.write_text("HOST")

    def _safe_then_plant(sd, rel, **kw):
        out = fs._get_safe_path(sd, rel, **kw)
        if str(rel).endswith("index.html") and not os.path.lexists(out):
            out.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(victim, out)
        return out
    ok, msg, _ = scaffold(root, "app", "web-app", _safe_then_plant)
    assert victim.read_text() == "HOST"
    assert not os.path.islink(root / "app" / "index.html")


def test_turn_scratch_never_moves_a_file_through_a_parent_swapped_mid_move(tmp_path, monkeypatch):
    """pre-fix: resolve() and the containment test passed, then `os.replace`
    re-walked the path — a parent swapped for a link in between moved a HOST
    file into the trash (deleted after 7 days)."""
    from ghost_agent.tools import turn_scratch as ts
    import ghost_agent.memory.projects as P
    root = tmp_path / "sandbox"
    (root / "d").mkdir(parents=True)
    (root / "d" / "f.png").write_text("SANDBOX")
    (tmp_path / "host").mkdir()
    (tmp_path / "host" / "f.png").write_text("HOST")

    def _swap(*a, **k):                  # runs between the checks and the move, old and new
        os.rename(root / "d", root / "d_real")
        os.symlink(tmp_path / "host", root / "d")
    monkeypatch.setattr(P, "note_system_path", _swap)
    ts._move_to_trash(root / "d" / "f.png", root, tmp_path / "trash", "r1")
    assert (tmp_path / "host" / "f.png").read_text() == "HOST"


def test_turn_scratch_still_moves_an_ordinary_file(tmp_path):
    from ghost_agent.tools import turn_scratch as ts
    root = tmp_path / "sandbox"
    (root / "d").mkdir(parents=True)
    (root / "d" / "f.png").write_text("x")
    dest = ts._move_to_trash(root / "d" / "f.png", root, tmp_path / "trash", "r1")
    assert dest is not None and dest.read_text() == "x" and not (root / "d" / "f.png").exists()


def test_a_decompression_bomb_is_refused_after_file_system_import():
    from PIL import Image
    import ghost_agent.tools.file_system  # noqa: F401 — the import sets the cap
    assert Image.MAX_IMAGE_PIXELS <= hp.MAX_DECODE_PIXELS
    buf = io.BytesIO()
    Image.new("1", (9000, 9000)).save(buf, format="PNG")      # 81M px, ~10 KB on disk
    with pytest.raises(Image.DecompressionBombError):
        Image.open(io.BytesIO(buf.getvalue())).load()


# ── the class: every sandbox read in the owned modules is capped (R1) ─────
_READERS = {"read_bytes_nofollow", "_read_bytes_nofollow", "read_text_nofollow", "read_bytes_nofollow_fd"}
_CAPPED_MODULES = ["sandbox/jobs.py", "sandbox/services.py", "tools/runs.py", "core/page_check.py",
                   "core/project_research.py", "tools/browser_support.py", "tools/vision.py",
                   "tools/subject_photos.py", "tools/file_system.py"]


def _uncapped_reads(src_root: Path, modules):
    import ast
    bad = []
    for m in modules:
        tree = ast.parse((src_root / m).read_text())
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for c in ast.walk(fn):
                if not isinstance(c, ast.Call):
                    continue
                name = getattr(c.func, "id", getattr(c.func, "attr", ""))
                if name in _READERS and not any(k.arg == "max_bytes" for k in c.keywords):
                    bad.append(f"{m}:{fn.name}:{name}")
    return sorted(set(bad))


def test_every_nofollow_read_in_the_sandbox_readers_is_capped():
    src = Path(hp.__file__).resolve().parents[1]
    assert _uncapped_reads(src, _CAPPED_MODULES) == []


def test_the_cap_enumeration_fires(tmp_path):
    (tmp_path / "m.py").write_text("def f(p):\n    return _read_bytes_nofollow(p)\n")
    assert _uncapped_reads(tmp_path, ["m.py"]) == ["m.py:f:_read_bytes_nofollow"]


@pytest.mark.parametrize("given", ["SOCKS5://127.0.0.1:9050", "Socks5://127.0.0.1:9050", "socks5://127.0.0.1:9050"])
def test_download_always_resolves_names_through_the_proxy(tmp_path, monkeypatch, given):
    """pre-fix: only a lower-case `socks5://` became `socks5h://`, so
    `SOCKS5://` resolved the host locally (a DNS leak beside Tor)."""
    from ghost_agent.tools import file_system as fs
    seen = []

    class _Stop(Exception):
        pass

    class _Session:
        def __init__(self, *a, proxies=None, **k):
            seen.append(proxies)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **k):
            raise _Stop("stop")
    monkeypatch.setattr(fs, "curl_requests", types.SimpleNamespace(AsyncSession=_Session))
    asyncio.run(fs.tool_download_file("https://files.example/a.bin", tmp_path, given, filename="a.bin"))
    assert seen and all(p and all(v.lower().startswith("socks5h://") for v in p.values()) for p in seen), seen
