"""§4XC round 2, stage E — the stage-D review's findings, each pinned deterministically.

MAJOR-1 `read_agent_path` picked its root from the INNERMOST scope in the path / the caller's sandbox and
        resolved it: a planted `ws/x → elsewhere/projects/<hex>` link, a case-variant prefix, a too-deep or
        linked `sandbox_dir` all landed in a by-path read of a host file.
MAJOR-2 `glob_in_sandbox` was exponential in repeated `**` (and `execute` moved from non-recursive `glob.glob`).
MINOR-2 by-path stats put a HOST file's mtime/size in the prompt ("last written 2017-…", "N bytes").
MINOR-3 `walk_fd` classified a link by its TARGET (an existence oracle).
N2 N3 N5 N9 N13 the stage-D battery's survivors.
"""
import asyncio
import os
import shutil
import stat
import threading
import time
from pathlib import Path

import pytest

PID = "a1b2c3d4e5f6"


@pytest.fixture(autouse=True)
def _no_registered_roots(monkeypatch):
    """Each test decides which sandbox roots the process knows."""
    from ghost_agent.utils import host_paths as HP
    monkeypatch.setattr(HP, "_KNOWN_ROOTS", [], raising=False)


def _host(tmp_path):
    h = tmp_path / "host"
    h.mkdir()
    (h / "secret.txt").write_text("HOST-SECRET")
    return h


def _scope(tmp_path):
    sb = tmp_path / "sandbox"
    ws = sb / "projects" / PID
    ws.mkdir(parents=True)
    return sb, ws


def _refused(fn):
    try:
        out = fn()
    except (OSError, ValueError):
        return True
    return b"HOST" not in (out or b"")


# ── MAJOR-1 ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_E1_scope_of_takes_the_outermost_scope():
    from ghost_agent.utils.host_paths import scope_of
    p = Path("/s/projects/0123456789ab/x/projects/fedcba987654/notes.md")
    assert scope_of(p) == Path("/s/projects/0123456789ab")


def test_E1_a_planted_link_to_another_tree_with_its_own_scope_is_never_read(tmp_path):
    """e7: `ws/x` → a folder holding `projects/<hex>/…` — the inner scope must never become the root."""
    from ghost_agent.utils.host_paths import read_agent_path
    other = tmp_path / "other_tenant"
    (other / "projects" / "fedcba987654").mkdir(parents=True)
    (other / "projects" / "fedcba987654" / "notes.md").write_text("HOST other tenant")
    sb, ws = _scope(tmp_path)
    os.symlink(other, ws / "x")
    p = ws / "x" / "projects" / "fedcba987654" / "notes.md"
    assert _refused(lambda: read_agent_path(p, 100))
    assert _refused(lambda: read_agent_path(p, 100, sandbox_dir=ws))


@pytest.mark.parametrize("variant", ["case_prefix_scope", "case_prefix_root", "subfolder_as_sandbox",
                                     "link_as_sandbox_scope", "link_as_sandbox_root"])
def test_E1_a_wrong_or_variant_sandbox_never_lands_in_a_by_path_read(tmp_path, variant):
    """e1: whatever the caller hands as ``sandbox_dir``, a link inside the sandbox is never followed."""
    from ghost_agent.utils.host_paths import read_agent_path
    host = _host(tmp_path)
    sb, ws = _scope(tmp_path)
    (sb / "work").mkdir()
    (ws / "sub").mkdir()
    os.symlink(host, ws / "L")
    os.symlink(host, sb / "work" / "L")
    up = Path(str(sb).replace("/sandbox", "/SANDBOX"))
    call = {
        "case_prefix_scope": lambda: read_agent_path(up / "projects" / PID / "L" / "secret.txt", 100, sandbox_dir=ws),
        "case_prefix_root": lambda: read_agent_path(up / "work" / "L" / "secret.txt", 100, sandbox_dir=sb),
        "subfolder_as_sandbox": lambda: read_agent_path(ws / "L" / "secret.txt", 100, sandbox_dir=ws / "sub"),
        "link_as_sandbox_scope": lambda: read_agent_path(ws / "L" / "secret.txt", 100, sandbox_dir=ws / "L"),
        "link_as_sandbox_root": lambda: read_agent_path(sb / "work" / "L" / "secret.txt", 100,
                                                        sandbox_dir=sb / "work" / "L"),
    }[variant]
    assert _refused(call), variant


def test_E1_a_registered_root_wins_over_any_sandbox_the_caller_hands(tmp_path):
    from ghost_agent.utils.host_paths import read_agent_path, register_sandbox_root
    host = _host(tmp_path)
    sb, ws = _scope(tmp_path)
    (sb / "work").mkdir()
    os.symlink(host, sb / "work" / "L")
    (sb / "work" / "ok.txt").write_text("fine")
    register_sandbox_root(sb)
    assert read_agent_path(sb / "work" / "ok.txt", 100) == b"fine"
    for sd in (None, sb / "work" / "L", tmp_path / "elsewhere"):
        assert _refused(lambda: read_agent_path(sb / "work" / "L" / "secret.txt", 100, sandbox_dir=sd)), sd


def test_E1_the_outermost_root_wins_so_a_registered_root_reached_through_a_link_still_reads(tmp_path):
    """The registered root is resolved ONCE (it may sit behind a link, e.g. a linked data folder); a deeper
    root the caller derives under it is not trusted through that link. The OUTERMOST root is the one walked
    from, so a legitimate read with a too-deep ``sandbox_dir`` still works (and a link inside is refused)."""
    from ghost_agent.utils.host_paths import read_agent_path, register_sandbox_root
    host = _host(tmp_path)
    real_parent = tmp_path / "data"
    (real_parent / "sandbox" / "work").mkdir(parents=True)
    (real_parent / "sandbox" / "work" / "ok.txt").write_text("fine")
    os.symlink(host, real_parent / "sandbox" / "work" / "L")
    linked = tmp_path / "linked_data"
    os.symlink(real_parent, linked)
    sb = linked / "sandbox"
    register_sandbox_root(sb)
    assert read_agent_path(sb / "work" / "ok.txt", 100, sandbox_dir=sb / "work") == b"fine"
    assert _refused(lambda: read_agent_path(sb / "work" / "L" / "secret.txt", 100, sandbox_dir=sb / "work"))


def test_N5_a_host_alias_into_the_sandbox_never_reads_through_a_link_inside_it(tmp_path):
    """A path spelled OUTSIDE every sandbox that reaches into one through a link (`alias → sandbox`), then
    leaves it again through a link planted inside (`work/L → host`): the full-path check called it
    "outside" (it resolves into the host) and read it."""
    from ghost_agent.utils.host_paths import read_agent_path, register_sandbox_root
    host = _host(tmp_path)
    sb, ws = _scope(tmp_path)
    (sb / "work").mkdir()
    os.symlink(host, sb / "work" / "L")
    register_sandbox_root(sb)
    alias = tmp_path / "alias"
    os.symlink(sb, alias)
    assert _refused(lambda: read_agent_path(alias / "work" / "L" / "secret.txt", 100))


def test_E1_every_former_no_sandbox_caller_passes_the_turn_sandbox(tmp_path):
    """The callers the review named read through the pinned walk from the sandbox they are given."""
    from ghost_agent.tools import memory as M
    from ghost_agent.core import task_deliverable as TD
    host = _host(tmp_path)
    (host / "projects" / "fedcba987654").mkdir(parents=True)
    (host / "projects" / "fedcba987654" / "r.md").write_text("HOST-SECRET words")
    sb, ws = _scope(tmp_path)
    os.symlink(host, ws / "x")
    p = ws / "x" / "projects" / "fedcba987654" / "r.md"
    assert M._binary_content_reason(p, sandbox_dir=ws) == ""          # nothing read → no verdict
    assert TD._read_head(p) is None
    from ghost_agent.tools.file_system import finish_parts_file
    out = asyncio.run(finish_parts_file(p, "r.md", ws))
    assert "HOST-SECRET" not in str(out)


# ── MAJOR-2 ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_E2_eight_double_stars_on_a_40_deep_chain_return_within_a_second(tmp_path):
    from ghost_agent.utils.host_paths import glob_in_sandbox
    sb = tmp_path / "sandbox"
    d = sb / "w"
    p = d
    for _ in range(40):
        p = p / "a"
    p.mkdir(parents=True)
    (p / "zz").write_text("z")
    t = time.monotonic()
    out = glob_in_sandbox(sb, d, "/".join(["**"] * 8 + ["zz"]))
    assert time.monotonic() - t < 1.0
    assert [x.name for x in out] == ["zz"]


def test_E2_interleaved_double_stars_stay_polynomial(tmp_path):
    """`**/a/**/a/…` cannot be collapsed: only the memoised matcher keeps it fast."""
    from ghost_agent.utils.host_paths import glob_in_sandbox
    sb = tmp_path / "sandbox"
    d = sb / "w"
    p = d
    for _ in range(40):
        p = p / "a"
    p.mkdir(parents=True)
    (p / "zz").write_text("z")
    t = time.monotonic()
    out = glob_in_sandbox(sb, d, "/".join(["**/a"] * 8 + ["**", "zz"]), max_seconds=30, max_entries=10**6)
    assert time.monotonic() - t < 1.0
    assert [x.name for x in out] == ["zz"]


def test_E2_the_task_turn_check_is_bounded_too(tmp_path):
    from ghost_agent.core.project_turns import run_touches_project
    sb, ws = _scope(tmp_path)
    p = ws
    for _ in range(40):
        p = p / "a"
    p.mkdir(parents=True)
    t = time.monotonic()
    run_touches_project("execute", {"command": "echo " + "/".join(["**"] * 8 + ["zz"])}, "", ws)
    assert time.monotonic() - t < 2.0


def test_E2_the_glob_is_bounded_by_entries(tmp_path):
    from ghost_agent.utils.host_paths import glob_in_sandbox
    sb = tmp_path / "sandbox"
    (sb / "w").mkdir(parents=True)
    for i in range(50):
        (sb / "w" / f"f{i}.txt").write_text("x")
    assert len(glob_in_sandbox(sb, sb / "w", "*.txt", max_entries=10)) <= 10


def test_E2_executes_glob_keeps_glob_globs_non_recursive_semantics(tmp_path):
    """`rm d/**/x.txt` in a shell without globstar removes `d/a/x.txt` only — the versions kept match
    `glob.glob`'s (non-recursive) reading, as before stage D."""
    from ghost_agent.utils.host_paths import glob_in_sandbox
    import glob as _glob
    sb = tmp_path / "sandbox"
    (sb / "d" / "a" / "b").mkdir(parents=True)
    (sb / "d" / "a" / "x.txt").write_text("1")
    (sb / "d" / "a" / "b" / "x.txt").write_text("2")
    want = sorted(_glob.glob(str(sb / "d" / "**" / "x.txt")))
    got = sorted(str(p) for p in glob_in_sandbox(sb, sb / "d", "**/x.txt", recursive=False))
    assert got == want == [str(sb / "d" / "a" / "x.txt")]
    from ghost_agent.tools.execute import _keep_versions_before_run
    assert _keep_versions_before_run("rm d/**/x.txt", sb) == 1      # d/a/x.txt only, as `glob.glob` reads it


# ── MINOR-2 ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_E3_a_linked_deliverable_never_reports_a_host_files_date(tmp_path):
    from ghost_agent.core.task_deliverable import stale_deliverable_problem
    host = _host(tmp_path)
    s = host / "id_rsa"
    s.write_text("k")
    os.utime(s, (1500000000, 1500000000))
    sb, ws = _scope(tmp_path)
    os.symlink(s, ws / "report.md")
    out = stale_deliverable_problem(ws, "write it → report.md", since=time.time())
    assert out is None or "2017" not in out


def test_E3_the_checklist_never_reports_a_host_files_size(tmp_path, monkeypatch):
    """The file is checked by `_get_safe_path`, then swapped for a link before the size is reported."""
    from ghost_agent.tools.checklist import _run_one
    from ghost_agent.tools import file_system as FS
    host = _host(tmp_path)
    (host / "big.bin").write_bytes(b"x" * 12345)
    sb, ws = _scope(tmp_path)
    (ws / "out.bin").write_bytes(b"mine")
    real = FS._get_safe_path

    def check_then_swap(sd, target, *a, **k):
        p = real(sd, target, *a, **k)
        os.unlink(ws / "out.bin")
        os.symlink(host / "big.bin", ws / "out.bin")
        return p
    monkeypatch.setattr(FS, "_get_safe_path", check_then_swap)
    ok, msg = asyncio.run(_run_one("file: out.bin", run_execute=None, page_probe=None, sandbox_dir=ws))
    assert not ok and "12345" not in msg, msg


def test_E3_the_scan_flags_by_path_stats():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_4xc_host_paths_enum import scan
    for src in ("import os\ndef f(p):\n    os.stat(p)\n", "def f(p):\n    p.stat()\n",
                "import os\ndef f(p):\n    os.path.getsize(p)\n", "import os\ndef f(p):\n    os.path.getmtime(p)\n",
                "import os\ndef f(p):\n    os.path.isfile(p)\n", "import os\ndef f(p):\n    os.path.isdir(p)\n",
                "import os\ndef f(p):\n    os.path.exists(p)\n"):
        assert scan(src), src
    assert not scan("import os\ndef f(n, d):\n    os.stat(n, dir_fd=d, follow_symlinks=False)\n")


# ── MINOR-3 ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_E4_a_link_is_never_a_folder_in_a_listing(tmp_path):
    """e4: classifying a link by its target told the model which host folders exist."""
    from ghost_agent.utils.host_paths import walk_in_sandbox
    host = _host(tmp_path)
    (host / "Documents").mkdir()
    sb, ws = _scope(tmp_path)
    os.symlink(host / "Documents", ws / "a")
    os.symlink(host / "Nope", ws / "b")
    top = next(iter(walk_in_sandbox(sb, ws)))
    assert top[1] == [] and sorted(top[2]) == ["a", "b"]


def test_E4_the_entry_page_finder_never_reports_a_linked_page(tmp_path):
    from ghost_agent.utils.host_paths import regular_files_named
    host = _host(tmp_path)
    (host / "index.html").write_text("<p>host</p>")
    sb, ws = _scope(tmp_path)
    (ws / "site").mkdir()
    os.symlink(host / "index.html", ws / "site" / "index.html")
    (ws / "real").mkdir()
    (ws / "real" / "index.html").write_text("<p>mine</p>")
    got = [str(p.relative_to(ws)) for p, _st in regular_files_named(ws, ws, "index.html")]
    assert got == ["real/index.html"]


# ── survivors ───────────────────────────────────────────────────────────────────────────────────────────────
def test_N2_a_folder_swapped_for_a_fifo_itself_never_wedges_the_walk(tmp_path, monkeypatch):
    """e6: not a link to a FIFO — the folder itself replaced by a FIFO between the listing and the open."""
    from ghost_agent.utils import host_paths as H
    sb = tmp_path / "sandbox"
    w = sb / "w"
    (w / "d").mkdir(parents=True)
    real = os.scandir

    class _Listing:
        def __init__(self, ents):
            self.ents = ents

        def __enter__(self):
            return iter(self.ents)

        def __exit__(self, *a):
            return False

        def __iter__(self):
            return iter(self.ents)

    def hook(fd):
        ents = list(real(fd))
        if any(e.name == "d" for e in ents) and (w / "d").is_dir() and not (w / "d").is_fifo():
            os.rmdir(w / "d")
            os.mkfifo(w / "d")
        return _Listing(ents)
    monkeypatch.setattr(H.os, "scandir", hook)
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("out", list(H.walk_in_sandbox(sb, w))), daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive(), "the walk WEDGED on a FIFO swapped in for a folder"
    assert (w / "d").is_fifo()


def test_N3_a_walk_whose_start_is_a_link_lists_and_changes_nothing(tmp_path):
    from ghost_agent.core import workspace_cleanup as WC
    from ghost_agent.api import routes as R
    host = _host(tmp_path)
    (host / "frozen").mkdir()
    os.chmod(host / "frozen", 0o500)
    sb, ws = _scope(tmp_path)
    os.symlink(host, ws / "lnk")
    try:
        assert [f for _d, _ds, fs in WC._walk(ws / "lnk") for f in fs] == []
        R._unfreeze_tree(ws / "lnk", sb)
        assert stat.S_IMODE(os.stat(host / "frozen").st_mode) == 0o500, "a HOST folder was unfrozen"
    finally:
        os.chmod(host / "frozen", 0o700)


def test_N9_dream_backfill_never_reads_through_a_folder_swapped_after_the_check(tmp_path, monkeypatch):
    import json
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.core.dream import Dreamer
    from ghost_agent.utils import host_paths as HP
    host = _host(tmp_path)
    (host / "notes.md").write_text("HOST-SECRET notes")
    sb = tmp_path / "sandbox"
    sb.mkdir()
    store = ProjectStore(tmp_path / "mem", sandbox_root=sb)
    pid = store.create_project("demo")
    ws = Path(store.get_project(pid)["workspace_dir"])
    tid = store.add_task(pid, "write notes")
    tid = tid if isinstance(tid, str) else tid.get("id")
    (ws / "docs").mkdir()
    (ws / "docs" / "notes.md").write_text("plain notes")
    store.register_file_artifact(tid, "docs/notes.md")
    real = HP.lstat_in_sandbox
    done = {}

    def check_then_swap(root, path):
        st = real(root, path)
        if Path(path).name == "notes.md" and not done:
            done["x"] = True
            os.rename(ws / "docs", ws / ".docs_old")
            os.symlink(host, ws / "docs")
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
    assert "HOST-SECRET" not in seen.get("prompt", "")


def test_N13_a_glob_never_returns_names_from_a_linked_folder(tmp_path):
    from ghost_agent.utils.host_paths import glob_in_sandbox
    host = _host(tmp_path)
    sb, ws = _scope(tmp_path)
    (ws / "real").mkdir()
    (ws / "real" / "a.txt").write_text("a")
    os.symlink(host, ws / "lnk")
    got = sorted(str(p.relative_to(ws)) for p in glob_in_sandbox(sb, ws, "*/*"))
    assert got == ["real/a.txt"]
    got = sorted(str(p.relative_to(ws)) for p in glob_in_sandbox(sb, ws, "**/*.txt"))
    assert got == ["real/a.txt"]


# ── the load lock ───────────────────────────────────────────────────────────────────────────────────────────
async def test_E5_two_loads_of_one_workspace_never_interleave(tmp_path, monkeypatch):
    from ghost_agent.api import routes as R
    from unittest.mock import patch
    from tests.test_4gm_round7_routes import _save_bytes, _ws_agent, _Req, _Upload
    src = tmp_path / "src"
    src.mkdir()
    (src / "n.txt").write_text("new")
    archive = await _save_bytes(src)
    live = tmp_path / "live"
    (live / "old1").mkdir(parents=True)
    (live / "old2").mkdir()
    state = {"in": 0, "max": 0}
    real = R._wipe_item

    def slow(sandbox_dir, item):
        state["in"] += 1
        state["max"] = max(state["max"], state["in"])
        time.sleep(0.2)
        try:
            return real(sandbox_dir, item)
        finally:
            state["in"] -= 1
    monkeypatch.setattr(R, "_wipe_item", slow)
    with patch.object(R, "get_agent", return_value=_ws_agent(live)):     # one patch for both loads
        await asyncio.gather(R.load_workspace(_Req(raw=b""), _Upload(archive)),
                             R.load_workspace(_Req(raw=b""), _Upload(archive)))
    assert state["max"] == 1, "two loads wiped the same workspace at once"
