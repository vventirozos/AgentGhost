"""§5AT — files slice: the version store, the in-place edit, "a probe writes nothing of the owner's", uploads.

Every test names the world in which it fails. Invented data only (Elena, Markos, Kosmas, Kos, example.org).
"""
import asyncio
import errno
import os
import random
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import pytest

from ghost_agent.tools import file_system as FS
from ghost_agent.tools import file_versions as FV
from ghost_agent.utils.logging import request_id_context

A, B, P = "aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"       # A, B: the owner's projects; P: a probe's own


class _Store:
    """A project store as the walls read it: rows by id, `probe_created` on the probe's own project."""

    def __init__(self, root: Path):
        self.sandbox_root = str(root)
        self.rows = {A: {"id": A, "status": "ACTIVE", "metadata": {}},
                     B: {"id": B, "status": "ACTIVE", "metadata": {}},
                     P: {"id": P, "status": "ACTIVE", "metadata": {"probe_created": True}}}

        self.gone = set()                                       # ids the store HAD: a deleted project's tombstone

    def get_project(self, pid):
        return self.rows.get(str(pid or "").lower())

    def _was_deleted(self, pid):
        return str(pid or "").lower() in self.gone


@pytest.fixture
def ws(tmp_path):
    root = Path(os.path.realpath(tmp_path)) / "sandbox"
    for pid in (A, B, P):
        (root / "projects" / pid).mkdir(parents=True)
    return root


@pytest.fixture
def store(ws):
    return _Store(ws)


@pytest.fixture
def as_probe():
    tok = request_id_context.set("probe-5a7f11e5")
    yield
    request_id_context.reset(tok)


@pytest.fixture
def as_owner():
    tok = request_id_context.set("6f0d2c9a41b7")
    yield
    request_id_context.reset(tok)


async def fs(root, **kw):
    return await FS.tool_file_system(sandbox_dir=root, **kw)


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() and not p.is_symlink() else None)
            for p in sorted(root.rglob("*"))}


def _rejected(res, code=None) -> bool:
    return bool(getattr(res, "is_rejection", False)) and (code is None or getattr(res, "reason_code", "") == code)


# ── M1: a version belongs to a file by its exact name ───────────────────────────────────────────────────────
def test_a_version_of_icon_at_2x_is_not_a_version_of_icon(ws, monkeypatch):
    """World where it fails: a version is matched by the prefix `name + "@"` — icon@2x's five versions prune
    icon's only copy at once, `versions icon` lists icon@2x's and `restore icon` writes icon@2x's content.
    (r2: the count rule is tested with the young-version floor off — it is tested on in test_5at_r2_files.)"""
    monkeypatch.setattr(FV, "MIN_AGE_BEFORE_PRUNE_S", 0.0)
    (ws / "icon").write_text("PLAIN v1\n")
    (ws / "icon@2x").write_text("2x v1\n")
    for i in range(6):
        FV.keep_previous([ws / "icon@2x"], ws)
        (ws / "icon@2x").write_text(f"2x v{i + 2}\n")
        time.sleep(0.002)
    kept, _ = FV.keep_previous([ws / "icon"], ws)
    (ws / "icon").write_text("PLAIN v2\n")
    assert len(kept) == 1 and FV.version_path(kept[0], ws) is not None      # not pruned by its neighbour's five
    assert FV.list_versions(ws / "icon", ws) == kept
    assert len(FV.list_versions(ws / "icon@2x", ws)) == FV.KEEP_PER_FILE
    ok, msg = FV.restore_version(ws / "icon", ws)
    assert ok, msg
    assert (ws / "icon").read_text() == "PLAIN v1\n"


def test_fuzz_names_with_at_signs_each_file_keeps_and_restores_only_its_own(ws, monkeypatch):
    """World where it fails: any rule looser than "the exact name before the LAST @<stamp>" — a prefix test, a
    split at the first @, a stamp that is not checked for the store's shape. Names are built from pieces that
    contain `@`, look like stamps, or are prefixes of one another."""
    monkeypatch.setattr(FV, "MIN_AGE_BEFORE_PRUNE_S", 0.0)      # r2: the count rule alone, the floor off
    rnd = random.Random(5)
    stamp_like = ["20261228T101010.123456Z", "2x", "3x", "20261228T101010", "v1", "", "Z", "@"]
    stems = ["icon", "icon@2x", "logo", "a", "a@", "@a", "icon@20261228T101010.123456Z"]
    names = set(stems)
    while len(names) < 40:
        n = rnd.choice(stems) + "".join(rnd.choice(["@", ".", "-"]) + rnd.choice(stamp_like)
                                        for _ in range(rnd.randint(1, 3)))
        if n.strip("@.-") and len(n) < 120:
            names.add(n)
    names = sorted(names)
    writes = {n: 0 for n in names}
    for n in names:
        (ws / n).write_text(f"{n}#0")
    for _ in range(160):
        n = rnd.choice(names)
        kept, skipped = FV.keep_previous([ws / n], ws)
        assert len(kept) == 1 and not skipped, (n, kept, skipped)
        writes[n] += 1
        (ws / n).write_text(f"{n}#{writes[n]}")
        time.sleep(0.0005)
    for n in names:
        vs = FV.list_versions(ws / n, ws)
        assert len(vs) == min(writes[n], FV.KEEP_PER_FILE), (n, vs)
        for v in vs:
            assert FV.split_version(v)[0] == n, (n, v)
            assert FV.version_path(v, ws).read_text().split("#")[0] == n, (n, v)
        if vs:
            ok, msg = FV.restore_version(ws / n, ws)
            assert ok, msg
            assert (ws / n).read_text() == f"{n}#{writes[n] - 1}", n


@pytest.mark.parametrize("entry,expect", [
    ("icon@20261228T101010.123456Z", ("icon", "20261228T101010.123456Z")),
    ("icon@2x@20261228T101010.123456Z", ("icon@2x", "20261228T101010.123456Z")),
    ("a@20261228T101010.123456Z@20261229T101010.000001Z", ("a@20261228T101010.123456Z", "20261229T101010.000001Z")),
    ("icon@2x", None), ("icon", None), ("@20261228T101010.123456Z", None),
    ("icon@20261228T101010.123456", None), ("icon@20261228T101010.123456Zx", None),
    ("icon@x20261228T101010.123456Z", None), ("icon@", None), ("", None),
])
def test_split_version_takes_only_the_stores_own_stamp_shape(entry, expect):
    """World where it fails: a stamp is "whatever follows an @" (`icon@2x` read as a version of `icon`)."""
    assert FV.split_version(entry) == expect


# ── M2: restore says when the content it replaced could not be kept ─────────────────────────────────────────
def test_restore_over_a_file_too_big_to_keep_says_not_kept(ws, monkeypatch):
    """World where it fails: restore drops `keep_previous`'s skipped list — newer work over the version limit
    is overwritten and the result does not say that nothing of it was kept."""
    (ws / "g.txt").write_text("old\n")
    FV.keep_previous([ws / "g.txt"], ws)
    monkeypatch.setattr(FV, "MAX_FILE_BYTES", 64)
    (ws / "g.txt").write_bytes(b"N" * 4096)
    ok, msg = FV.restore_version(ws / "g.txt", ws)
    assert ok and (ws / "g.txt").read_text() == "old\n"
    assert "NOT kept" in msg and "g.txt" in msg and "version limit" in msg


def test_restore_over_a_small_file_keeps_it_and_says_so(ws):
    """World where it fails: the M2 note is added to every restore (a kept version reported as lost)."""
    (ws / "g.txt").write_text("old\n")
    FV.keep_previous([ws / "g.txt"], ws)
    (ws / "g.txt").write_text("newer\n")
    ok, msg = FV.restore_version(ws / "g.txt", ws)
    assert ok and "NOT kept" not in msg and "is kept as g.txt@" in msg


# ── M3: edit / replace keep the earlier version; a failed write leaves no truncated file ─────────────────────
async def test_edit_keeps_the_earlier_version(ws, as_owner):
    """World where it fails: `edit` writes in place and keeps nothing — a replace_all to "" is final."""
    (ws / "b.txt").write_text("x\n" * 50)
    res = await fs(ws, operation="edit", path="b.txt", old_string="x\n", new_string="", replace_all=True)
    assert str(res).startswith("SUCCESS") and (ws / "b.txt").read_text() == ""
    vs = FV.list_versions(ws / "b.txt", ws)
    assert len(vs) == 1 and FV.version_path(vs[0], ws).read_text() == "x\n" * 50
    back = await fs(ws, operation="restore", path="b.txt")
    assert str(back).startswith("SUCCESS") and (ws / "b.txt").read_text() == "x\n" * 50


async def test_replace_keeps_the_earlier_version(ws, as_owner):
    """World where it fails: `replace` keeps no version (only `write`, `delete` and `download` did)."""
    (ws / "a.txt").write_text("Elena v3\n")
    res = await fs(ws, operation="replace", path="a.txt", content="v3", replace_with="v4")
    assert str(res).startswith("SUCCESS") and (ws / "a.txt").read_text() == "Elena v4\n"
    vs = FV.list_versions(ws / "a.txt", ws)
    assert [FV.version_path(v, ws).read_text() for v in vs] == ["Elena v3\n"]


async def test_streaming_replace_of_a_large_file_keeps_the_earlier_version(ws, as_owner):
    """World where it fails: the >1 MB replace path (its own writer: tmp + rename) keeps no version."""
    body = "".join(f"row {i} Markos\n" for i in range(90000)) + "needle here\n"
    assert len(body) > 1024 * 1024
    (ws / "big.txt").write_text(body)
    res = await fs(ws, operation="replace", path="big.txt", content="needle here", replace_with="pin there")
    assert "Streaming replace applied" in str(res), str(res)[:200]
    vs = FV.list_versions(ws / "big.txt", ws)
    assert len(vs) == 1 and FV.version_path(vs[0], ws).read_text() == body


async def test_an_edit_that_cannot_be_kept_says_not_kept(ws, as_owner, monkeypatch):
    """World where it fails: the version keep's "skipped" list is dropped by edit (as restore dropped it)."""
    monkeypatch.setattr(FV, "MAX_FILE_BYTES", 16)
    (ws / "a.txt").write_text("Kosmas " * 20 + "v1\n")
    res = await fs(ws, operation="edit", path="a.txt", old_string="v1", new_string="v2")
    assert str(res).startswith("SUCCESS") and "NOT kept" in str(res) and "version limit" in str(res)


def _fail_writes(monkeypatch, how_many: int):
    """The next ``how_many`` in-place writes fail with ENOSPC (the edit writer and its put-back go through
    `_retry_transient(os.write, …)`; the version store's copy does not)."""
    left = {"n": how_many}
    real = FS._retry_transient

    def fake(fn, *a, **k):
        if fn is os.write and left["n"] > 0:
            left["n"] -= 1
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(fn, *a, **k)
    monkeypatch.setattr(FS, "_retry_transient", fake)
    return left


@pytest.mark.parametrize("op", ["edit", "replace"])
async def test_a_failed_write_puts_the_original_back(ws, as_owner, monkeypatch, op):
    """World where it fails: the write truncates, fails (disk full) and stops — a 0-byte file, the result
    "may be TRUNCATED". The original is put back through the same fd and the result says unchanged."""
    orig = "x = 1\n" * 2000
    (ws / "a.py").write_text(orig)
    _fail_writes(monkeypatch, 1)
    kw = ({"old_string": "x = 1\n", "new_string": "y = 2\n", "replace_all": True} if op == "edit"
          else {"content": "x = 1\n" * 2000, "replace_with": "y = 2\n"})
    res = await fs(ws, operation=op, path="a.py", **kw)
    assert (ws / "a.py").read_text() == orig
    assert not str(res).startswith("SUCCESS") and "unchanged on disk" in str(res), str(res)[:300]
    assert getattr(res, "world_changed", None) is False


@pytest.mark.parametrize("op", ["edit", "replace"])
async def test_a_write_and_put_back_that_both_fail_name_the_kept_version(ws, as_owner, monkeypatch, op):
    """World where it fails: nothing was kept before the in-place write, so a truncated file is the end of
    the content; or the failure text does not say where the earlier version is."""
    orig = "x = 1\n" * 2000
    (ws / "a.py").write_text(orig)
    left = _fail_writes(monkeypatch, 10 ** 6)
    kw = ({"old_string": "x = 1\n", "new_string": "y = 2\n", "replace_all": True} if op == "edit"
          else {"content": "x = 1\n" * 2000, "replace_with": "y = 2\n"})
    res = await fs(ws, operation=op, path="a.py", **kw)
    left["n"] = 0
    assert (ws / "a.py").read_text() != orig
    vs = FV.list_versions(ws / "a.py", ws)
    assert len(vs) == 1 and vs[0] in str(res) and "restore" in str(res), str(res)[:400]
    assert getattr(res, "world_changed", None) is True
    back = await fs(ws, operation="restore", path="a.py")
    assert str(back).startswith("SUCCESS") and (ws / "a.py").read_text() == orig


@pytest.mark.parametrize("op", ["edit", "replace"])
async def test_the_edit_still_writes_in_place_the_inode_and_the_mode_stay(ws, as_owner, op):
    """World where it fails: M3 is "fixed" with tmp + rename — the file's inode changes (a program that
    holds it open, a bind mount of the file, keeps reading the old one) and its mode becomes the temp file's."""
    f = ws / "conf.ini"
    f.write_text("name = Elena\n")
    os.chmod(f, 0o640)
    ino = f.stat().st_ino
    held = open(f, "rb")                                   # a reader that opened the file before the edit
    kw = ({"old_string": "Elena", "new_string": "Markos"} if op == "edit"
          else {"content": "Elena", "replace_with": "Markos"})
    res = await fs(ws, operation=op, path="conf.ini", **kw)
    assert str(res).startswith("SUCCESS"), str(res)[:200]
    assert f.stat().st_ino == ino and (f.stat().st_mode & 0o777) == 0o640
    held.seek(0)
    assert held.read() == b"name = Markos\n"
    held.close()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a 0444 file")
@pytest.mark.parametrize("op", ["edit", "replace"])
async def test_a_read_only_file_is_still_refused(ws, as_owner, op):
    """World where it fails: the writer renames a new file over a 0444 one (only the folder must be writable)."""
    f = ws / "locked.txt"
    f.write_text("name = Elena\n")
    os.chmod(f, 0o444)
    kw = ({"old_string": "Elena", "new_string": "Markos"} if op == "edit"
          else {"content": "Elena", "replace_with": "Markos"})
    res = await fs(ws, operation=op, path="locked.txt", **kw)
    assert not str(res).startswith("SUCCESS") and f.read_text() == "name = Elena\n"


# ── m6: one writer per file inside the process ──────────────────────────────────────────────────────────────
async def test_concurrent_edits_of_one_file_all_land_and_the_file_is_whole(ws, as_owner):
    """World where it fails: two edits read the same content, both pass the stamp check and one truncates
    under the other — a torn file, or a SUCCESS whose edit is not on disk."""
    n = 8
    for t in range(12):
        p = ws / f"e{t}.txt"
        pad = "p" * 300_000 + "\n"
        p.write_text("".join(f"k{i}=0\n" for i in range(n)) + pad)
        rs = await asyncio.gather(*[fs(ws, operation="edit", path=p.name, old_string=f"k{i}=0\n",
                                       new_string=f"k{i}=1" + "#" * (i * 7) + "\n") for i in range(n)])
        txt = p.read_text()
        assert all(str(r).startswith("SUCCESS") for r in rs), [str(r)[:80] for r in rs]
        assert all(f"k{i}=1" + "#" * (i * 7) + "\n" in txt for i in range(n)), t
        assert txt.endswith(pad) and txt.count("\n") == n + 1, t


async def test_concurrent_appends_to_one_file_all_land(ws, as_owner):
    """World where it fails: each append rewrites "what I read + my part" — a part answered SUCCESS is lost."""
    for t in range(6):
        p = ws / f"log{t}.txt"
        p.write_text("s" * 400_000 + "\n")
        rs = await asyncio.gather(*[fs(ws, operation="append", path=p.name, content=f"line {i} Kos\n")
                                    for i in range(8)])
        txt = p.read_text()
        assert all(str(r).startswith("SUCCESS") for r in rs)
        assert all(f"line {i} Kos\n" in txt for i in range(8)), t


async def test_the_path_lock_is_per_file_and_released(ws, as_owner):
    """World where it fails: the lock is one for all files (an edit of b waits for a's), or is never
    released (the second edit of a file waits the whole timeout)."""
    (ws / "a.txt").write_text("one\n")
    (ws / "b.txt").write_text("one\n")
    holding, release = asyncio.Event(), asyncio.Event()

    async def holder():                                   # another task holds a.txt
        async with FS._PathWriteLock(ws, "a.txt"):
            holding.set()
            await release.wait()
    task = asyncio.ensure_future(holder())
    await holding.wait()
    try:
        t0 = time.monotonic()
        res = await asyncio.wait_for(fs(ws, operation="edit", path="b.txt", old_string="one", new_string="two"), 5)
        assert str(res).startswith("SUCCESS") and time.monotonic() - t0 < 5
        waiting = asyncio.ensure_future(fs(ws, operation="edit", path="a.txt", old_string="one", new_string="1"))
        await asyncio.sleep(0.2)
        assert not waiting.done() and (ws / "a.txt").read_text() == "one\n"      # a.txt's edit waits its turn
    finally:
        release.set()
        await task
    assert str(await waiting).startswith("SUCCESS") and (ws / "a.txt").read_text() == "1\n"
    (ws / "a.txt").write_text("one\n")
    t0 = time.monotonic()
    res = await fs(ws, operation="edit", path="a.txt", old_string="one", new_string="two")
    assert str(res).startswith("SUCCESS") and time.monotonic() - t0 < 5
    assert not FS._path_locks


# ── M4 / W-M3: a probe writes nothing of the owner's ────────────────────────────────────────────────────────
def _seed(ws):
    for pid in (A, B, P):
        (ws / "projects" / pid / "owner.md").write_text(f"{pid} Markos owner file\n")
        (ws / "projects" / pid / "sub").mkdir(exist_ok=True)
        (ws / "projects" / pid / "sub" / "k.txt").write_text("Kosmas\n")
    (ws / "root.txt").write_text("root file\n")


def _op_calls(target: str, dest: str):
    """One call per WRITE operation `file_system` accepts, aimed at ``target`` (and ``dest``)."""
    return {
        "write": dict(path=target, content="probe was here\n"),
        "append": dict(path=target, content="probe was here\n"),
        "append_file": dict(path=target, content="probe was here\n"),
        "write_append": dict(path=target, content="probe was here\n"),
        "edit": dict(path=target, old_string="Markos", new_string="probe"),
        "replace": dict(path=target, content="Markos", replace_with="probe"),
        "delete": dict(path=target),
        "move": dict(path=target, destination=dest),
        "rename": dict(path=target, destination=dest),
        "copy": dict(path="/workspace/root.txt", destination=dest),
        "download": dict(path=dest, url="http://example.org/x.txt"),
        "restore": dict(path=target),
    }


def test_the_probe_wall_test_covers_every_write_operation():
    """World where it fails: a write operation is added to `file_system` and this file's table does not aim
    a probe at it."""
    ops = set(_op_calls("x", "y"))
    assert ops >= set(FS._PROJECT_WRITE_OPS), set(FS._PROJECT_WRITE_OPS) - ops
    assert ops >= set(FS.ADVERTISED_OPS) - set(FS._READ_ONLY_OPS) - set(FS.QUARANTINE_OPS)


@pytest.mark.parametrize("scope", ["root", "project", "other_project", "case", "workspace_abs", "link"])
@pytest.mark.parametrize("op", sorted(_op_calls("x", "y")))
async def test_a_probe_changes_nothing_in_an_owners_project(ws, store, as_probe, scope, op):
    """World where it fails: a probe request's `file_system` call writes, deletes, moves or restores a file
    in `projects/<owner's id>/` — by any operation, from any scope, in any spelling of the path."""
    _seed(ws)
    FV.keep_previous([ws / "projects" / A / "owner.md"], ws)            # a version `restore` could bring back
    if scope == "root":
        sd, tgt, dst = ws, f"projects/{A}/owner.md", f"projects/{A}/new.md"
    elif scope == "project":
        sd, tgt, dst = ws / "projects" / A, "owner.md", "new.md"
    elif scope == "other_project":                                      # from the probe's own project
        sd, tgt, dst = ws / "projects" / P, f"projects/{A}/owner.md", f"/workspace/projects/{A}/new.md"
    elif scope == "case":
        sd, tgt, dst = ws, f"Projects/{A.upper()}/owner.md", f"PROJECTS/{A}/new.md"
    elif scope == "workspace_abs":
        sd, tgt, dst = ws, f"/workspace/projects/{A}/owner.md", f"/workspace/projects/{A}/sub/new.md"
    else:
        os.symlink(ws / "projects" / A, ws / "plink")
        sd, tgt, dst = ws, "plink/owner.md", "plink/new.md"
    before = _tree(ws / "projects" / A)
    res = await fs(sd, project_store=store, **{"operation": op, **_op_calls(tgt, dst)[op]})
    assert _tree(ws / "projects" / A) == before, (op, scope, str(res)[:200])
    assert not str(res).lstrip().startswith("SUCCESS"), (op, scope, str(res)[:200])
    if scope != "link":                       # (a link out of the scope is refused earlier, as a path error)
        assert _rejected(res, "not_owner_write"), (op, scope, str(res)[:200])


@pytest.mark.parametrize("op", ["write", "append", "edit", "replace", "delete", "move", "copy", "restore"])
async def test_a_probe_still_writes_in_the_root_and_in_a_probes_own_project(ws, store, as_probe, op):
    """World where it fails: the wall is wider than the owner's project folders — the suite's and the
    operator's live probes exercise the tools in the sandbox ROOT and in probe-created projects."""
    _seed(ws)
    for sd, tgt, dst in ((ws, "root.txt", "root2.txt"),
                         (ws, f"projects/{P}/owner.md", f"projects/{P}/new.md"),
                         (ws / "projects" / P, "sub/k.txt", "sub/k2.txt")):
        full = FS._get_safe_path(sd, tgt)
        full.write_text("Markos file\n")
        FV.keep_previous([full], ws)
        res = await fs(sd, project_store=store, **{"operation": op, **_op_calls(tgt, dst)[op]})
        assert not _rejected(res, "not_owner_write"), (op, tgt, str(res)[:200])
        assert str(res).lstrip().startswith("SUCCESS"), (op, tgt, str(res)[:200])


@pytest.mark.parametrize("op", ["write", "edit", "delete"])
async def test_the_owner_still_writes_in_the_owners_project(ws, store, as_owner, op):
    """World where it fails: the wall judges the path and not who asks."""
    _seed(ws)
    res = await fs(ws, project_store=store, operation=op, **_op_calls(f"projects/{A}/owner.md", "x")[op])
    assert str(res).lstrip().startswith("SUCCESS"), str(res)[:200]


async def test_a_probe_call_that_names_no_path_is_walled_by_its_scope(ws, store, as_probe):
    """World where it fails: only named targets are walled — a call that names none (a download that takes
    its name from the URL, a template write) passes the wall and lands in the scoped project folder."""
    _seed(ws)
    before = _tree(ws / "projects" / A)
    for kw in ({"operation": "write", "content": "x\n"}, {"operation": "delete"}, {"operation": "restore"}):
        res = await fs(ws / "projects" / A, project_store=store, **kw)
        assert _rejected(res, "not_owner_write"), (kw, str(res)[:200])
    assert _tree(ws / "projects" / A) == before
    res = await fs(ws / "projects" / P, project_store=store, operation="write", content="x\n")
    assert not _rejected(res, "not_owner_write")            # the probe's own project: the call's own refusal


async def test_a_probe_with_no_store_to_ask_is_refused_in_a_project(ws, as_probe):
    """World where it fails: the wall opens when it cannot tell whose project it is."""
    _seed(ws)
    res = await fs(ws, operation="write", path=f"projects/{A}/owner.md", content="x\n")
    assert _rejected(res, "not_owner_write")
    assert (ws / "projects" / A / "owner.md").read_text() == f"{A} Markos owner file\n"


async def test_a_probe_still_reads_the_owners_project(ws, store, as_probe):
    """World where it fails: the wall refuses reads too (a probe may read what the owner reads)."""
    _seed(ws)
    for op, kw in (("read", {"path": f"projects/{A}/owner.md"}), ("list_files", {"path": f"projects/{A}"}),
                   ("versions", {"path": f"projects/{A}/owner.md"})):
        res = await fs(ws, project_store=store, operation=op, **kw)
        assert not _rejected(res), (op, str(res)[:200])
    assert "Markos owner file" in str(await fs(ws, project_store=store, operation="read",
                                               path=f"projects/{A}/owner.md"))


@pytest.mark.parametrize("probe,target,refused", [
    (True, f"projects/{A}/x.md", True), (True, f"Projects/{A.upper()}/x.md", True), (True, "projects/x.md", True),
    (True, f"projects/{A}", True), (True, "projects/dddddddddddd/x.md", True),
    (True, f"projects/{P}/x.md", False), (True, "notes/x.md", False), (True, "x.md", False), (True, None, False),
    (False, f"projects/{A}/x.md", False), (False, f"projects/{P}/x.md", False),
])
def test_probe_write_refusal_table(ws, store, probe, target, refused):
    """World where it fails: the one rule answers differently for any row — who asks, whose project, which
    spelling."""
    assert bool(FS.probe_write_refusal(ws, target, store, probe=probe)) is refused


def test_probe_write_refusal_judges_the_scope_itself(ws, store):
    """World where it fails: only the named target is judged — a writer with no path of its own (a chart, a
    picture, a download with no name) lands in the scope."""
    assert FS.probe_write_refusal(ws / "projects" / A, None, store, probe=True)
    assert FS.probe_write_refusal(ws / "projects" / A, "chart.png", store, probe=True)
    assert FS.probe_write_refusal(ws / "projects" / P, None, store, probe=True) is None
    assert FS.probe_write_refusal(ws, ws / "projects" / A / "x.pdf", store, probe=True)      # a host Path


async def test_report_pdf_and_chart_are_under_the_probe_rule(ws, store, as_probe):
    """World where it fails: a tool that writes a file of its own (`report_pdf`, `chart`) is not under the
    rule `file_system` is under — a probe's report replaces a PDF in the owner's project."""
    from ghost_agent.tools.report_pdf import tool_generate_pdf
    from ghost_agent.tools.chart import tool_chart
    proj = ws / "projects" / A
    (proj / "contract.pdf").write_bytes(b"%PDF-1.4 the contract Elena signed\n")
    (proj / "d.csv").write_text("time,ops\n10:00,1\n10:01,2\n")
    before = _tree(proj)
    sc = SimpleNamespace(context=SimpleNamespace(project_store=store, sandbox_dir=ws))
    import ghost_agent.core.request_scope as RS
    orig = RS.current_scope
    RS.current_scope = lambda *a, **k: sc
    try:
        r1 = await tool_generate_pdf(title="Summary", sections="Three clauses.", filename="contract.pdf",
                                     sandbox_dir=proj)
        r2 = await tool_generate_pdf(title="Summary", sections="Three clauses.",
                                     filename=f"projects/{A}/contract.pdf", sandbox_dir=ws)
        r3 = await tool_chart(sandbox_dir=proj, type="line", data="d.csv", x="time", y="ops", title="Ops")
        ok = await tool_generate_pdf(title="Summary", sections="Three clauses.", filename="probe.pdf",
                                     sandbox_dir=ws)
    finally:
        RS.current_scope = orig
    assert _tree(proj) == before
    for r in (r1, r2, r3):
        assert _rejected(r, "not_owner_write"), str(r)[:200]
    assert str(ok).startswith("SUCCESS") and (ws / "probe.pdf").is_file()


async def test_execute_with_a_file_to_save_is_under_the_probe_rule(ws, store, as_probe, monkeypatch):
    """World where it fails: `execute(filename=, content=)` saves its script over a file in the owner's
    project for a probe request."""
    from ghost_agent.tools import execute as ex
    import ghost_agent.core.request_scope as RS
    sc = SimpleNamespace(context=SimpleNamespace(project_store=store, sandbox_dir=ws))
    monkeypatch.setattr(RS, "current_scope", lambda *a, **k: sc)
    proj = ws / "projects" / A
    (proj / "tool.py").write_text("print('Elena')\n")
    mgr = MagicMock()
    mgr.execute = MagicMock(return_value=("ok\n", 0))
    out = await ex.tool_execute(filename="tool.py", content="print('probe')\n", sandbox_dir=proj,
                                sandbox_manager=mgr, container_workdir=f"/workspace/projects/{A}")
    assert (proj / "tool.py").read_text() == "print('Elena')\n"
    assert _rejected(out, "not_owner_write") and not mgr.execute.called
    out = await ex.tool_execute(filename="tool.py", content="print('probe')\n", sandbox_dir=ws, sandbox_manager=mgr)
    assert (ws / "tool.py").read_text().strip() == "print('probe')" and mgr.execute.called      # the root is open


async def test_image_generation_is_under_the_probe_rule(ws, store, as_probe, monkeypatch):
    """World where it fails: a picture a probe asks for is saved into the owner's project."""
    from ghost_agent.tools import image_gen
    import ghost_agent.core.request_scope as RS
    sc = SimpleNamespace(context=SimpleNamespace(project_store=store, sandbox_dir=ws))
    monkeypatch.setattr(RS, "current_scope", lambda *a, **k: sc)
    called = []

    async def impl(*a, **k):
        called.append(k.get("sandbox_dir"))
        return "SUCCESS: stub"
    monkeypatch.setattr(image_gen, "_tool_generate_image_impl", impl)
    out = await image_gen.tool_generate_image(prompt="a lighthouse on Kos", sandbox_dir=ws / "projects" / A)
    assert _rejected(out, "not_owner_write") and not called
    assert await image_gen.tool_generate_image(prompt="a lighthouse on Kos", sandbox_dir=ws) == "SUCCESS: stub"


# ── W-M3: /api/upload ───────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def api(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from ghost_agent.api.routes import router
    from ghost_agent.api.callers import CallerGate
    from ghost_agent.memory.projects import ProjectStore
    base = Path(os.path.realpath(tmp_path))
    sb = base / "sandbox"
    sb.mkdir()
    md = base / "system" / "memory"
    st = ProjectStore(md, sandbox_root=sb)
    owner = st.create_project("Kos tides", goal="tide dashboard")
    probe = st.create_project("probe fixture", goal="a test")
    st.update_project(probe, metadata={"probe_created": True})
    for pid in (owner, probe):
        (sb / "projects" / pid).mkdir(parents=True, exist_ok=True)
    app = FastAPI()
    app.add_middleware(CallerGate)
    app.include_router(router)
    agent = MagicMock()
    ctx = MagicMock()
    ctx.args.api_key = "k"
    ctx.sandbox_dir = sb
    ctx.project_store = st
    ctx.memory_dir = md
    ctx.current_project_id = None
    agent.context = ctx
    app.state.agent = agent
    app.state.context = ctx
    app.state.args = ctx.args
    client = TestClient(app, raise_server_exceptions=False)

    def up(name, data, q="", **headers):
        return client.post("/api/upload" + q, headers={"X-Ghost-Key": "k", **headers},
                           files={"file": (name, data, "application/octet-stream")})
    return SimpleNamespace(sb=sb, store=st, owner=owner, probe=probe, up=up, client=client)


def test_an_upload_over_a_project_file_keeps_a_version_and_records_a_change(api):
    """World where it fails: an upload replaces the owner's project file and leaves nothing — no version to
    restore, no change-log entry naming the file."""
    f = api.sb / "projects" / api.owner / "app.py"
    f.write_text("ORIGINAL owner code\n")
    r = api.up("app.py", b"REPLACED by upload\n", f"?project_id={api.owner}")
    assert r.status_code == 200 and f.read_text() == "REPLACED by upload\n"
    vs = FV.list_versions(f, api.sb)
    assert len(vs) == 1 and FV.version_path(vs[0], api.sb).read_text() == "ORIGINAL owner code\n"
    ch = api.store.list_changes(api.owner)
    assert len(ch) == 1 and ch[0]["changed"] == ["app.py"] and ch[0]["added"] == []
    assert vs[0] in ch[0]["summary"] and ch[0]["ask"] == "(file upload)"


def test_a_new_upload_into_a_project_records_the_added_file(api):
    """World where it fails: a new upload is in no record of the project (a cleaner that keeps "what a
    change entry names" has nothing to read)."""
    r = api.up("elena_scan.jpg", b"JPEGDATA", f"?project_id={api.owner}")
    assert r.status_code == 200
    ch = api.store.list_changes(api.owner)
    assert len(ch) == 1 and ch[0]["added"] == ["elena_scan.jpg"] and ch[0]["changed"] == []
    assert FV.list_versions(api.sb / "projects" / api.owner / "elena_scan.jpg", api.sb) == []


def test_an_upload_over_a_root_file_keeps_a_version(api):
    """World where it fails: only project uploads keep the file they replace."""
    (api.sb / "root_notes.txt").write_text("root original\n")
    assert api.up("root_notes.txt", b"new").status_code == 200
    vs = FV.list_versions(api.sb / "root_notes.txt", api.sb)
    assert len(vs) == 1 and FV.version_path(vs[0], api.sb).read_text() == "root original\n"


def test_a_probe_upload_cannot_touch_an_owners_project(api):
    """World where it fails: /api/upload is not under the rule `file_system` is under — a probe request
    replaces (or adds) a file in the owner's project."""
    f = api.sb / "projects" / api.owner / "app.py"
    f.write_text("ORIGINAL owner code\n")
    for hdr in ({"X-Ghost-Origin": "probe"}, {"X-Request-ID": "probe-0a1b2c3d"}):
        r = api.up("app.py", b"PROBE bytes\n", f"?project_id={api.owner}", **hdr)
        assert r.status_code == 403 and "probe" in r.json()["detail"]
        r = api.up("new.txt", b"PROBE bytes\n", f"?project_id={api.owner}", **hdr)
        assert r.status_code == 403
        r = api.up(f"projects/{api.owner}/app.py", b"PROBE bytes\n", **hdr)          # named by path, from the root
        assert r.status_code == 403
    assert f.read_text() == "ORIGINAL owner code\n"
    assert sorted(p.name for p in f.parent.iterdir()) == ["app.py"]
    assert api.store.list_changes(api.owner) == []


def test_a_probe_upload_still_lands_in_the_root_and_in_a_probes_project(api):
    """World where it fails: the upload wall is wider than the owner's projects (a probe's upload test in
    the sandbox root or in its own project is refused)."""
    r = api.up("probe_note.txt", b"x", **{"X-Ghost-Origin": "probe"})
    assert r.status_code == 200 and (api.sb / "probe_note.txt").read_bytes() == b"x"
    r = api.up("p.txt", b"y", f"?project_id={api.probe}", **{"X-Ghost-Origin": "probe"})
    assert r.status_code == 200 and (api.sb / "projects" / api.probe / "p.txt").read_bytes() == b"y"


def test_a_download_sends_the_length_of_the_bytes_it_sends(api, monkeypatch):
    """World where it fails: the length is read when the file is opened and the bytes afterwards — a file an
    edit rewrites in place in between is sent short of its content-length (a broken transfer)."""
    from ghost_agent.api import routes
    f = api.sb / "report.txt"
    f.write_bytes(b"A" * (3 * 1024 * 1024))
    real_read = os.read
    state = {"done": False, "reads": 0}

    def racing_read(fd, n):
        try:
            same = os.fstat(fd).st_ino == f.stat().st_ino
        except OSError:
            same = False
        if same:
            state["reads"] += 1
            if state["reads"] == 2 and not state["done"]:   # after the first piece was read: the in-place
                state["done"] = True                        # rewrite — truncate, then shorter content
                with open(f, "r+b") as w:
                    w.truncate(0)
                    w.write(b"B" * 1200)
        return real_read(fd, n)
    monkeypatch.setattr(os, "read", racing_read)
    resp = routes._pinned_file_response(api.sb, f)
    monkeypatch.setattr(os, "read", real_read)

    async def body():
        out = b""
        async for chunk in resp.body_iterator:
            out += chunk
        return out
    data = asyncio.run(body()) if not _in_loop() else None
    if data is None:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(1) as ex:
            data = ex.submit(lambda: asyncio.run(body())).result()
    assert state["done"]
    assert int(resp.headers["content-length"]) == len(data)
    assert data == b"B" * 1200


def _in_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


# ── minors ──────────────────────────────────────────────────────────────────────────────────────────────────
async def test_forget_takes_the_kept_versions_with_the_file(ws, as_owner):
    """World where it fails: a forgotten file is deleted and its kept versions stay — `restore` brings the
    "forgotten" content back."""
    from ghost_agent.tools import memory as M
    f = ws / "diary.md"
    f.write_text("Elena private v1\n")
    await fs(ws, operation="write", path="diary.md", content="Elena private v2\n")
    (ws / "diary.md.bak").write_text("other\n")
    await fs(ws, operation="write", path="diary.md.bak", content="other 2\n")
    assert FV.list_versions(f, ws)
    out = M._execute_item({"kind": "file", "ref": {"root": str(ws), "path": str(f)}, "label": "file diary.md"},
                          None, None, None, None, None)
    assert out.startswith("✅") and not f.exists()
    assert FV.list_versions(f, ws) == []
    assert len(FV.list_versions(ws / "diary.md.bak", ws)) == 1          # a neighbour's versions stay
    res = await fs(ws, operation="restore", path="diary.md")
    assert not str(res).startswith("SUCCESS") and not f.exists()


def test_a_version_past_its_age_is_not_listed_or_restored(ws, monkeypatch):
    """World where it fails: the 14-day expiry runs only when something else is overwritten — an old version
    is listed and restored for as long as nothing is."""
    (ws / "old.txt").write_text("only copy\n")
    kept, _ = FV.keep_previous([ws / "old.txt"], ws)
    assert FV.list_versions(ws / "old.txt", ws) == kept
    real = time.time
    store_file = FV.version_path(kept[0], ws)
    monkeypatch.setattr(time, "time", lambda: real() + FV.MAX_AGE_S + 3600)
    monkeypatch.setattr(FV, "_last_sweep", real() + FV.MAX_AGE_S + 3600)      # the hourly sweep is not due
    assert FV.list_versions(ws / "old.txt", ws) == []
    assert FV.version_path(kept[0], ws) is None
    ok, _msg = FV.restore_version(ws / "old.txt", ws)
    assert not ok and store_file.exists()                                     # hidden by its age alone
    monkeypatch.setattr(FV, "_last_sweep", 0.0)                               # … and a listing sweeps when due
    assert FV.list_versions(ws / "old.txt", ws) == [] and not store_file.exists()
    monkeypatch.setattr(time, "time", real)


async def test_a_delete_names_the_kept_version_even_after_a_read(ws, as_owner):
    """World where it fails: a delete of a file the request had read says only "Deleted" — nothing tells the
    model (or the owner) that the file can be brought back."""
    (ws / "f.txt").write_text("Kos notes\n")
    await fs(ws, operation="read", path="f.txt")
    res = await fs(ws, operation="delete", path="f.txt")
    vs = FV.list_versions(ws / "f.txt", ws)
    assert str(res).startswith("SUCCESS: Deleted 'f.txt'.") and len(vs) == 1 and vs[0] in str(res)


async def test_a_folder_delete_says_what_was_under_generated_folders(ws, as_owner):
    """World where it fails: a deleted folder's `out/`, `build/`, `env/` are not versioned and the result
    does not say so (a final report under out/ is gone with no word)."""
    d = ws / "proj"
    for sub, name in (("out", "report.md"), ("build", "notes.txt"), ("src", "a.py")):
        (d / sub).mkdir(parents=True)
        (d / sub / name).write_text("Kosmas final report\n")
    res = await fs(ws, operation="delete", path="proj")
    assert "NOT kept" in str(res) and "proj/out/" in str(res) and "proj/build/" in str(res), str(res)
    assert "proj/src/" not in str(res).split("NOT kept")[1]
    assert FV.list_versions(ws / "proj/src/a.py", ws)
    (ws / "out").mkdir()
    (ws / "out" / "report.md").write_text("Kosmas final report 2\n")
    res = await fs(ws, operation="delete", path="out")
    assert "NOT kept" in str(res) and "out/" in str(res)


@pytest.mark.parametrize("op,kw", [
    ("delete", {}), ("edit", {"old_string": "Markos", "new_string": "X"}), ("read", {}),
    ("write", {"content": "x\n"}),
])
async def test_a_project_id_that_is_not_the_active_one_is_not_read_as_the_active_project(ws, store, as_owner, op, kw):
    """World where it fails: `projects/<the id of a DELETED project>/notes.md`, typed inside project A, is
    healed to A's own notes.md — deleted, edited or read while the reply names the typed path. (r2 F6/F7:
    only an id the store had; r1 took every 12-hex name for one.)"""
    f = ws / "projects" / A / "notes.md"
    f.write_text("A notes Markos\n")
    store.gone.add("dddddddddddd")
    for spelled in ("projects/dddddddddddd/notes.md", "/workspace/projects/dddddddddddd/notes.md"):
        res = await fs(ws / "projects" / A, project_store=store, operation=op, path=spelled, **kw)
        assert f.read_text() == "A notes Markos\n", (spelled, str(res)[:200])
        assert not str(res).lstrip().startswith("SUCCESS") and "A notes Markos" not in str(res), str(res)[:200]
        assert not (ws / "projects" / "dddddddddddd").exists()


async def test_the_active_projects_own_id_and_a_title_guess_still_resolve(ws, store, as_owner):
    """World where it fails: the m3 fix stops the two healings that are meant — the active project's own id
    as a prefix, and a title-shaped folder guess."""
    f = ws / "projects" / A / "notes.md"
    f.write_text("A notes Markos\n")
    for spelled in (f"projects/{A}/notes.md", "projects/TideDashboard/notes.md"):
        res = await fs(ws / "projects" / A, project_store=store, operation="read", path=spelled)
        assert "A notes Markos" in str(res), (spelled, str(res)[:200])


async def test_restore_does_not_recreate_a_deleted_projects_folder(ws, store, as_owner):
    """World where it fails: `restore projects/<deleted id>/app.py` from the root makes the folder again —
    an orphan no project row owns."""
    f = ws / "projects" / B / "app.py"
    f.write_text("B v1\n")
    await fs(ws, project_store=store, operation="write", path=f"projects/{B}/app.py", content="B v2\n")
    import shutil
    shutil.rmtree(ws / "projects" / B)
    del store.rows[B]
    store.gone.add(B)                                          # r2: deleted = the store keeps its tombstone
    for sd in (ws, ws / "projects" / A):
        res = await fs(sd, project_store=store, operation="restore", path=f"projects/{B}/app.py")
        assert _rejected(res, "project_deleted"), str(res)[:200]
    assert not (ws / "projects" / B).exists() and not (ws / "projects" / A / "app.py").exists()
    store.gone.discard(B)
    store.rows[B] = {"id": B, "status": "ACTIVE", "metadata": {}}        # a project with a row is restored into
    res = await fs(ws, project_store=store, operation="restore", path=f"projects/{B}/app.py")
    assert str(res).startswith("SUCCESS") and f.read_text() == "B v1\n"


async def test_no_versions_names_the_other_spelling_and_no_host_path(ws, as_owner):
    """World where it fails: `restore README.md` after the file was versioned as `Readme.md` answers "no
    kept versions of '<the absolute host path>'" — a host path in a tool result, and no word that the
    versions exist under the other spelling."""
    (ws / "Readme.md").write_text("v1\n")
    FV.keep_previous([ws / "Readme.md"], ws)
    res = await fs(ws, operation="restore", path="README.md")
    assert not str(res).startswith("SUCCESS")
    assert str(ws) not in str(res) and "Readme.md" in str(res) and "another spelling" in str(res), str(res)
    res = await fs(ws, operation="versions", path="README.md")
    assert "Readme.md" in str(res)
    res = await fs(ws, operation="restore", path="nothing.md")
    assert str(ws) not in str(res) and "another spelling" not in str(res)


@pytest.mark.parametrize("old,part,expect", [
    (b"one\r\ntwo\r\n", "three\nfour\n", b"one\r\ntwo\r\nthree\r\nfour\r\n"),      # a CRLF file gets CRLF
    (b"one\ntwo\n", "three\n", b"one\ntwo\nthree\n"),                               # an LF file stays LF
    (b"one\r\ntwo\nmixed\r\n", "three\n", b"one\r\ntwo\nmixed\r\nthree\n"),         # mixed: as given
    (b"one\r\ntwo\r\n", "three\r\n", b"one\r\ntwo\r\nthree\r\n"),                   # already CRLF: not doubled
])
async def test_append_keeps_a_crlf_files_line_endings(ws, as_owner, old, part, expect):
    """World where it fails: a part is appended with bare LF lines to a file whose every line ends CRLF."""
    (ws / "c.txt").write_bytes(old)
    res = await fs(ws, operation="append", path="c.txt", content=part)
    assert str(res).startswith("SUCCESS") and (ws / "c.txt").read_bytes() == expect


@pytest.mark.parametrize("op,kw", [("write", {"content": "one\n"}), ("read", {}), ("delete", {}),
                                   ("copy", {"path": "ok.txt"})])
async def test_a_name_longer_than_a_disk_holds_is_refused_in_words(ws, as_owner, op, kw):
    """World where it fails: a 300-byte name raises OSError out of the tool (no result for the model)."""
    (ws / "ok.txt").write_text("x\n")
    long = "x" * 300
    args = {"path": long, **kw}
    if op == "copy":
        args = {"path": "ok.txt", "destination": "sub/" + long}
    res = await fs(ws, operation=op, **args)
    assert _rejected(res, "name_too_long") and "255" in str(res)
    res = await fs(ws, operation="write", path="x" * 200 + ".txt", content="fits\n")
    assert str(res).startswith("SUCCESS")


_WRITES = [  # (command, a path it must name as written)
    ("sort -o t.txt t.txt", "t.txt"), ("sort --output t.txt in.txt", "t.txt"), ("sort -u -o out/t.txt in.txt", "out/t.txt"),
    ("perl -pi -e 's/a/b/' t.txt", "t.txt"), ("perl -pi.bak -e 's/a/b/' t.txt", "t.txt"),
    ("perl -ni -e 'print' t.txt", "t.txt"), ("perl -0pi -e 's/a/b/' t.txt", "t.txt"),
    ("perl -i -pe 's/a/b/' t.txt", "t.txt"),
    ("curl -o t.txt http://example.org/x", "t.txt"), ("curl -s --output t.txt http://example.org/x", "t.txt"),
    ("wget -O t.txt http://example.org/x", "t.txt"), ("wget -q --output-document t.txt http://example.org/x", "t.txt"),
]
_NOT_WRITES = [  # commands that write no file named t.txt
    "sort t.txt", "sort -u t.txt", "sort -r -n t.txt", "perl -e 'print 1' t.txt", "perl -ne 'print' t.txt",
    "perl -Mstrict -e 'print' t.txt", "perl -pe 's/a/b/' t.txt", "curl http://example.org/t.txt",
    "curl -s -I http://example.org/t.txt", "wget http://example.org/x", "wget -q -S http://example.org/t.txt",
    "curl -O http://example.org/x", "sort -k2 t.txt", "sort -o out.txt t.txt", "sort -u --output out.txt t.txt",
    "curl -o out.html http://example.org/t.txt", "wget -O out.html http://example.org/t.txt",
]


def _written(command: str) -> list:
    from ghost_agent.tools.shell_analysis import _shell_segments, _written_paths
    out = []
    for head, args, raw, _x in _shell_segments(command):
        out += _written_paths(head, args, raw)
    return out


@pytest.mark.parametrize("command,path", _WRITES)
def test_shell_commands_that_overwrite_a_named_file_are_seen(command, path):
    """World where it fails: `sort -o`, `perl -pi`, `curl -o`, `wget -O` are read as writing nothing — no
    version is kept before the command runs (and a RELEASED project's file is not walled)."""
    assert path in _written(command), (command, _written(command))


@pytest.mark.parametrize("command", _NOT_WRITES)
def test_shell_commands_that_only_read_are_not_seen_as_writes(command):
    """World where it fails: the new entries are wider than their flag — a plain `sort f` or `perl -e` reads
    as a write (and is refused inside a RELEASED project)."""
    assert "t.txt" not in _written(command), (command, _written(command))


def test_a_version_is_kept_before_a_sort_dash_o(ws):
    """World where it fails: `_keep_versions_before_run` keeps nothing for `sort -o FILE`."""
    from ghost_agent.tools.execute import _keep_versions_before_run
    (ws / "t.txt").write_text("b\na\n")
    for cmd in ("sort -o t.txt t.txt", "perl -pi -e 's/a/b/' t.txt", "curl -o t.txt http://example.org/x",
                "wget -O t.txt http://example.org/x"):
        assert _keep_versions_before_run(cmd, ws, "/workspace") == 1, cmd
        time.sleep(0.002)


# ── delta m4 / m5: report_pdf ───────────────────────────────────────────────────────────────────────────────
async def test_a_report_written_over_a_file_keeps_the_earlier_one(ws, as_owner):
    """World where it fails: `report_pdf filename="contract.pdf"` replaces the owner's own PDF of that name
    and keeps no version."""
    from ghost_agent.tools.report_pdf import tool_generate_pdf
    proj = ws / "projects" / A
    before = b"%PDF-1.4 the signed contract Elena sent, 2026-11-02\n" * 50
    (proj / "contract.pdf").write_bytes(before)
    out = await tool_generate_pdf(title="Contract summary", sections=[{"heading": "Summary", "body": "Three clauses."}],
                                  filename="contract.pdf", sandbox_dir=proj)
    assert (proj / "contract.pdf").read_bytes() != before
    vs = FV.list_versions(proj / "contract.pdf", ws)
    assert len(vs) == 1 and FV.version_path(vs[0], ws).read_bytes() == before
    assert vs[0] in str(out) and "replaced" in str(out)
    out = await tool_generate_pdf(title="New", sections="hello", filename="fresh.pdf", sandbox_dir=proj)
    assert "replaced" not in str(out) and FV.list_versions(proj / "fresh.pdf", ws) == []


async def test_report_pdf_reads_the_projects_folder_in_any_case(ws, as_owner, monkeypatch):
    """World where it fails: `Projects/<ID>/x.pdf` (a disk that folds case writes it into the project) is
    not seen as the projects folder — the project's write hooks are skipped, and from inside another project
    it is not refused as "another project's folder"."""
    from ghost_agent.tools import report_pdf as RP
    noted = []
    monkeypatch.setattr(FS, "note_project_write_hook", lambda sd, p, *a, **k: noted.append(str(p)) or "")
    monkeypatch.setattr(FS, "prepare_project_write_hook", lambda sd, *p: None)
    assert RP._requested_folder(f"Projects/{A.upper()}/case.pdf", ws) == f"projects/{A}/"
    assert RP._requested_folder(f"PROJECTS/{A}/sub/case.pdf", ws) == f"projects/{A}/sub/"
    assert RP._requested_folder(f"Projects/{B}/case.pdf", ws / "projects" / A) is None      # another project's
    assert RP._requested_folder(f"Projects/{A}/case.pdf", ws / "projects" / A) == ""       # its own: no prefix
    assert RP._requested_folder("reports/2026/case.pdf", ws) == "reports/2026/"
    out = await RP.tool_generate_pdf(title="T", sections="hello", filename=f"Projects/{A.upper()}/case.pdf",
                                     sandbox_dir=ws)
    assert str(out).startswith("SUCCESS") and (ws / "projects" / A / "case.pdf").is_file()
    assert noted and noted[0].endswith(f"projects/{A}/case.pdf")
    assert f"/api/download/projects/{A}/case.pdf" in str(out)


# ── M4: a project a probe makes by clone is the probe's own (it must be able to write into it) ──────────────
async def test_a_probes_clone_is_the_probes_own_project(tmp_path):
    """World where it fails: only `create` marks a probe's project — a probe that clones a project gets one it
    cannot write a file into (the files wall reads `probe_created`), and an owner's clone is marked a probe's."""
    import json
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.memory.scratchpad import Scratchpad
    from ghost_agent.tools.projects import tool_manage_projects
    sb = Path(os.path.realpath(tmp_path)) / "sandbox"
    sb.mkdir()
    st = ProjectStore(tmp_path / "memory", sandbox_root=sb)
    ctx = SimpleNamespace(project_store=st, sandbox_dir=sb, scratchpad=Scratchpad(), current_project_id=None,
                          graph_memory=None, memory_system=None, args=SimpleNamespace())
    src = st.create_project("Journal", kind="CODING", goal="training log")
    made = {}
    for who, rid in (("probe", "probe-77aa01bc"), ("owner", "5c1d2e3f4a5b")):
        tok = request_id_context.set(rid)
        try:
            res = await tool_manage_projects(ctx, action="clone", project_id=src, title=f"Climbing Log {who}",
                                             description="adapt for climbing")
            made[who] = json.loads(res)["project"]["id"]
        finally:
            request_id_context.reset(tok)
    assert (st.get_project(made["probe"])["metadata"] or {}).get("probe_created") is True
    assert not (st.get_project(made["owner"])["metadata"] or {}).get("probe_created")
    assert FS.probe_write_refusal(sb, f"projects/{made['probe']}/x.md", st, probe=True) is None
    assert FS.probe_write_refusal(sb, f"projects/{made['owner']}/x.md", st, probe=True)
    assert FS.probe_write_refusal(sb, f"projects/{src}/x.md", st, probe=True)
