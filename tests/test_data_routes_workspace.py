"""Workspace save/load: what a load refuses before it touches the sandbox, how it
reads the archive, where it runs, which folders it does not own, and what a save
reports as left out.

Every test drives the real handlers on a temp sandbox with invented files.
"""
import asyncio
import bz2
import io
import json
import os
import stat
import struct
import time
import tracemalloc
import zipfile
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from ghost_agent.api import routes as R


# ── doubles ──────────────────────────────────────────────────────────────────

class _Req:
    def __init__(self, raw=b""):
        self._raw = raw
        self.headers = {}
        self.query_params = {}
        self.app = MagicMock()

    async def body(self):
        return self._raw


class _Upload:
    filename = "workspace.zip"

    def __init__(self, data: bytes):
        self._data, self._pos = data, 0

    async def read(self, size=-1):
        if size is None or size < 0:
            chunk, self._pos = self._data[self._pos:], len(self._data)
            return chunk
        chunk = self._data[self._pos:self._pos + size]
        self._pos += len(chunk)
        return chunk


def _agent(sandbox: Path, scratchpad=None):
    agent = MagicMock()
    agent.context.sandbox_dir = sandbox
    agent.context.scratchpad = scratchpad
    agent.agent_semaphore = None
    return agent


async def _load(sandbox: Path, zip_bytes: bytes, agent=None):
    """(status, body) of one load, whatever shape the route answers in."""
    with patch.object(R, "get_agent", return_value=agent or _agent(sandbox)):
        try:
            out = await R.load_workspace(_Req(), _Upload(zip_bytes))
        except HTTPException as exc:
            return exc.status_code, {"detail": exc.detail}
    if isinstance(out, dict):
        return 200, out
    return out.status_code, json.loads(out.body)


async def _save(sandbox: Path, raw=b""):
    with patch.object(R, "get_agent", return_value=_agent(sandbox)):
        resp = await R.save_workspace(_Req(raw=raw))
    assert isinstance(resp, R.FileResponse), getattr(resp, "status_code", resp)
    data = Path(resp.path).read_bytes()
    os.unlink(resp.path)
    return data, dict(resp.headers)


def _zip(members, method=zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as zf:
        for name, body in members:
            zf.writestr(name, body)
    return buf.getvalue()


def _snapshot(root: Path) -> dict:
    """Every entry under ``root``: kind, mode, link target or content."""
    out = {}
    for p in sorted(root.rglob("*")):
        st = p.lstat()
        rel = str(p.relative_to(root))
        if stat.S_ISLNK(st.st_mode):
            out[rel] = ("link", os.readlink(p))
        elif stat.S_ISDIR(st.st_mode):
            out[rel] = ("dir", stat.S_IMODE(st.st_mode))
        elif not stat.S_ISREG(st.st_mode):
            out[rel] = ("special", stat.S_IFMT(st.st_mode))
        else:
            out[rel] = ("file", stat.S_IMODE(st.st_mode), p.read_bytes(), st.st_mtime_ns)
    return out


@pytest.fixture
def sandbox(tmp_path):
    sb = (tmp_path / "sandbox").resolve()
    sb.mkdir()
    (sb / "notes.txt").write_text("the owner's notes")
    (sb / "src").mkdir()
    (sb / "src" / "main.py").write_text("print('tide tables')\n")
    (sb / "run.sh").write_text("#!/bin/sh\n")
    (sb / "run.sh").chmod(0o755)
    yield sb
    import shutil                                   # (a file whose path is too long to name stays after a load now)
    for top, dirs, _files, fd in os.fwalk(sb, topdown=True):
        for d in dirs:
            if not os.path.islink(os.path.join(top, d)):
                os.chmod(d, 0o755, dir_fd=fd)
    shutil.rmtree(sb)


# ── hand-built archives a zipper would not write ─────────────────────────────

def _patch_member(zip_bytes: bytes, name: str, *, crc_xor=0, method=None, flags=None) -> bytes:
    """Rewrite one member's CRC / method / flags in both of its headers."""
    zb = bytearray(zip_bytes)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        infos = zf.infolist()
        zi = zf.getinfo(name)
    # the central directory record of this member: the n-th "PK\x01\x02"
    pos, cd = -1, None
    start = bytes(zb).rfind(b"PK\x05\x06")
    first_cd = struct.unpack("<I", bytes(zb[start + 16:start + 20]))[0]
    pos = first_cd
    for info in infos:
        assert bytes(zb[pos:pos + 4]) == b"PK\x01\x02"
        nlen, xlen, clen = struct.unpack("<HHH", bytes(zb[pos + 28:pos + 34]))
        if info.filename == name:
            cd = pos
            break
        pos += 46 + nlen + xlen + clen
    lh = zi.header_offset
    if crc_xor:
        new = struct.pack("<I", zi.CRC ^ crc_xor)
        zb[lh + 14:lh + 18] = new
        zb[cd + 16:cd + 20] = new
    if method is not None:
        zb[lh + 8:lh + 10] = struct.pack("<H", method)
        zb[cd + 10:cd + 12] = struct.pack("<H", method)
    if flags is not None:
        zb[lh + 6:lh + 8] = struct.pack("<H", flags)
        zb[cd + 8:cd + 10] = struct.pack("<H", flags)
    return bytes(zb)


def _raw_member_zip(name: str, stream: bytes, method: int, declared: int, crc: int) -> bytes:
    """One member whose headers say what the test wants, whatever the stream holds."""
    fn = name.encode()
    lh = struct.pack("<4sHHHHHIIIHH", b"PK\x03\x04", 20, 0, method, 0, 0x21, crc,
                     len(stream), declared, len(fn), 0) + fn
    cd = struct.pack("<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", 0x031e, 20, 0, method, 0, 0x21,
                     crc, len(stream), declared, len(fn), 0, 0, 0, 0, 0o100644 << 16, 0) + fn
    body = lh + stream
    eocd = struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, 1, 1, len(cd), len(body), 0)
    return body + cd + eocd


def _deflate_bomb(megabytes: int) -> bytes:
    """Declares 1 byte, with a CRC that matches that byte; the stream holds megabytes."""
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    block = b"\0" * (1 << 20)
    stream = b"".join(co.compress(block) for _ in range(megabytes)) + co.flush()
    return _raw_member_zip("sandbox/bomb.bin", stream, 8, 1, zlib.crc32(b"\0"))


def _bzip2_bomb(megabytes: int) -> bytes:
    co = bz2.BZ2Compressor(9)
    block = b"\0" * (1 << 20)
    stream = b"".join(co.compress(block) for _ in range(megabytes)) + co.flush()
    return _raw_member_zip("sandbox/bomb.bin", stream, 12, 1, zlib.crc32(b"\0"))


_GOOD = [("session.json", '{"chat_history": [], "scratchpad": {}}'),
         ("sandbox/a.txt", "A" * 100), ("sandbox/b.txt", "B" * 5000)]


def _refused_archives():
    good = _zip(_GOOD)
    truncated = bytearray(_zip(_GOOD, zipfile.ZIP_STORED))
    with zipfile.ZipFile(io.BytesIO(bytes(truncated))) as zf:
        b_info = zf.getinfo("sandbox/b.txt")
    # the stored size no longer matches the declared one
    cd = bytes(truncated).rfind(b"PK\x01\x02")
    truncated[cd + 24:cd + 28] = struct.pack("<I", b_info.file_size + 7)
    cut = bytearray(_patch_member(good, "sandbox/b.txt"))
    with zipfile.ZipFile(io.BytesIO(good)) as zf:
        zi = zf.getinfo("sandbox/b.txt")
    data_at = zi.header_offset + 30 + len(zi.filename)
    cut[data_at + 2:data_at + zi.compress_size] = b"\xff" * (zi.compress_size - 2)
    return [
        # (label, archive, status, words the answer must carry)
        ("not a workspace archive", _zip([("docs/readme.txt", "hi")]), 400, ["session.json", "sandbox/"]),
        ("an empty zip", _zip([]), 400, ["session.json"]),
        ("not a zip", b"plain text, not an archive", 400, []),
        ("session.json is a list", _zip([("session.json", "[1, 2]"), ("sandbox/a.txt", "A")]),
         400, ["session.json", "object"]),
        ("session.json is not JSON", _zip([("session.json", "{nope"), ("sandbox/a.txt", "A")]),
         400, ["session.json"]),
        ("chat_history is a number", _zip([("session.json", '{"chat_history": 5}')]),
         400, ["chat_history"]),
        ("scratchpad is a list", _zip([("session.json", '{"scratchpad": [1]}')]),
         400, ["scratchpad"]),
        ("a wrong CRC", _patch_member(good, "sandbox/b.txt", crc_xor=1), 400, ["sandbox/b.txt"]),
        ("a wrong CRC on session.json", _patch_member(good, "session.json", crc_xor=1),
         400, ["session.json"]),
        ("an unknown compression method", _patch_member(good, "sandbox/b.txt", method=99),
         400, ["sandbox/b.txt"]),
        ("an encrypted member", _patch_member(good, "sandbox/b.txt", flags=1), 400,
         ["sandbox/b.txt", "encrypted"]),
        ("a damaged deflate stream", bytes(cut), 400, ["sandbox/b.txt"]),
        ("a stored member with a false size", bytes(truncated), 400, ["sandbox/b.txt"]),
        ("a member holding more than it declares (deflate)", _deflate_bomb(2), 400,
         ["sandbox/bomb.bin"]),
        ("a bzip2 member", _bzip2_bomb(2), 400, ["sandbox/bomb.bin"]),
    ]


_REFUSED = _refused_archives()


# ── F1: the whole archive is judged before anything is removed ───────────────

@pytest.mark.parametrize("label,archive,status,words", _REFUSED, ids=[r[0] for r in _REFUSED])
async def test_a_refused_load_leaves_the_sandbox_byte_identical(sandbox, label, archive, status, words):
    before = _snapshot(sandbox)
    got, body = await _load(sandbox, archive)
    assert _snapshot(sandbox) == before, f"{label}: the sandbox changed on a refused load"
    assert got == status, (label, got, body)
    detail = str(body.get("detail"))
    for word in words:
        assert word in detail, (label, detail)
    if words:
        assert "Nothing was changed" in detail, (label, detail)


async def test_a_good_archive_still_loads_whole(sandbox):
    got, body = await _load(sandbox, _zip(_GOOD + [("sandbox/sub/c.txt", "C")]))
    assert (got, body["status"]) == (200, "success"), body
    assert body["unrestored"] == [] and body["not_cleared"] == [] and body["restored"] == 3
    assert {k: v[2] for k, v in _snapshot(sandbox).items() if v[0] == "file"} == {
        "a.txt": b"A" * 100, "b.txt": b"B" * 5000, "sub/c.txt": b"C"}


async def test_an_archive_of_session_json_alone_is_a_saved_empty_sandbox(sandbox):
    """What a save of an empty sandbox writes: accepted, and it empties the sandbox."""
    got, body = await _load(sandbox, _zip([("session.json", '{"chat_history": [{"role": "user", "content": "hi"}]}')]))
    assert (got, body["status"]) == (200, "success")
    assert body["chat_history"] == [{"role": "user", "content": "hi"}]
    assert _snapshot(sandbox) == {}


class _BrokenScratchpad:
    def clear(self):
        pass

    def restore_state(self, data):
        raise TypeError("invented failure")


async def test_a_scratchpad_that_cannot_be_restored_is_a_partial_restore(sandbox):
    """After the wipe there is no refusing any more: the answer says partial and what is missing."""
    got, body = await _load(sandbox, _zip(_GOOD), agent=_agent(sandbox, _BrokenScratchpad()))
    assert got == 200 and body["status"] == "partial", body
    assert [u["path"] for u in body["unrestored"]] == ["session.json"]
    assert "invented failure" not in json.dumps(body)
    assert body["restored"] == 2 and (sandbox / "a.txt").read_bytes() == b"A" * 100


async def test_a_member_that_cannot_be_written_makes_the_restore_partial(sandbox):
    archive = _zip([("sandbox/a", "a file"), ("sandbox/a/b.txt", "under a file"), ("sandbox/ok.txt", "ok")])
    got, body = await _load(sandbox, archive)
    assert got == 200 and body["status"] == "partial", body
    assert [u["path"] for u in body["unrestored"]] == ["a/b.txt"]
    assert body["restored"] == 2 and (sandbox / "ok.txt").read_text() == "ok"


async def test_a_restore_that_stops_after_the_wipe_says_failed_and_what_is_back(sandbox, monkeypatch):
    """A fault nobody planned for, after the wipe: never a bare 500 and never success."""
    real = R._restore_file_member
    calls = []

    def _dies_on_the_second(path, *a, **k):
        calls.append(path)
        if len(calls) == 2:
            raise RuntimeError("invented disk fault at /private/secret/place")
        return real(path, *a, **k)

    monkeypatch.setattr(R, "_restore_file_member", _dies_on_the_second)
    archive = _zip([("sandbox/one.txt", "1"), ("sandbox/two.txt", "2"), ("sandbox/three.txt", "3")])
    got, body = await _load(sandbox, archive)
    assert got == 500 and body["status"] == "failed", body
    assert body["restored"] == 1 and body["not_attempted"] == 1
    assert "error id" in body["error"] and "secret" not in json.dumps(body)
    assert (sandbox / "one.txt").read_text() == "1" and not (sandbox / "three.txt").exists()


# ── F2: archive content is read in bounded chunks, counting real bytes ───────

@pytest.mark.parametrize("make", [_deflate_bomb, _bzip2_bomb], ids=["deflate", "bzip2"])
async def test_a_bomb_is_refused_without_being_inflated(sandbox, make):
    megabytes = 200
    archive = make(megabytes)
    assert len(archive) < 300_000
    before = _snapshot(sandbox)
    tracemalloc.start()
    try:
        got, body = await _load(sandbox, archive)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert got == 400 and "sandbox/bomb.bin" in body["detail"], body
    assert _snapshot(sandbox) == before
    assert peak < 16 * 1024 * 1024, f"peak {peak / 1e6:.0f} MB for a {megabytes} MB stream"


async def test_a_bomb_in_session_json_is_refused_without_being_inflated(sandbox):
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    stream = b"".join(co.compress(b" " * (1 << 20)) for _ in range(200)) + co.flush()
    archive = _raw_member_zip("session.json", stream, 8, 2, zlib.crc32(b"  "))
    before = _snapshot(sandbox)
    tracemalloc.start()
    try:
        got, body = await _load(sandbox, archive)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert got == 400 and "session.json" in body["detail"], body
    assert _snapshot(sandbox) == before
    assert peak < 16 * 1024 * 1024


async def test_the_total_over_the_cap_is_refused(sandbox, monkeypatch):
    """Each member within its declared size, the sum over the cap: refused, untouched. (No
    member can hold more than it declares, so the declared sum bounds the real one.)"""
    monkeypatch.setattr(R, "_MAX_LOAD_BYTES", 150_000)
    before = _snapshot(sandbox)
    ok = _zip([(f"sandbox/f{i}.bin", b"x" * 40_000) for i in range(3)])
    got, body = await _load(sandbox, ok)
    assert got == 200, body
    over = _zip([(f"sandbox/f{i}.bin", b"x" * 40_000) for i in range(4)])
    for p in sandbox.iterdir():
        p.unlink()
    before = _snapshot(sandbox)
    got, body = await _load(sandbox, over)
    assert got == 413 and _snapshot(sandbox) == before, body


async def test_no_site_of_the_load_reads_the_archive_unbounded(sandbox, monkeypatch):
    """Every whole-member read zipfile offers is made to fail: a load that still restores
    every byte goes through the bounded reader at every site (session.json, the check, the
    extraction)."""
    def _unbounded(*a, **k):
        raise AssertionError("an unbounded zipfile read was used by the load")

    big = os.urandom(700_000)                     # several chunks
    archive = _zip([("session.json", '{"chat_history": ["kept"]}'),
                    ("sandbox/big.bin", big), ("sandbox/d/small.txt", "s")])
    for name in ("read", "open", "extract", "extractall", "testzip"):
        monkeypatch.setattr(zipfile.ZipFile, name, _unbounded)
    got, body = await _load(sandbox, archive)
    assert got == 200 and body["status"] == "success" and body["chat_history"] == ["kept"], body
    assert (sandbox / "big.bin").read_bytes() == big


async def test_a_large_member_is_written_without_being_held_whole(sandbox):
    payload = b"\0" * (64 * 1024 * 1024)
    archive = _zip([("sandbox/zeros.bin", payload)])
    del payload
    tracemalloc.start()
    try:
        got, body = await _load(sandbox, archive)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert got == 200 and body["status"] == "success"
    assert (sandbox / "zeros.bin").stat().st_size == 64 * 1024 * 1024
    assert peak < 16 * 1024 * 1024, f"peak {peak / 1e6:.0f} MB for a 64 MB member"


# ── F3: off the event loop, and a bounded number of members ──────────────────

async def test_the_event_loop_keeps_ticking_during_a_load(sandbox):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for i in range(6000):
            zf.writestr(f"sandbox/d{i % 60}/f{i}.txt", b"x")
    gaps = []

    async def _ticker():
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    ticker = asyncio.create_task(_ticker())
    await asyncio.sleep(0.05)
    started = time.perf_counter()
    got, body = await _load(sandbox, buf.getvalue())
    took = time.perf_counter() - started
    await asyncio.sleep(0.05)              # a stalled ticker records its gap when it next runs
    ticker.cancel()
    assert got == 200 and body["restored"] == 6000, body
    assert max(gaps) < 0.3, f"the loop stalled {max(gaps):.2f}s during a {took:.2f}s load"
    assert took > 2 * max(gaps)


async def test_too_many_members_are_refused_before_the_wipe(sandbox, monkeypatch):
    monkeypatch.setattr(R, "_MAX_LOAD_MEMBERS", 50)
    before = _snapshot(sandbox)
    got, body = await _load(sandbox, _zip([(f"sandbox/f{i}", b"") for i in range(51)]))
    assert got == 413 and "51" in body["detail"] and _snapshot(sandbox) == before, body
    got, body = await _load(sandbox, _zip([(f"sandbox/f{i}", b"") for i in range(50)]))
    assert got == 200 and body["restored"] == 50


def test_the_member_cap_admits_a_real_dependency_tree():
    """The save comment's own case: one node_modules passes 65,535 entries."""
    assert R._MAX_LOAD_MEMBERS > 65_535


# ── F4: a load does not write into the folders it does not own ───────────────

def _kept_tree(sandbox: Path):
    released = sandbox / "projects" / "abc123abc123"
    released.mkdir(parents=True)
    (released / "deliverable.txt").write_text("ATTESTED")
    (released / "deliverable.txt").chmod(0o444)
    released.chmod(0o555)
    skill = sandbox / "acquired_skills" / "tides"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("the owner's skill")
    return released, skill


_KEPT_SPELLINGS = [
    "sandbox/projects/abc123abc123/deliverable.txt",
    "sandbox/projects/abc123abc123/planted.txt",
    "sandbox/projects/newproj/planted.txt",
    "sandbox/acquired_skills/tides/SKILL.md",
    "sandbox/acquired_skills/planted/SKILL.md",
]

#: review round 1: a member whose name is not a plain path under the sandbox refuses the
#: whole load, before the wipe. `../sandbox/projects/…` passed the kept-folder rule (its
#: first part is `..`) and was written into a released project.
_NOT_A_SANDBOX_PATH = [
    "sandbox/../sandbox/projects/abc123abc123/deliverable.txt",
    "sandbox/../sandbox/acquired_skills/planted.py",
    "sandbox/./projects/abc123abc123/planted2.txt",
    "sandbox/x/../projects/abc123abc123/planted3.txt",
    "sandbox/projects//abc123abc123/planted4.txt",
    "sandbox/x/../acquired_skills/planted2/SKILL.md",
    "sandbox/../escaped.txt", "sandbox/a/../../escaped.txt", "sandbox/./", "sandbox/a/./b.txt",
    "sandbox//abs/olute.txt", "sandbox/" + "n" * 300, "sandbox/ok/" + "n" * 256 + "/f.txt",
]


@pytest.mark.parametrize("member", _NOT_A_SANDBOX_PATH, ids=[repr(m)[:40] for m in _NOT_A_SANDBOX_PATH])
async def test_a_member_that_is_not_a_path_under_the_sandbox_refuses_the_load_unchanged(sandbox, member):
    _kept_tree(sandbox)
    before = _snapshot(sandbox)
    got, body = await _load(sandbox, _zip([("sandbox/fresh.txt", "new"), (member, "PLANTED")]))
    assert got == 400 and "Nothing was changed" in body["detail"], body
    assert _snapshot(sandbox) == before


async def test_the_spelling_that_got_past_the_kept_rule_through_the_absolute_sandbox_path(sandbox):
    """The other route into a kept folder: a member that names the sandbox by its own
    absolute path."""
    _kept_tree(sandbox)
    before = _snapshot(sandbox)
    member = "sandbox/" + str(sandbox.resolve()) + "/projects/abc123abc123/planted.txt"
    got, body = await _load(sandbox, _zip([(member, "PLANTED")]))
    assert got == 400 and _snapshot(sandbox) == before, body


async def test_members_under_the_kept_folders_are_skipped_and_counted(sandbox):
    released, skill = _kept_tree(sandbox)
    kept_before = {k: v for k, v in _snapshot(sandbox).items()
                   if k.split("/")[0] in ("projects", "acquired_skills")}
    members = [(name, "PLANTED") for name in _KEPT_SPELLINGS] + [("sandbox/fresh.txt", "new")]
    got, body = await _load(sandbox, _zip(members))
    after = _snapshot(sandbox)
    assert {k: v for k, v in after.items()
            if k.split("/")[0] in ("projects", "acquired_skills")} == kept_before
    assert got == 200 and body["skipped_members"] == len(_KEPT_SPELLINGS), body
    assert body["kept"] == ["acquired_skills", "projects"]
    # the rest of the load happened: the old files are gone, the new one is there
    assert sorted(k for k in after if k.split("/")[0] not in ("projects", "acquired_skills")) == ["fresh.txt"]
    assert stat.S_IMODE(released.stat().st_mode) == 0o555


async def test_kept_folders_are_not_a_failed_wipe(sandbox):
    _kept_tree(sandbox)
    got, body = await _load(sandbox, _zip([("sandbox/fresh.txt", "new")]))
    assert got == 200 and body["status"] == "success", body
    assert body["not_cleared"] == [] and body["unrestored"] == []
    assert body["kept"] == ["acquired_skills", "projects"] and body["skipped_members"] == 0


async def test_a_load_without_kept_folders_reports_none(sandbox):
    got, body = await _load(sandbox, _zip([("sandbox/projects/p/x.txt", "x"), ("sandbox/fresh.txt", "new")]))
    assert body["kept"] == [] and body["skipped_members"] == 1 and body["status"] == "success"
    assert not (sandbox / "projects").exists()


async def test_a_kept_folder_that_is_a_link_is_not_written_through(sandbox, tmp_path):
    host = tmp_path / "host"
    host.mkdir()
    (host / "victim.txt").write_text("HOST")
    os.symlink(host, sandbox / "projects")
    got, body = await _load(sandbox, _zip([("sandbox/projects/victim.txt", "PWN"),
                                            ("sandbox/projects/new.txt", "PWN")]))
    assert got == 200 and body["skipped_members"] == 2
    assert sorted(os.listdir(host)) == ["victim.txt"] and (host / "victim.txt").read_text() == "HOST"


async def test_a_member_naming_the_sandbox_root_does_not_restamp_it(sandbox):
    root = zipfile.ZipInfo("sandbox/./")
    root.external_attr = (0o040000 << 16) | 0x10          # a directory with mode 000
    before = _snapshot(sandbox)
    got, body = await _load(sandbox, _zip([(root, b""), ("sandbox/a.txt", "A")]))
    assert stat.S_IMODE(sandbox.stat().st_mode) & 0o700 == 0o700
    assert got == 400 and _snapshot(sandbox) == before          # round 1: refused whole, before the wipe


# ── F5: a save says what it left out ─────────────────────────────────────────

async def test_save_then_load_round_trip_names_everything_not_archived(sandbox, tmp_path):
    (sandbox / "proj" / "acquired_skills").mkdir(parents=True)
    (sandbox / "proj" / "acquired_skills" / "mine.py").write_text("the owner's work")
    (sandbox / "deep" / "er" / "acquired_skills" / "x").mkdir(parents=True)
    (sandbox / "deep" / "er" / "acquired_skills" / "x" / "y.txt").write_text("deeper")
    (sandbox / "acquired_skills" / "learned").mkdir(parents=True)
    (sandbox / "acquired_skills" / "learned" / "SKILL.md").write_text("top-level skill")
    os.symlink("notes.txt", sandbox / "link_to_notes")
    os.symlink("src", sandbox / "link_to_dir")
    (sandbox / "node" / ".bin").mkdir(parents=True)
    os.symlink("../missing.js", sandbox / "node" / ".bin" / "tool")
    os.mkfifo(sandbox / "src" / "pipe")
    regular = {k: v[2] for k, v in _snapshot(sandbox).items()
               if v[0] == "file" and not k.startswith("acquired_skills/")}
    not_archived = {"link_to_notes", "link_to_dir", "node/.bin/tool", "src/pipe"}

    archive, headers = await _save(sandbox)

    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        omitted = json.loads(zf.read("omitted.json"))
        names = zf.namelist()
    assert {o["path"] for o in omitted} == not_archived
    assert headers["x-ghost-archive-omitted"] == str(len(not_archived))
    assert all(o["reason"] for o in omitted)
    assert not any(n.startswith("sandbox/acquired_skills/") for n in names)

    fresh = (tmp_path / "fresh").resolve()
    fresh.mkdir()
    got, body = await _load(fresh, archive)
    assert got == 200 and body["status"] == "success", body
    assert {k: v[2] for k, v in _snapshot(fresh).items() if v[0] == "file"} == regular
    assert (fresh / "proj" / "acquired_skills" / "mine.py").read_text() == "the owner's work"


async def test_a_save_with_nothing_left_out_reports_nothing(sandbox):
    archive, headers = await _save(sandbox)
    assert "x-ghost-archive-omitted" not in headers
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        assert "omitted.json" not in zf.namelist()


async def test_a_save_does_not_write_a_session_the_load_refuses(sandbox):
    with patch.object(R, "get_agent", return_value=_agent(sandbox)):
        resp = await R.save_workspace(_Req(raw=b'{"chat_history": 5}'))
    assert resp.status_code == 400 and b"chat_history" in resp.body


# ── found by an independent reader ───────────────────────────────────────────

@pytest.mark.parametrize("size", [262_144, 262_165, 262_144 * 2 + 1, 262_144 * 4 + 100, 1_048_676])
@pytest.mark.parametrize("unit", [b"\0", b"ab"], ids=["zeros", "ab"])
async def test_a_saved_compressible_file_at_a_chunk_edge_loads_back(sandbox, tmp_path, size, unit):
    """The inflater can still hold output when its input is used up: a save's own archive of
    such a file was refused as cut short."""
    payload = (unit * (size // len(unit) + 1))[:size]
    (sandbox / "data.bin").write_bytes(payload)
    archive, _ = await _save(sandbox)
    fresh = (tmp_path / "fresh").resolve()
    fresh.mkdir()
    got, body = await _load(fresh, archive)
    assert got == 200 and body["status"] == "success", body
    assert (fresh / "data.bin").read_bytes() == payload


_FOLDED = ["Projects", "PROJECTS", "project\u017f", "Acquired_Skills", "acquired_s\u212aills"]


@pytest.mark.parametrize("top", _FOLDED)
async def test_a_folded_spelling_of_a_kept_folder_is_skipped_when_none_exists(sandbox, top):
    members = [(f"sandbox/{top}/one.txt", "1"), (f"sandbox/{top}/sub/two.txt", "2"),
               ("sandbox/fresh.txt", "new")]
    got, body = await _load(sandbox, _zip(members))
    assert got == 200 and body["skipped_members"] == 2 and body["restored"] == 1, body
    assert sorted(p.name for p in sandbox.iterdir()) == ["fresh.txt"]


@pytest.mark.parametrize("member", ["sandbox/" + "d/" * 64 + "f", "sandbox/" + "d/" * 4000 + "f",
                                    "sandbox/" + "/".join(["n" * 200] * 6)],
                         ids=["65-levels", "4000-deep", "1200-bytes"])
async def test_a_member_nested_past_any_real_tree_is_refused_before_the_wipe(sandbox, member):
    before = _snapshot(sandbox)
    started = time.perf_counter()
    got, body = await _load(sandbox, _zip([(member, "x"), ("sandbox/ok.txt", "ok")]))
    assert got == 400 and "Nothing was changed" in body["detail"], body
    assert _snapshot(sandbox) == before and time.perf_counter() - started < 2


async def test_a_member_at_the_depth_limit_is_restored_and_the_next_load_clears_it(sandbox):
    """The load's depth limit is the wipe's: a tree 70 deep loaded as `success` and no later
    load could clear it."""
    member = "sandbox/" + "d/" * 63 + "f"
    got, body = await _load(sandbox, _zip([(member, "deep")]))
    assert got == 200 and body["status"] == "success", body
    assert (sandbox / ("d/" * 63) / "f").read_text() == "deep"
    got, body = await _load(sandbox, _zip([("sandbox/other.txt", "o")]))
    assert got == 200 and body["status"] == "success" and body["not_cleared"] == [], body
    assert sorted(p.name for p in sandbox.iterdir()) == ["other.txt"]


@pytest.mark.parametrize("mutate", ["version", "bad-utf8-name"])
async def test_an_archive_zipfile_cannot_open_is_a_400(sandbox, mutate):
    zb = bytearray(_zip(_GOOD))
    cd = bytes(zb).find(b"PK\x01\x02")
    if mutate == "version":
        zb[cd + 6:cd + 8] = struct.pack("<H", 990)           # "version needed" nobody implements
    else:
        zb[cd + 8:cd + 10] = struct.pack("<H", 0x800)        # utf-8 flag on a name that is not
        zb[cd + 46:cd + 48] = b"\xff\xfe"
    before = _snapshot(sandbox)
    got, body = await _load(sandbox, bytes(zb))
    assert got == 400 and _snapshot(sandbox) == before, (got, body)


async def test_a_load_cancelled_twice_keeps_its_locks_until_the_thread_ends(sandbox, monkeypatch):
    import threading
    release, entered = threading.Event(), threading.Event()
    real = R._wipe_for_load

    def _slow_wipe(*a, **k):
        entered.set()
        release.wait(5)
        return real(*a, **k)

    monkeypatch.setattr(R, "_wipe_for_load", _slow_wipe)
    agent = _agent(sandbox)
    agent.agent_semaphore = asyncio.Semaphore(1)
    task = asyncio.ensure_future(_load(sandbox, _zip(_GOOD), agent=agent))
    while not entered.is_set():
        await asyncio.sleep(0.01)
    for _ in range(3):
        task.cancel()
        await asyncio.sleep(0.05)
    assert not task.done() and agent.agent_semaphore.locked(), "the turn lock was released mid-load"
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not agent.agent_semaphore.locked()
    assert (sandbox / "a.txt").read_bytes() == b"A" * 100


async def test_a_save_names_the_folders_and_entries_it_could_not_read(sandbox):
    if os.geteuid() == 0:
        pytest.skip("root reads everything")
    (sandbox / "noread").mkdir()
    (sandbox / "noread" / "hidden.txt").write_text("unseen")
    (sandbox / "nox").mkdir()
    (sandbox / "nox" / "hidden2.txt").write_text("unseen too")
    (sandbox / "noread").chmod(0o000)
    (sandbox / "nox").chmod(0o600)
    try:
        archive, headers = await _save(sandbox)
    finally:
        (sandbox / "noread").chmod(0o755)
        (sandbox / "nox").chmod(0o755)
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        names = zf.namelist()
        omitted = {o["path"] for o in json.loads(zf.read("omitted.json"))}
    assert "sandbox/noread/hidden.txt" not in names and "sandbox/nox/hidden2.txt" not in names
    assert omitted == {"noread/", "nox/hidden2.txt"}, omitted
    assert headers["x-ghost-archive-omitted"] == "2"


# ── review round 1 ───────────────────────────────────────────────────────────

async def test_two_members_this_filesystem_holds_as_one_file_are_not_called_success(sandbox):
    members = [("sandbox/Readme.txt", "first"), ("sandbox/README.TXT", "second"), ("sandbox/ok.txt", "ok")]
    got, body = await _load(sandbox, _zip(members))
    names = sorted(p.name for p in sandbox.iterdir())
    if len([n for n in names if n.lower() == "readme.txt"]) == 2:
        assert body["status"] == "success" and body["restored"] == 3          # a case-sensitive volume
    else:
        assert got == 200 and body["status"] == "partial" and body["restored"] == 2, body
        assert [u["path"] for u in body["unrestored"]] == ["README.TXT"]
        assert (sandbox / "Readme.txt").read_text() == "first", "the second member replaced the first"


async def test_more_path_steps_than_the_cap_are_refused_before_the_wipe(sandbox, monkeypatch):
    monkeypatch.setattr(R, "_MAX_LOAD_COMPONENTS", 12)
    before = _snapshot(sandbox)
    ok = [(f"sandbox/a/b/f{i}.txt", "x") for i in range(4)]                   # 12 steps
    got, body = await _load(sandbox, _zip(ok + [("sandbox/one-more.txt", "x")]))
    assert got == 413 and "Nothing was changed" in body["detail"] and _snapshot(sandbox) == before
    got, body = await _load(sandbox, _zip(ok))
    assert got == 200 and body["restored"] == 4


async def test_a_session_json_of_millions_of_values_is_refused_before_it_is_parsed(sandbox, monkeypatch):
    monkeypatch.setattr(R, "_MAX_LOAD_SESSION_VALUES", 1000)
    before = _snapshot(sandbox)
    big = json.dumps({"chat_history": [{} for _ in range(600)], "scratchpad": {}})
    got, body = await _load(sandbox, _zip([("session.json", big), ("sandbox/a.txt", "A")]))
    assert got == 400 and "Nothing was changed" in body["detail"] and _snapshot(sandbox) == before, body
    small = json.dumps({"chat_history": [{"role": "user", "content": "a, b, c " * 50}], "scratchpad": {}})
    got, body = await _load(sandbox, _zip([("session.json", small), ("sandbox/a.txt", "A")]))
    assert got == 200 and len(body["chat_history"]) == 1


async def test_a_save_of_a_scratchpad_with_a_nan_is_loaded_and_answers_clean_json(sandbox):
    """A save writes what the scratchpad holds; the stricter reader refused the load of an
    archive the agent itself had just written."""
    raw = '{"chat_history": [{"role": "user", "content": "lone \\ud800 half"}], "scratchpad": {"x": NaN, "y": [Infinity, 1.5]}}'
    got, body = await _load(sandbox, _zip([("session.json", raw), ("sandbox/a.txt", "A")]))
    assert got == 200 and body["status"] == "success", body
    json.dumps(body, allow_nan=False).encode("utf-8")                         # what the route must send
    assert body["chat_history"][0]["content"].startswith("lone ")
    body["chat_history"][0]["content"].encode("utf-8")                        # no lone half left in the text


async def test_the_answer_says_what_was_skipped_and_what_the_save_left_out(sandbox):
    _kept_tree(sandbox)
    members = [("session.json", "{}"), ("sandbox/projects/abc123abc123/x.txt", "x"), ("sandbox/a.txt", "A"),
               ("omitted.json", json.dumps([{"path": "link", "reason": "symlink"}, {"path": "p", "reason": "fifo"}]))]
    got, body = await _load(sandbox, _zip(members))
    assert got == 200 and body["skipped_members"] == 1 and body["omitted_at_save"] == 2
    assert "1 archive member(s)" in body["note"] and "2 entr(ies)" in body["note"]
    got, body = await _load(sandbox, _zip([("sandbox/a.txt", "A")]))
    assert "note" not in body and body["omitted_at_save"] == 0


async def test_a_failed_load_that_removed_nothing_does_not_say_the_workspace_was_cleared(sandbox, monkeypatch):
    before = _snapshot(sandbox)

    def boom(*a, **k):
        raise RuntimeError("the wipe could not start")
    monkeypatch.setattr(R, "_wipe_for_load", boom)
    got, body = await _load(sandbox, _zip([("sandbox/a.txt", "A")]))
    assert got == 500 and "Nothing was changed" in body["detail"] and _snapshot(sandbox) == before, body


async def test_a_save_and_an_upload_during_a_load_are_refused(sandbox):
    """Through the routes: while a load holds the sandbox, a save answered 200 with an
    archive of the half-empty tree and an upload landed in a tree being wiped."""
    agent = _agent(sandbox)
    before = _snapshot(sandbox)
    lock = R._LOAD_LOCKS.setdefault(str(sandbox), asyncio.Lock())
    await lock.acquire()
    try:
        with patch.object(R, "get_agent", return_value=agent):
            with pytest.raises(HTTPException) as saved:
                await R.save_workspace(_Req())
            up = _Upload(b"data")
            up.filename = "new.txt"
            with pytest.raises(HTTPException) as uploaded:
                await R.upload_file(_Req(), up)
        assert (saved.value.status_code, uploaded.value.status_code) == (409, 409)
        assert _snapshot(sandbox) == before
    finally:
        lock.release()
    data, _headers = await _save(sandbox)                   # free again: the save works
    assert zipfile.ZipFile(io.BytesIO(data)).namelist()


# ── review round 2: a save does not write what its own load refuses ──────────

async def test_a_save_leaves_out_and_names_what_a_load_would_refuse(sandbox):
    deep = sandbox / Path(*["d"] * 64)
    deep.mkdir(parents=True)
    (deep / "too-deep.txt").write_text("x")                     # 65 levels
    ok = sandbox / Path(*["e"] * 63)
    ok.mkdir(parents=True)
    (ok / "fits.txt").write_text("y")                           # 64 levels
    data, _headers = await _save(sandbox)
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = zf.namelist()
    assert "sandbox/" + "e/" * 63 + "fits.txt" in names
    assert not any(n.endswith("too-deep.txt") for n in names)
    omitted = json.loads(zf.read("omitted.json"))
    assert any(o["path"].endswith("too-deep.txt") and "load" in o["reason"] for o in omitted)
    got, body = await _load(sandbox, data)
    assert got == 200 and body["omitted_at_save"] >= 1, body


async def test_a_member_whose_path_this_system_cannot_hold_is_refused_before_the_wipe(sandbox):
    """1,012 bytes passed the plan, the wipe ran, the member failed with ENAMETOOLONG."""
    room = 1023 - len(os.fsencode(os.path.realpath(sandbox))) - 1
    parts, left = [], room + 5
    while left > 0:
        n = min(200, left)
        parts.append("n" * n)
        left -= n + 1
    member = "sandbox/" + "/".join(parts)
    assert len(member) - len("sandbox/") <= 1024
    before = _snapshot(sandbox)
    got, body = await _load(sandbox, _zip([(member, "x"), ("sandbox/ok.txt", "ok")]))
    assert got == 400 and "Nothing was changed" in body["detail"] and _snapshot(sandbox) == before, body


def test_the_kept_folder_rule_is_judged_where_the_bytes_would_land(sandbox):
    """The write step by itself (the plan refuses `..` before it): a member spelled around the
    sandbox and back into a kept folder is skipped, not written."""
    (sandbox / "projects" / "p1").mkdir(parents=True)
    (sandbox / "projects" / "p1" / "plan.md").write_text("the owner's plan")
    rel = f"../{sandbox.name}/projects/p1/plan.md"
    data = _zip([("sandbox/" + rel, "REPLACED"), ("sandbox/ok.txt", "ok")])
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        members = [(zi, zi.filename[len("sandbox/"):]) for zi in zf.infolist()]
    report = {"unrestored": [], "pending": len(members), "skipped_members": 0, "restored": 0}
    R._extract_for_load(sandbox, data, members, report)
    assert (sandbox / "projects" / "p1" / "plan.md").read_text() == "the owner's plan"
    assert (sandbox / "ok.txt").read_text() == "ok" and report["skipped_members"] == 1


def test_a_second_name_for_an_owners_file_is_not_a_members_file(sandbox):
    (sandbox / "mu_11112222_photo.png").write_bytes(b"the member's")
    names = {"mu_11112222_photo.png", "mu_33334444_other.png"}
    assert R._is_member_file(sandbox, sandbox / "mu_11112222_photo.png", names)
    os.link(sandbox / "notes.txt", sandbox / "mu_33334444_other.png")       # a hard link to the owner's notes
    assert not R._is_member_file(sandbox, sandbox / "mu_33334444_other.png", names)


async def test_the_save_and_the_load_agree_on_how_long_a_path_this_sandbox_holds(sandbox):
    """Round 3: the save judged a path against 1,024 bytes, the load against the room under
    the sandbox, so a save wrote a member that made its own load refuse the whole archive."""
    room = R._load_path_room(sandbox)
    assert room and 200 < room < 1024

    def path_of(n):
        parts, left = [], n
        while left > 0:
            k = min(200, left)
            parts.append("p" * k)
            left -= k + 1
        return "/".join(parts)
    fits, over = path_of(room), path_of(room + 1)
    assert len(fits) == room and len(over) == room + 1
    assert R._loadable_member(fits, room) and not R._loadable_member(over, room)
    f = sandbox / fits
    f.parent.mkdir(parents=True)
    f.write_text("kept")
    data, _h = await _save(sandbox)
    assert "sandbox/" + fits in zipfile.ZipFile(io.BytesIO(data)).namelist()
    got, body = await _load(sandbox, data)
    assert got == 200 and body["status"] == "success" and f.read_text() == "kept", body
    # one byte more is left out by the save (and named), so the archive still loads
    import shutil
    shutil.rmtree(sandbox / fits.split("/")[0])
    # step by step from an open folder: the whole path is too long to be named in one call
    fd = os.open(sandbox, os.O_RDONLY)
    try:
        steps = over.split("/")
        for step in steps[:-1]:
            os.mkdir(step, dir_fd=fd)
            nxt = os.open(step, os.O_RDONLY, dir_fd=fd)
            os.close(fd)
            fd = nxt
        out = os.open(steps[-1], os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=fd)
        os.write(out, b"too long")
        os.close(out)
    finally:
        os.close(fd)
    data, _h = await _save(sandbox)
    zf = zipfile.ZipFile(io.BytesIO(data))
    assert "sandbox/" + over not in zf.namelist()
    assert any(o["path"] == over for o in json.loads(zf.read("omitted.json")))
    got, body = await _load(sandbox, data)
    assert got == 200, body
