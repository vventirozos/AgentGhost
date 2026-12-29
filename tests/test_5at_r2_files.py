"""§5AT round 2 — files slice: defects found INSIDE the round-1 fixes.

The version rule (one place: `file_versions`): after any sequence of overwrites inside one request, `restore`
brings back what the file held when that request first changed it. The write lock, the probe wall through a
nested turn, the writers the wall missed, the deleted-project rule cut back to the store's own record.

Every test names the world in which it fails. Invented data only (Elena, Markos, Kosmas, Kos, example.org).
"""
import asyncio
import os
import random
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import pytest

from ghost_agent.tools import file_system as FS
from ghost_agent.tools import file_versions as FV
from ghost_agent.tools import shell_analysis as SA
from ghost_agent.utils import logging as GL
from ghost_agent.utils.logging import request_id_context
from tests.test_5at_files import (A, B, P, _Store, _fail_writes, _rejected, api, as_owner, as_probe, fs,  # noqa: F401
                                  store, ws)

GONE, ROWONLY, HAND, STAMP = "dddddddddddd", "eeeeeeeeeeee", "cafebabe1234", "202612280930"
SECTIONS = [{"heading": "Findings", "body": "Load rose at 13:00."}]


@pytest.fixture(autouse=True)
def _own_request_context():
    """A sync test shares its context with every later sync test of the process: what it set is put back."""
    saved = [(v, v.get()) for v in (request_id_context, GL.probe_root_context, GL.request_origin_context)]
    yield
    for v, was in saved:
        v.set(was)


def _contents(path, root):
    return [FV.version_path(v, root).read_bytes() for v in FV.list_versions(path, root)]


def _request(n):
    """A new owner request (its id), as `handle_chat` sets it."""
    return request_id_context.set(f"{n:04d}c0ffee{n % 7}")


async def _report(sandbox_dir, name):
    from ghost_agent.tools.report_pdf import tool_generate_pdf
    return await tool_generate_pdf(title="Incident", sections=SECTIONS, filename=name, sandbox_dir=sandbox_dir)


# ── R2-F1: one version per file and request, kept by `file_versions` itself ─────────────────────────────────
async def test_seven_edits_in_one_request_keep_what_the_file_held_before(ws, as_owner):
    """World where it fails: every edit spends one of the five version slots — after a write and seven
    edits the owner's original is the version that was pruned, and `restore` brings back a mid-request text."""
    f = ws / "six.txt"
    f.write_text("ORIGINAL owner content 0\n")
    await fs(ws, operation="write", path="six.txt", content="v1 line\n")
    for i in range(1, 8):
        res = await fs(ws, operation="edit", path="six.txt", old_string=f"v{i} line", new_string=f"v{i + 1} line")
        assert str(res).startswith("SUCCESS"), str(res)[:200]
    assert f.read_text() == "v8 line\n"
    assert _contents(f, ws) == [b"ORIGINAL owner content 0\n"]
    res = await fs(ws, operation="restore", path="six.txt")
    assert str(res).startswith("SUCCESS") and f.read_text() == "ORIGINAL owner content 0\n"


async def _big_replace(root, name, n):
    return await fs(root, operation="replace", path=name, content=f"needle {n}\n", replace_with=f"needle {n + 1}\n")


def _shell_manager(root, name, text):
    """A sandbox whose every command naming ``name`` writes ``text`` into it (what the shell would do)."""
    def run(cmd, *a, **k):
        if name in str(cmd):
            (root / name).write_text(text)
        return "ok\n", 0
    mgr = MagicMock()
    mgr.execute = MagicMock(side_effect=run)
    return mgr


async def _sort_o(root, name, n):
    from ghost_agent.tools import execute as ex
    await ex.tool_execute(command=f"sort -o {name} {name}", sandbox_dir=root,
                          sandbox_manager=_shell_manager(root, name, f"sorted {n}\n"))


async def _execute_file(root, name, n):
    from ghost_agent.tools import execute as ex
    mgr = MagicMock()
    mgr.execute = MagicMock(return_value=("ok\n", 0))
    await ex.tool_execute(filename=name, content=f"print({n})\n", sandbox_dir=root, sandbox_manager=mgr)


KEEPERS = {
    # name -> (file, its content before the request, one overwrite of it — called twice or more per request)
    "write": ("k.txt", b"Elena before\n",
              lambda root, name, n: fs(root, operation="write", path=name, content=f"write {n}\n")),
    "edit": ("k.txt", b"edit 0\n",
             lambda root, name, n: fs(root, operation="edit", path=name, old_string=f"edit {n}",
                                      new_string=f"edit {n + 1}")),
    "replace": ("k.txt", b"rep 0\n",
                lambda root, name, n: fs(root, operation="replace", path=name, content=f"rep {n}",
                                         replace_with=f"rep {n + 1}")),
    "replace_big": ("big.txt", ("".join(f"row {i} Markos\n" for i in range(90000)) + "needle 0\n").encode(),
                          _big_replace),
    "append": ("k.txt", b"line 0\n",
               lambda root, name, n: fs(root, operation="write", path=name, content=f"line {n + 1}\n", append=True)),
    "delete_then_write": ("k.txt", b"Kosmas before\n", None),
    "report_pdf": ("contract.pdf", b"%PDF-1.4 the contract Elena signed\n" * 40,
                   lambda root, name, n: _report(root, name)),
    "execute_command": ("k.txt", b"b\na\n", _sort_o),
    "execute_filename": ("tool.sh", b"print('Markos')\n", _execute_file),
    "restore": ("k.txt", b"Kos before\n", None),
}


def test_the_keeper_table_names_every_caller_of_keep_previous():
    """World where it fails: a NEW caller of `file_versions.keep_previous` is added and no test runs it twice
    in one request. The callers are found by importing the modules that name the function."""
    import ghost_agent.tools.execute as ex
    import ghost_agent.tools.report_pdf as rp
    import ghost_agent.api.routes as routes
    callers = {
        "file_system.keep_before_replace": FS.keep_before_replace,      # write, delete, download, move, copy
        "file_system._keep_edit_version": FS._keep_edit_version,        # edit, replace
        "execute._keep_versions_before_run": ex._keep_versions_before_run,
        "report_pdf._keep_replaced": rp._keep_replaced,
        "routes._keep_before_upload": routes._keep_before_upload,
        "file_versions.restore_version": FV.restore_version,
    }
    assert all(callable(c) for c in callers.values())
    assert {"write", "edit", "replace", "replace_big", "append", "report_pdf", "execute_command",
            "execute_filename", "restore", "delete_then_write"} == set(KEEPERS)


@pytest.mark.parametrize("keeper", sorted(KEEPERS))
async def test_every_keeper_keeps_one_version_per_request_the_content_from_before(ws, as_owner, keeper):
    """World where it fails: a keeper (write, edit, replace, a big replace, append, report_pdf, a
    shell command, execute's saved script, restore, delete) adds a version on EVERY overwrite of one request —
    the content from before the request is pushed out by the request's own intermediate states."""
    name, before, step = KEEPERS[keeper]
    f = ws / name
    f.write_bytes(before)
    if keeper == "delete_then_write":
        for n in range(4):
            await fs(ws, operation="delete", path=name)
            await fs(ws, operation="write", path=name, content=f"again {n}\n")
    elif keeper == "restore":
        await fs(ws, operation="write", path=name, content="mid 1\n")
        await fs(ws, operation="restore", path=name)
        assert f.read_bytes() == before
        await fs(ws, operation="write", path=name, content="mid 2\n")
        await fs(ws, operation="restore", path=name)
    else:
        for n in range(7):
            await step(ws, name, n)
            assert f.read_bytes() != before, (keeper, n)
    # §5BB: a delete also keeps what the request had made of the file, one per request
    assert _contents(f, ws) == [before] + ([b"again 2\n"] if keeper == "delete_then_write" else []), keeper
    res = await fs(ws, operation="restore", path=name)
    assert str(res).startswith("SUCCESS") and f.read_bytes() == before


async def test_the_next_request_keeps_its_own_before(ws):
    """World where it fails: the collapse is per FILE, not per request — a second request's overwrite keeps
    nothing, and its "before" (the first request's result) cannot be restored."""
    f = ws / "n.txt"
    f.write_text("Markos 0\n")
    for r in range(1, 4):
        _request(r)
        for _ in range(3):
            await fs(ws, operation="write", path="n.txt", content=f"request {r}\n")
    assert _contents(f, ws) == [b"Markos 0\n", b"request 1\n", b"request 2\n"]


async def test_a_failed_edit_adds_no_version(ws, as_owner, monkeypatch):
    """World where it fails: an edit whose write fails (disk full) and is put back still leaves the version
    it kept — failed edits spend the file's version slots though nothing changed."""
    f = ws / "a.txt"
    f.write_text("Elena v1\n" * 300)
    left = _fail_writes(monkeypatch, 1)
    res = await fs(ws, operation="edit", path="a.txt", old_string="Elena v1\n", new_string="x\n", replace_all=True)
    assert left["n"] == 0 and "unchanged on disk" in str(res) and f.read_text() == "Elena v1\n" * 300
    assert FV.list_versions(f, ws) == []
    res = await fs(ws, operation="edit", path="a.txt", old_string="Elena v1\n", new_string="x\n", replace_all=True)
    assert str(res).startswith("SUCCESS")
    assert _contents(f, ws) == [("Elena v1\n" * 300).encode()]       # the same request's next edit keeps it


async def test_a_failed_edit_that_left_the_file_short_keeps_its_version(ws, as_owner, monkeypatch):
    """World where it fails: the take-back also runs when the put-back failed — the truncated file's only
    copy is removed."""
    f = ws / "a.txt"
    f.write_text("Elena v1\n" * 300)
    _fail_writes(monkeypatch, 2)                                    # the write AND the put-back
    res = await fs(ws, operation="edit", path="a.txt", old_string="Elena v1\n", new_string="x\n", replace_all=True)
    assert "TRUNCATED" in str(res), str(res)[:300]
    assert _contents(f, ws) == [("Elena v1\n" * 300).encode()]


def test_a_young_version_is_not_pruned_for_the_count(ws, monkeypatch):
    """World where it fails: the prune is "the newest five" whatever their age — eight requests in an hour
    and the first three "befores" are gone. With the floor every version younger than an hour stays; past
    the floor the count rule holds again."""
    f = ws / "p.txt"
    f.write_text("p 0\n")
    for r in range(1, 9):
        kept, skipped = FV.keep_previous([f], ws, scope=f"request-{r}")
        assert len(kept) == 1 and not skipped
        f.write_text(f"p {r}\n")
        time.sleep(0.002)
    assert _contents(f, ws) == [f"p {r}\n".encode() for r in range(0, 8)]
    monkeypatch.setattr(FV, "MIN_AGE_BEFORE_PRUNE_S", 0.0)          # an hour later
    FV.keep_previous([f], ws, scope="request-9")
    assert _contents(f, ws) == [f"p {r}\n".encode() for r in range(4, 9)]
    assert len(FV.list_versions(f, ws)) == FV.KEEP_PER_FILE


def test_the_per_file_byte_cap_drops_the_oldest_and_says_not_kept(ws, monkeypatch):
    """World where it fails: (a) with the floor one file's versions grow without a bound, or (b) the cap
    drops a young version and the result says nothing about it."""
    monkeypatch.setattr(FV, "MAX_BYTES_PER_FILE", 2500)
    f = ws / "c.dat"
    said = []
    for r in range(5):
        f.write_bytes(bytes([65 + r]) * 1000)
        kept, skipped = FV.keep_previous([f], ws, scope=f"request-{r}")
        assert len(kept) == 1
        said.append(skipped)
        time.sleep(0.002)
    assert said[0] == [] and said[1] == []
    for s in said[2:]:
        assert len(s) == 1 and "dropped" in s[0] and "c.dat" in s[0], said
        assert "NOT kept" in FV.versions_note(["x"], s)
    assert _contents(f, ws) == [b"D" * 1000, b"E" * 1000]           # never the newest; oldest first


def test_a_scope_with_a_window_is_one_version_per_window(ws):
    """World where it fails: a caller with no request id (the upload route) keeps a version on every call —
    or, collapsed without a window, never keeps one again."""
    f = ws / "u.csv"
    f.write_text("row 0\n")
    for i in range(1, 6):
        FV.keep_previous([f], ws, scope="upload:owner", window_s=0.25)
        f.write_text(f"row {i}\n")
        FV.note_own_write(f, ws, "upload:owner")
    assert _contents(f, ws) == [b"row 0\n"]
    time.sleep(0.3)
    kept, _ = FV.keep_previous([f], ws, scope="upload:owner", window_s=0.25)        # the window is over
    assert len(kept) == 1
    time.sleep(0.002)
    kept, _ = FV.keep_previous([f], ws, scope="upload:member:U1", window_s=0.25)    # another caller: its own
    assert len(kept) == 1
    assert _contents(f, ws) == [b"row 0\n", b"row 5\n", b"row 5\n"]


def test_no_request_and_no_scope_collapses_nothing(ws):
    """World where it fails: keeps made by internal code (no request id: "SYSTEM") are taken for one request
    for ever — after the first, nothing such code overwrites is kept again."""
    f = ws / "s.txt"
    for i in range(3):
        f.write_text(f"s {i}\n")
        kept, _ = FV.keep_previous([f], ws)
        assert len(kept) == 1
        time.sleep(0.002)
    assert _contents(f, ws) == [b"s 0\n", b"s 1\n", b"s 2\n"]


@pytest.mark.parametrize("seed", [3, 11, 28, 41, 77, 1202])
async def test_the_versions_of_every_file_follow_the_model(ws, monkeypatch, seed):
    """World where it fails: any keeper, or any order of them, that leaves the store different from the
    model — MODEL: a file has a list of versions and an OWNER of its present content (the last scope that kept
    it and wrote it); an overwrite (or delete) of a file that exists and is not empty appends its content
    unless it is that request's own; a program or an upload that writes the file makes the content somebody
    else's; a failed edit, an edit that matches nothing, appends nothing; `restore` writes the newest
    version. §5BB: a delete of a request's own content appends that content too, marked (one per kept "before"),
    and `restore` over a file that stands never takes such a one. INVARIANT checked at the end of each request: the first version a request added to a file IS that
    file's content at the request's begin, and when nobody else touched the file it is the NEWEST version —
    what `restore` brings back."""
    from ghost_agent.api import routes
    rnd = random.Random(seed)
    names = ["a.txt", "notes.md", "data.csv", "doc.pdf"]
    content = {n: None for n in names}             # the model's file content (None = no file)
    versions = {n: [] for n in names}
    deleted = {n: [] for n in names}               # §5BB: what a request had made of a file it then deleted
    slot = {n: False for n in names}               # the last of them belongs to the present "before"
    owner = {n: None for n in names}               # whose the present content is (None: nobody's we kept)
    counter = [0]
    left = _fail_writes(monkeypatch, 0)
    agent = SimpleNamespace(context=SimpleNamespace(sandbox_dir=ws))

    def fresh(n):
        counter[0] += 1
        return f"{n} Kosmas {counter[0]}\n"

    def keep(n, scope):
        if content[n] and owner[n] != scope:
            versions[n].append(content[n])
            owner[n], slot[n] = scope, False
            return True
        return False

    def check(step):
        for n in names:
            on_disk = (ws / n).read_bytes() if (ws / n).exists() else None
            assert on_disk == content[n], (seed, step, n)
            ids = FV.list_versions(ws / n, ws)
            held = [[FV.version_path(v, ws).read_bytes() for v in ids if FV.at_delete(v) is d] for d in (False, True)]
            assert held == [versions[n], deleted[n]], (seed, step, n)

    for r in range(1, 9):
        _request(r)
        rid = str(request_id_context.get())
        start = dict(content)
        added = {}
        foreign = set()                            # files another actor (an upload, a program) wrote in this request
        for _ in range(rnd.randint(3, 9)):
            n = rnd.choice(names)
            text = n != "doc.pdf"
            ops = ["write", "write", "upload", "shell", "program"] if text else ["report", "report", "upload"]
            if content[n]:
                ops += ["delete", "restore"] if versions[n] else ["delete"]
                if text:
                    ops += ["edit", "edit", "replace", "failed_edit", "missed_edit", "append"]
            op = rnd.choice(ops)
            cur = content[n]
            if op == "write":
                new = fresh(n)
                await fs(ws, operation="write", path=n, content=new)
                if keep(n, rid):
                    added.setdefault(n, cur)
                content[n] = new.encode()
            elif op in ("edit", "replace"):
                new = fresh(n)
                kw = (dict(old_string=cur.decode(), new_string=new) if op == "edit"
                      else dict(content=cur.decode(), replace_with=new))
                res = await fs(ws, operation=op, path=n, **kw)
                assert str(res).startswith("SUCCESS"), (seed, op, str(res)[:200])
                if keep(n, rid):
                    added.setdefault(n, cur)
                content[n] = new.encode()
            elif op == "append":
                new = fresh(n)
                await fs(ws, operation="write", path=n, content=new, append=True)
                if keep(n, rid):
                    added.setdefault(n, cur)
                content[n] = cur + new.encode()
            elif op == "failed_edit":
                left["n"] = 1
                res = await fs(ws, operation="edit", path=n, old_string=cur.decode(), new_string=fresh(n))
                assert left["n"] == 0 and not str(res).startswith("SUCCESS")
            elif op == "missed_edit":
                res = await fs(ws, operation="edit", path=n, old_string="no such text Markos", new_string="x")
                assert not str(res).startswith("SUCCESS")
            elif op == "delete":
                await fs(ws, operation="delete", path=n)
                if keep(n, rid):
                    added.setdefault(n, cur)
                elif cur != versions[n][-1]:
                    deleted[n][len(deleted[n]) - slot[n]:] = [cur]
                    slot[n] = True
                content[n] = None
            elif op == "restore":
                newest = versions[n][-1]
                res = await fs(ws, operation="restore", path=n)
                assert str(res).startswith("SUCCESS"), (seed, str(res)[:200])
                if keep(n, rid):
                    added.setdefault(n, cur)
                content[n] = newest
            elif op == "report":
                await _report(ws, n)
                if keep(n, rid):
                    added.setdefault(n, cur)
                content[n] = (ws / n).read_bytes()
            elif op == "upload":                                   # the route's keeper: its own scope
                routes._keep_before_upload(agent, ws / n, "owner")
                if not keep(n, "upload:owner") and owner[n] != "upload:owner":
                    owner[n] = None
                foreign.add(n)
                new = fresh(n).encode()
                (ws / n).write_bytes(new)
                FV.note_own_write(ws / n, ws, "upload:owner")
                content[n] = new
            elif op == "program":                                  # a service in the sandbox: no tool call at all
                new = fresh(n).encode()
                (ws / n).write_bytes(new)
                content[n], owner[n] = new, None
                foreign.add(n)
            elif op == "shell":                                    # `sort -o FILE FILE`, as execute keeps it
                from ghost_agent.tools import execute as ex
                new = fresh(n)
                await ex.tool_execute(command=f"sort -o {n} {n}", sandbox_dir=ws,
                                      sandbox_manager=_shell_manager(ws, n, new))
                if keep(n, rid):
                    added.setdefault(n, cur)
                content[n] = new.encode()
            check(op)
            time.sleep(0.001)
        for n, was in added.items():
            if start[n] and n not in foreign:
                assert was == start[n] == versions[n][-1], (seed, r, n)               # THE invariant


async def test_content_somebody_else_put_there_is_kept_in_the_same_request(ws):
    """World where it fails: "one version per request" is a flag on the NAME — after the request's first keep of a
    file, whatever stands there is taken for the request's own: an upload, another request's work, a service's
    data, the owner's other file renamed onto the name, or a file that changed under an edit is overwritten and
    in no version (main kept each)."""
    from ghost_agent.api import routes
    agent = SimpleNamespace(context=SimpleNamespace(sandbox_dir=ws))
    f = ws / "n.txt"
    mine, other = "1111aaaa", "2222bbbb"

    async def write(rid, text):
        tok = request_id_context.set(rid)
        try:
            assert str(await fs(ws, operation="write", path="n.txt", content=text)).startswith("SUCCESS")
        finally:
            request_id_context.reset(tok)

    async def upload():
        routes._keep_before_upload(agent, f, "owner")
        f.write_bytes(b"theirs upload\n")
        FV.note_own_write(f, ws, "upload:owner")

    async def upload_to_an_empty_name():
        await fs(ws, operation="delete", path="n.txt")
        routes._keep_before_upload(agent, f, "owner")
        f.write_bytes(b"theirs after delete\n")
        FV.note_own_write(f, ws, "upload:owner")

    async def other_request():
        await write(other, "theirs request\n")

    async def program():
        f.write_text("theirs program\n")

    async def renamed():
        (ws / "old.txt").write_text("theirs renamed\n")
        await fs(ws, operation="delete", path="n.txt")
        await fs(ws, operation="rename", path="old.txt", destination="n.txt")

    async def copied():
        (ws / "src.txt").write_text("theirs copied\n")
        await fs(ws, operation="delete", path="n.txt")
        await fs(ws, operation="copy", path="src.txt", destination="n.txt")

    for act in (upload, upload_to_an_empty_name, other_request, program, renamed, copied):
        f.write_text("before\n")
        request_id_context.set(mine + act.__name__)
        await write(mine + act.__name__, "mine 1\n")
        await act()
        theirs = f.read_bytes()
        assert theirs.startswith(b"theirs"), act.__name__
        await write(mine + act.__name__, "mine 2\n")
        assert _contents(f, ws)[-1] == theirs, act.__name__
        await write(mine + act.__name__, "mine 3\n")
        assert _contents(f, ws)[-1] == theirs, act.__name__        # and then the request's own again: nothing added
        for v in FV.list_versions(f, ws):
            FV.version_path(v, ws).unlink()
        FV._first_keep.clear()


async def test_a_file_that_changed_under_an_edit_is_kept_by_the_next_write(ws, as_owner, monkeypatch):
    """World where it fails: the refused edit's call ends by noting the file as the request's own — the other
    program's content is overwritten by the request's next write and in no version."""
    f = ws / "a.txt"
    f.write_text("Elena 0\n")
    await fs(ws, operation="write", path="a.txt", content="Elena one\n")
    real = FS._keep_edit_version

    def racing(real_path, keep_root):
        out = real(real_path, keep_root)
        f.write_text("Markos wrote this\n")
        return out
    monkeypatch.setattr(FS, "_keep_edit_version", racing)
    res = await fs(ws, operation="edit", path="a.txt", old_string="one", new_string="two")
    assert not str(res).startswith("SUCCESS")
    await fs(ws, operation="write", path="a.txt", content="Elena three\n")
    assert _contents(f, ws) == [b"Elena 0\n", b"Markos wrote this\n"]


def test_a_write_during_the_version_copy_is_not_taken_for_the_requests_own(ws, as_owner, monkeypatch):
    """World where it fails: the stamp of "what the request left" is read after the copy — a program that wrote the
    file in between is taken for the request, and its content is in no version."""
    f = ws / "a.txt"
    f.write_text("Elena 0\n")
    real = FV._copy_one

    def racing(src, dest, **k):
        out = real(src, dest, **k)
        f.write_text("Markos wrote this\n")
        return out
    monkeypatch.setattr(FV, "_copy_one", racing)
    FV.keep_previous([f], ws)
    monkeypatch.setattr(FV, "_copy_one", real)
    time.sleep(0.002)
    FV.keep_previous([f], ws)
    assert _contents(f, ws) == [b"Elena 0\n", b"Markos wrote this\n"]


async def test_a_scheduled_tasks_next_run_is_another_request(ws):
    """World where it fails: the scope is the request id alone — a scheduled task's id is `sched-<task>` on every
    run, so from the second day on its report is overwritten with nothing kept."""
    f = ws / "daily.md"
    f.write_text("day 0\n")
    request_id_context.set("sched-task_77")
    for day in range(1, 4):
        GL.pretty_log("Request", "start", special_marker="BEGIN")
        for part in range(3):
            await fs(ws, operation="write", path="daily.md", content=f"day {day} part {part}\n")
        GL.pretty_log("Request", "end", special_marker="END")
    assert _contents(f, ws) == [b"day 0\n", b"day 1 part 2\n", b"day 2 part 2\n"]


async def test_an_unread_file_appended_to_and_then_replaced_says_where_it_went(ws, as_owner):
    """World where it fails: the append kept the file, so the replace keeps nothing — and the "had not read whole"
    note names no version: the reply does not say the content can be brought back."""
    f = ws / "o.txt"
    f.write_text("owner line\n" * 50)
    await fs(ws, operation="write", path="o.txt", content="one more\n", append=True)
    res = str(await fs(ws, operation="write", path="o.txt", content="NEW\n"))
    vid = FV.list_versions(f, ws)[-1]
    assert "had not read whole" in res and vid in res, res[:400]
    assert _contents(f, ws) == [b"owner line\n" * 50]


async def test_a_restore_says_that_the_requests_own_change_was_not_kept(ws, as_owner):
    """World where it fails: `restore` in the request that made the change drops that change without a word (it said
    "the content it replaced is kept as …" when every overwrite was kept)."""
    f = ws / "r.txt"
    f.write_text("before\n")
    await fs(ws, operation="write", path="r.txt", content="mine\n")
    res = str(await fs(ws, operation="restore", path="r.txt"))
    assert f.read_text() == "before\n" and "was not kept" in res, res[:300]


def test_the_cap_never_drops_the_newest_version(ws, monkeypatch):
    """World where it fails: one version larger than the per-file cap is dropped right after it was kept — the
    overwrite then loses the content it had just saved."""
    monkeypatch.setattr(FV, "MAX_BYTES_PER_FILE", 500)
    f = ws / "big.dat"
    for r in range(3):
        f.write_bytes(bytes([65 + r]) * 1000)
        FV.keep_previous([f], ws, scope=f"request-{r}")
        assert _contents(f, ws) == [bytes([65 + r]) * 1000]
        time.sleep(0.002)


def test_fifty_uploads_of_one_name_keep_the_first_content_and_one_entry(api):
    """World where it fails: every upload keeps a version (the five slots hold uploads 45-49 and the file
    the owner had is gone) and writes its own change-log entry (fifty entries for one file)."""
    f = api.sb / "projects" / api.owner / "data.csv"
    f.write_text("the owner's rows, Elena 2026\n")
    for i in range(50):
        r = api.up("data.csv", f"row {i}\n".encode(), f"?project_id={api.owner}")
        assert r.status_code == 200
    assert f.read_text() == "row 49\n"
    assert _contents(f, api.sb) == [b"the owner's rows, Elena 2026\n"]
    ch = api.store.list_changes(api.owner)
    assert len(ch) == 1 and ch[0]["changed"] == ["data.csv"]
    assert FV.list_versions(f, api.sb)[0] in ch[0]["summary"]
    api.up("other.csv", b"x\n", f"?project_id={api.owner}")        # another file: its own entry
    assert [c["added"] + c["changed"] for c in api.store.list_changes(api.owner)] == [["other.csv"], ["data.csv"]]


def test_an_upload_after_the_window_is_a_new_change(api, monkeypatch):
    """World where it fails: the same-file rule has no window — a file uploaded again next week is never in
    the change log again."""
    from ghost_agent.api import routes
    api.up("data.csv", b"one\n", f"?project_id={api.owner}")
    monkeypatch.setattr(routes, "_UPLOAD_WINDOW_S", 0.0)
    api.up("data.csv", b"two\n", f"?project_id={api.owner}")
    assert len(api.store.list_changes(api.owner)) == 2


def test_an_upload_after_a_tools_change_of_the_file_is_its_own_entry(api):
    """World where it fails: the same-file rule looks at any newest entry — an upload right after the agent's
    own change of that file is not recorded at all."""
    api.store.add_change(api.owner, ask="tidy the rows", changed=["data.csv"], summary="Sorted the rows")
    api.up("data.csv", b"one\n", f"?project_id={api.owner}")
    assert [c["ask"] for c in api.store.list_changes(api.owner)] == ["(file upload)", "tidy the rows"]


def test_an_upload_into_an_archived_project_is_no_change_entry(api):
    """World where it fails: an upload into an ARCHIVED project writes a change entry (work recorded on a
    project that was put away). The file is still stored."""
    arch = api.store.create_project("Old thing", goal="x")
    (api.sb / "projects" / arch).mkdir(parents=True, exist_ok=True)
    api.store.update_project(arch, status="ARCHIVED")
    r = api.up("f.txt", b"new\n", f"?project_id={arch}")
    assert r.status_code == 200 and (api.sb / "projects" / arch / "f.txt").read_bytes() == b"new\n"
    assert api.store.list_changes(arch) == []


# ── R2-F2 / F3: the write lock ──────────────────────────────────────────────────────────────────────────────
async def test_a_cancelled_edit_holds_the_lock_until_its_thread_has_written(ws, as_owner, monkeypatch):
    """World where it fails: cancelling the edit releases the file's lock while its thread sits between the
    truncate and the write — the next append reads a 0-byte file and reports SUCCESS on a torn file."""
    f = ws / "c.txt"
    f.write_text("alpha\n" * 2000)
    ino = f.stat().st_ino
    gate, entered = threading.Event(), threading.Event()
    real = os.ftruncate

    def slow(fd, n):
        out = real(fd, n)
        if os.fstat(fd).st_ino == ino and not entered.is_set():
            entered.set()
            gate.wait(10)
        return out
    monkeypatch.setattr(os, "ftruncate", slow)
    t = asyncio.ensure_future(fs(ws, operation="edit", path="c.txt", old_string="alpha", new_string="BETA",
                                 replace_all=True))
    while not entered.is_set():
        await asyncio.sleep(0.01)
    t.cancel()
    await asyncio.sleep(0.15)
    assert not t.done() and f.stat().st_size == 0                    # the thread is mid-write: still the holder
    assert FS._path_locks, "the lock was released under a writing thread"
    app = asyncio.ensure_future(fs(ws, operation="write", path="c.txt", content="tail part\n", append=True))
    await asyncio.sleep(0.15)
    assert not app.done()                                            # the append waits its turn
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await t
    assert str(await app).startswith("SUCCESS")
    assert f.read_text() == "BETA\n" * 2000 + "tail part\n"
    assert not FS._path_locks


def test_the_lock_key_asks_the_disk_about_case(ws, monkeypatch):
    """World where it fails: the key is the real path as typed — on a disk that folds case `a.txt` and
    `A.TXT` are one file under two locks. (Asked of the disk: on a case-sensitive disk they stay two.)"""
    (ws / "a.txt").write_text("x\n")
    try:
        folds = os.path.samefile(ws / "a.txt", ws / "A.TXT")
    except OSError:
        folds = False
    FS._disk_folds.clear()
    assert FS._disk_folds_case(str(ws / "a.txt")) is folds
    same = FS._PathWriteLock(ws, "a.txt").key == FS._PathWriteLock(ws, "A.TXT").key
    assert same is folds
    for answer in (True, False):                                   # both kinds of disk, whatever this one is
        monkeypatch.setattr(FS, "_disk_folds_case", lambda p, _a=answer: _a)
        k1, k2 = FS._path_lock_key(str(ws / "Notes.md")), FS._path_lock_key(str(ws / "NOTES.MD"))
        assert (k1 == k2) is answer
        assert FS._path_lock_key(str(ws / "notes.md")) != FS._path_lock_key(str(ws / "other.md"))


async def test_a_name_with_no_letters_asks_the_folder_above(ws):
    """World where it fails: the probe looks only at the file's own name — `2026` has no case to swap, so a
    folding disk is read as case-sensitive."""
    (ws / "Reports").mkdir()
    (ws / "Reports" / "2026").write_text("x\n")
    try:
        folds = os.path.samefile(ws / "Reports", ws / "rEPORTS")
    except OSError:
        folds = False
    FS._disk_folds.clear()
    assert FS._disk_folds_case(str(ws / "Reports" / "2026")) is folds


def test_a_disk_that_does_not_fold_case_is_read_as_one(ws, monkeypatch):
    """World where it fails: "the other case is not there" is read as a folding disk — on a case-sensitive disk
    (Linux) `a.txt` and `A.TXT` are two files under one key."""
    (ws / "a.txt").write_text("x\n")
    names = {"a.txt"} | set(ws.parts)
    real = os.lstat

    def exact(p, *a, **k):
        if os.path.basename(str(p)) not in names:
            raise FileNotFoundError(2, "no such file", str(p))
        return real(p, *a, **k)
    FS._disk_folds.clear()
    monkeypatch.setattr(os, "lstat", exact)
    try:
        assert FS._disk_folds_case(str(ws / "a.txt")) is False
    finally:
        FS._disk_folds.clear()


async def test_a_task_the_holder_started_does_not_wait_the_full_give_up(ws, as_owner, monkeypatch):
    """World where it fails: a task started inside the locked operation (a gather) waits the whole 30 s for a
    lock its own parent holds and cannot release. It gives up after the short wait, with a warning; a task
    that is NOT the holder's child still waits its turn."""
    monkeypatch.setattr(FS, "_PATH_LOCK_CHILD_WAIT_S", 0.2)
    (ws / "a.txt").write_text("x\n")
    logged = []
    monkeypatch.setattr(FS, "pretty_log", lambda *a, **k: logged.append((a, k)))
    holding, release = asyncio.Event(), asyncio.Event()
    child_took = []

    async def holder():
        async with FS._PathWriteLock(ws, "a.txt"):
            t0 = time.monotonic()
            await asyncio.gather(fs(ws, operation="write", path="a.txt", content="child\n", append=True))
            child_took.append(time.monotonic() - t0)
            holding.set()
            await release.wait()
    task = asyncio.ensure_future(holder())
    await asyncio.wait_for(holding.wait(), 10)
    assert child_took[0] < 5 and (ws / "a.txt").read_text() == "x\nchild\n"
    assert any("going on without the lock" in str(a) and k.get("level") == "WARNING" for a, k in logged)
    other = asyncio.ensure_future(fs(ws, operation="write", path="a.txt", content="other\n", append=True))
    await asyncio.sleep(0.6)
    assert not other.done()                                          # no child of the holder: the full wait
    release.set()
    await task
    assert str(await other).startswith("SUCCESS") and not FS._path_locks


# ── R2-F11: the stamp is checked next to the truncate ───────────────────────────────────────────────────────
async def test_a_write_that_lands_during_the_version_keep_is_not_overwritten(ws, as_owner, monkeypatch):
    """World where it fails: the stamp is checked once, before the original is read and the version copied —
    a program that writes the file during that copy loses its write to the edit."""
    f = ws / "a.txt"
    f.write_text("Elena one\n")
    real = FS._keep_edit_version

    def racing(real_path, keep_root):
        out = real(real_path, keep_root)
        with open(f, "r+b") as w:                                   # the same size: only the stamp tells
            w.write(b"Markos 1!\n")
        os.utime(f, ns=(time.time_ns(), time.time_ns() + 5_000_000))
        return out
    monkeypatch.setattr(FS, "_keep_edit_version", racing)
    res = await fs(ws, operation="edit", path="a.txt", old_string="one", new_string="two")
    assert f.read_bytes() == b"Markos 1!\n", str(res)[:200]
    assert not str(res).startswith("SUCCESS")
    assert FV.list_versions(f, ws) == []                            # nothing written: nothing added


# ── R2-F4: a turn a probe starts is under the wall ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("nested_id", ["sub-leaf-t1-a1", "sub-ptask-77", "job-12ab", "sched-77", "3f9a1c2e"])
async def test_a_turn_started_under_a_probe_turn_writes_nothing_of_the_owners(ws, store, nested_id):
    """World where it fails: the wall reads the request id's prefix — the leaf or task turn a probe starts
    (`handle_chat` again, id `sub-leaf-…`) is "background" and its write into the owner's project succeeds."""
    f = ws / "projects" / A / "app.txt"
    f.write_text("OWNER\n")
    request_id_context.set("probe-5a7f11e5")
    handle = GL.enter_probe_turn("probe-5a7f11e5")                  # what handle_chat does for the probe turn

    async def nested():
        request_id_context.set(nested_id)                           # …and for the turn it starts
        GL.request_origin_context.set("sim")
        inner = GL.enter_probe_turn(nested_id)
        try:
            return (await fs(ws / "projects" / A, project_store=store, operation="write", path="app.txt",
                             content="written by the nested turn\n"),
                    await fs(ws / "projects" / P, project_store=store, operation="write", path="mine.txt",
                             content="ok\n"),
                    GL.request_kind())
        finally:
            GL.leave_probe_turn(inner)
    try:
        res, own, kind = await asyncio.ensure_future(nested())
    finally:
        GL.leave_probe_turn(handle)
    assert _rejected(res, "not_owner_write") and f.read_text() == "OWNER\n"
    assert str(own).startswith("SUCCESS")                           # the probe's own project stays open
    assert kind != "probe" or nested_id.startswith("probe-")        # the kind itself is still the id's


async def test_a_context_left_over_from_a_finished_probe_turn_is_not_a_probe(ws, store):
    """World where it fails: the probe root is a plain inherited flag — a timer or loop first started inside
    a probe's context stays "probe" for good, and the owner's own scheduled task is refused its writes."""
    f = ws / "projects" / A / "app.txt"
    f.write_text("OWNER\n")
    request_id_context.set("probe-0b1d2c3e")
    handle = GL.enter_probe_turn("probe-0b1d2c3e")
    started = asyncio.Event()
    go = asyncio.Event()

    async def later():                                              # started under the probe, runs after it
        started.set()
        await go.wait()
        request_id_context.set("sched-77")
        return GL.under_live_probe(), await fs(ws / "projects" / A, project_store=store, operation="write",
                                               path="app.txt", content="the owner's scheduled task\n")
    t = asyncio.ensure_future(later())
    await started.wait()
    assert GL.under_live_probe()
    GL.leave_probe_turn(handle)
    assert not GL.under_live_probe() and not GL._live_probe_turns
    request_id_context.set("6f0d2c9a41b7")
    go.set()
    live, res = await t
    assert live is False and str(res).startswith("SUCCESS") and "scheduled" in f.read_text()


def test_a_turn_a_probe_started_keeps_the_probe_live_until_it_ends(ws):
    """World where it fails: the probe's reply is sent while a turn it started still runs — from then on that turn
    is an ordinary background turn and writes into the owner's project."""
    root = GL.enter_probe_turn("probe-77aa77aa")
    nested = GL.enter_probe_turn("sub-leaf-t3-a1")
    GL.probe_root_context.set("probe-77aa77aa")                      # the nested task's own copy of the context
    GL.leave_probe_turn(root)
    GL.probe_root_context.set("probe-77aa77aa")
    assert GL.under_live_probe()
    GL.leave_probe_turn(nested)
    GL.probe_root_context.set("probe-77aa77aa")
    assert not GL.under_live_probe() and not GL._live_probe_turns


@pytest.mark.parametrize("under_probe", [True, False])
async def test_a_job_started_under_a_probe_never_wakes_the_model(tmp_path, monkeypatch, under_probe):
    """World where it fails: a job a `sub-leaf-…` turn of a probe started is recorded under that id alone — hours
    later it wakes as a background turn that may write into the owner's project. An owner's nested turn's job
    still wakes."""
    import ghost_agent.main as M
    from ghost_agent.sandbox import jobs as SJ
    from tests.test_4ns_tasks_and_jobs import _row, _sup_raw
    jid = "job-1a2b3c4d" if under_probe else "job-5a6b7c8d"
    sup = _sup_raw(tmp_path, _row(jid, "done", exit_code=0, reported_at=None, woken_at=None))
    handle = GL.enter_probe_turn("probe-5a7f11e5") if under_probe else None
    request_id_context.set("sub-leaf-t1-a1")
    sup._record_launch(jid, SJ._current_request_id(), "pytest -q")
    GL.leave_probe_turn(handle)
    entry = sup.pending_wakes()[0]
    assert entry["started_by"] == "sub-leaf-t1-a1"
    woken = []

    async def chat(*a, **k):
        woken.append(a)
        return "ok", None, None
    monkeypatch.setattr(M, "_handle_chat_foreground", chat)
    M._RESUMED_JOBS.discard(jid)
    ctx = MagicMock()
    ctx.llm_client.foreground_requests = 0
    ctx.llm_client.foreground_tasks = 0
    monkeypatch.setattr("ghost_agent.tools.tasks.should_defer_scheduled_task", lambda *a, **k: False)
    await M._resume_after_job(ctx, entry)
    assert bool(woken) is (not under_probe)
    M._RESUMED_JOBS.discard(jid)


def test_a_turn_under_a_probe_schedules_nothing():
    """World where it fails: a turn a probe started under a plain id adds a scheduled task, which fires for ever as
    an ordinary one after the probe is gone. The owner's own turn still may."""
    from ghost_agent.tools import tasks as TT
    sched = SimpleNamespace(get_jobs=lambda: [])
    request_id_context.set("3f9a1c2e")
    assert TT._schedule_refusal("create", sched, "tides", "0 9 * * *", None) is None
    handle = GL.enter_probe_turn("probe-5a7f11e5")
    try:
        res = TT._schedule_refusal("create", sched, "tides", "0 9 * * *", None)
    finally:
        GL.leave_probe_turn(handle)
    assert _rejected(res, "who_may_act") and "probe" in str(res)


async def test_an_owner_turn_is_never_under_a_probe(ws, store, as_owner):
    """World where it fails: `enter_probe_turn` registers every turn (an owner turn becomes a probe root and
    its own sub-agents are walled out of the owner's project)."""
    assert GL.enter_probe_turn("6f0d2c9a41b7") is None and not GL.under_live_probe()
    request_id_context.set("sub-leaf-t9-a1")
    res = await fs(ws / "projects" / A, project_store=store, operation="write", path="x.txt", content="ok\n")
    assert str(res).startswith("SUCCESS")


async def test_handle_chat_makes_a_probe_turn_the_probe_root_and_ends_it(tmp_path):
    """World where it fails: `handle_chat` does not register the probe turn (nothing it starts is walled) —
    or never ends it (every later use of that context stays a probe)."""
    from ghost_agent.core.agent import GhostAgent, GhostContext
    context = MagicMock(spec=GhostContext)
    context.llm_client = MagicMock()
    context.llm_client.vision_clients = None
    context.sandbox_dir = str(tmp_path)
    context.args = MagicMock()
    context.args.shell = "bash"
    context.args.max_context = 8000
    context.args.temperature = 0.5
    context.args.smart_memory = 0.0
    context.args.model = "qwen3.6"
    context.args.perfect_it = False
    context.profile_memory = MagicMock()
    context.profile_memory.get_context_string.return_value = ""
    context.memory_system = None
    context.scratchpad = MagicMock()
    context.scratchpad.list_all.return_value = ""
    agent = GhostAgent(context)
    seen = {}

    async def reply(payload, **kwargs):
        seen.setdefault(str(request_id_context.get()), []).append(GL.under_live_probe())
        return {"choices": [{"message": {"content": "Done.", "tool_calls": []}}]}
    context.llm_client.chat_completion = AsyncMock(side_effect=reply)

    class Bg:
        def add_task(self, *a, **k):
            pass
    body = {"messages": [{"role": "user", "content": "say done"}]}
    with patch("ghost_agent.core.agent.pretty_log"), \
            patch("ghost_agent.core.agent.get_active_tool_definitions", return_value=[]):
        await agent.handle_chat(dict(body), Bg(), request_id="probe-7e57ab1e")
        assert not GL.under_live_probe() and "probe-7e57ab1e" not in GL._live_probe_turns
        await agent.handle_chat(dict(body), Bg(), request_id="7e57ab1e")
    assert seen.get("probe-7e57ab1e") and all(seen["probe-7e57ab1e"])
    assert seen.get("7e57ab1e") and not any(seen["7e57ab1e"])


async def test_the_projects_tool_reads_a_nested_probe_turn_as_a_probe_and_the_scope_does_not(tmp_path):
    """World where it fails: (a) a project made by a turn a probe started is not the probe's own (not marked,
    so the files wall then refuses the probe its own project), or (b) the nested turn's request scope changes
    (it is built as before: unattended)."""
    from ghost_agent.tools import projects as TP
    from ghost_agent.core.agent import GhostAgent
    from ghost_agent.core.request_scope import ORIGIN_UNATTENDED
    request_id_context.set("probe-5a7f11e5")
    handle = GL.enter_probe_turn("probe-5a7f11e5")
    try:
        request_id_context.set("sub-ptask-77")
        GL.request_origin_context.set("internal")
        assert TP._probe_turn_now() is True and TP._probe_turn_now(nested=False) is False
        store = MagicMock()
        TP._mark_probe_project(store, "cccccccccccc")
        store.update_project.assert_called_once_with("cccccccccccc", metadata={"probe_created": True})
        sc = GhostAgent._build_request_scope(SimpleNamespace(context=None), {"messages": []}, "sub-ptask-77",
                                             "internal")
        assert sc.origin == ORIGIN_UNATTENDED
    finally:
        GL.leave_probe_turn(handle)
    assert TP._probe_turn_now() is False


# ── R2-F5: the writers the wall had missed ──────────────────────────────────────────────────────────────────
async def test_probe_model_save_to_is_under_the_probe_rule(ws, store, as_probe):
    """World where it fails: a probe's `probe_model save_to=results/r.md` writes the transcript into the
    owner's project (a new file: no other wall looks at it)."""
    from ghost_agent.tools.probe_model import tool_probe_model
    llm = MagicMock()
    llm.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": "hi"}}]})
    ctx = SimpleNamespace(sandbox_dir=ws, project_store=store, current_project_id=A, llm_client=llm)
    out = await tool_probe_model(ctx, prompts=["Say hi to Elena"], save_to="results/r.md")
    assert _rejected(out, "not_owner_write"), str(out)[:300]
    assert not (ws / "projects" / A / "results").exists() and not llm.chat_completion.called


async def test_probe_model_save_to_is_still_open_to_the_owner(ws, store, as_owner):
    """World where it fails: the new wall refuses the owner's own transcript."""
    from ghost_agent.tools.probe_model import tool_probe_model
    ctx = SimpleNamespace(sandbox_dir=ws, project_store=store, current_project_id=A, llm_client=None)
    out = await tool_probe_model(ctx, prompts=["Say hi to Elena"], save_to="results/r.md")
    assert getattr(out, "reason_code", "") == "no_llm", str(out)[:300]      # past the wall, to the next check


async def test_a_probes_screenshot_is_under_the_probe_rule(ws, store, as_probe, monkeypatch):
    """World where it fails: a probe's `browser screenshot out_path=shot.png` puts a picture into the owner's
    project."""
    from ghost_agent.tools import browser as BR
    import ghost_agent.core.request_scope as RS
    sc = SimpleNamespace(context=SimpleNamespace(project_store=store, sandbox_dir=ws))
    monkeypatch.setattr(RS, "current_scope", lambda *a, **k: sc)
    monkeypatch.setattr(BR, "_sandbox_down_recently", lambda: False)
    mgr = MagicMock()
    out = await BR.tool_browser(operation="screenshot", url="https://example.org/", out_path="shot.png",
                                sandbox_dir=ws / "projects" / A, sandbox_manager=mgr)
    assert _rejected(out) and "probe" in str(out) and "nothing was changed" in str(out), str(out)[:300]
    assert not (ws / "projects" / A / "shot.png").exists() and not mgr.execute.called


async def test_a_probe_does_not_delete_from_the_quarantine(ws, store, as_probe, monkeypatch):
    """World where it fails: a probe's `quarantine_delete` removes a file the owner quarantined."""
    from ghost_agent.tools import quarantine as Q
    called = []

    async def fake(fid, **k):
        called.append(fid)
        return "Deleted"
    monkeypatch.setattr(Q, "quarantine_delete", fake)
    out = await fs(ws, project_store=store, operation="quarantine_delete", quarantine_id="ab" * 32)
    assert _rejected(out, "not_owner_write") and not called, str(out)[:300]


async def test_the_owner_still_deletes_from_the_quarantine(ws, store, as_owner, monkeypatch):
    """World where it fails: the quarantine wall refuses the owner."""
    from ghost_agent.tools import quarantine as Q
    called = []

    async def fake(fid, **k):
        called.append(fid)
        return "Deleted"
    monkeypatch.setattr(Q, "quarantine_delete", fake)
    out = await fs(ws, project_store=store, operation="quarantine_delete", quarantine_id="ab" * 32)
    assert called and str(out) == "Deleted"


# ── R2-F6 / F7: a folder that is not there is a project only if the store says so ───────────────────────────
def _projects_world(ws, store):
    (ws / "projects" / A / "notes.md").write_text("A notes Markos\n")
    (ws / "projects" / HAND).mkdir()                                 # made by hand: 12 hex, no row
    (ws / "projects" / HAND / "old.txt").write_text("hand made\n")
    store.rows[ROWONLY] = {"id": ROWONLY, "status": "ACTIVE", "metadata": {}}      # a row, no folder yet
    store.gone.add(GONE)                                             # deleted: the store keeps its tombstone


def _new_files(ws):
    known = {f"projects/{A}/notes.md", f"projects/{HAND}/old.txt"}
    return sorted(str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file()
                  and str(p.relative_to(ws)) not in known)


PROJECT_PATHS = [
    # scope, with a store, path typed, where the file lands (None = refused: nothing is written)
    ("root", True, f"projects/{HAND}/new.txt", f"projects/{HAND}/new.txt"),      # a folder that EXISTS: usable
    (A, True, f"projects/{HAND}/new.txt", f"projects/{HAND}/new.txt"),
    ("root", True, f"projects/{ROWONLY}/first.txt", f"projects/{ROWONLY}/first.txt"),   # a row: a project
    (A, True, f"projects/{ROWONLY}/first.txt", f"projects/{ROWONLY}/first.txt"),
    ("root", True, f"projects/{GONE}/x.txt", None),                              # deleted: no orphan folder
    (A, True, f"projects/{GONE}/x.txt", None),
    (A, True, f"/workspace/projects/{GONE.upper()}/x.txt", None),
    (A, False, f"projects/{GONE}/x.txt", f"projects/{A}/x.txt"),                 # no store to ask: as main
    (A, True, f"projects/{STAMP}/report.md", f"projects/{A}/report.md"),         # never an id: as main (healed)
    ("root", True, f"projects/{STAMP}/report.md", f"projects/{STAMP}/report.md"),    # …a plain folder
    ("root", False, f"projects/{STAMP}/report.md", f"projects/{STAMP}/report.md"),
    (A, True, "projects/kos-tides/index.html", f"projects/{A}/index.html"),      # a title guess: healed
    (A, True, f"projects/{A.upper()}/x.txt", f"projects/{A}/x.txt"),             # its own id
]


@pytest.mark.parametrize("scope,with_store,typed,lands", PROJECT_PATHS)
async def test_where_a_write_under_projects_lands(ws, store, as_owner, scope, with_store, typed, lands):
    """World where it fails: (r1) every 12-hex name is taken for a project id — `projects/202612280930/` is
    refused, a path with no store to ask makes an orphan `projects/<gone id>/`; or (main) a deleted project's
    folder is made again. The rule: a folder that exists is usable; one that does not is a project only when
    the store has, or had, a row with that id; anything else is as before."""
    _projects_world(ws, store)
    sd = ws if scope == "root" else ws / "projects" / scope
    res = await fs(sd, project_store=store if with_store else None, operation="write", path=typed, content="x\n")
    if lands is None:
        assert _rejected(res, "project_deleted"), str(res)[:200]
        assert _new_files(ws) == [] and not (ws / "projects" / GONE).exists()
    else:
        assert str(res).startswith("SUCCESS"), str(res)[:200]
        assert _new_files(ws) == [lands]
    assert (ws / "projects" / A / "notes.md").read_text() == "A notes Markos\n"
    assert not (ws / "projects" / GONE).exists()


async def test_execute_does_not_remake_a_deleted_projects_folder(ws, store, as_owner, monkeypatch):
    """World where it fails: `execute(filename='projects/<deleted id>/run.py', content=…)` saves its script
    and makes the deleted project's folder again — the one file writer that never asked."""
    from ghost_agent.tools import execute as ex
    import ghost_agent.core.request_scope as RS
    _projects_world(ws, store)
    sc = SimpleNamespace(context=SimpleNamespace(project_store=store, sandbox_dir=ws))
    monkeypatch.setattr(RS, "current_scope", lambda *a, **k: sc)
    mgr = MagicMock()
    mgr.execute = MagicMock(return_value=("ok\n", 0))
    for sd, wd in ((ws, None), (ws / "projects" / A, f"/workspace/projects/{A}")):
        kw = {"container_workdir": wd} if wd else {}
        out = await ex.tool_execute(filename=f"projects/{GONE}/run.py", content="print('Kos')\n", sandbox_dir=sd,
                                    sandbox_manager=mgr, **kw)
        assert _rejected(out, "project_deleted"), str(out)[:200]
    assert not (ws / "projects" / GONE).exists() and not mgr.execute.called and _new_files(ws) == []
    out = await ex.tool_execute(filename=f"projects/{HAND}/run.py", content="print('Kos')\n", sandbox_dir=ws,
                                sandbox_manager=mgr)
    assert (ws / "projects" / HAND / "run.py").exists() and mgr.execute.called        # a folder that is there


async def test_a_deleted_project_of_the_real_store_is_not_written_into(tmp_path, as_owner):
    """World where it fails: the rule reads a method the real store does not have (the fake store's
    `_was_deleted`) — against `ProjectStore` nothing is ever "gone"."""
    from ghost_agent.memory.projects import ProjectStore
    sb = Path(os.path.realpath(tmp_path)) / "sandbox"
    sb.mkdir()
    st = ProjectStore(Path(os.path.realpath(tmp_path)) / "system" / "memory", sandbox_root=sb)
    keep = st.create_project("Kos tides", goal="tide dashboard")
    gone = st.create_project("Old thing", goal="x")
    for pid in (keep, gone):
        (sb / "projects" / pid).mkdir(parents=True, exist_ok=True)
    st.delete_project(gone, hard=True)
    assert not (sb / "projects" / gone).exists()
    assert FS._project_id_state(st, gone) == "gone" and FS._project_id_state(st, keep) == "live"
    assert FS._project_id_state(st, "0123456789ab") == "" and FS._project_id_state(None, gone) == ""
    for sd in (sb, sb / "projects" / keep):
        res = await fs(sd, project_store=st, operation="write", path=f"projects/{gone}/x.txt", content="x\n")
        assert _rejected(res, "project_deleted"), str(res)[:200]
    assert not (sb / "projects" / gone).exists() and not (sb / "projects" / keep / "x.txt").exists()


# ── R2-F8: `-` is the standard output ───────────────────────────────────────────────────────────────────────
def _written(command):
    return [p for head, args, raw, _ in SA._shell_segments(command) for p in SA._written_paths(head, args, raw)]


@pytest.mark.parametrize("command", [
    "wget -O - https://example.org/x.tgz | tar tz",
    "wget -qO- https://example.org/x.tgz | tar tz",
    "wget --output-document=- https://example.org/x | head",
    "wget --output-document - https://example.org/x | head",
    "curl -o - https://example.org/x",
    "curl --output - https://example.org/x | jq .",
    "curl --output=- https://example.org/x | jq .",
    "curl -sSLo - https://example.org/x | wc -c",
    "sort -o - data.txt",
    "sort --output=- data.txt",
    "curl -s https://example.org/x",
    "wget https://example.org/file.bin",
])
def test_a_dash_is_the_standard_output_never_a_file(command):
    """World where it fails: `-o -` / `-O -` is read as a write of a file named `-` — a pipe is refused by the
    RELEASED wall and a version of nothing is looked for."""
    assert _written(command) == [], (command, _written(command))
    assert not SA._released_written_ids(command, [A], f"/workspace/projects/{A}")


@pytest.mark.parametrize("command,path", [
    ("curl -o out.txt https://example.org", "out.txt"),
    ("curl --output out.txt https://example.org", "out.txt"),
    ("curl --output=out.txt https://example.org", "out.txt"),
    ("curl -sSLo out.txt https://example.org", "out.txt"),
    ("wget -O out.bin https://example.org", "out.bin"),
    ("wget --output-document=out.bin https://example.org", "out.bin"),
    ("sort -o sorted.txt data.txt", "sorted.txt"),
    ("sort --output=sorted.txt data.txt", "sorted.txt"),
    ("sort data.txt -o data.txt", "data.txt"),
    ("curl -o ./-/x.txt https://example.org", "./-/x.txt"),
    ("curl -o -x.txt https://example.org", "-x.txt"),
])
def test_a_named_output_file_is_still_a_write(command, path):
    """World where it fails: the `-` rule (or the new `--flag=VALUE` reading) loses a real output file."""
    assert _written(command) == [path], (command, _written(command))


# ── R2-F10: the download's snapshot read is off the event loop ──────────────────────────────────────────────
def test_the_download_snapshot_is_read_in_a_thread(api, monkeypatch):
    """World where it fails: `_stable_read` (up to 16 MB, re-read with `time.sleep` while the file moves) runs
    on the event loop — every other request waits for it."""
    from ghost_agent.api import routes
    (api.sb / "report.txt").write_bytes(b"Elena " * 1000)
    where = []
    real = routes._stable_read

    def spy(fd, *a, **k):
        try:
            asyncio.get_running_loop()
            where.append("loop")
        except RuntimeError:
            where.append("thread")
        return real(fd, *a, **k)
    monkeypatch.setattr(routes, "_stable_read", spy)
    r = api.client.get("/api/download/report.txt", headers={"X-Ghost-Key": "k"})
    assert r.status_code == 200 and r.content == b"Elena " * 1000
    assert where == ["thread"]


# ── R2-F12: only `Projects/<an existing project id>/` is folded ─────────────────────────────────────────────
@pytest.mark.parametrize("scope,typed,expect", [
    ("root", f"Projects/{A.upper()}/x.pdf", f"projects/{A}/"),
    ("root", f"PROJECTS/{A}/sub/x.pdf", f"projects/{A}/sub/"),
    (A, f"PROJECTS/{A}/sub/x.pdf", "sub/"),
    (A, f"Projects/{B}/x.pdf", None),                                # another project's folder: refused
    ("root", "Projects/2026/q3.pdf", "Projects/2026/"),              # the owner's own folder: as typed
    (A, "Projects/2026/q3.pdf", "Projects/2026/"),
    ("root", f"Projects/{GONE}/x.pdf", f"Projects/{GONE}/"),         # no such project folder: as typed
    ("root", f"projects/{A}/x.pdf", f"projects/{A}/"),
    (A, "reports/x.pdf", "reports/"),
])
def test_report_pdf_folds_only_an_existing_projects_folder(ws, scope, typed, expect):
    """World where it fails: every leading `Projects/` is rewritten to `projects/` — `Projects/2026/q3.pdf`,
    a folder of the owner's own, is renamed in the reply and (inside a project) refused as another project's."""
    from ghost_agent.tools import report_pdf as RP
    sd = ws if scope == "root" else ws / "projects" / scope
    assert RP._requested_folder(typed, sd) == expect


# ── the item the reader did not reach: a probe's `create` with an owner's title ─────────────────────────────
async def test_a_probes_create_with_an_owners_title_leaves_the_owners_project_alone(tmp_path):
    """World where it fails: the duplicate-title branch of `create` REUSES the owner's project for a probe —
    the probe's constraints and retry counters are written into the owner's row and the probe's conversation
    is focused on it."""
    import json
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as TP
    base = Path(os.path.realpath(tmp_path))
    sb = base / "sandbox"
    sb.mkdir()
    st = ProjectStore(base / "system" / "memory", sandbox_root=sb)
    owner = st.create_project("Kos tides", goal="tide dashboard")
    before = json.dumps(st.get_project(owner), sort_keys=True, default=str)
    ctx = SimpleNamespace(project_store=st, sandbox_dir=sb, current_project_id=None,
                          last_user_content="create a project called Kos tides", args=SimpleNamespace())
    request_id_context.set("probe-5a7f11e5")
    out = await TP.tool_manage_projects(ctx, action="create", title="Kos tides", goal="probe goal",
                                        constraints=["never use red"])
    assert json.dumps(st.get_project(owner), sort_keys=True, default=str) == before
    assert ctx.current_project_id != owner and owner not in str(out)
    mine = [p for p in st.list_projects() if p["id"] != owner]
    assert len(mine) == 1 and (mine[0].get("metadata") or {}).get("probe_created") is True
    out = await TP.tool_manage_projects(ctx, action="create", title="Kos tides", goal="probe goal")
    assert len(st.list_projects()) == 2 and mine[0]["id"] in str(out)        # a probe reuses a PROBE's project
    request_id_context.set("6f0d2c9a41b7")                                   # the owner's duplicate: as before
    ctx2 = SimpleNamespace(project_store=st, sandbox_dir=sb, current_project_id=None,
                           last_user_content="create a project called Kos tides", args=SimpleNamespace())
    out = await TP.tool_manage_projects(ctx2, action="create", title="Kos tides", goal="again")
    assert len(st.list_projects()) == 2 and "reused_existing_project" in str(out)
