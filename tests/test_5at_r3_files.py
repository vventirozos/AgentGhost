"""§5AT round 3 — files slice: defects found INSIDE the round-2 fixes.

A tool call notes as the request's own only the files a keep named during that call; the owner's `create` never
lands on a probe's project; a cancelled write is waited for, but not for ever.

Every test names the world in which it fails. Invented data only (Elena, Markos, Kosmas, Kos, example.org).
"""
import asyncio
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import pytest

from ghost_agent.tools import file_system as FS
from ghost_agent.tools import file_versions as FV
from ghost_agent.utils.logging import request_id_context
from tests.test_5at_files import as_owner, fs, store, ws  # noqa: F401
from tests.test_5at_r2_files import _contents, _own_request_context  # noqa: F401


async def _run(root, effect, command="python3 build.py"):
    """`execute` of a command whose text names no file; ``effect`` is what happens on disk while it runs."""
    from ghost_agent.tools import execute as ex

    def run(cmd, *a, **k):
        if "build.py" in str(cmd):
            effect()
        return "ok\n", 0
    mgr = MagicMock()
    mgr.execute = MagicMock(side_effect=run)
    await ex.tool_execute(command=command, sandbox_dir=root, sandbox_manager=mgr)


def _named_version(reply, root):
    """The content of the version the reply says was kept."""
    vid = str(reply).split("[previous version kept: ", 1)[1].split(" ", 1)[0]
    return FV.version_path(vid, root).read_bytes()


def _renamed_onto(ws):
    (ws / "owner_new.csv").write_text("OWNER EXPORT\n")
    os.replace(ws / "owner_new.csv", ws / "data.csv")


def _saved_by_a_service(ws):
    (ws / "data.csv").write_text("OWNER EXPORT\n")


@pytest.mark.parametrize("effect", [_renamed_onto, _saved_by_a_service])
async def test_content_a_command_did_not_name_is_kept_before_the_next_write(ws, as_owner, effect):
    """World where it fails: when a command ends, every file the request wrote EARLIER is noted as its own as
    it now stands — the owner's export a script renamed onto it, or a service saved to it, is overwritten with
    no version, and the reply names the older version as the one kept."""
    f = ws / "data.csv"
    f.write_text("before\n")
    await fs(ws, operation="write", path="data.csv", content="draft 1\n")
    await _run(ws, lambda: effect(ws))
    assert f.read_text() == "OWNER EXPORT\n"
    res = await fs(ws, operation="write", path="data.csv", content="draft 2\n")
    assert f.read_text() == "draft 2\n"
    assert _contents(f, ws) == [b"before\n", b"OWNER EXPORT\n"]
    assert _named_version(res, ws) == b"OWNER EXPORT\n"


@pytest.mark.parametrize("gone", ["delete", "move"])
async def test_a_file_another_request_made_at_a_removed_name_is_kept(ws, as_owner, gone):
    """World where it fails: a file the request removed counts as "still as it left it" (no stamp == no
    stamp), so what another request creates at that name while a command runs is taken for its own."""
    f = ws / "report.md"
    f.write_text("before\n")
    await fs(ws, operation="write", path="report.md", content="draft 1\n")
    if gone == "delete":
        await fs(ws, operation="delete", path="report.md")
    else:
        await fs(ws, operation="move", path="report.md", destination="old.md")
    assert not f.exists()
    await _run(ws, lambda: f.write_text("MARKOS REPORT\n"))
    await fs(ws, operation="write", path="report.md", content="draft 2\n")
    assert b"MARKOS REPORT\n" in _contents(f, ws)


async def test_a_command_that_names_its_file_still_costs_one_version(ws, as_owner):
    """World where it fails: nothing a command leaves is ever noted — each `sort -o` of one request spends a
    version, and five of them push out the owner's original."""
    from ghost_agent.tools import execute as ex
    f = ws / "names.txt"
    f.write_text("Kosmas\nElena\n")
    n = iter(range(100))
    mgr = MagicMock()

    def run(cmd, *a, **k):
        if "names.txt" in str(cmd):
            f.write_text(f"sorted {next(n)}\n")
        return "ok\n", 0
    mgr.execute = MagicMock(side_effect=run)
    for _ in range(7):
        await ex.tool_execute(command="sort -o names.txt names.txt", sandbox_dir=ws, sandbox_manager=mgr)
    assert _contents(f, ws) == [b"Kosmas\nElena\n"]


async def test_a_call_notes_nothing_for_another_request(ws, as_owner):
    """World where it fails: a call that ends notes every file named meanwhile, whoever named it — what a
    service saved over the OTHER request's file becomes that request's own, and its next write drops it."""
    f = ws / "data.csv"
    f.write_text("before\n")

    async def other(content):
        request_id_context.set("0002c0ffee2")
        await fs(ws, operation="write", path="data.csv", content=content)
    request_id_context.set("0001c0ffee1")
    with FV.own_writes():                                  # request 1's command is running …
        await asyncio.create_task(other("draft 1\n"))
        _saved_by_a_service(ws)
    await asyncio.create_task(other("draft 2\n"))
    assert _contents(f, ws) == [b"before\n", b"OWNER EXPORT\n"]


async def test_the_owners_create_never_lands_on_a_probes_project(tmp_path):
    """World where it fails: the newest project of the title is reused whoever made it — after a probe's
    `create`, the owner's own `create` is focused on the test project and their work goes there."""
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as TP
    base = Path(os.path.realpath(tmp_path))
    sb = base / "sandbox"
    sb.mkdir()
    st = ProjectStore(base / "system" / "memory", sandbox_root=sb)
    ctx = SimpleNamespace(project_store=st, sandbox_dir=sb, current_project_id=None,
                          last_user_content="create a project called Kos tides", args=SimpleNamespace())

    async def create(rid):
        request_id_context.set(rid)
        ctx.current_project_id = None
        out = str(await TP.tool_manage_projects(ctx, action="create", title="Kos tides", goal="tide dashboard"))
        return ctx.current_project_id, out

    probes, _ = await create("probe-5a7f11e5")
    owners, _ = await create("0001c0ffee1")            # only a probe's project has the title: the owner gets one
    assert owners and owners != probes
    assert not (st.get_project(owners).get("metadata") or {}).get("probe_created")
    again, _ = await create("probe-5a7f11e6")
    assert again == probes
    back, out = await create("0002c0ffee2")
    assert back == owners and owners in out and probes not in out
    assert len(st.list_projects()) == 2


async def test_a_cancelled_write_on_a_dead_disk_lets_the_turn_go(monkeypatch, caplog):
    """World where it fails: the wait for a cancelled write has no end and swallows every cancel — with a disk
    that does not answer, `/stop` does nothing and the turn holds its place until a restart."""
    monkeypatch.setattr(FS, "CANCELLED_WRITE_WAIT_S", 0.4)
    gate, entered = threading.Event(), threading.Event()

    def hung():
        entered.set()
        gate.wait(20)
        raise OSError("late")
    try:
        t = asyncio.ensure_future(FS._thread_to_the_end(hung))
        while not entered.is_set():
            await asyncio.sleep(0.01)
        t0 = time.monotonic()
        t.cancel()
        await asyncio.sleep(0.1)
        t.cancel()                                       # a second `/stop` does not cut the wait short
        await asyncio.sleep(0.1)
        assert not t.done()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(t), 5)
        assert 0.35 <= time.monotonic() - t0 < 4
        assert "still running" in caplog.text
    finally:
        gate.set()
