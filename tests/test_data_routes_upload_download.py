"""Upload and download: one name rule for both routes, a project id that is checked before
anything is made for it, and a member download judged on the file that would be served.

The real handlers, a temp sandbox, invented files.
"""
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from ghost_agent.api import routes as R
from ghost_agent.memory.projects import ProjectStore


class _Req:
    def __init__(self, headers=None, query=None):
        self.headers = headers or {}
        self.query_params = query or {}
        self.app = MagicMock()


class _Upload:
    def __init__(self, data: bytes, filename):
        self._data, self._pos, self.filename = data, 0, filename

    async def read(self, size=-1):
        chunk = self._data[self._pos:self._pos + size] if size and size > 0 else self._data[self._pos:]
        self._pos += len(chunk)
        return chunk


def _tree(root: Path) -> list:
    return sorted(str(p.relative_to(root)) + ("@" if p.is_symlink() else "/" if p.is_dir() else "")
                  for p in root.rglob("*"))


@pytest.fixture
def world(tmp_path):
    sandbox = (tmp_path / "sandbox").resolve()
    sandbox.mkdir()
    (sandbox / "keep.txt").write_text("the owner's file")
    store = ProjectStore(tmp_path / "mem", sandbox_root=sandbox)
    pid = store.create_project(title="Harbour survey", kind="GENERAL", goal="charts")
    agent = MagicMock()
    agent.context.sandbox_dir = sandbox
    agent.context.project_store = store
    agent.context.current_project_id = None
    agent.context.args.api_key = "table-test-key"
    return agent, sandbox, pid


async def _up(agent, name, data=b"NEW", query=None, headers=None):
    with patch.object(R, "get_agent", return_value=agent):
        try:
            return 200, await R.upload_file(_Req(headers, query), file=_Upload(data, name))
        except HTTPException as exc:
            return exc.status_code, exc.detail


async def _down(agent, name, query=None, headers=None):
    """(status, body bytes or detail) — the body is read, so what is SERVED is what is compared."""
    with patch.object(R, "get_agent", return_value=agent):
        try:
            resp = await R.download_file(_Req(headers, query), name)
        except HTTPException as exc:
            return exc.status_code, exc.detail
    chunks = [chunk async for chunk in resp.body_iterator]
    return 200, b"".join(chunks)


#: names neither route may act on
_BAD_NAMES = ["a\x00b.txt", "keep.txt\x00.png", "a\nb.txt", "a\rb", "tab\there", "\x1b[2Jx", "del\x7f",
              "nel\x85x", "lone\ud800", ".", "./", "a/..", "../keep.txt", "/etc/hosts", "", "sub/.", "sub/./x", "keep.txt/"]


# ── (a) one name rule, both routes ───────────────────────────────────────────

@pytest.mark.parametrize("name", _BAD_NAMES, ids=[repr(n) for n in _BAD_NAMES])
@pytest.mark.parametrize("query", [None, {"on_conflict": "rename"}], ids=["replace", "rename"])
async def test_upload_refuses_a_bad_name_with_400_and_writes_nothing(world, name, query):
    agent, sandbox, _pid = world
    before = _tree(sandbox)
    status, _ = await _up(agent, name, query=query)
    assert status == 400, (name, query, status)
    assert _tree(sandbox) == before


@pytest.mark.parametrize("name", _BAD_NAMES, ids=[repr(n) for n in _BAD_NAMES])
@pytest.mark.parametrize("headers", [None, {"X-Ghost-Requester": "member"}], ids=["owner", "member"])
async def test_download_refuses_a_bad_name_with_404(world, name, headers):
    agent, _sandbox, _pid = world
    agent._member_files = lambda: {name}
    status, _ = await _down(agent, name, headers=headers)
    assert status == 404, (name, headers, status)


def test_a_nul_in_the_name_is_not_a_500_through_the_real_app(world):
    """Through multipart parsing and the path converter, where the raw bytes arrive."""
    agent, sandbox, _pid = world
    from ghost_agent.api.app import create_app
    app = create_app()
    app.state.agent = agent
    client = TestClient(app, raise_server_exceptions=False)
    key = {"X-Ghost-Key": "table-test-key"}
    for filename, query in ((b"a\x00b.txt", ""), (b".", "?on_conflict=rename")):
        body = (b'--B\r\nContent-Disposition: form-data; name="file"; filename="' + filename
                + b'"\r\n\r\nDATA\r\n--B--\r\n')
        r = client.post("/api/upload" + query, content=body,
                        headers={**key, "content-type": "multipart/form-data; boundary=B"})
        assert r.status_code == 400, (filename, r.status_code, r.text)
    assert client.get("/api/download/keep.txt%00.png", headers=key).status_code == 404
    assert client.get("/api/download/keep.txt", headers=key).content == b"the owner's file"
    assert _tree(sandbox) == ["keep.txt", "projects/", f"projects/{_pid}/"]


async def test_ordinary_names_still_work_on_both_routes(world):
    agent, sandbox, _pid = world
    for name in ("report.txt", "sub/dir/n.txt", "naïve résumé.txt", "a b (2).tar.gz"):
        assert await _up(agent, name, data=name.encode()) == (200, {"status": "success", "filename": name})
        assert await _down(agent, name) == (200, name.encode())
    assert await _up(agent, "keep.txt", query={"on_conflict": "rename"}) == (
        200, {"status": "success", "filename": "keep-2.txt"})
    assert (sandbox / "keep.txt").read_text() == "the owner's file"


async def test_keep_leaves_the_file_that_is_there(world, monkeypatch):
    """§5BE B1. Fails where a file sent again replaces the copy the agent has worked on. A name nothing holds is
    written; two at once are one file; a member's upload keeps its fresh name."""
    import asyncio
    from ghost_agent.utils import provenance
    own, foreign = [], []
    monkeypatch.setattr(provenance, "note_owner_upload", lambda root, p: own.append(p.name))
    monkeypatch.setattr(provenance, "note_outside_file", lambda p, why="": foreign.append(p.name))
    agent, sandbox, _pid = world
    keep = {"on_conflict": "keep"}
    assert await _up(agent, "keep.txt", query=keep) == (200, {"status": "success", "filename": "keep.txt", "kept": True})
    assert (sandbox / "keep.txt").read_text() == "the owner's file" and own == []
    assert await _up(agent, "new.txt", query=keep) == (200, {"status": "success", "filename": "new.txt"})
    got = await asyncio.gather(*(_up(agent, "two.txt", data=d, query=keep) for d in (b"1", b"2")))
    assert sorted(bool(r.get("kept")) for _, r in got) == [False, True]
    # §5BE B7: what the owner only forwarded is not noted as the owner's own
    assert (await _up(agent, "fwd.txt", query={**keep, "foreign": "1"}))[0] == 200
    assert own == ["new.txt", "two.txt"] and foreign == ["fwd.txt"]
    _, r = await _up(agent, "keep.txt", query=keep, headers={"X-Ghost-Requester": "member"})
    assert r["filename"].startswith("mu_") and "kept" not in r


async def test_the_place_of_an_upload_is_told(world, monkeypatch):
    """§5BE. Fails where the bot cannot learn that a file is gone, or that the conversation moved to another project
    whose file of the same name is a different one."""
    from starlette.datastructures import Headers, QueryParams
    agent, sandbox, pid = world

    async def ask(names, **h):
        req = _Req(Headers(h), QueryParams([("name", n) for n in names]))
        with patch.object(R, "get_agent", return_value=agent):
            return await R.upload_place(req)
    names = ["keep.txt", "gone.txt", "../secret.txt", "projects"]
    (sandbox.parent / "secret.txt").write_text("x")
    assert await ask(names) == {"project": "", "there": ["keep.txt"]}
    monkeypatch.setattr(R, "_session_focus_pid", lambda a, r: pid)
    assert await ask(names) == {"project": pid, "there": []}
    with pytest.raises(HTTPException) as e:
        await ask(names, **{"X-Ghost-Requester": "member"})
    assert e.value.status_code == 403


# ── (b) the project id ───────────────────────────────────────────────────────

@pytest.mark.parametrize("pid", ["../../x", "/abs", "..", "a/b", "x\x00y", "../../../esc"])
async def test_upload_refuses_an_unsafe_project_id_instead_of_storing_at_the_root(world, pid):
    agent, sandbox, _pid = world
    before = _tree(sandbox)
    status, detail = await _up(agent, "n.txt", query={"project_id": pid})
    assert status == 400 and "project_id" in str(detail), (pid, status, detail)
    assert _tree(sandbox) == before


async def test_upload_to_a_project_that_does_not_exist_is_404_and_makes_no_folder(world):
    agent, sandbox, _pid = world
    before = _tree(sandbox)
    status, _ = await _up(agent, "n.txt", query={"project_id": "abcdef012345"})
    assert status == 404
    assert _tree(sandbox) == before


async def test_upload_with_a_refused_name_makes_no_project_folder(world):
    """The scope (which creates the folder) is built only for an accepted name."""
    agent, sandbox, pid = world
    (sandbox / "projects" / pid).rmdir()
    before = _tree(sandbox)
    status, _ = await _up(agent, "", query={"project_id": pid})
    assert status == 400 and _tree(sandbox) == before
    status, _ = await _up(agent, "a\x00b", query={"project_id": pid})
    assert status == 400 and _tree(sandbox) == before


async def test_upload_to_an_existing_project_lands_in_it(world):
    agent, sandbox, pid = world
    assert await _up(agent, "n.txt", query={"project_id": pid.upper()}) == (
        200, {"status": "success", "filename": "n.txt"})
    assert (sandbox / "projects" / pid / "n.txt").read_bytes() == b"NEW"
    assert not (sandbox / "n.txt").exists()


async def test_download_refuses_an_unsafe_project_id(world):
    agent, _sandbox, _pid = world
    status, detail = await _down(agent, "keep.txt", query={"project_id": "../../x"})
    assert status == 400 and "project_id" in str(detail)


# ── (c) a member download is judged on the file that would be served ─────────

async def test_a_member_name_linked_to_an_owner_file_is_not_served(world):
    agent, sandbox, pid = world
    (sandbox / "mu_11112222_photo.png").write_bytes(b"a member's own picture")
    (sandbox / "mu_33334444_other.png").write_bytes(b"another member's picture")
    (sandbox / "projects" / pid / "plan.txt").write_text("the owner's plan")
    links = {
        "mu_aaaa0001_root.png": sandbox / "keep.txt",
        "mu_aaaa0002_rel.png": Path("keep.txt"),
        "mu_aaaa0003_project.png": sandbox / "projects" / pid / "plan.txt",
        "mu_aaaa0004_chain.png": Path("mu_aaaa0001_root.png"),
    }
    for name, target in links.items():
        os.symlink(target, sandbox / name)
    agent._member_files = lambda: set(links) | {"mu_11112222_photo.png", "mu_33334444_other.png"}
    member = {"X-Ghost-Requester": "member"}
    for name in links:
        status, body = await _down(agent, name, headers=member)
        assert status == 404, (name, status, body)
        assert b"owner" not in (body if isinstance(body, bytes) else b"")
    # the rule still serves what it is for
    assert await _down(agent, "mu_11112222_photo.png", headers=member) == (200, b"a member's own picture")
    assert await _down(agent, "mu_33334444_other.png", headers=member) == (200, b"another member's picture")
    # a member name linked to another member file serves a member file
    os.symlink("mu_33334444_other.png", sandbox / "mu_aaaa0005_tomember.png")
    agent._member_files = lambda: {"mu_aaaa0005_tomember.png", "mu_33334444_other.png"}
    assert await _down(agent, "mu_aaaa0005_tomember.png", headers=member) == (200, b"another member's picture")
    # and the owner's own file stays out of reach by its own name
    assert (await _down(agent, "keep.txt", headers=member))[0] == 404
    assert await _down(agent, "keep.txt") == (200, b"the owner's file")


@pytest.mark.parametrize("name", ["n" * 300, "d/" * 600 + "f", "n" * 300 + ".png"])
@pytest.mark.parametrize("query", [None, {"project_id": "__PID__"}])
async def test_download_of_a_name_the_filesystem_cannot_hold_is_404(world, name, query):
    agent, _sandbox, pid = world
    query = {"project_id": pid} if query else None
    assert (await _down(agent, name, query=query))[0] == 404


# ── review round 1: two dots inside a name are not a path step ───────────────

async def test_two_dots_inside_a_name_are_a_name_and_a_step_up_is_not(world):
    agent, sandbox, _pid = world
    for name in ("notes..final.txt", "v1..2/report..txt"):
        assert await _up(agent, name, data=b"x") == (200, {"status": "success", "filename": name})
        assert await _down(agent, name) == (200, b"x")
    for name in ("..", "a/../keep.txt", "a\\..\\keep.txt", "..\\keep.txt", "sub/.."):
        assert (await _down(agent, name))[0] == 404
        assert (await _up(agent, name))[0] == 400
