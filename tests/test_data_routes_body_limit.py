"""The request-body caps, driven through the real app: the larger caps reach only a POST on
the exact path of a route that takes such a body, and every method is capped.

The table is spellings × methods. For each cell the route that would serve the request is
asked of the app's own router, so the cap observed is the one in front of the handler that
really runs.
"""
import io
import os
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from starlette.routing import Match

_JSON_CAP = 4096
_UPLOAD_CAP = 64 * 1024
_SAVE_CAP = 32 * 1024
_KEY = "table-test-key"

#: route name → the cap it may be given
_BIG = {"upload_file": _UPLOAD_CAP, "load_workspace": _UPLOAD_CAP, "save_workspace": _SAVE_CAP}

_SPELLINGS = [
    "/api/upload", "/api/upload/", "//api/upload", "/api//upload", "/api/upload//",
    "/API/UPLOAD", "/api/upload/x", "/api/upload%2F", "/api/%75pload",
    "/api/workspace/load", "/api/workspace/load/", "//api/workspace/load",
    "/api/workspace//load", "/api/workspace/load/x",
    "/api/workspace/save", "/api/workspace/save/", "//api/workspace/save",
    "/api/workspace//save", "/api/memory/correct", "/v1/anything", "/",
]
_METHODS = ["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_AGENT_MAX_JSON_BYTES", str(_JSON_CAP))
    monkeypatch.setenv("GHOST_AGENT_MAX_UPLOAD_BYTES", str(_UPLOAD_CAP))
    monkeypatch.setenv("GHOST_AGENT_MAX_WORKSPACE_JSON_BYTES", str(_SAVE_CAP))
    from ghost_agent.api.app import create_app
    from ghost_agent.api import body_limit
    app = create_app()
    sandbox = (tmp_path / "sandbox").resolve()
    sandbox.mkdir()
    agent = MagicMock()
    agent.context.sandbox_dir = sandbox
    agent.context.scratchpad = None
    agent.context.args.api_key = _KEY
    agent.context.project_store = None
    agent.agent_semaphore = None
    upstream = {"bytes": 0, "calls": 0}

    class _Upstream:                       # the catch-all proxy's upstream: counts what it is sent
        class http_client:
            @staticmethod
            def build_request(method, url, headers=None, content=None):
                upstream["content"] = content
                return (method, url)

            @staticmethod
            async def send(req, stream=True):
                upstream["calls"] += 1
                content = upstream.pop("content", None)
                if isinstance(content, (bytes, bytearray)):
                    upstream["bytes"] += len(content)
                elif content is not None:
                    async for chunk in content:
                        upstream["bytes"] += len(chunk)
                raise RuntimeError("the invented upstream is down")

    agent.context.llm_client = _Upstream
    app.state.agent = agent
    client = TestClient(app, raise_server_exceptions=False)
    slack = body_limit.UPLOAD_CAP_SLACK_BYTES
    return app, client, upstream, sandbox, slack


def _route_for(app, method: str, raw_path: str) -> str:
    from urllib.parse import unquote
    for route in app.router.routes:
        match, _ = route.matches({"type": "http", "path": unquote(raw_path), "method": method})
        if match == Match.FULL:
            return getattr(route, "name", "?")
    return "none"


@pytest.mark.parametrize("method", _METHODS)
def test_cap_table_over_spellings_and_methods(world, method):
    app, client, upstream, _sandbox, slack = world
    body = b'{"pad": "' + b"x" * (_JSON_CAP + 1024) + b'"}'          # over the JSON cap only
    big_served = []
    for path in _SPELLINGS:
        route = _route_for(app, method, path)
        upstream.update(bytes=0, calls=0)
        r = client.request(method, path, content=body,
                           headers={"X-Ghost-Key": _KEY, "content-type": "application/json"})
        if r.status_code != 413:
            # a body over the JSON cap got through: only to a route that takes such a body
            assert route in _BIG and method == "POST", (method, path, route, r.status_code)
            big_served.append(path)
        # refused or not, the proxy never saw it
        assert upstream["bytes"] == 0 and upstream["calls"] == 0, (method, path, upstream)
    if method == "POST":
        assert big_served == ["/api/upload", "/api/workspace/load", "/api/workspace/save"]
    else:
        assert big_served == []


@pytest.mark.parametrize("method", _METHODS)
def test_a_body_without_a_declared_length_is_counted_for_every_method(world, method):
    app, client, upstream, _sandbox, _slack = world

    def _chunks():
        for _ in range(8):
            yield b"y" * 1024

    r = client.request(method, "/v1/anything", content=_chunks(), headers={"X-Ghost-Key": _KEY})
    # PATCH has no route here: 405 without the body being read is as good
    assert r.status_code == (405 if method == "PATCH" else 413), (method, r.status_code)
    # the proxy streams such a body: what it passed on stops at the cap (8 KiB were sent)
    assert upstream["bytes"] <= _JSON_CAP


def test_a_small_body_still_reaches_the_proxy_on_every_method(world):
    """The fixture's other world: under the cap, the proxy is called and gets the body."""
    app, client, upstream, _sandbox, _slack = world
    for method in ("GET", "POST", "PUT", "DELETE"):
        upstream.update(bytes=0, calls=0)
        r = client.request(method, "/api/upload/", content=b"tiny", headers={"X-Ghost-Key": _KEY})
        assert r.status_code == 502 and upstream == {"bytes": 4, "calls": 1}, (method, r.status_code, upstream)


def test_the_real_upload_and_load_routes_take_a_body_over_the_json_cap(world):
    app, client, _upstream, sandbox, _slack = world
    payload = os.urandom(_JSON_CAP * 4)
    r = client.post("/api/upload", files={"file": ("tide.bin", payload)}, headers={"X-Ghost-Key": _KEY})
    assert r.status_code == 200 and (sandbox / "tide.bin").read_bytes() == payload
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("sandbox/restored.bin", payload)
    r = client.post("/api/workspace/load", files={"file": ("w.zip", buf.getvalue())},
                    headers={"X-Ghost-Key": _KEY})
    assert r.status_code == 200 and (sandbox / "restored.bin").read_bytes() == payload
    history = [{"role": "user", "content": "x" * (_JSON_CAP * 2)}]
    r = client.post("/api/workspace/save", json={"chat_history": history}, headers={"X-Ghost-Key": _KEY})
    assert r.status_code == 200 and r.content[:2] == b"PK"


def test_the_big_caps_are_still_caps(world):
    app, client, _upstream, sandbox, slack = world
    r = client.post("/api/upload", content=b"z" * (_UPLOAD_CAP + slack + 1),
                    headers={"X-Ghost-Key": _KEY, "content-type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413
    r = client.post("/api/workspace/save", content=b"z" * (_SAVE_CAP + 1),
                    headers={"X-Ghost-Key": _KEY, "content-type": "application/json"})
    assert r.status_code == 413
    assert list(Path(sandbox).iterdir()) == []
