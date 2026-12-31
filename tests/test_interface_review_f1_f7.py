"""The web interface server after its review: who may call, what goes to the agent, what Stop and the push say.

Each block names the world in which it fails.

F1  the key is checked before a request body is read, on every `/api/*` route
F2  the page cookie holds a derived token, never the key
F3  one builder for the headers sent to the agent; the caller's marks go with every call
F4  Stop answers what the agent said, and a refused Stop leaves the reply reachable
F5  a stopped or interrupted stream ends with a frame that says so (the classic page in a browser:
    test_interface_review_f5_classic_page.py; a browser's own event loop cannot share a file with these)
F6  the reply-ready push: not for a probe, honest about a cut reply, not silenced early, not lost at eviction
F7  smaller answers: push store errors, download checks, empty upstream bodies, repeated query parameters

All names, hosts and addresses here are invented.
"""
import ast
import asyncio
import gzip
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import wave
import io
from pathlib import Path

import httpx
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.datastructures import Headers
from starlette.websockets import WebSocketDisconnect

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("GHOST_API_KEY", "test-ghost-key")

import interface.server as server  # noqa: E402
from interface import webpush_notify  # noqa: E402

AGENT = "localhost:8000"
STOPPED = b'data: {"ghost":{"stopped":true}}\n\n'
DONE = b"data: [DONE]\n\n"
PROBE = {"X-Ghost-Origin": "probe"}
MEMBER = {"X-Ghost-Requester": "member", "X-Ghost-Member": "U123ELENA",
          "X-Ghost-Surface": "public", "X-Ghost-Screen": "1"}


def _auth(extra=None):
    return {"X-Ghost-Key": server.GHOST_API_KEY, **(extra or {})}


def _frame(text):
    return ("data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n").encode()


class _Req:
    """What `chat_proxy` reads of a request, for starting a stream without consuming it."""

    def __init__(self, body, headers=None):
        self._body = body
        # as Starlette holds them: names lower-cased, values read as latin-1
        self.headers = Headers(raw=[(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()])

    async def json(self):
        return self._body


async def _drain(resp):
    out = b""
    async for chunk in resp.body_iterator:
        out += chunk
    return out


async def _read(task, offset=0):
    out = b""
    async for chunk in server._relay_task_stream(task, offset):
        out += chunk
    return out


@pytest.fixture(autouse=True)
async def _isolated(tmp_path, monkeypatch):
    """No file of the real installation is read or written, and no task or push outlives its test."""
    monkeypatch.setattr(webpush_notify, "_SUBS_FILE", tmp_path / "push_subs.json")
    monkeypatch.setattr(webpush_notify, "_VAPID_FILE", tmp_path / "vapid.json")
    monkeypatch.setattr(webpush_notify, "_vapid_cache", None)
    monkeypatch.setattr(webpush_notify, "_vapid_signer", None)
    before = dict(server.active_chat_tasks)
    yield
    left = list(server._push_probe_tasks)
    for tid, t in list(server.active_chat_tasks.items()):
        if tid not in before:
            bg = t.get("background_task")
            if isinstance(bg, asyncio.Future) and not bg.done():
                left.append(bg)
            server.active_chat_tasks.pop(tid, None)
    for t in left:
        t.cancel()
    await asyncio.gather(*left, return_exceptions=True)
    for t in list(server._push_probe_tasks):          # the ones the cancelled workers scheduled on their way out
        t.cancel()


@pytest.fixture
def agent(monkeypatch):
    """The agent as an in-process transport. `agent.seen` = every request this server sent anywhere;
    `agent.on(fn)` sets what it answers (fn may be async; None = a plain JSON answer)."""
    class Agent:
        def __init__(self):
            self.seen = []
            self._fn = None

        def on(self, fn):
            self._fn = fn

        def to_agent(self, path=None):
            return [r for r in self.seen
                    if f"{r.url.host}:{r.url.port}" == AGENT and (path is None or r.url.path == path)]

        async def _handle(self, req):
            self.seen.append(req)
            out = self._fn(req) if self._fn else None
            if asyncio.iscoroutine(out):
                out = await out
            return out if out is not None else httpx.Response(200, json={"ok": True})

    a = Agent()
    client = httpx.AsyncClient(transport=httpx.MockTransport(a._handle), timeout=server._chat_timeout())
    monkeypatch.setattr(server, "_get_http_client", lambda: client)
    return a


@pytest.fixture
def pushes(monkeypatch):
    sent = []

    async def broadcast(title, body, *, url="/", tag=""):
        sent.append(body)
        return 1
    monkeypatch.setattr(webpush_notify, "broadcast_async", broadcast)
    monkeypatch.setattr(webpush_notify, "subscription_count", lambda: 1)
    monkeypatch.setenv("GHOST_PUSH_ACK_GRACE", "0.15")
    return sent


def _iface(headers=None):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://eve.example.ts.net",
                             headers=_auth() if headers is None else headers)


def _api_routes():
    """(method, concrete path, route path) of every route under /api/ plus the schema, from the app itself."""
    out = []
    for r in server.app.routes:
        if isinstance(r, APIRoute) and (r.path.startswith("/api/") or r.path == "/openapi.json"):
            for m in sorted(r.methods - {"HEAD", "OPTIONS"}):
                out.append((m, re.sub(r"\{[^}]+\}", "x1", r.path), r.path))
    return out


def test_the_route_walk_sees_the_api():
    paths = {p for _, _, p in _api_routes()}
    assert len(_api_routes()) >= 31
    assert {"/api/chat", "/api/upload", "/api/workspace/load", "/api/download/{filename:path}",
            "/api/chat/cancel/{task_id}", "/api/push/vapid", "/openapi.json"} <= paths


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# F1 — world where it fails: the key is checked by the route's dependency only, after FastAPI has
# read and parsed the body (a stranger's multipart upload was parsed whole before its 401).
# ══════════════════════════════════════════════════════════════════════════════════════════════════

async def _asgi(method, path, headers=(), chunks=(), query=b""):
    """One raw ASGI request. Returns (status, body, how many times the app asked for the body)."""
    pending, asked = list(chunks), []
    out = {"status": None, "body": b""}

    async def receive():
        asked.append(1)
        if pending:
            return {"type": "http.request", "body": pending.pop(0), "more_body": bool(pending)}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(m):
        if m["type"] == "http.response.start":
            out["status"] = m["status"]
        elif m["type"] == "http.response.body":
            out["body"] += m.get("body", b"")

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "path": path, "raw_path": path.encode(), "query_string": query, "root_path": "",
             "scheme": "https", "server": ("eve.example.ts.net", 8080), "client": ("100.64.0.7", 50000),
             "headers": [(b"host", b"eve.example.ts.net"), *headers]}
    await server.app(scope, receive, send)
    return out["status"], out["body"], len(asked)


def _multipart(n_bytes):
    b = b"----ghosttestboundary"
    head = (b"--" + b + b'\r\nContent-Disposition: form-data; name="file"; filename="a.bin"\r\n'
            b"Content-Type: application/octet-stream\r\n\r\n")
    body = head + b"x" * n_bytes + b"\r\n--" + b + b"--\r\n"
    return [(b"content-type", b"multipart/form-data; boundary=" + b)], [body[i:i + 65536] for i in range(0, len(body), 65536)]


@pytest.mark.parametrize("key_header", [(), ((b"x-ghost-key", b"not-the-key"),), ((b"x-ghost-key", b""),),
                                         ((b"x-ghost-key", "κλειδί".encode()),)])
async def test_no_api_route_reads_a_body_before_the_key_is_checked(key_header):
    headers, chunks = _multipart(300_000)
    bad = []
    for method, path, _ in _api_routes() + [("PUT", "/api/upload", ""), ("POST", "/api/no-such-route", ""),
                                             ("PATCH", "/api/sessions/x1", "")]:
        status, body, asked = await _asgi(method, path, [*headers, *key_header], list(chunks))
        if status != 401 or asked or json.loads(body) != {"detail": "Missing or invalid X-Ghost-Key header."}:
            bad.append((method, path, status, asked))
    assert bad == []


async def test_a_stranger_gets_401_not_a_verdict_on_the_size_of_the_body():
    """The gate sits outside the body limit: 413 would tell a caller without the key what the limit is."""
    status, _, asked = await _asgi("POST", "/api/chat", [(b"content-length", str(10 ** 12).encode())])
    assert (status, asked) == (401, 0)


async def test_with_the_key_the_body_is_read_and_the_route_answers():
    body = json.dumps({"endpoint": "https://push.example.test/elena"}).encode()
    status, out, asked = await _asgi(
        "POST", "/api/push/unsubscribe", [(b"x-ghost-key", server.GHOST_API_KEY.encode()), (b"content-type", b"application/json")], [body])
    assert status == 200 and json.loads(out)["ok"] is True and asked >= 1


async def test_the_gate_lets_a_preflight_and_the_vapid_cookie_through_and_nothing_else():
    pre = [(b"origin", b"https://eve.example.ts.net"), (b"access-control-request-method", b"POST")]
    assert (await _asgi("OPTIONS", "/api/chat", pre))[0] == 200
    assert (await _asgi("OPTIONS", "/api/chat"))[0] == 401          # OPTIONS alone is not a preflight
    cookie = [(b"cookie", f"{server._PAGE_COOKIE}={server._page_cookie_token()}".encode())]
    assert (await _asgi("GET", "/api/push/vapid", cookie))[0] == 200
    assert (await _asgi("GET", "/api/push/vapid"))[0] == 401
    assert (await _asgi("POST", "/api/push/vapid", cookie))[0] == 401
    # pages and files stay where they were: the gate is for /api/ only
    assert (await _asgi("GET", "/sw.js"))[0] == 200


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# F2 — world where it fails: the cookie's value is the master key. A browser sends a cookie to every
# port of its host, so the sandbox services on the same host received the key.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

def _cookie_value(response):
    m = re.search(re.escape(server._PAGE_COOKIE) + r"=([^;]+)", response.headers.get("set-cookie", ""))
    return m.group(1) if m else None


@pytest.mark.parametrize("page", ["/", "/dash"])
def test_the_page_cookie_never_holds_the_key(page):
    key = server.GHOST_API_KEY
    expected = hmac.new(key.encode(), b"ghost-ui-page-cookie-v1", hashlib.sha256).hexdigest()
    by_url = TestClient(server.app).get(page, params={"key": key})
    old = TestClient(server.app)
    old.cookies.set(server._PAGE_COOKIE, key)                   # a cookie set before the change
    by_old_cookie = old.get(page)
    for r in (by_url, by_old_cookie):
        assert r.status_code == 200
        assert _cookie_value(r) == expected
        assert key not in r.headers["set-cookie"]


@pytest.mark.parametrize("page", ["/", "/dash"])
def test_the_derived_cookie_opens_the_page_and_a_wrong_one_does_not(page):
    def get(value, **kw):
        c = TestClient(server.app)
        c.cookies.set(server._PAGE_COOKIE, value)
        return c.get(page, **kw).status_code
    token = server._page_cookie_token()
    assert get(token) == 200
    assert get(token[:-1] + ("0" if token[-1] != "0" else "1")) == 401
    assert get(hmac.new(b"another-key", b"ghost-ui-page-cookie-v1", hashlib.sha256).hexdigest()) == 401
    assert get(token, params={"key": "wrong"}) == 401           # a key on the URL is judged as the key
    assert get("x", params={"key": token}) == 401               # and the token is not a key


def test_the_cookie_opens_nothing_but_the_pages_and_the_vapid_route():
    for value in (server._page_cookie_token(), server.GHOST_API_KEY):
        c = TestClient(server.app)
        c.cookies.set(server._PAGE_COOKIE, value)
        opened = [(m, p) for m, p, _ in _api_routes() if c.request(m, p).status_code != 401]
        assert opened == ([("GET", "/api/push/vapid")] if value != server.GHOST_API_KEY else [])
        assert c.get("/manifest.webmanifest").status_code == 401
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/ws"):
                pass


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# F3 — world where it fails: each proxy builds its own headers. Only /api/chat forwarded the probe
# mark, and nothing forwarded who the request is from: a request marked `member` ran as the owner.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

def _mentions_the_agent(call):
    """An argument of this very call is the agent's address (a string, or an f-string that starts with it)."""
    parts = [p for a in call.args for p in ([a] if isinstance(a, ast.Constant) else a.values if isinstance(a, ast.JoinedStr) else [])]
    return any(isinstance(p, ast.Constant) and isinstance(p.value, str) and AGENT in p.value for p in parts)


def _is_builder_call(node):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_agent_headers"


def test_every_call_to_the_agent_takes_its_headers_from_the_one_builder():
    tree = ast.parse(Path(server.__file__).read_text(encoding="utf-8"))
    owner = {}                                   # node -> the functions around it
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(fn):
                owner.setdefault(id(n), []).append(fn)
    inside = lambda n: any(f.name == "_agent_headers" for f in owner.get(id(n), []))          # noqa: E731

    def only_ever_the_builders(call, name):
        """``name``, in the functions around ``call``: every value bound to it is the builder's, nothing writes into it."""
        values, written = [], False
        for fn in owner.get(id(call), []):
            for n in ast.walk(fn):
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
                    values.append(n.value)
                if isinstance(n, (ast.AugAssign, ast.AnnAssign)) and isinstance(n.target, ast.Name) and n.target.id == name:
                    written = True
                if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == name:
                    written = True
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) \
                        and n.func.value.id == name and n.func.attr in ("update", "setdefault", "pop", "clear"):
                    written = True
        return bool(values) and all(_is_builder_call(v) for v in values) and not written
    bad, calls = [], 0
    for n in ast.walk(tree):
        # the key in a dict, or written into one, anywhere but the builder
        if isinstance(n, ast.Dict) and not inside(n):
            for k, v in zip(n.keys, n.values):
                if (isinstance(k, ast.Constant) and str(k.value).lower() == "x-ghost-key") or \
                        (isinstance(v, ast.Name) and v.id == "GHOST_API_KEY"):
                    bad.append(f"line {n.lineno}: a dict holds the key")
        if isinstance(n, ast.Assign) and not inside(n):
            for t in n.targets:
                if isinstance(t, ast.Subscript) and (
                        (isinstance(t.slice, ast.Constant) and str(t.slice.value).lower() == "x-ghost-key")
                        or (isinstance(n.value, ast.Name) and n.value.id == "GHOST_API_KEY")):
                    bad.append(f"line {n.lineno}: the key is written into a mapping")
        if isinstance(n, ast.Call):
            for kw in n.keywords:
                if kw.arg == "headers" and isinstance(kw.value, ast.Name) and kw.value.id == "GHOST_API_KEY":
                    bad.append(f"line {n.lineno}: the key passed as headers")
            if _mentions_the_agent(n):
                calls += 1
                h = next((kw.value for kw in n.keywords if kw.arg == "headers"), None)
                if _is_builder_call(h):
                    continue
                if isinstance(h, ast.Name) and only_ever_the_builders(n, h.id):
                    continue
                bad.append(f"line {n.lineno}: a call to the agent without _agent_headers(...)")
    assert bad == []
    assert calls >= 9        # chat x2, cancel, save, load, upload, download, the allowlist proxy, the poller x2


def _agent_answers(req):
    p = req.url.path
    if p == "/api/chat":
        if json.loads(req.content).get("stream"):
            return httpx.Response(200, content=_frame("hello") + DONE)
        return httpx.Response(200, json={"message": {"content": "hello"}})
    if p.startswith("/api/download/"):
        return httpx.Response(200, content=b"PNGDATA", headers={"content-type": "image/png"})
    if p == "/api/workspace/save":
        return httpx.Response(200, content=b"PK\x03\x04", headers={"content-type": "application/zip"})
    return httpx.Response(200, json={"ok": True, "cancelled": False})


async def _call_every_route(marks):
    """Call every /api route once with the key and ``marks``; {route path: was the agent called}."""
    reached = {}
    async with _iface(_auth(marks)) as c:
        for method, path, route in _api_routes():
            if route in ("/api/stt", "/api/tts"):        # the voice nodes: their own test below
                continue
            if route in ("/api/upload", "/api/workspace/load"):
                kw = {"files": {"file": ("notes.txt", b"hello", "text/plain")}}
            elif method in ("POST", "DELETE"):
                kw = {"json": {"session_id": "s1", "request_id": "r1", "messages": [{"role": "user", "content": "hi"}]}}
            else:
                kw = {}
            await c.request(method, path, **kw)
            reached[(method, route)] = True
        # the streamed chat, and a Stop of a running task
        await c.post("/api/chat", json={"stream": True, "messages": [{"role": "user", "content": "hi"}]})
    return reached


@pytest.mark.parametrize("marks", [PROBE, MEMBER, {**PROBE, "X-Ghost-Arm": "b", **MEMBER}])
async def test_the_callers_marks_reach_the_agent_on_every_proxied_route(agent, marks):
    agent.on(_agent_answers)
    await _call_every_route(marks)
    sent = agent.to_agent()
    paths = {(r.method, r.url.path) for r in sent}
    assert {("POST", "/api/chat"), ("POST", "/api/upload"), ("POST", "/api/workspace/load"), ("POST", "/api/workspace/save"),
            ("GET", "/api/download/x1"), ("GET", "/api/sessions"), ("DELETE", "/api/sessions/x1"), ("POST", "/api/turn/cancel"),
            ("POST", "/api/turn/inbox"), ("POST", "/api/turn/inbox/leftovers"), ("POST", "/api/turn/interrupt"),
            ("POST", "/api/feedback"), ("POST", "/api/memory/delete"), ("GET", "/api/health"), ("GET", "/api/turns")} <= paths
    assert len([r for r in sent if r.url.path == "/api/chat"]) == 2          # streamed and not
    missing = [(r.method, r.url.path, name) for r in sent for name, value in marks.items() if r.headers.get(name) != value]
    assert missing == []
    assert all(r.headers["x-ghost-key"] == server.GHOST_API_KEY for r in sent)


async def test_a_request_without_marks_sends_none(agent):
    agent.on(_agent_answers)
    await _call_every_route({})
    marked = [(r.url.path, n) for r in agent.to_agent() for n in r.headers
              if n in {"x-ghost-origin", "x-ghost-arm", *(m.lower() for m in MEMBER)}]
    assert marked == [] and len(agent.to_agent()) >= 20


async def test_an_arm_without_the_probe_mark_is_not_forwarded(agent):
    async with _iface(_auth({"X-Ghost-Arm": "b", "X-Ghost-Probe-Rule": "r1"})) as c:
        await c.get("/api/sessions")
    assert [n for n in agent.to_agent()[0].headers if n.startswith("x-ghost-") and n != "x-ghost-key"] == []


async def test_stop_cancels_with_the_marks_of_the_request_that_asked(agent):
    gate = asyncio.Event()

    async def answers(req):
        if req.url.path == "/api/chat":
            async def gen():
                yield _frame("part one ")
                await gate.wait()
            return httpx.Response(200, content=gen())
        return httpx.Response(200, json={"cancelled": False})
    agent.on(answers)
    resp = await server.chat_proxy(_Req({"stream": True, "messages": [{"role": "user", "content": "hi"}]}, PROBE))
    tid = resp.headers["X-Task-ID"]
    await asyncio.sleep(0.05)
    async with _iface() as c:
        # review r1: a member's Stop of a task is refused here (tests/test_interface_review_r1_callers.py),
        # so the marks that travel with a Stop are a probe's
        await c.post(f"/api/chat/cancel/{tid}", headers={**PROBE, "X-Ghost-Arm": "b", "X-Ghost-Surface": "public"})
        await c.post(f"/api/chat/cancel/{tid}")
    first, second = agent.to_agent("/api/turn/cancel")
    assert first.headers.get("x-ghost-origin") == "probe" and first.headers.get("x-ghost-arm") == "b"
    assert first.headers.get("x-ghost-surface") == "public"
    assert "x-ghost-origin" not in second.headers and "x-ghost-surface" not in second.headers
    assert json.loads(first.content)["request_id"].startswith("probe-")
    gate.set()


@pytest.mark.parametrize("value", ["member\r\nX-Ghost-Key: other", "mem\x07ber", "m" * 129, "member\x7f", "mem\tber"])
async def test_a_mark_that_could_not_be_sent_whole_refuses_the_request(agent, value):
    """Dropping the mark would run the request as the owner: it is the request that is refused."""
    for name in MEMBER:
        with pytest.raises(Exception) as e:
            server._agent_headers(_Req({}, {name: value}))
        assert getattr(e.value, "status_code", None) == 400
    assert server._agent_headers(_Req({}, {"X-Ghost-Member": "m" * 128}))["X-Ghost-Member"] == b"m" * 128
    if len(value) > 128:                                    # the one of these a real HTTP client can send
        async with _iface(_auth({"X-Ghost-Requester": value})) as c:
            for method, path, kw in (("GET", "/api/sessions", {}), ("GET", "/api/download/a.png", {}),
                                     ("POST", "/api/chat", {"json": {"stream": True, "messages": []}}),
                                     ("POST", "/api/chat", {"json": {"messages": []}}),
                                     ("POST", "/api/upload", {"files": {"file": ("a.txt", b"x", "text/plain")}})):
                assert (await c.request(method, path, **kw)).status_code == 400, path
        assert agent.seen == [] and not server.active_chat_tasks


@pytest.mark.parametrize("sent, forwarded", [("900", "900"), ("0.5", "0.5"), (" 120 ", "120"), (None, "inf"), ("inf", "inf"),
                                             ("nan", "inf"), ("0", "inf"), ("-5", "inf"), ("1e3", "inf"), ("9_0", "inf"),
                                             ("0.0", "inf"), ("abc", "inf")])
async def test_a_streamed_chat_forwards_the_clients_own_deadline(agent, sent, forwarded):
    agent.on(_agent_answers)
    async with _iface(_auth({"X-Ghost-Client-Timeout": sent} if sent is not None else {})) as c:
        await c.post("/api/chat", json={"stream": True, "messages": [{"role": "user", "content": "hi"}]})
        await c.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    streamed, plain = agent.to_agent("/api/chat")
    assert streamed.headers["x-ghost-client-timeout"] == forwarded
    assert plain.headers["x-ghost-client-timeout"] == str(int(server.CHAT_TIMEOUT_S))     # not streamed: as before


def _one_second_wav():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x01\x00" * 16000)
    return buf.getvalue()


async def test_the_voice_nodes_get_neither_the_key_nor_the_marks(agent, monkeypatch, tmp_path):
    def answers(req):
        if req.url.path == "/speak":
            return httpx.Response(200, content=b"RIFF....WAVEfmt ")
        if req.url.path == "/inference":
            return httpx.Response(200, json={"text": "hello Markos"})
    agent.on(answers)
    keyfile = tmp_path / "tts_key"
    keyfile.write_text("tts-node-key")
    wav = _one_second_wav()

    async def as_wav(raw):
        return wav
    monkeypatch.setattr(server.voice, "TTS_URL", "http://voice.example.test:8091")
    monkeypatch.setattr(server.voice, "TTS_KEY_FILE", str(keyfile))
    monkeypatch.setattr(server.voice, "_tts_remote_skip_until", 0.0)
    monkeypatch.setattr(server.voice, "STT_URL", "http://voice.example.test:8090")
    monkeypatch.setattr(server.voice, "transcode_to_wav16k", as_wav)
    # a probe's marks: a member-marked request never gets as far as the voice nodes (review r1)
    async with _iface(_auth({**PROBE, "X-Ghost-Surface": "public", "X-Ghost-Screen": "1"})) as c:
        spoken = await c.post("/api/tts", json={"text": "Hello Elena, the report is ready."})
        heard = await c.post("/api/stt", files={"file": ("clip.wav", wav, "audio/wav")})
    assert spoken.status_code == 200 and heard.json()["text"] == "hello Markos"
    assert sorted(r.url.path for r in agent.seen) == ["/inference", "/speak"]
    leaked = [(r.url.path, n) for r in agent.seen for n in r.headers if n.startswith("x-ghost-")]
    assert leaked == []


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# F4 — world where it fails: Stop answers "cancelled" and cuts the relay whatever the agent said.
# A turn the agent would not (or could not be asked to) stop ran on with its reply unreachable.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

class _Turn:
    """One streamed turn at the agent: text, then it waits for `finish`; `cancel` = what the agent answers a Stop."""

    def __init__(self, agent, cancel):
        self.finish, self.cancel, self.cancel_calls, self.closed = asyncio.Event(), cancel, 0, False
        agent.on(self._answers)

    async def _answers(self, req):
        if req.url.path == "/api/chat":
            async def gen():
                try:
                    yield _frame("part one ")
                    await self.finish.wait()
                    yield _frame("part two") + DONE
                except BaseException:
                    self.closed = True
                    raise
            return httpx.Response(200, content=gen())
        if req.url.path == "/api/turn/cancel":
            self.cancel_calls += 1
            return await self.cancel(self)

    async def start(self, headers=None):
        resp = await server.chat_proxy(_Req({"stream": True, "messages": [{"role": "user", "content": "the question"}]}, headers))
        tid = resp.headers["X-Task-ID"]
        await asyncio.sleep(0.05)
        return tid, server.active_chat_tasks[tid]


async def _refuses(turn):
    return httpx.Response(404, json={"cancelled": False, "error": "no active turn"})


async def _is_down(turn):
    raise httpx.ConnectError("")


async def _accepts_and_ends(turn):
    turn.finish.set()                           # a cooperative cancel: the agent's stream ends by itself
    return httpx.Response(200, json={"cancelled": True, "mode": "cooperative", "undelivered": ["later"]})


async def _accepts_and_hangs(turn):
    return httpx.Response(200, json={"cancelled": True})


@pytest.mark.parametrize("cancel", [_refuses, _is_down])
async def test_a_stop_the_agent_did_not_take_leaves_the_reply_reachable(agent, monkeypatch, cancel):
    turn = _Turn(agent, cancel)
    tid, task = await turn.start()
    async with _iface() as c:
        r = await c.post(f"/api/chat/cancel/{tid}")
        assert r.status_code == 200
        out = r.json()
        assert out["status"] == "not_cancelled" and out["agent"]["cancelled"] is False and out["request_id"] == task["request_id"]
        state = (await c.get(f"/api/chat/task/{tid}/state")).json()
        assert state["done"] is False and state["cancelled"] is False
        assert turn.closed is False                                   # the relay still reads the agent
        turn.finish.set()
        replay = (await c.get(f"/api/chat/resume/{tid}?offset=0")).content
    assert replay == _frame("part one ") + _frame("part two") + DONE


async def test_a_stop_the_agent_took_ends_the_task_and_says_so(agent, monkeypatch):
    turn = _Turn(agent, _accepts_and_ends)
    tid, task = await turn.start()
    async with _iface() as c:
        out = (await c.post(f"/api/chat/cancel/{tid}")).json()
        state = (await c.get(f"/api/chat/task/{tid}/state")).json()
    assert out == {"status": "cancelled", "request_id": task["request_id"],
                   "agent": {"cancelled": True, "mode": "cooperative", "undelivered": ["later"], "status_code": 200}}
    assert state["done"] is True and state["cancelled"] is True


async def test_a_second_stop_inside_the_grace_neither_asks_again_nor_cuts_the_relay(agent, monkeypatch):
    turn = _Turn(agent, _accepts_and_hangs)
    monkeypatch.setattr(server, "STOP_DRAIN_GRACE_S", 0.6)
    tid, task = await turn.start()
    first = asyncio.ensure_future(server.chat_cancel_proxy(tid))
    await asyncio.sleep(0.1)
    second = await server.chat_cancel_proxy(tid)
    assert second["status"] == "cancelled" and second["agent"]["cancelled"] is True
    assert turn.cancel_calls == 1 and turn.closed is False and not task["done"]
    turn.finish.set()                                                # the agent ends its stream inside the grace
    assert (await first)["status"] == "cancelled"
    assert b"".join(task["buffer"]).endswith(_frame("part two") + DONE)


async def test_asking_the_agent_to_stop_is_bounded_in_all(agent, monkeypatch):
    async def never_answers(turn):
        await asyncio.sleep(30)
    turn = _Turn(agent, never_answers)
    monkeypatch.setattr(server, "AGENT_CANCEL_TIMEOUT_S", 0.2)
    tid, task = await turn.start()
    out = await asyncio.wait_for(server.chat_cancel_proxy(tid), 3.0)
    assert out["status"] == "not_cancelled" and out["agent"]["cancelled"] is False and out["agent"]["error"]
    assert task["done"] is False


@pytest.mark.parametrize("stream_ends", [True, False])
async def test_a_cancel_the_agent_took_on_the_turn_route_ends_the_task_as_stopped(agent, pushes, monkeypatch, stream_ends):
    """The classic page falls back to /api/turn/cancel after a refused Stop. The turn is stopped then: its
    readers are told, no "reply ready" follows, and a stream the agent does not end is cut after the grace."""
    async def refuses_then_accepts(turn):
        if turn.cancel_calls == 1:                                  # the Stop on /api/chat/cancel
            return httpx.Response(404, json={"cancelled": False})
        if turn.cancel_calls == 3 and stream_ends:
            turn.finish.set()
        return httpx.Response(200, json={"cancelled": True})
    turn = _Turn(agent, refuses_then_accepts)
    monkeypatch.setattr(server, "STOP_DRAIN_GRACE_S", 0.2)
    tid, task = await turn.start()
    async with _iface() as c:
        assert (await c.post(f"/api/chat/cancel/{tid}")).json()["status"] == "not_cancelled"
        other = await c.post("/api/turn/cancel", json={"request_id": "another-turn"})
        await asyncio.sleep(0.05)
        assert other.json() == {"cancelled": True} and not task.get("cancelled") and not task["done"]
        assert (await c.post("/api/turn/cancel", json={"request_id": task["request_id"]})).json() == {"cancelled": True}
        await asyncio.sleep(0.05)
        assert (await c.get(f"/api/chat/task/{tid}/state")).json()["cancelled"] is True
        replay = (await c.get(f"/api/chat/resume/{tid}?offset=0")).content
    if stream_ends:
        assert replay == _frame("part one ") + _frame("part two") + DONE + STOPPED and turn.closed is False
    else:
        assert replay == _frame("part one ") + STOPPED + DONE and turn.closed is True
    await asyncio.sleep(0.4)
    assert pushes == []


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# F5 — world where it fails: a reader of a task somebody else stopped gets the buffered text and then
# a clean end with no terminal frame, and stores the partial text as a whole reply.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

async def test_every_reader_of_a_stopped_task_is_told_and_done_is_said_once(agent, monkeypatch):
    turn = _Turn(agent, _accepts_and_hangs)                         # the agent's stream does not end: the relay is cut
    monkeypatch.setattr(server, "STOP_DRAIN_GRACE_S", 0.05)
    tid, task = await turn.start()
    other_tab = asyncio.ensure_future(_read(task))
    await asyncio.sleep(0.05)
    await server.chat_cancel_proxy(tid)
    assert await other_tab == _frame("part one ") + STOPPED + DONE
    assert await _read(task) == _frame("part one ") + STOPPED + DONE       # and one that comes later


@pytest.mark.parametrize("split", [False, True])
async def test_a_stopped_task_whose_stream_already_said_done_says_it_once(agent, monkeypatch, split):
    async def answers(req):
        if req.url.path == "/api/chat":
            async def gen():
                yield _frame("the reply")
                if split:
                    yield b"data: [DO"
                    yield b"NE]\n\n"
                else:
                    yield DONE
                await asyncio.sleep(30)
            return httpx.Response(200, content=gen())
        return httpx.Response(200, json={"cancelled": True})
    agent.on(answers)
    monkeypatch.setattr(server, "STOP_DRAIN_GRACE_S", 0.05)
    resp = await server.chat_proxy(_Req({"stream": True, "messages": [{"role": "user", "content": "q"}]}))
    await asyncio.sleep(0.05)
    await server.chat_cancel_proxy(resp.headers["X-Task-ID"])
    out = await _drain(resp)
    assert out == _frame("the reply") + DONE + STOPPED and out.count(b"[DONE]") == 1


async def test_reply_text_that_quotes_the_marker_is_not_the_marker(agent, monkeypatch):
    quoted = _frame('the stream ends with data: [DONE]')
    assert quoted.rstrip().endswith(b'data: [DONE]"}}]}')

    async def answers(req):
        if req.url.path == "/api/chat":
            async def gen():
                yield quoted
                await asyncio.sleep(30)
            return httpx.Response(200, content=gen())
        return httpx.Response(200, json={"cancelled": True})
    agent.on(answers)
    monkeypatch.setattr(server, "STOP_DRAIN_GRACE_S", 0.05)
    resp = await server.chat_proxy(_Req({"stream": True, "messages": [{"role": "user", "content": "q"}]}))
    await asyncio.sleep(0.05)
    await server.chat_cancel_proxy(resp.headers["X-Task-ID"])
    assert await _drain(resp) == quoted + STOPPED + DONE


async def test_a_relay_that_ended_before_the_agent_did_says_so(agent):
    """The worker cancelled at shutdown: nobody stopped the turn and nothing failed upstream."""
    turn = _Turn(agent, _refuses)
    tid, task = await turn.start()
    task["background_task"].cancel()
    out = await _read(task)
    assert out.startswith(_frame("part one ") + b"event: error\ndata: ")
    err = json.loads(out.split(b"event: error\ndata: ", 1)[1])["error"]
    assert "interface stopped before the reply finished" in err["message"] and b"[DONE]" not in out
    assert STOPPED not in out


async def test_a_reply_that_ran_to_its_end_gets_nothing_added(agent):
    agent.on(_agent_answers)
    resp = await server.chat_proxy(_Req({"stream": True, "messages": [{"role": "user", "content": "q"}]}))
    assert await _drain(resp) == _frame("hello") + DONE


_NODE = shutil.which("node")
_DASH = _ROOT / "interface" / "static" / "dash"


@pytest.mark.skipif(not _NODE, reason="node not on PATH")
def test_the_dashboard_reader_takes_a_stopped_stream_as_not_a_whole_reply():
    src = (_DASH / "live.js").read_text(encoding="utf-8")
    imp = re.search(r"import \{ _httpError \} from '\./shared\.js\?v=\d+';", src).group(0)
    assert src.count(imp) == 1
    src = re.sub(r"import \{ ME \} from '\./feed\.js\?v=\d+';", "const ME = 'me';", src)
    body = """
const run = async (s) => { const got = []; const on = {progress(){}, retract(){}, unparsed(){}, text(t){ got.push(t); }, error(e){ got.push('ERR ' + e); }};
  return [await readStream(new Response(s), on), got]; };
const text = 'data: ' + JSON.stringify({choices: [{delta: {content: 'Half an answer'}}]}) + '\\n\\n';
console.log(JSON.stringify({
  stopped: await run(text + 'data: {"ghost":{"stopped":true}}\\n\\ndata: [DONE]\\n\\n'),
  stoppedAfterDone: await run(text + 'data: [DONE]\\n\\ndata: {"ghost":{"stopped":true}}\\n\\n'),
  whole: await run(text + 'data: [DONE]\\n\\n'),
  lost: await run(text)}));"""
    r = subprocess.run([_NODE, "--input-type=module", "-e", src.replace(imp, "const _httpError = async () => new Error('x');") + body],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[:2000]
    out = json.loads(r.stdout)
    assert out == {"stopped": [False, ["Half an answer"]], "stoppedAfterDone": [False, ["Half an answer"]],
                   "whole": [True, ["Half an answer"]], "lost": [False, ["Half an answer"]]}


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# F6 — world where it fails: the push looks the task up by id after the grace and knows only
# "error or ready": a probe turn pushed to the owner's phone, a cut reply was "ready", an early ack
# silenced the push of a reply that finished unread, and an evicted task pushed nothing.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

async def _finished_turn(headers=None, text="tell Elena about the trip"):
    resp = await server.chat_proxy(_Req({"stream": True, "messages": [{"role": "user", "content": text}]}, headers))
    tid = resp.headers["X-Task-ID"]
    task = server.active_chat_tasks[tid]
    await asyncio.wait_for(asyncio.shield(task["background_task"]), 5)
    return tid, task


@pytest.mark.parametrize("headers, expected", [(None, ["Reply ready — tell Elena about the trip"]), (PROBE, []),
                                               ({**PROBE, **MEMBER}, []), (MEMBER, ["Reply ready — tell Elena about the trip"])])
async def test_a_probe_turn_pushes_nothing(agent, pushes, headers, expected):
    agent.on(_agent_answers)
    await _finished_turn(headers)
    await asyncio.sleep(0.4)
    assert pushes == expected


async def test_a_reply_cut_at_the_buffer_cap_is_not_called_ready(agent, pushes, monkeypatch):
    def answers(req):
        async def gen():
            for _ in range(10):
                yield b"x" * 1000
        return httpx.Response(200, content=gen())
    agent.on(answers)
    monkeypatch.setenv("GHOST_INTERFACE_STREAM_CAP", "3500")
    _, task = await _finished_turn()
    assert task["truncated"] is True
    await asyncio.sleep(0.4)
    assert len(pushes) == 1 and "cut short" in pushes[0] and "tell Elena about the trip" in pushes[0]
    assert "Reply ready" not in pushes[0]


# what `api/routes.py` writes when a streamed turn raises: its error frame, the message as text, its end marker
_AGENT_ERROR = (b'event: error\ndata: {"error": {"message": "internal server error (error_id=ab12)", "type": "InternalError"}}\n\n'
                + _frame("internal server error (error_id=ab12)") + DONE)


@pytest.mark.parametrize("chunks", [[_AGENT_ERROR], [_frame("half a reply"), _AGENT_ERROR],
                                    [_AGENT_ERROR[:7], _AGENT_ERROR[7:13], _AGENT_ERROR[13:]],
                                    [_AGENT_ERROR.replace(b"event: error", b"event:error")],
                                    [_AGENT_ERROR.replace(b"\n", b"\r\n")],
                                    # the model client's and the final generation's spelling: no event line
                                    [b'data: {"error": "Upstream stalled (first token, 120s without data)."}\n\n' + DONE],
                                    [_frame("half a reply"), b'data: {"error": "Stream broke mid-response: ' + b"x" * 200 + b'"}\n\n', DONE],
                                    [b'data: {"er', b'ror": "stream raised ValueError: no"}\n', b"\n" + DONE],
                                    [b'data:{ "error" : "spaced"}\n\n' + DONE]])
async def test_a_turn_the_agent_failed_is_not_called_ready(agent, pushes, chunks):
    """World where it fails: the agent ends a failed turn with its error frame and then `[DONE]`, a stream
    that ended well, so the phone was told "Reply ready"."""
    def answers(req):
        async def gen():
            for c in chunks:
                yield c
                await asyncio.sleep(0)
        return httpx.Response(200, content=gen())
    agent.on(answers)
    _, task = await _finished_turn()
    assert task["agent_failed"] is True
    assert task["error"] is None and task["saw_done"] is True       # the relay adds no error frame of its own
    await asyncio.sleep(0.4)
    assert pushes == ["Failed — tell Elena about the trip"]


@pytest.mark.parametrize("chunks", [
    [_frame("the stream format is:\nevent: error\ndata: ...") + b"event: errors\n\n: event: error\n\n" + DONE],
    [_frame("a"), b"event: error", b" codes are listed below\n\n" + DONE],            # the line goes on in the next chunk
    [_frame('data: {"error": "x"}') + b'data: {"choices": [{"delta": {"content": "{\\"error\\": 1}"}}]}\n\n' + DONE],
    [b'data: {"ghost": {"error": "inner"}}\n\n' + _frame("fine") + DONE],             # not the first key
    [b"x" * 70 + b'data: {"error": "not at the line start"}\n\n' + DONE]])
async def test_a_reply_that_writes_the_words_of_an_error_frame_is_ready(agent, pushes, chunks):
    def answers(req):
        async def gen():
            for c in chunks:
                yield c
                await asyncio.sleep(0)
        return httpx.Response(200, content=gen())
    agent.on(answers)
    _, task = await _finished_turn()
    assert task["agent_failed"] is False and task["saw_done"] is True
    await asyncio.sleep(0.4)
    assert pushes == ["Reply ready — tell Elena about the trip"]


@pytest.mark.parametrize("stream, failed", [
    (b"event: error\r\n\r\n", True), (b"event: error \t\n\n", True), (b"event:error\n", True),
    (b"event: error", False),                                   # no line end yet: it may go on
    (b': note data: {"error": "x"}\n\n', False),                # a comment line that quotes one
    (b'data: [{"error": "x"}]\n\n', False), (b'data: {"errors": 2}\n\n', False),
    (b'data: {"error": "x"}\r\n\r\n', True)])
def test_the_scanner_reads_a_failure_only_from_a_whole_line_that_says_it(stream, failed):
    scan = server._DoneMarkerScan()
    scan.feed(_frame("before") + stream)
    assert scan.failed is failed
    rest = b"" if stream.endswith(b"\n") else b" goes on\n\n"
    assert scan.feed(rest + DONE) is True and scan.failed is failed


def test_a_long_line_that_opens_like_the_end_marker_is_not_the_end():
    scan = server._DoneMarkerScan()
    assert scan.feed(b"data: [DONE]" + b" " * 52 + b"and more\n\n") is False
    assert scan.feed(b"data: [DONE]" + b" " * 53) is False and scan.feed(b"\n") is False
    assert scan.feed(b"data: [DONE]" + b" " * 40 + b"\n") is True


def test_the_push_names_the_worst_thing_first():
    body = server._reply_push_body
    assert body({"error": "ReadTimeout contacting the agent", "agent_failed": True, "truncated": True}, "q") == "Failed: ReadTimeout contacting the agent"
    assert body({"error": None, "agent_failed": True, "truncated": True}, "q") == "Failed — q"
    assert body({"error": None, "agent_failed": False, "truncated": True}, "q").startswith("Reply cut short")


async def test_an_ack_of_a_running_turn_is_refused_and_silences_nothing(agent, pushes):
    turn = _Turn(agent, _refuses)
    tid, task = await turn.start()
    async with _iface() as c:
        early = await c.post(f"/api/chat/ack/{tid}")
        assert (early.status_code, early.json()) == (409, {"error": "still running"})
        assert not task.get("client_acked")
        unknown = await c.post("/api/chat/ack/no-such-task")
        assert (unknown.status_code, unknown.json()) == (404, {"error": "not found"})
        turn.finish.set()
        await asyncio.wait_for(asyncio.shield(task["background_task"]), 5)
        await asyncio.sleep(0.4)
        assert pushes == ["Reply ready — the question"]              # it finished unread
        late = await c.post(f"/api/chat/ack/{tid}")
        assert (late.status_code, late.json()) == (200, {"ok": True})


async def test_an_ack_after_the_end_still_silences_the_push(agent, pushes):
    agent.on(_agent_answers)
    tid, _ = await _finished_turn()
    async with _iface() as c:
        assert (await c.post(f"/api/chat/ack/{tid}")).status_code == 200
    await asyncio.sleep(0.4)
    assert pushes == []


def _evict_by_reclaim(monkeypatch):
    server._reclaim_buffered_bytes(1, 0)


def _evict_by_task_cap(monkeypatch):
    monkeypatch.setattr(server, "ACTIVE_TASK_HARD_CAP", 0)
    server._enforce_active_task_cap()


@pytest.mark.parametrize("evict", [_evict_by_reclaim, _evict_by_task_cap])
async def test_a_finished_unread_reply_evicted_inside_the_grace_is_still_pushed(agent, pushes, monkeypatch, evict):
    agent.on(_agent_answers)
    tid, _ = await _finished_turn()
    probe_tid, _ = await _finished_turn(PROBE, "a probe")
    acked_tid, acked = await _finished_turn(text="already read")
    acked["client_acked"] = True
    evict(monkeypatch)
    assert not {tid, probe_tid, acked_tid} & set(server.active_chat_tasks)
    await asyncio.sleep(0.4)
    assert pushes == ["Reply ready — tell Elena about the trip"]


async def test_a_live_task_evicted_at_the_cap_pushes_its_failure(agent, pushes, monkeypatch):
    turn = _Turn(agent, _refuses)
    tid, task = await turn.start()
    _evict_by_task_cap(monkeypatch)
    assert tid not in server.active_chat_tasks
    await asyncio.sleep(0.5)
    assert pushes == ["Failed: evicted: active task cap exceeded"]


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# F7 — world where it fails: "could not look" answered as "not there" (unsubscribe), a bad session id
# as a 502, a file name with two dots refused, an empty upstream answer as `502 {"error": ""}`, and a
# repeated query parameter cut to its last value.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

_SUB = {"endpoint": "https://web.push.apple.com/elena-phone", "keys": {"p256dh": "a", "auth": "b"}}


async def test_unsubscribe_tells_not_there_from_could_not_look(monkeypatch):
    async with _iface() as c:
        assert (await c.post("/api/push/subscribe", json={"subscription": _SUB})).json() == {"ok": True, "count": 1, "test": None, "last": "unknown"}
        r = await c.post("/api/push/unsubscribe", json={"endpoint": "https://web.push.apple.com/markos-phone"})
        assert (r.status_code, r.json()) == (200, {"ok": True, "removed": False})
        webpush_notify._SUBS_FILE.write_text("{broken")
        r = await c.post("/api/push/unsubscribe", json={"endpoint": _SUB["endpoint"]})
        assert r.status_code == 503 and "removed" not in r.json() and r.json()["error"]
        assert webpush_notify._SUBS_FILE.read_text() == "{broken"
        webpush_notify._SUBS_FILE.write_text(json.dumps({_SUB["endpoint"]: _SUB}))
        r = await c.post("/api/push/unsubscribe", json={"endpoint": _SUB["endpoint"]})
        assert (r.status_code, r.json()) == (200, {"ok": True, "removed": True})
        assert json.loads(webpush_notify._SUBS_FILE.read_text()) == {}


async def test_a_store_that_cannot_be_written_is_a_503_for_subscribe_and_unsubscribe(monkeypatch):
    webpush_notify._SUBS_FILE.write_text(json.dumps({_SUB["endpoint"]: _SUB}))

    def full(subs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(webpush_notify, "_save_subs", full)
    async with _iface() as c:
        other = {**_SUB, "endpoint": "https://web.push.apple.com/markos-phone"}
        for path, body in (("/api/push/subscribe", {"subscription": other}), ("/api/push/unsubscribe", {"endpoint": _SUB["endpoint"]})):
            r = await c.post(path, json=body)
            assert r.status_code == 503 and "OSError" in r.json()["error"], path


def test_remove_subscription_raises_for_a_store_it_cannot_read():
    webpush_notify._SUBS_FILE.write_text("[1, 2]")
    with pytest.raises(webpush_notify.SubscriptionsUnreadable):
        webpush_notify.remove_subscription(_SUB["endpoint"])
    webpush_notify._SUBS_FILE.unlink()
    assert webpush_notify.remove_subscription(_SUB["endpoint"]) is False       # no file: nothing to remove


@pytest.mark.parametrize("where", ["query", "header"])
@pytest.mark.parametrize("sid", ["συνεδρία", "a b", "s" * 65, "../x", "a.b"])
async def test_a_bad_session_id_on_a_download_is_the_callers_400(agent, where, sid):
    async with _iface() as c:
        if where == "query":
            r = await c.get("/api/download/plot.png", params={"session_id": sid})
        else:
            r = await c.get("/api/download/plot.png", headers={"X-Ghost-Session": sid.encode("utf-8")})
    assert r.status_code == 400 and agent.seen == []


async def test_download_forwards_the_session_the_project_and_the_length(agent):
    data = b"PNGDATA" * 300

    def answers(req):
        return httpx.Response(200, content=data, headers={"content-type": "image/png"})
    agent.on(answers)
    async with _iface() as c:
        r = await c.get("/api/download/plot.png", params={"session_id": "web-elena_1", "project_id": "Trip-2026"},
                        headers={"Accept-Encoding": "identity"})
        by_header = await c.get("/api/download/plot.png", headers={"X-Ghost-Session": "web-markos"})
        bad = await c.get("/api/download/plot.png", params={"project_id": "../etc"})
    first, second = agent.to_agent()
    assert r.content == data and r.headers["content-length"] == str(len(data))
    assert first.url.query == b"project_id=Trip-2026" and first.headers["x-ghost-session"] == "web-elena_1"
    assert second.url.query == b"" and second.headers["x-ghost-session"] == "web-markos" and by_header.status_code == 200
    assert bad.status_code == 400 and len(agent.seen) == 2


async def test_download_states_no_length_for_a_body_it_decoded(agent):
    data = b"a,b\n" + b"1,2\n" * 2000
    packed = gzip.compress(data)

    def answers(req):
        return httpx.Response(200, content=packed, headers={"content-type": "text/csv", "content-encoding": "gzip",
                                                            "content-length": str(len(packed))})
    agent.on(answers)
    async with _iface() as c:
        r = await c.get("/api/download/table.csv", headers={"Accept-Encoding": "identity"})
    assert r.content == data and r.headers.get("content-length") in (None, str(len(data)))


@pytest.mark.parametrize("name, status", [("notes..final.txt", 200), ("reports/q4..draft.pdf", 200), ("..hidden", 200),
                                          ("a/../b.txt", 400), ("../b.txt", 400), ("a/..", 400), ("a\\..\\b.txt", 400)])
async def test_two_dots_are_refused_as_a_path_segment_only(agent, name, status):
    def answers(req):
        return httpx.Response(200, content=b"text", headers={"content-type": "text/plain"})
    agent.on(answers)
    # the route itself, as Starlette hands it the decoded path (an HTTP client would tidy `..` away first)
    route = next(r for r in server.app.routes if getattr(r, "path", "") == "/api/download/{filename:path}")
    scope = {"type": "http", "method": "GET", "path": "/api/download/" + name, "query_string": b"", "headers": []}
    try:
        resp = await route.endpoint(filename=name, request=server.Request(scope), session_id="", project_id="")
        got = resp.status_code
    except server.HTTPException as e:
        got = e.status_code
    assert got == status
    assert [r.url.path for r in agent.to_agent()] == (["/api/download/" + name] if status == 200 else [])


async def test_an_empty_answer_from_the_agent_is_passed_on_as_it_is(agent):
    def answers(req):
        if req.method == "DELETE":
            return httpx.Response(204)
        if req.url.path == "/api/turn/interrupt":
            return httpx.Response(409)
        if req.url.path == "/api/health":
            return httpx.Response(200, content=b"not json")
        return httpx.Response(200)
    agent.on(answers)
    async with _iface() as c:
        gone = await c.delete("/api/sessions/web-elena_1")
        empty = await c.post("/api/turn/inbox", json={"text": "x"})
        refused = await c.post("/api/turn/interrupt", json={})
        garbled = await c.get("/api/health")
    assert (gone.status_code, gone.content) == (204, b"")
    assert (empty.status_code, empty.json()) == (200, {})
    assert (refused.status_code, refused.json()) == (409, {})
    assert (garbled.status_code, garbled.json()) == (502, {"error": "not json"})      # a body that is not JSON still is


async def test_a_repeated_query_parameter_reaches_the_agent_as_sent(agent):
    async with _iface() as c:
        await c.get("/api/sessions?limit=5&tag=a&limit=7&tag=b")
    # every value, in the order sent for its name (a dict kept `limit=7&tag=b`)
    assert agent.to_agent("/api/sessions")[0].url.params.multi_items() == [("limit", "5"), ("limit", "7"), ("tag", "a"), ("tag", "b")]


async def test_an_ack_once_the_agents_end_marker_is_in_the_buffer_is_taken(agent, pushes):
    """Review round 1: a client that read `[DONE]` acks at once; the agent closes its stream a
    moment later. That ack was refused as "still running" and the heard reply was pushed."""
    turn = _Turn(agent, _refuses)
    tid, task = await turn.start()
    async with _iface() as c:
        assert (await c.post(f"/api/chat/ack/{tid}")).status_code == 409
        task["saw_done"] = True                                   # what the relay sets on the marker
        assert (await c.post(f"/api/chat/ack/{tid}")).status_code == 200
        turn.finish.set()
        await asyncio.wait_for(asyncio.shield(task["background_task"]), 5)
        await asyncio.sleep(0.4)
        assert pushes == []
