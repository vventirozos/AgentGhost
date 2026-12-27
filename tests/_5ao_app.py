"""§5AO: the real app over a thin fake agent, and one request at the ASGI level."""
import asyncio
import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

from ghost_agent.api.app import create_app
from ghost_agent.core.sessions import SessionStore
from ghost_agent.core.turns import TurnRegistry

KEY = "k-test-5ao"
OWNER = {"X-Ghost-Key": KEY}
MEMBER = {"X-Ghost-Key": KEY, "X-Ghost-Requester": "member", "X-Ghost-Member": "U1"}
PROBE = {"X-Ghost-Key": KEY, "X-Ghost-Origin": "probe"}


class _Pad(dict):
    def set(self, k, v, namespace=None):
        self[k] = v

    def delete(self, k):
        self.pop(k, None)


def make_app(api_key=KEY, handle_chat=None):
    tmp = Path(tempfile.mkdtemp(prefix="t5ao-"))
    app = create_app()

    async def stream_openai(model, content, created, req_id, extra=None):
        yield ("data: " + json.dumps({"id": f"chatcmpl-{req_id}",
                                      "choices": [{"delta": {"content": content}}]}) + "\n\n").encode()
        yield b"data: [DONE]\n\n"

    llm = SimpleNamespace(foreground_requests=0, foreground_tasks=0, usage_for=lambda r: {},
                          stream_openai=stream_openai, upstream_url="http://upstream.invalid")
    ctx = SimpleNamespace(args=SimpleNamespace(api_key=api_key, model="test-model"), llm_client=llm,
                          session_store=SessionStore(tmp / "sessions"), scratchpad=_Pad(),
                          project_store=None, memory_dir=tmp / "system" / "memory", sandbox_manager=None,
                          sandbox_dir=tmp / "sandbox")
    (tmp / "sandbox").mkdir()
    agent = SimpleNamespace(context=ctx, turn_registry=TurnRegistry(), seen=[])
    if handle_chat is None:
        async def handle_chat(body, bg, request_id=None):
            agent.seen.append((request_id, json.loads(json.dumps(body, default=str))))
            return ("the reply", 1234, request_id or "req-1")
    agent.handle_chat = handle_chat
    app.state.agent, app.state.context, app.state.args = agent, ctx, ctx.args
    return app, agent


def routes(app):
    for r in app.router.routes:
        for m in sorted(getattr(r, "methods", None) or []):
            yield m, r.path


def concrete(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "x1", path)


async def asgi(app, method, path, headers, body=b"{}"):
    """One request at the ASGI level. Returns (status, response body, how many times the
    app asked for the request body)."""
    asked = {"n": 0}
    sent = []

    async def receive():
        asked["n"] += 1
        if asked["n"] == 1:
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.sleep(3600)

    async def send(m):
        sent.append(m)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": method, "path": path, "raw_path": path.encode(), "query_string": b"",
             "root_path": "", "scheme": "http", "server": ("t", 80), "client": ("100.64.0.9", 1), "app": app,
             "headers": [(b"content-type", b"application/json"),
                         (b"content-length", str(len(body)).encode())]
                        + [(k.lower().encode(), v.encode()) for k, v in headers.items()]}
    try:
        await asyncio.wait_for(app(scope, receive, send), 20)
    except Exception:  # noqa: BLE001 — the thin fake agent behind a route that was let through
        if not sent:
            return 0, b"", asked["n"]
    status = next((m["status"] for m in sent if m["type"] == "http.response.start"), 0)
    return status, b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body"), asked["n"]
