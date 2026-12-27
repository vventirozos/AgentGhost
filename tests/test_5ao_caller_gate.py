"""§5AO: who may call which route, checked before the body is read; one JSON body reader.

Each test names the world in which it fails:
* a route added without a row in `callers.POLICY` (the enumeration);
* a route that answers a stranger, a member or a probe it should refuse;
* a refusal that comes only after the body was received;
* a body a client can send that ends in a bare 500.
"""
import asyncio
import json
import os
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ghost_agent.api import callers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _5ao_app import KEY, MEMBER, OWNER, PROBE, asgi as _asgi, concrete as _concrete, make_app, routes as _routes  # noqa: E402


# ── the enumeration ─────────────────────────────────────────────────────────

def test_every_route_has_a_row_and_every_row_a_route():
    app, _ = make_app()
    have = set(_routes(app))
    assert have - set(callers.POLICY) == set(), "a route with no caller rule"
    assert set(callers.POLICY) - have == set(), "a caller rule for a route that is gone"


def test_a_route_without_a_row_is_the_owners_alone():
    assert callers.rule_for("POST", "/api/brand-new") == callers.Rule(probe=False)
    assert callers.rule_for("PATCH", None) == callers.Rule(probe=False)


# ── the table: route × caller, at the ASGI level ────────────────────────────

def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_a_stranger_is_refused_before_the_body_is_read_on_every_closed_route(monkeypatch):
    monkeypatch.setattr(callers, "pretty_log", lambda *a, **k: None)
    app, _ = make_app()
    for method, path in _routes(app):
        rule = callers.POLICY[(method, path)]
        status, body, asked = _run(_asgi(app, method, _concrete(path), {}, body=b'{"a": 1}'))
        if rule.public:
            assert status != 403, (method, path)
            continue
        assert status == 403, (method, path, status)
        assert json.loads(body) == {"detail": "Invalid API Key"}, (method, path)
        assert asked == 0, f"{method} {path}: the body was received before the refusal"


def test_a_stranger_cannot_tell_routes_apart():
    """An unknown path, a known path with a method no route takes, and a route whose
    body would not validate all answer the same 403."""
    app, _ = make_app()
    answers = {
        _run(_asgi(app, m, p, {}, body=b"not json"))[:2]
        for m, p in (("POST", "/api/projects"), ("POST", "/api/game/move"), ("PATCH", "/api/nothing/here"),
                     ("PATCH", "/api/sessions/x1"), ("POST", "/api/upload"), ("GET", "/no/such/thing"))
    }
    assert len(answers) == 1 and next(iter(answers))[0] == 403


def test_a_member_gets_only_the_member_routes():
    app, _ = make_app()
    for method, path in _routes(app):
        rule = callers.POLICY[(method, path)]
        status, body, asked = _run(_asgi(app, method, _concrete(path), MEMBER))
        refused_by_gate = status == 403 and b"not open to a member" in body
        if rule.public or rule.member:
            assert not refused_by_gate, (method, path)
        else:
            assert refused_by_gate and asked == 0, (method, path, status, body[:80])


def test_a_probe_is_refused_the_routes_that_replace_the_owners_data():
    app, _ = make_app()
    refused = set()
    for method, path in _routes(app):
        status, body, _ = _run(_asgi(app, method, _concrete(path), PROBE))
        if status == 403 and b"not open to a probe request" in body:
            refused.add((method, path))
    assert refused == {("POST", "/api/workspace/load"), ("POST", "/api/notifications/ack"),
                       ("POST", "/api/memory/correct")}


def test_a_probe_request_id_is_a_probe_without_the_header():
    app, _ = make_app()
    status, body, _ = _run(_asgi(app, "POST", "/api/notifications/ack",
                                 {"X-Ghost-Key": KEY, "X-Request-ID": "probe-abc"}))
    assert status == 403 and b"probe" in body


@pytest.mark.parametrize("value", ["member", "Member", " MEMBER ", "members", "guest", "member;x", "member, member", "0"])
def test_a_requester_mark_that_is_not_owner_is_a_member(value):
    """`members` or `guest` used to parse as "not sent" = the owner."""
    app, _ = make_app()
    c = TestClient(app)
    r = c.get("/api/sessions", headers={"X-Ghost-Key": KEY, "X-Ghost-Requester": value})
    assert r.status_code == 403


@pytest.mark.parametrize("value", ["owner", " Owner ", ""])
def test_the_owner_mark_and_no_mark_are_the_owner(value):
    app, _ = make_app()
    r = TestClient(app).get("/api/sessions", headers={"X-Ghost-Key": KEY, "X-Ghost-Requester": value})
    assert r.status_code == 200


def test_a_service_token_opens_the_game_routes_and_nothing_else(monkeypatch):
    import ghost_agent.sandbox.services as services
    monkeypatch.setattr(services, "valid_service_token", lambda mgr, tok: tok == "tok-live")
    monkeypatch.setattr(callers, "pretty_log", lambda *a, **k: None)
    app, _ = make_app()
    c = TestClient(app)
    assert c.get("/api/game/games", headers={"X-Ghost-Service-Token": "tok-live"}).status_code == 200
    assert c.get("/api/game/games", headers={"X-Ghost-Service-Token": "tok-dead"}).status_code == 403
    assert c.get("/api/sessions", headers={"X-Ghost-Service-Token": "tok-live"}).status_code == 403
    assert c.get("/api/health", headers={"X-Ghost-Service-Token": "tok-live"}).status_code == 403
    # the gate refuses by itself, with the routes' own key check taken away
    from ghost_agent.api import routes
    app.dependency_overrides[routes.verify_api_key] = lambda: None
    assert c.get("/api/sessions", headers={"X-Ghost-Service-Token": "tok-live"}).status_code == 403
    assert c.get("/api/sessions").status_code == 403


def test_with_no_key_configured_the_api_is_open_and_the_marks_still_apply():
    app, _ = make_app(api_key="")
    c = TestClient(app)
    assert c.get("/api/sessions").status_code == 200
    assert c.get("/api/sessions", headers={"X-Ghost-Requester": "member"}).status_code == 403


def test_a_refused_path_cannot_write_terminal_codes_into_the_log(monkeypatch):
    lines = []
    monkeypatch.setattr(callers, "pretty_log", lambda title, content=None, **k: lines.append(str(content)))
    app, _ = make_app()
    status, _, _ = _run(_asgi(app, "GET", "/api/sessions/x\n\x1b[2K\x9b2J\u2028y", {"User-Agent": "cu\x1brl"}))
    assert status == 403 and len(lines) == 1
    assert not re.search(r"[\x00-\x1f\x7f-\x9f\u2028]", lines[0]), repr(lines[0])
    assert "path=/api/sessions/x" in lines[0] and "ip=100.64.0.9" in lines[0]


def test_the_self_test_mark_lowers_the_level_from_loopback_only(monkeypatch):
    seen = []
    monkeypatch.setattr(callers, "pretty_log", lambda title, content=None, **k: seen.append(k.get("level")))
    callers.log_auth_rejected("/api/health", "127.0.0.1", callers.SELF_TEST_UA)
    callers.log_auth_rejected("/api/health", "100.64.0.9", callers.SELF_TEST_UA)
    callers.log_auth_rejected("/api/health", "127.0.0.1", "curl/8")
    assert seen == ["INFO", "WARNING", "WARNING"]


# ── one JSON body reader ────────────────────────────────────────────────────

ODD_BODIES = [
    b"[1]", b'"x"', b"7", b"null", b"true", b"", b"not json", b'{"a": NaN}', b'{"a": [Infinity]}',
    b'{"n": 1e999}', b'{"t": "\\ud800"}', b'{"title": "\\ud800", "model": "\\udfff"}',
    b"[" * 3000 + b"]" * 3000, b'{"a":' * 3000 + b"1" + b"}" * 3000, b"\xff\xfe{}",
    b'{"n": ' + b"9" * 5000 + b"}", b'{"watermark": 1e999, "consumer": "slack"}',
    b'{"request_id": 5, "hard": "false"}', b'{"session_id": ["a"], "text": {"x": 1}}',
]


def test_no_body_a_client_can_send_ends_in_a_bare_500():
    """Every route that takes a body × every odd body: never Starlette's bare
    "Internal Server Error". (A 500 with a JSON body and an error id is a route saying
    its upstream failed, which the thin agent here makes happen. Multipart routes have
    their own tests.)"""
    app, _ = make_app()
    c = TestClient(app, raise_server_exceptions=False)
    skip = {"/api/upload", "/api/workspace/load", "/{path:path}"}
    bad = []
    for method, path in _routes(app):
        if method not in ("POST", "PUT", "PATCH", "DELETE") or path in skip:
            continue
        for raw in ODD_BODIES:
            r = c.request(method, _concrete(path), content=raw,
                          headers={**OWNER, "Content-Type": "application/json"})
            try:
                answered = isinstance(r.json(), (dict, list))
            except ValueError:
                answered = False
            if r.status_code == 500 and not answered:
                bad.append((method, path, raw[:30], r.text[:60]))
    assert bad == []


def test_api_routes_read_json_through_the_one_reader():
    """A handler that calls `request.json()` itself is outside the rule."""
    import ast
    import ghost_agent.api as api_pkg
    offenders = []
    for py in Path(api_pkg.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(py.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "json" and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "request"):
                offenders.append(f"{py.name}:{node.lineno}")
    assert offenders == []


def test_a_chat_body_with_nan_is_refused_and_the_session_stays_readable():
    app, agent = make_app()
    c = TestClient(app)
    raw = b'{"session_id": "nan1", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "n": NaN}]}]}'
    r = c.post("/api/chat", content=raw, headers={**OWNER, "Content-Type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["type"] == "InvalidRequestBody"
    assert agent.seen == [] and agent.context.session_store.get("nan1") is None


@pytest.mark.parametrize("field,route,extra", [
    ("stream", "/api/chat", {"messages": [{"role": "user", "content": "hi"}]}),
    ("hard", "/api/turn/cancel", {}),
])
def test_a_string_is_not_a_boolean(field, route, extra):
    app, agent = make_app()
    r = TestClient(app).post(route, json={**extra, field: "false"}, headers=OWNER)
    assert r.status_code == 400 and field in r.json()["error"]["message"]
    assert agent.seen == []


@pytest.mark.parametrize("rid", ["A" * 65, "a b", "x\ty", "a/b", "é"])
def test_a_request_id_is_a_short_token(rid):
    app, agent = make_app()
    r = TestClient(app).post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]},
                             headers={**OWNER, "X-Request-ID": rid.encode("utf-8")})
    assert r.status_code == 400 and agent.seen == []


def test_a_usual_request_id_still_reaches_the_turn():
    app, agent = make_app()
    r = TestClient(app).post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]},
                             headers={**OWNER, "X-Request-ID": "slack-1a2b3c4d"})
    assert r.status_code == 200 and agent.seen[-1][0] == "slack-1a2b3c4d"


def test_a_repeated_mark_is_read_as_the_route_reads_it():
    """Two `X-Ghost-Requester` values: the route takes the first, so the gate must too.
    Taking the last let `member, owner` through the gate as the owner."""
    app, _ = make_app()

    async def call(values):
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(m):
            sent.append(m)
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
                 "path": "/api/turns", "raw_path": b"/api/turns", "query_string": b"", "root_path": "",
                 "scheme": "http", "server": ("t", 80), "client": ("127.0.0.1", 1), "app": app,
                 "headers": [(b"x-ghost-key", KEY.encode())] + [(b"x-ghost-requester", v) for v in values]}
        await app(scope, receive, send)
        return sent[0]["status"]

    run = asyncio.new_event_loop().run_until_complete
    assert run(call([b"member", b"owner"])) == 403
    assert run(call([b"owner", b"member"])) == 200
    assert run(call([b"member"])) == 403
