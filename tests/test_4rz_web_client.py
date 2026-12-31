"""§4RZ step 6a — the web client of queued messages.

The interface proxies the three agent routes (inbox, leftovers, tool
interrupt) and the page acts on the inbox's answer. The page's handlers are
EXECUTED under node against a small fake DOM (tests/helpers.eval_js), not
only matched as text.

World where each test fails: a proxy route is missing, unauthenticated, or
masks the agent's status (a 409 "nothing running" read as 200); the page
sends a mid-turn message to /api/chat instead of the inbox; a message the
turn read is shown twice or out of place; a leftover is dropped; a Stop
re-sends what the user stopped; the feature being off loses the text.
"""
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("GHOST_API_KEY", "test-ghost-key")

import interface.server as server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from tests.helpers import eval_js, extract_js_function, strip_js_comments  # noqa: E402

STATIC = _ROOT / "interface" / "static"
APP = (STATIC / "dash/shared.js").read_text(encoding="utf-8")

ROUTES = ["/api/turn/inbox", "/api/turn/inbox/leftovers", "/api/turn/interrupt"]


# ── the proxy routes ─────────────────────────────────────────────────────

def _fake_upstream(status_code=200, payload=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json = MagicMock(return_value=payload if payload is not None else {"ok": True})
    resp.text = "raw"
    client = MagicMock()
    client.request = AsyncMock(return_value=resp)
    return client


@pytest.mark.parametrize("path", ROUTES)
def test_each_route_requires_the_interface_key(path):
    fake = _fake_upstream()
    with patch.object(server, "_get_http_client", return_value=fake):
        r = TestClient(server.app).post(path, json={"session_id": "web-s1"})
    assert r.status_code == 401
    fake.request.assert_not_called()


@pytest.mark.parametrize("path", ROUTES)
def test_each_route_forwards_the_body_verbatim_to_the_same_agent_path(path):
    fake = _fake_upstream(payload={"path": "inject", "request_id": "abcd1234"})
    body = b'{"session_id": "web-s1", "text": "use metric units"}'
    with patch.object(server, "_get_http_client", return_value=fake):
        r = TestClient(server.app).post(
            path, content=body,
            headers={"Content-Type": "application/json", "X-Ghost-Key": server.GHOST_API_KEY})
    assert r.status_code == 200
    args, kwargs = fake.request.call_args
    assert args[0] == "POST" and args[1] == f"http://localhost:8000{path}"
    assert kwargs["content"] == body
    assert kwargs["headers"]["X-Ghost-Key"] == server.GHOST_API_KEY
    # the sender is the owner, as on /api/chat: no requester/origin header
    assert "X-Ghost-Requester" not in kwargs["headers"]
    assert "X-Ghost-Origin" not in kwargs["headers"]


@pytest.mark.parametrize("status,payload", [
    (409, {"request_id": "abcd1234", "interrupted": [], "reason": "no tool is running"}),
    (404, {"interrupted": [], "reason": "queued messages are off"}),
    (200, {"request_id": "abcd1234", "interrupted": ["execute"]}),
])
def test_interrupt_status_and_body_pass_through(status, payload):
    fake = _fake_upstream(status_code=status, payload=payload)
    with patch.object(server, "_get_http_client", return_value=fake):
        r = TestClient(server.app).post(
            "/api/turn/interrupt", json={"session_id": "web-s1"},
            headers={"X-Ghost-Key": server.GHOST_API_KEY})
    assert r.status_code == status
    assert r.json() == payload


def test_an_unreachable_agent_is_an_error_not_a_path():
    """The page reads a non-2xx as "queue it locally"; a proxy failure
    must not come back as a 200 the page could read as an answer."""
    client = MagicMock()
    client.request = AsyncMock(side_effect=ConnectionError("refused"))
    with patch.object(server, "_get_http_client", return_value=client):
        r = TestClient(server.app).post(
            "/api/turn/inbox", json={"session_id": "web-s1", "text": "x"},
            headers={"X-Ghost-Key": server.GHOST_API_KEY})
    assert r.status_code >= 500
    assert "path" not in r.json()


def test_routes_sit_in_the_authenticated_proxy_block():
    """No key (or a wrong one) → refused before anything reaches the agent."""
    client = MagicMock()
    client.request = AsyncMock(side_effect=AssertionError("reached the agent"))
    with patch.object(server, "_get_http_client", return_value=client):
        tc = TestClient(server.app)
        for path in ROUTES:
            for headers in ({}, {"X-Ghost-Key": "wrong"}):
                r = tc.post(path, json={"session_id": "web-s1", "text": "x"}, headers=headers)
                assert r.status_code in (401, 403), (path, headers, r.status_code)
    client.request.assert_not_called()


# ── the page, executed ───────────────────────────────────────────────────


L = "/api/turn/inbox/leftovers"


# ── r6a5: never lose; a duplicate in the composer is acceptable ────────────


# ── r6a7: a tray, not the composer; no dedup, no implicit pruning ──────────


# ── r6a8: storage merges, every text reaches a tray ────────────────────────


# ── r6a9: random ids, removals stick under quota, duplicated tabs ──────────


# ── r6a10: one localStorage key per item ───────────────────────────────────


# ── r6a11: the confirmed list on every retry and in the migration ──────────


# ── r6a12: an id-less old item gets the same id on every run ───────────────


# ── §4SB: stop/hold words never auto-sent; the inject debt survives a reload; a11y ──


def test_the_web_hold_words_are_the_agents_own():
    """The two regexes are copies of core/queued_messages._STOP_RE and
    tools/memory._DENY_RE (as in bin/ghost): the alternations must match."""
    import re as _re
    # (pin-quality ratchet: the Python side is read from the COMPILED patterns,
    #  not from the source text — a behavioural parity check)
    from ghost_agent.core import queued_messages as _qm
    from ghost_agent.tools import memory as _mem
    stop_py = _re.search(r"\(\?:([^)]*)\)", _qm._STOP_RE.pattern).group(1)
    deny_py = _re.search(r"\(\?:([^)]*)\)", _mem._DENY_RE.pattern).group(1)
    stop_js = _re.search(r"^const _STOP_WORD_RE = /\^\(\?:([^)]*)\)", APP, _re.M).group(1)
    hold_js = _re.search(r"^const _HOLD_WORD_RE = /\(\?<!\[\\p\{L\}\\p\{N\}_\]\)\(\?:([^)]*)\)", APP, _re.M).group(1)
    assert stop_js == stop_py
    assert set(hold_js.split("|")) == set(deny_py.split("|"))
    out = eval_js(APP[:APP.rindex("export {")], "['stop', 'Stop!', 'wait, no', 'σταμάτησε', 'Όχι', 'nope.', 'hold  on', 'nothing', 'stopwatch', 'and the weather', 'nonstop'].map(t => _holdWordIn(t) !== null)")
    assert out == [True, True, True, True, True, True, True, False, False, False, False]


# ── §4SB r2 ───────────────────────────────────────────────────────────────


# ── §4SB r2 (operator): a clean reply re-sends the agent's leftovers ──────


# ── §4SB r4: the re-send chain is stoppable ────────────────────────────────


# ── §4SB r5 (client review r4) ─────────────────────────────────────────────


# ── §4SB r6 (client review r5) ─────────────────────────────────────────────


# ── §4SB r7 (client review r6) ─────────────────────────────────────────────


# ── §4SB r8 (client review r7) ─────────────────────────────────────────────


# ── §4SB r9 (client review r8: NITs) ───────────────────────────────────────


