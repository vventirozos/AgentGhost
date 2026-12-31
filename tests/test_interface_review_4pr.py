"""§4PR (2026-10-17) — web client review: the defects four fresh-eye readers
found in app.js, the console modules, the service worker, the stylesheet
and interface/server.py (the faces are pinned in
test_interface_face_review_4pr.py).

Executed where the logic is reachable (node, Playwright Chromium, the
FastAPI TestClient); a few ORDER checks read the source where the code sits
inside a 5,000-line closure no harness boots.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.helpers import eval_js, extract_js_function

_ROOT = Path(__file__).resolve().parent.parent
_STATIC = _ROOT / "interface" / "static"


def _js(name: str) -> str:
    return (_STATIC / name).read_text(encoding="utf-8")


# ── CRIT: mermaid runs in the sandboxed frame, never in the key's document ──

# one statement: in the sandbox `top.PWNED=` throws (cross-origin); in the
# host document it lands on window


# ── app.js behaviour ─────────────────────────────────────────────────────


# ── console modules ─────────────────────────────────────────────────────


def test_the_service_worker_precaches_from_the_network():
    sw = _js("sw.js")
    i = sw.index("self.addEventListener('install'")
    assert "cache: 'reload'" in sw[i:sw.index("});", i)]


# ── server ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client(monkeypatch_module=None):
    import os
    os.environ.setdefault("GHOST_API_KEY", "testkey")
    import sys
    sys.path.insert(0, str(_ROOT / "interface"))
    import interface.server as server
    from fastapi.testclient import TestClient
    return TestClient(server.app), server


def _h(server):
    return {"X-Ghost-Key": server.GHOST_API_KEY}


def test_a_malformed_stt_upload_is_a_400(client):
    c, server = client
    r = c.post("/api/stt", headers={**_h(server), "Content-Type": "multipart/form-data"}, content=b"x")
    assert r.status_code == 400, r.text


def test_tts_rejects_non_string_text(client):
    c, server = client
    r = c.post("/api/tts", headers=_h(server), json={"text": ["x"]})
    assert r.status_code == 400


@pytest.mark.parametrize("keys", ["abc", ["a"], {"p256dh": 1, "auth": "x"}, {"p256dh": "x"}])
def test_push_subscriptions_need_string_keys(keys, tmp_path, monkeypatch):
    import interface.webpush_notify as wp
    monkeypatch.setattr(wp, "_load_subs", lambda: {})
    saved = []
    monkeypatch.setattr(wp, "_save_subs", lambda s: saved.append(s))
    assert wp.add_subscription({"endpoint": "https://web.push.apple.com/x", "keys": keys}) is False
    assert not saved


def test_a_stored_subscription_carries_only_what_a_send_needs(monkeypatch):
    import interface.webpush_notify as wp
    monkeypatch.setattr(wp, "_load_subs", lambda: {})
    saved = []
    monkeypatch.setattr(wp, "_save_subs", lambda s: saved.append(s))
    assert wp.add_subscription({"endpoint": "https://web.push.apple.com/x",
                                "keys": {"p256dh": "p", "auth": "a"}, "junk": "x" * 10}) is True
    assert saved[0]["https://web.push.apple.com/x"] == {
        "endpoint": "https://web.push.apple.com/x", "keys": {"p256dh": "p", "auth": "a"}}


@pytest.mark.parametrize("size", [2 * 1024 * 1024, 1024 * 1024 + 10])
def test_a_long_log_line_does_not_kill_the_stream(tmp_path, monkeypatch, size):
    """Fails where one line over 64 KiB raised out of the tail loop."""
    import asyncio
    import interface.server as server
    log = tmp_path / "agent.log"
    # 2 MiB: dropped before its newline arrives; limit+10: its newline
    # arrives in the chunk that crosses the limit
    log.write_text("first\n" + "x" * size + "\nafter\n", encoding="utf-8")
    monkeypatch.setattr(server, "AGENT_LOG_PATH", str(log))
    got = []

    class _WS:
        async def send_text(self, m):
            got.append(json.loads(m)["content"])
    monkeypatch.setattr(server, "connected_websockets", {_WS()})

    async def run():
        t = asyncio.create_task(server._log_streamer_once())
        for _ in range(100):
            await asyncio.sleep(0.05)
            if "after" in got:
                break
        t.cancel()
        try:
            await t
        except (asyncio.CancelledError, Exception):
            pass
    # its own thread: a sync-Playwright fixture in this module may hold a
    # running loop on the test thread
    import threading
    th = threading.Thread(target=lambda: asyncio.run(run()))
    th.start()
    th.join(30)
    assert "first" in got and "after" in got
    # r2: no fragment of the over-long line reaches the console
    assert got == ["first", "after"], [g[:20] for g in got]


def test_a_long_line_is_shortened_for_the_console(tmp_path, monkeypatch):
    import asyncio, threading
    import interface.server as server
    log = tmp_path / "agent.log"
    log.write_text("y" * 100_000 + "\nend\n", encoding="utf-8")
    monkeypatch.setattr(server, "AGENT_LOG_PATH", str(log))
    got = []

    class _WS:
        async def send_text(self, m):
            got.append(json.loads(m)["content"])
    monkeypatch.setattr(server, "connected_websockets", {_WS()})

    async def run():
        t = asyncio.create_task(server._log_streamer_once())
        for _ in range(100):
            await asyncio.sleep(0.05)
            if "end" in got:
                break
        t.cancel()
        try:
            await t
        except (asyncio.CancelledError, Exception):
            pass
    th = threading.Thread(target=lambda: asyncio.run(run()))
    th.start()
    th.join(30)
    assert got[-1] == "end" and got[0].endswith("[truncated]") and len(got[0]) < 20_000


def test_a_client_that_drops_mid_upload_is_a_400():
    import asyncio
    import interface.server as server
    from starlette.requests import ClientDisconnect

    class _Req:
        async def form(self):
            raise ClientDisconnect()
    import threading
    box = {}
    th = threading.Thread(target=lambda: box.setdefault("r", asyncio.run(server.stt_proxy(_Req()))))
    th.start()
    th.join(30)
    assert box["r"].status_code == 400


# ── review round 4: the network-error resume vs the recovery ─────────────


