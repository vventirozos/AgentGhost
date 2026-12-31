"""Web client "fix first" batch (2026-09-11) — eight user-visible defects.

Each section names the WORLD in which its test fails (the pre-fix code, or
the obvious regression), and the behavioural ones are EXECUTED under node
or against the FastAPI app rather than matched as text — a text pin over
this file's own vocabulary would pass with `if (false)` around every fix.

  1. Blank bubble while reasoning   — the typing dots stayed until the first
     VISIBLE character, not the first chunk (which opens a <think> block).
  2. Retry / regenerate / edit      — cut the conversation at a known
     history index, refill the composer, optionally resend.
  3. IME Enter                      — a composing Enter must not send.
  4. Global dblclick preventDefault — deleted (pin the deletion).
  5. Scroll-jacking                 — only the user's own message scrolls
     unconditionally; other appends follow only while pinned.
  6. Notification permission        — no prompt on the first click anywhere;
     an explicit control reads a three-world state.
  7. SSE heartbeat                  — a parked reader emits a comment frame
     every SSE_PING_S, which also recovers a lost wake.
  8. Stop is one call               — the proxy mints X-Request-ID, sends it
     upstream and on the response, and /api/chat/cancel cancels the agent.
"""

import asyncio
import re
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.helpers import eval_js, extract_js_function, strip_js_comments

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import interface.server as server  # noqa: E402


# A minimal element: classList, dataset, children, textContent/innerHTML.


# ═══════════════════════════════════════════════════════════════════════════
# 1. The bubble reveals on the first VISIBLE character
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# 2. Retry / regenerate / edit-and-resend
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# 3. Composer keydown: IME guard + ArrowUp recall
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# 4. The document-wide dblclick guard is gone (pin the deletion)
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# 5. Reading position: follow only while pinned
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# 6. Notification permission behind an explicit control
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# 7. SSE heartbeat on a parked reader
# ═══════════════════════════════════════════════════════════════════════════

def _task(**over):
    t = {"buffer": [], "buffer_size": 0, "done": False, "error": None,
         "truncated": False, "new_data_event": asyncio.Event()}
    t.update(over)
    return t


async def _next(gen, timeout=2.0):
    return await asyncio.wait_for(gen.__anext__(), timeout)


class TestHeartbeat:
    @pytest.mark.asyncio
    async def test_a_silent_task_emits_a_ping_within_the_interval(self, monkeypatch):
        """FAILS pre-fix: the reader awaited the event with no timeout, so
        the test's own 2s bound expired with NO bytes on the wire."""
        monkeypatch.setattr(server, "SSE_PING_S", 0.05)
        t = _task()
        gen = server._relay_task_stream(t, 0)
        first = await _next(gen)
        assert first == b": ping\n\n"
        # Then real data, then the terminal break.
        t["buffer"].append(b"data: {}\n\n")
        t["new_data_event"].set()
        assert await _next(gen) == b"data: {}\n\n"
        t["done"] = True
        t["new_data_event"].set()
        with pytest.raises(StopAsyncIteration):
            await _next(gen)

    @pytest.mark.asyncio
    async def test_ping_is_an_sse_comment_the_client_skips(self):
        """The bundled client keeps only `data:` lines; a comment frame must
        parse to nothing. Mirrors app.js: `if (!trimmedLine.startsWith("data: ")) continue`."""
        frame = b": ping\n\n".decode()
        kept = [ln for ln in frame.split("\n") if ln.strip() and ln.strip().startswith("data: ")]
        assert kept == []

    @pytest.mark.asyncio
    async def test_a_lost_wake_is_recovered_by_the_next_ping(self, monkeypatch):
        """Two readers share ONE Event. If reader B clears it between reader
        A's clear and wait, A misses the set. Pre-fix A parked forever (a
        permanent spinner); now the ping timeout re-checks the buffer."""
        monkeypatch.setattr(server, "SSE_PING_S", 0.05)
        t = _task()
        gen = server._relay_task_stream(t, 0)
        # Let A reach its wait().
        pending = asyncio.ensure_future(gen.__anext__())
        await asyncio.sleep(0.01)
        # Producer appends and sets; "reader B" clears immediately after.
        t["buffer"].append(b"data: late\n\n")
        t["new_data_event"].set()
        t["new_data_event"].clear()
        got = await asyncio.wait_for(pending, 2.0)
        if got == b": ping\n\n":          # a ping may land first
            got = await _next(gen)
        assert got == b"data: late\n\n"

    @pytest.mark.asyncio
    async def test_wait_helper_reports_timeout_vs_wake(self, monkeypatch):
        t = _task()
        assert await server._wait_for_new_data(t, timeout=0.02) is False
        t["new_data_event"].set()
        assert await server._wait_for_new_data(t, timeout=0.5) is True

    def test_both_readers_use_the_shared_relay(self):
        import inspect
        src = inspect.getsource(server.chat_proxy) + inspect.getsource(server.chat_resume_proxy)
        assert src.count("_relay_task_stream(task, ") == 2
        assert 'await task["new_data_event"].wait()' not in src, "an unbounded wait is back"

    def test_default_interval_is_env_tunable_and_sane(self):
        assert 5.0 <= server.SSE_PING_S <= 30.0

    @pytest.mark.asyncio
    async def test_resume_offset_is_clamped_not_trusted(self):
        t = _task(buffer=[b"a", b"b"], done=True)
        out = [c async for c in server._relay_task_stream(t, 99)]
        assert out == []
        out = [c async for c in server._relay_task_stream(t, -5)]
        assert out == [b"a", b"b"]

    @pytest.mark.asyncio
    async def test_terminal_markers_still_ride_the_relay(self):
        t = _task(done=True, truncated=True, truncated_reason="per-task buffer cap exceeded")
        out = b"".join([c async for c in server._relay_task_stream(t, 0)])
        assert b"BufferCapExceeded" in out
        t = _task(done=True, error="agent returned HTTP 503")
        out = b"".join([c async for c in server._relay_task_stream(t, 0)])
        assert b"503" in out


# ═══════════════════════════════════════════════════════════════════════════
# 8. Stop is one call: proxy-minted request id, cancel reaches the agent
# ═══════════════════════════════════════════════════════════════════════════

def _fake_stream_client(chunks=(b"data: {}\n\n",)):
    resp = MagicMock()
    resp.raise_for_status = MagicMock()

    async def _aiter(*a, **k):
        for c in chunks:
            yield c
    resp.aiter_bytes = MagicMock(side_effect=_aiter)
    ctx = AsyncMock()
    ctx.__aenter__.return_value = resp
    ctx.__aexit__.return_value = None
    client = MagicMock()
    client.stream = MagicMock(return_value=ctx)
    return client


class TestStopIsOneCall:
    @pytest.mark.asyncio
    async def test_proxy_mints_the_id_sends_it_upstream_and_exposes_it(self):
        """FAILS pre-fix: no X-Request-ID anywhere — the id was born inside
        the agent and surfaced on the first content frame, after the
        thinking phase, i.e. exactly when Stop gets pressed."""
        client = _fake_stream_client()
        req = MagicMock()
        req.json = AsyncMock(return_value={"stream": True, "messages": [{"role": "user", "content": "hi"}]})
        req.headers = {}
        with patch.object(server, "_get_http_client", return_value=client):
            response = await server.chat_proxy(req)
            async for _ in response.body_iterator:
                pass
        task_id = response.headers["x-task-id"]
        rid = response.headers["x-request-id"]
        try:
            assert re.fullmatch(r"[0-9a-f]{8}", rid), rid
            assert "X-Request-ID" in response.headers["access-control-expose-headers"]
            _, kwargs = client.stream.call_args
            assert kwargs["headers"]["X-Request-ID"] == rid, "the agent was not told the id"
            assert server.active_chat_tasks[task_id]["request_id"] == rid
        finally:
            server.active_chat_tasks.pop(task_id, None)

    @pytest.mark.asyncio
    async def test_cancel_cancels_the_agent_turn_by_the_minted_id(self):
        tid = "fix-first-cancel"
        server.active_chat_tasks[tid] = _task(request_id="abcd1234", background_task=MagicMock())
        post = AsyncMock(return_value=MagicMock(status_code=200, json=lambda: {"cancelled": True, "request_id": "abcd1234"}))
        client = MagicMock(post=post)
        try:
            with patch.object(server, "_get_http_client", return_value=client):
                out = await server.chat_cancel_proxy(tid)
            assert out["status"] == "cancelled" and out["request_id"] == "abcd1234"
            assert out["agent"]["cancelled"] is True
            args, kwargs = post.call_args
            assert args[0].endswith("/api/turn/cancel")
            assert kwargs["json"] == {"request_id": "abcd1234"}
            assert kwargs["headers"]["X-Ghost-Key"] == server.GHOST_API_KEY
            t = server.active_chat_tasks[tid]
            assert t["done"] and t["cancelled"] and t["new_data_event"].is_set()
        finally:
            server.active_chat_tasks.pop(tid, None)

    @pytest.mark.asyncio
    async def test_a_refused_cancel_is_reported_not_swallowed(self):
        tid = "fix-first-refused"
        server.active_chat_tasks[tid] = _task(request_id="abcd1234", background_task=None)
        post = AsyncMock(return_value=MagicMock(status_code=404, json=lambda: {"cancelled": False, "detail": "no such turn"}))
        try:
            with patch.object(server, "_get_http_client", return_value=MagicMock(post=post)):
                out = await server.chat_cancel_proxy(tid)
            assert out["agent"]["cancelled"] is False
            assert out["agent"]["status_code"] == 404
            assert out["agent"]["detail"] == "no such turn"
        finally:
            server.active_chat_tasks.pop(tid, None)

    @pytest.mark.asyncio
    async def test_a_transport_failure_is_reported_not_raised(self):
        tid = "fix-first-down"
        server.active_chat_tasks[tid] = _task(request_id="abcd1234", background_task=None)
        post = AsyncMock(side_effect=ConnectionError())
        try:
            with patch.object(server, "_get_http_client", return_value=MagicMock(post=post)):
                out = await server.chat_cancel_proxy(tid)
            assert out["agent"]["cancelled"] is False
            assert out["agent"]["error"], "an empty str(e) left the client with no reason"
        finally:
            server.active_chat_tasks.pop(tid, None)

    @pytest.mark.asyncio
    async def test_a_legacy_task_without_an_id_keeps_the_old_shape(self):
        tid = "fix-first-legacy"
        server.active_chat_tasks[tid] = _task(background_task=None)
        post = AsyncMock()
        try:
            with patch.object(server, "_get_http_client", return_value=MagicMock(post=post)):
                out = await server.chat_cancel_proxy(tid)
            assert out == {"status": "cancelled"}
            post.assert_not_awaited()
        finally:
            server.active_chat_tasks.pop(tid, None)

    def test_task_state_exposes_the_id(self):
        from fastapi.testclient import TestClient
        tid = "fix-first-state"
        server.active_chat_tasks[tid] = _task(request_id="abcd1234")
        try:
            r = TestClient(server.app).get(f"/api/chat/task/{tid}/state",
                                           headers={"X-Ghost-Key": server.GHOST_API_KEY})
            assert r.json()["request_id"] == "abcd1234"
        finally:
            server.active_chat_tasks.pop(tid, None)


# ═══════════════════════════════════════════════════════════════════════════
# Cache-bust: every touched module moved (the manifest test pins content)
# ═══════════════════════════════════════════════════════════════════════════


