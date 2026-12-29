"""§5BI: the connection to the model. What Splash 1.9.3 is sent (thinking off, date, order, samplers), how many calls it
gets at once, and when the agent notices another model. llama-server keeps what it had."""
import asyncio
import base64
import copy
import http.server
import json
import logging
import re
import threading
from types import SimpleNamespace as NS

import httpx
import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import effort as EF
from ghost_agent.core import engine as E
from ghost_agent.core import llm as L
from ghost_agent.core import model_boot as MB
from ghost_agent.core import model_profile as M
from ghost_agent.utils import logging as GL
from ghost_agent.utils import token_counter as TC

MUSE = {"name": "muse-s", "match": ["muse"], "engine": "splash", "think_off": {"enable_thinking": False},
        "think_off_request": None,
        "effort": {"levels": {"low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh"},
                   "sentence_re": r"Reasoning strength: (\d+)\.", "unmarked": "medium", "in_head": True},
        "dialect": {"history": "native", "think_tags": False, "soft_no_think": ""}}
QWEN4 = {"name": "qwen4-s", "extends": "qwen38", "match": ["qwen4"], "engine": "splash",
         "think_off": {"enable_thinking": False}, "think_off_request": None,
         "effort": {"levels": {"low": "low", "medium": "high", "xhigh": "xhigh"}, "unmarked": "medium", "in_head": True}}
MAIN = "http://127.0.0.1:18088"
TOOL = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]
SYS = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]


@pytest.fixture(autouse=True)
def _clean():
    was, tc, huge = M.main(), TC._CHARS_PER_TOKEN, TC._HUGE_ESTIMATE_TOKENS
    E.set_main("")
    M._request_dialects.clear()
    yield
    E.set_main("")
    M.set_main(was)
    M._request_dialects.clear()
    TC._CHARS_PER_TOKEN, TC._HUGE_ESTIMATE_TOKENS = tc, huge


def _on(profile):
    p = M.from_dict(copy.deepcopy(profile))
    M.set_main(p)
    E.set_main(p.engine)
    return p


@pytest.fixture
def owner():
    """A person's turn (`request_origin_label` says owner)."""
    tok = GL.request_id_context.set("ab12cd34")
    yield
    GL.request_id_context.reset(tok)


# --- thinking off ----------------------------------------------------------------

@pytest.mark.parametrize("prof", [MUSE, QWEN4])
@pytest.mark.parametrize("level", ["", "low", "medium", "high", "xhigh"])
def test_thinking_off_is_the_budget_and_never_another_head(prof, level):
    """Fails where the template's own switch goes along: Qwen4 answers 400 beside a picked level, and on both models
    the first line of the prompt changes, so the whole conversation is read again."""
    p = _on(prof)
    turn = {"messages": SYS, "tools": TOOL, "chat_template_kwargs": {"reasoning_effort": level} if level else {}}
    off = {**turn, "chat_template_kwargs": {**turn["chat_template_kwargs"], **M.no_think_kwargs()}}
    a, b = M.shape_main(turn), M.shape_main(off)
    assert b.pop("thinking_token_budget") == 0
    assert "enable_thinking" not in b["chat_template_kwargs"] and a == b
    if level:
        assert b["chat_template_kwargs"]["reasoning_effort"] == p.effort.levels.get(level, level)


def test_the_booked_level_of_a_thinking_off_call_is_the_one_its_head_has():
    """Fails where the log books "off, rendered low" for a call whose prompt says the picked level."""
    _on(MUSE)
    assert EF.thinking_off_level() is None


def test_a_cap_of_the_callers_own_still_needs_the_switch():
    """Fails where a call that asks not to think, with a cap that is not 0, is left thinking."""
    _on(MUSE)
    w = M.shape_main({"messages": SYS, "chat_template_kwargs": M.no_think_kwargs(), "thinking_token_budget": 64})
    assert w["thinking_token_budget"] == 64 and w["chat_template_kwargs"]["enable_thinking"] is False


def test_a_llama_profile_made_from_a_splash_one_keeps_its_switch():
    """Fails where the child inherits "no switch" and Splash's budget, which llama-server ignores: it would think."""
    base = M.from_dict(copy.deepcopy(MUSE))
    child = M.from_dict({"name": "c", "extends": "muse-s", "engine": "llama"}, {**M.BUILTIN, "muse-s": base})
    w = M.shape({"messages": SYS, "chat_template_kwargs": M.no_think_kwargs()}, child)
    assert w["chat_template_kwargs"] == {"enable_thinking": False} and "thinking_token_budget" not in w


@pytest.mark.parametrize("path", ["/x/some-unknown.gguf", "/x/Qwen3.8-27B.gguf"])
def test_a_model_without_a_file_does_not_think_on_splash_either(path):
    """Fails where a built-in profile runs on Splash: its calls carried the template's switch alone ("a little")."""
    p, _why, _sure = M.choose_main("some-model", path, known=dict(M.BUILTIN), override="", engine="splash")
    w = M.shape({"messages": SYS, "chat_template_kwargs": M.no_think_kwargs()}, p)
    assert w["thinking_token_budget"] == 0 and "enable_thinking" not in w.get("chat_template_kwargs", {})
    q, _why, _sure = M.choose_main("some-model", path, known=dict(M.BUILTIN), override="", engine="llama")
    assert "thinking_token_budget" not in M.shape({"messages": SYS, "chat_template_kwargs": M.no_think_kwargs()}, q)


# --- what a profile may say --------------------------------------------------------

def test_a_splash_profile_sends_only_the_samplers_splash_reads(caplog):
    """Fails where `repeat_penalty` is sent and ignored without a word, where Splash's own name for it is refused, or
    where `top_k: 20.0` loads and every call is a 400."""
    with caplog.at_level(logging.WARNING):
        p = M.from_dict({"name": "s", "engine": "splash", "sampling": {"default": {
            "temperature": 0.7, "top_k": 20.0, "repeat_penalty": 1.1, "dry_multiplier": 0.5, "repetition_penalty": 1.05}}})
    got = p.sampler()
    assert got == {"temperature": 0.7, "top_k": 20, "repetition_penalty": 1.05} and type(got["top_k"]) is int
    assert "dry_multiplier, repeat_penalty" in caplog.text
    with pytest.raises(M.ProfileError):
        M.from_dict({"name": "s", "engine": "splash", "sampling": {"default": {"top_k": 20.5}}})
    with pytest.raises(M.ProfileError):
        M.from_dict({"name": "l", "sampling": {"default": {"repetition_penalty": 1.05}}})
    assert M.from_dict({"name": "l", "sampling": {"default": {"repeat_penalty": 1.1}}}).sampler()["repeat_penalty"] == 1.1


def test_a_cap_under_the_other_engines_name_is_said(caplog):
    """Fails where a Splash profile names llama's cap: the server ignores it, the call thinks, and nobody is told."""
    with caplog.at_level(logging.WARNING):
        p = M.from_dict({"name": "s", "engine": "splash", "think_off_request": {"reasoning_budget_tokens": 0}})
        q = M.from_dict({"name": "l", "engine": "llama", "think_off_request": {"thinking_token_budget": 0}})
    assert p.think_off_request == {"thinking_token_budget": 0} and q.think_off_request == {}
    assert "reasoning_budget_tokens" in caplog.text and "llama does not read thinking_token_budget" in caplog.text


@pytest.fixture
def template_server():
    """A server whose /apply-template answers as ``srv.answer(kwargs)`` says: (status, body)."""
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):                       # Splash, serving a model of a million tokens
            out = {"/v1/models": {"data": [{"id": "some-qwen4", "owned_by": "splash", "context_length": 1048576}]}}.get(self.path)
            data = json.dumps(out or {}).encode()
            self.send_response(200 if out else 404)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            srv.seen.append(body)
            code, out = srv.answer(body.get("chat_template_kwargs") or {})
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.seen, srv.answer = [], lambda kw: (200, {"prompt": "x"})
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_a_profile_whose_template_refuses_thinking_off_is_named_at_the_check(template_server, caplog):
    """Fails where the refusal shows for the first time as a 400 on the owner's report."""
    srv, url = template_server
    prof = M.from_dict({**copy.deepcopy(QWEN4), "engine": "llama", "think_off_request": None})
    srv.answer = lambda kw: ((400, {"error": "Conflicting thinking settings"})
                             if "enable_thinking" in kw and "reasoning_effort" in kw else (200, {"prompt": "x"}))
    with caplog.at_level(logging.WARNING):
        MB._check_template(url, prof, 3.0)
    assert "refuses a call with thinking off at level low" in caplog.text and "Conflicting" in caplog.text
    caplog.clear()
    srv.seen.clear()
    good = M.from_dict(copy.deepcopy(QWEN4))
    with caplog.at_level(logging.WARNING):
        MB._check_template(url, good, 3.0)
    assert not caplog.text and len(srv.seen) == 1 + len(good.effort.levels)
    srv.answer = lambda kw: (404, {})
    with caplog.at_level(logging.WARNING):
        MB._check_template(url, prof, 3.0)
        MB._check_template("http://127.0.0.1:9", prof, 0.2)
    assert not caplog.text


def test_the_boot_tries_the_profile_and_tells_the_counter_its_window(template_server, tmp_path, monkeypatch, caplog):
    """Fails where the check exists and nothing calls it, or where the "exceeds the window" line keeps its old number."""
    srv, url = template_server
    (tmp_path / "p").mkdir()
    # a hand-made "no budget": the template's switch goes along, and this template refuses it
    (tmp_path / "p" / "q.json").write_text(json.dumps({**QWEN4, "think_off_request": {}, "tokenizer": None}))
    monkeypatch.setenv("GHOST_MODEL_PROFILES", str(tmp_path / "p"))
    monkeypatch.setattr(TC, "load_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(MB, "_state", dict(MB._FRESH))
    srv.answer = lambda kw: (400, {"error": "Conflicting"}) if len(kw) > 1 else (200, {"prompt": "x"})
    args = NS(upstream_url=url, model="m", max_context=900000)
    with caplog.at_level(logging.WARNING):
        got = MB.sync(args, tmp_path, boot=True, now=0.0)
    assert got["profile"] == "qwen4-s" and TC._HUGE_ESTIMATE_TOKENS == args.max_context == 900000
    assert caplog.text.count("refuses a call with thinking off at level low") == 1
    MB.sync(args, now=100.0)
    assert caplog.text.count("refuses a call") == 1          # said when chosen, not every minute


# --- the head: no date ---------------------------------------------------------------

def test_the_head_of_a_turn_holds_no_date_on_splash():
    """Fails where Muse's template writes today's date in the first tokens: at midnight every kept prompt is lost. Or
    where a helper's call (a research brief) loses the only line that tells it the day."""
    _on(MUSE)
    turn = {"messages": SYS, "tools": TOOL}
    assert M.shape_main(turn)["chat_template_kwargs"] == {"current_date": ""}
    own = {**turn, "chat_template_kwargs": {"current_date": "2026-01-02"}}
    assert M.shape_main(own)["chat_template_kwargs"]["current_date"] == "2026-01-02"
    assert "chat_template_kwargs" not in M.shape_main({"messages": SYS})
    E.set_main("llama")
    assert "chat_template_kwargs" not in M.shape_main(turn)


@pytest.mark.parametrize("prof", [MUSE, QWEN4])
def test_a_turn_its_report_and_the_warm_up_start_with_one_head(prof):
    """Fails where one of the three is sent with another date line, level or tool list than the others: what is kept
    of the prompt then fits none of them."""
    _on(prof)
    turn = {"model": "m", "messages": SYS, "tools": TOOL, "tool_choice": "auto"}
    warm = {"model": "m", "messages": [SYS[0], {"role": "user", "content": "ok"}], "tools": TOOL, "tool_choice": "auto", "max_tokens": 1}

    def head(p):
        w = M.shape_main(p)
        return w["messages"][0], w["tools"], w.get("chat_template_kwargs")
    assert head(turn) == head(A.report_turn_payload(turn)) == head(warm)


# --- order -----------------------------------------------------------------------------

class _Server:
    """The main server: counts how many calls it holds at once and keeps every body."""

    def __init__(self, hold=0.0):
        self.bodies, self.now, self.most, self.hold, self.props = [], 0, 0, hold, 0
        self.slots, self.fail = None, None

    async def __call__(self, req):
        if req.url.path.endswith("/props"):
            self.props += 1
            return httpx.Response(200, json={"total_slots": self.slots}) if self.slots else httpx.Response(404)
        if self.fail:
            raise self.fail
        self.bodies.append(json.loads(req.content))
        self.now += 1
        self.most = max(self.most, self.now)
        try:
            await asyncio.sleep(self.hold)
        finally:
            self.now -= 1
        if req.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"embedding": [0.0]}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})


def _client(srv, **kw):
    node = [{"url": MAIN, "model": "m"}]
    c = L.LLMClient(MAIN, worker_nodes=node, critic_nodes=node, **kw)
    fake = httpx.AsyncClient(transport=httpx.MockTransport(srv), base_url=MAIN)
    c.http_client = fake
    for n in c.worker_clients + c.critic_clients:
        n["client"] = fake
    return c


def _p():
    return {"model": "m", "messages": list(SYS), "max_tokens": 8}


def test_splash_is_told_which_call_goes_first(owner, monkeypatch):
    """Fails where every call is "normal": background work and the owner's step were read in the order they came."""
    _on(MUSE)
    srv = _Server()

    async def go():
        c = _client(srv)
        await c.chat_completion(_p())
        await c.chat_completion(_p(), use_worker=True)
        await c.chat_completion(_p(), use_worker=True, is_background=True)
        await c.chat_completion({**_p(), "priority": "background"})
        monkeypatch.setattr(L, "_nobody_waits_for_it", lambda: True)
        await c.chat_completion(_p())
    asyncio.run(go())
    assert [b.get("priority") for b in srv.bodies] == ["foreground", None, "background", "background", None]


def test_a_streamed_step_goes_first_too_and_another_server_is_not_told(owner):
    """Fails where only the plain calls carry the order: the turn's steps are streams."""
    _on(MUSE)
    bodies = []

    async def answer(req):
        bodies.append((req.url.host, json.loads(req.content)))
        return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

    async def go():
        c = L.LLMClient(MAIN, coding_nodes=[{"url": "http://192.0.2.1:8081", "model": "x"}])
        c.http_client = httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url=MAIN)
        c.coding_clients[0]["client"] = httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://192.0.2.1:8081")
        for kw in ({}, {"side_main": True}, {"is_background": True}, {"use_coding": True}):
            async for _ in c.stream_chat_completion({**_p(), "stream": True}, **kw):
                pass
    asyncio.run(go())
    assert [(h, b.get("priority")) for h, b in bodies] == [
        ("127.0.0.1", "foreground"), ("127.0.0.1", None), ("127.0.0.1", "background"), ("192.0.2.1", None)]


def test_llama_server_never_gets_a_priority(owner):
    """Fails where the field goes to an engine that does not know it, or to another server than the main one."""
    E.set_main("llama")
    srv = _Server()

    async def go():
        c = _client(srv)
        await c.chat_completion(_p())
        await c.chat_completion({**_p(), "priority": "foreground"}, use_worker=True, is_background=True)
    asyncio.run(go())
    assert all("priority" not in b for b in srv.bodies) and len(srv.bodies) == 2
    E.set_main("splash")
    c = _client(srv)
    other = {"url": "http://192.0.2.1:8081", "model": "x"}
    assert "priority" not in c._for_node({**_p(), "priority": "background"}, other)


# --- how many at once --------------------------------------------------------------------

def _together(c, n=3):
    return asyncio.gather(*[c.chat_completion(_p()) for _ in range(n)])


def test_main_calls_run_side_by_side_on_splash_and_one_by_one_on_llama(owner):
    """Fails where the owner's report waits in the agent for a background call to end, though Splash runs four."""
    for engine, most in (("splash", 3), ("llama", 1)):
        E.set_main(engine)
        srv = _Server(hold=0.05)

        async def go():
            c = _client(srv)
            t = asyncio.ensure_future(_together(c))
            await asyncio.sleep(0.02)
            flying = c._own_inflight(c.upstream_url)
            await t
            return flying, c._own_inflight(c.upstream_url)
        flying, after = asyncio.run(go())
        assert srv.most == most and flying == most and after == 0, engine


def test_embeddings_and_the_generate_route_take_no_turn_on_splash():
    """Fails where one of the other two holders of the lock still makes calls wait for each other."""
    from ghost_agent.api import routes as R

    async def go():
        c = _client(_Server(hold=0.05))
        async with c._main_node_lock:
            if E.is_splash():
                await asyncio.wait_for(c.get_embeddings(["a"]), 2)
            else:
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(c.get_embeddings(["a"]), 0.2)

        async def enter():
            async with R._main_node_request(c, hold_lock=True):
                return c._own_inflight(c.upstream_url)
        async with c._main_node_lock:
            if E.is_splash():
                assert await asyncio.wait_for(enter(), 2) == 2
            else:
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(enter(), 0.2)
    for engine in ("splash", "llama"):
        E.set_main(engine)
        asyncio.run(go())


def test_three_background_calls_leave_room_for_the_requests_own_helper():
    """Fails where the gate has three places, all held by background calls: the owner's check waited in the agent,
    where Splash's order cannot help it."""
    E.set_main("splash")

    async def go():
        srv = _Server()
        c = _client(srv)
        node = c.worker_clients[0]
        async with c._node_slot(node, 1.0), c._node_slot(node, 1.0), c._node_slot(node, 1.0):
            async with c._node_slot(node, 0.2):
                pass
        assert await c._node_capacity(node) < E.ADMITS
        return srv.props
    assert asyncio.run(go()) == 0           # and it is not asked for a route it does not have


def test_a_change_of_engine_forgets_the_old_servers_places():
    """Fails where llama's one slot stays the gate for good after the switch to Splash, or the other way round."""
    async def go():
        srv = _Server()
        srv.slots = 1
        c = _client(srv)
        node = c.worker_clients[0]
        E.set_main("llama")
        async with c._node_slot(node, 1.0):
            with pytest.raises(L.NodeSaturated):
                async with c._node_slot(node, 0.05):
                    pass
        E.set_main("splash")
        async with c._node_slot(node, 1.0), c._node_slot(node, 1.0):
            pass
        E.set_main("llama")
        async with c._node_slot(node, 1.0):
            pass
        assert await c._node_capacity(node) == 1
        return srv.props
    assert asyncio.run(go()) == 2


def test_a_plan_counts_on_no_more_than_splash_runs_at_once():
    """Fails where a fan-out is timed for six calls together on a server that runs four."""
    E.set_main("splash")

    async def go():
        c = _client(_Server())
        async with c._node_slot(c.worker_clients[0], 1.0):
            pass
        seen = {}
        c.node_throughput.plan_worst_of = lambda urls, budget, **kw: seen.update(kw)
        c.plan_distill(30.0, use_worker=True, concurrency=9)
        return seen["concurrency"]
    assert asyncio.run(go()) == E.RUNS_AT_ONCE


def test_a_late_answer_of_splash_does_not_take_the_helpers_away():
    """Fails where a call Splash held back for a more urgent one counts as a fault: three of them closed the pool."""
    slow = httpx.ReadTimeout("", request=httpx.Request("POST", MAIN))
    c, node = NS(upstream_url=MAIN), {"url": MAIN}
    E.set_main("splash")
    assert L._charge_node_fault(c, node, slow, "x") is False
    assert L._charge_node_fault(c, node, httpx.ConnectError("x"), "x") is True
    assert L._charge_node_fault(c, {"url": "http://192.0.2.1:1"}, slow, "x") is True
    E.set_main("llama")
    assert L._charge_node_fault(c, node, slow, "x") is True


# --- the routed check, the warm-up -----------------------------------------------------------

@pytest.mark.parametrize("timeout", [None, 45])         # 45: the answer check, `route`'s only caller today
def test_a_routed_check_inside_a_request_does_not_wait_for_that_request(timeout):
    """Fails where it goes as background work: it parked until the request that waits for it was over, always its
    whole time."""
    from ghost_agent.core.verifier import deferred_verdict_context
    seen = []

    async def go(live, deferred=False):
        c = _client(_Server())
        c.foreground_requests = live

        async def fake(payload, **kw):
            seen.append(kw["is_background"])
            return {"choices": [{"message": {"content": "ok"}}]}
        c.chat_completion = fake
        tok = deferred_verdict_context.set(deferred)
        try:
            await c.route("VERIFY", _p(), fallback=None, timeout=timeout)
        finally:
            deferred_verdict_context.reset(tok)
    asyncio.run(go(1))
    asyncio.run(go(0))
    asyncio.run(go(1, deferred=True))
    assert seen == [False, True, True]


def test_the_head_is_not_warmed_again_on_splash():
    """Fails where each background call costs a warm-up: Splash has no slot the head could have been pushed out of."""
    llm = NS(_head_ref=("x", 1), _head_displaced=True, _head_displaced_early=True, foreground_requests=0, _last_foreground_monotonic=0.0)
    E.set_main("splash")
    assert L.head_rewarm_due(llm, 0.0) is False
    E.set_main("llama")
    assert L.head_rewarm_due(llm, 0.0) is True


# --- another model on the server -------------------------------------------------------------------

def test_another_model_is_looked_for_while_a_request_runs(monkeypatch):
    """Fails where only the head warm-up looks: never while a request is live, not at all with the re-warm off."""
    looks = []

    async def go():
        ag = NS(context=NS(llm_client=NS(foreground_requests=1)))

        async def look():
            looks.append(1)
        ag._model_resync = look

        async def sleep(s):
            assert 0 < s <= 60
            if len(looks) == 3:
                raise asyncio.CancelledError
        with pytest.raises(asyncio.CancelledError):
            await A.GhostAgent.watch_model_loop(ag, sleep=sleep)
    asyncio.run(go())
    assert len(looks) == 3


def test_the_watch_starts_with_the_rewarm_off(monkeypatch):
    """Fails where GHOST_MAIN_PREFIX_REWARM_S=0 also stops the look for another model."""
    from ghost_agent import main as MAIN_MOD
    monkeypatch.setenv("GHOST_MAIN_PREFIX_REWARM_S", "0")

    async def go():
        ran = asyncio.Event()

        async def loop():
            ran.set()
        t = MAIN_MOD._spawn_model_watch(NS(context=NS(llm_client=NS(upstream_url=MAIN)), watch_model_loop=loop))
        await asyncio.wait_for(ran.wait(), 2)
        await t
        assert MAIN_MOD._spawn_model_watch(NS(context=NS(llm_client=None))) is None
    asyncio.run(go())


def test_the_agent_starts_the_watch_at_boot(monkeypatch):
    """Fails where the loop exists and the boot does not start it."""
    import os
    from unittest.mock import AsyncMock, MagicMock, patch
    from ghost_agent.main import lifespan
    from tests.helpers import scratch_dir
    app = MagicMock()
    app.state.args.no_memory, app.state.args.upstream_url, app.state.args.api_key = True, MAIN, "k"
    app.state.context.tor_proxy = None
    app.state.context.memory_dir = os.path.join(scratch_dir("home"), "memory")
    ag = MagicMock()
    ag.biological_watchdog = AsyncMock(side_effect=asyncio.sleep)
    ag.context.llm_client.upstream_url = MAIN
    ran = []

    async def loop():
        ran.append(1)
    ag.watch_model_loop = loop

    async def go():
        async with lifespan(app):
            await asyncio.sleep(0.05)
    with patch("ghost_agent.main.LLMClient") as client, \
            patch("ghost_agent.main.importlib.util.find_spec", return_value=False), \
            patch("ghost_agent.main.ProfileMemory"), patch("ghost_agent.main.GraphMemory"), \
            patch("ghost_agent.main.GhostAgent", return_value=ag):
        client.return_value.close = AsyncMock()
        asyncio.run(go())
    assert ran == [1]


def test_a_request_keeps_the_call_format_it_began_with():
    """Fails where the model changes in the middle of a request and its next step explains one call format above a
    history written in another. What the server is sent follows the server at once."""
    _on(QWEN4)
    old = M.main().dialect
    tok = GL.request_id_context.set("r-1")
    try:
        assert M.dialect() == old
        _on(MUSE)
        assert M.main().dialect != old and M.dialect() == old
        GL.request_id_context.set("r-2")
        assert M.dialect() == M.main().dialect
        # a scheduled task has the same id every time: a new run begins anew
        GL.request_id_context.set("r-1")
        A.GhostAgent._state_anchor_reset(NS(context=NS()), "r-1")
        assert M.dialect() == M.main().dialect
        GL.request_id_context.set("SYSTEM")
        assert M.dialect() == M.main().dialect
        _on(QWEN4)
        assert M.dialect() == M.main().dialect
    finally:
        GL.request_id_context.reset(tok)


# --- counts ----------------------------------------------------------------------------------------

DENSE_TEXTS = {        # invented text → its tokens by Splash's own Qwen4 tokenizer (counted once, 12-29)
    'csv of floats': ("\n".join(",".join(f"{(i * 7919 % 100000) / 100:.4f}" for i in range(j, j + 8)) for j in range(200)), 14223),
    'single digits, tabs': ("\n".join("\t".join(str((i * j) % 10) for i in range(20)) for j in range(100)), 3999),
    'iostat': ("\n".join(f"sda {i * 37 % 9900 / 100:8.2f} {i * 53 % 99900 / 100:10.2f} {i * 7 % 100 / 100:6.2f}" for i in range(200)), 4563),
    'web log': ("\n".join(f'10.0.{i % 255}.7 - - [14/Mar/2026:09:{i % 60:02}:01 +0000] "GET /api/{i * 911:06x} HTTP/1.1" 200 {i}' for i in range(200)), 12305),
    'base64': (base64.b64encode(bytes((i * i * 31 + i * 7) % 251 for i in range(3000))).decode(), 2932),
    'chinese': ("服务器回答得很晚，因为另一个请求占用了它的位置。" * 40, 520),
    'emoji': ("🙂🚀🔥🎉 " * 100, 1001),
    'signs': ("".join("{}[]()<>;:,.!@#$%^&*-+=/|"[(i * i * 7 + i * 3) % 25] for i in range(2000)), 1200),
}


@pytest.mark.parametrize("name", sorted(DENSE_TEXTS))
def test_dense_text_is_not_counted_far_below_its_size(name):
    """Fails where the fallback counts characters only, or gives no weight to what separates numbers: a number table
    counted 31 % of its real size on Qwen4, base64 43 %, emoji 20 %, so a large file "fits"."""
    TC._CHARS_PER_TOKEN = 3.184
    text, real = DENSE_TEXTS[name]
    assert 0.8 * real <= TC._chars_estimate(text) <= 1.25 * real


def test_plain_text_and_code_are_counted_as_before():
    """Fails where the weights for dense text swell ordinary text, whose estimate is already on the high side."""
    TC._CHARS_PER_TOKEN = 3.184
    text = "Plain words, no figures in them; a (short) aside, too. " * 40
    assert TC._chars_estimate(text) == int(len(text) / 3.184)
    code = "def load(path, limit=100):\n    rows = [r for r in read(path) if r['ok']]\n    return rows[:limit]\n" * 40
    assert len(code) / 3.184 <= TC._chars_estimate(code) <= 1.1 * len(code) / 3.184
    for run in ("x" * 5000, "=" * 5000, "-+" * 2500):          # a run of one or two signs is cheap in every tokenizer
        assert TC._chars_estimate(run) == int(5000 / 3.184)
    assert TC._chars_estimate("") == 0 and TC._chars_estimate("1中" * 500) == 1300     # a sign in two sets: never below their sum


def test_the_too_large_line_names_the_window_in_force(caplog):
    """Fails where the log speaks of a window of 131072 on a model with a million."""
    TC.set_window(1000)

    class Enc:
        def encode(self, t, **k):
            return [0] * len(t)
    with caplog.at_level(logging.INFO, logger=TC._logger.name):
        was = TC.TOKEN_ENCODER
        TC.TOKEN_ENCODER = Enc()
        try:
            TC._encoder_count("x" * 1500)
        finally:
            TC.TOKEN_ENCODER = was
    assert "1000" in caplog.text


# --- the probe tool ---------------------------------------------------------------------------------

def test_probe_model_offers_a_second_model_only_where_there_is_one():
    """Fails where the tool promises "a different model" and the call it leads to always answers with an error."""
    from ghost_agent.tools import registry as R

    def tool(same):
        ctx = NS(llm_client=NS(_served_on_main_box=lambda served: same, image_gen_clients=None), args=NS())
        return next(t["function"] for t in R.get_active_tool_definitions(ctx, serve_tuned=False)
                    if t["function"]["name"] == "probe_model")
    one, two = tool(True), tool(False)
    assert "worker" not in json.dumps(one) and "worker" in json.dumps(two)
    assert "node" in two["parameters"]["properties"] and json.dumps(one) == json.dumps(tool(True))
