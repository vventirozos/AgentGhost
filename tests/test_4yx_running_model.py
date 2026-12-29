"""§4YX: the agent can look up which model, server program and context window it runs on. Before, nothing it could read
said so, and it named the previous ones."""
import asyncio
import types

import pytest

from ghost_agent.core import engine, model_boot
from ghost_agent.core import model_profile as mp
from ghost_agent.core import self_knowledge as sk
from ghost_agent.tools import health_internals as hi
from ghost_agent.tools import introspect as I
from ghost_agent.utils import logging as ulog

SPLASH = {"model_path": "/models/Tern-2-30B-Q4_K_M.gguf", "engine": "splash", "n_ctx": 1048576}
LLAMA = {"model_path": "/models/Heron-00001-of-00002.gguf", "n_ctx": 524288}
TERN = "Tern-2-30B-Q4_K_M, served by Splash, context window 1,048,576 tokens"
HERON = "Heron, served by llama-server (llama.cpp), context window 524,288 tokens"
ARGS = types.SimpleNamespace(upstream_url="http://main:1/v1")
NOW = " (its server said so just now)"


@pytest.fixture(autouse=True)
def _clean():
    before = engine.main()
    model_boot.reset()
    yield
    model_boot.reset()
    engine.set_main(before)


@pytest.fixture
def server(monkeypatch):
    """The main server: ``says`` is its answer now, ``asked`` the addresses asked."""
    srv = types.SimpleNamespace(says=dict(SPLASH), asked=[])

    def probe(base, timeout=3.0):
        srv.asked.append(base)
        if isinstance(srv.says, Exception):
            raise srv.says
        return dict(srv.says)
    monkeypatch.setattr(mp, "probe_server", probe)
    model_boot._state["booted"] = True
    return srv


@pytest.mark.parametrize("says,text", [
    (SPLASH, TERN), (LLAMA, HERON), ({**LLAMA, "n_ctx": 0}, "Heron, served by llama-server (llama.cpp)")])
def test_what_runs_is_said_as_the_server_says_it(server, says, text):
    server.says = says
    assert model_boot.running_now(ARGS) == text + NOW and server.asked == ["http://main:1"]


def test_after_a_switch_the_new_model_is_named_before_any_resync(server):
    model_boot._state["seen"] = dict(SPLASH)
    model_boot._state["last"] = {"server_model": "Tern-2-30B-Q4_K_M.gguf", "engine": "splash", "n_ctx": 1048576}
    server.says = LLAMA
    assert model_boot.running_now(ARGS) == HERON + NOW


def test_a_server_that_does_not_say_leaves_the_last_known_said_as_that(server):
    server.says = {}
    assert model_boot.running_now(ARGS) == ""                       # nothing was ever named: nothing is claimed
    model_boot._state["seen"] = dict(SPLASH)
    assert model_boot.running_now(ARGS) == f"not known now, its server did not say; the last known was {TERN}"
    server.says = RuntimeError("x")
    assert model_boot.running_now(ARGS) == ""


def test_no_server_is_asked_before_a_boot(server):
    model_boot.reset()
    assert model_boot.running_now(ARGS) == "" and server.asked == []


def _ctx(tmp_path=None):
    breaker = types.SimpleNamespace(get_status=lambda: {})
    llm = types.SimpleNamespace(circuit_breaker=breaker, upstream_url="http://main:1",
                                worker_clients=[{"url": "http://node-a:1"}])
    return types.SimpleNamespace(llm_client=llm, args=ARGS, memory_dir=tmp_path)


async def _surfaces(monkeypatch):
    monkeypatch.setattr(hi, "SECTIONS", [s for s in hi.SECTIONS if s[0] == "Models"])
    lines, problems, _ = await hi.internals_report(_ctx())
    assert problems == []
    monkeypatch.setattr(I, "_overview_selfhood", lambda *a, **k: "")
    monkeypatch.setattr(I, "_overview_matters", lambda *a, **k: "")
    monkeypatch.setattr(I, "_overview_owner", lambda *a, **k: "")
    return lines[0], await I._render_overview(None, _ctx())


async def test_the_health_check_and_the_overview_name_it(server, monkeypatch):
    for text in await _surfaces(monkeypatch):
        assert f"main model answering (it is writing this): {TERN}{NOW}; " in text


async def test_without_a_known_model_both_read_as_before(server, monkeypatch):
    server.says = {}
    for text in await _surfaces(monkeypatch):
        assert "main model answering (it is writing this); " in text


async def test_a_reply_others_read_does_not_name_it(server, monkeypatch):
    monkeypatch.setattr(ulog, "reply_is_public", lambda: True)
    for text in await _surfaces(monkeypatch):
        assert "main model answering (it is writing this); " in text and "Tern" not in text


async def test_a_stuck_server_does_not_hold_the_report(monkeypatch):
    async def late(coro, timeout):
        coro.close()
        raise asyncio.TimeoutError
    from ghost_agent.utils import aio
    monkeypatch.setattr(aio, "wait_for", late)
    assert await I.running_model(_ctx()) == ""
    model_boot._state["seen"] = dict(SPLASH)                        # slow is not silent: the last known one is said
    assert await I.running_model(_ctx()) == f"not known now, its server did not say; the last known was {TERN}"


@pytest.mark.parametrize("section", ["", "performance"])
async def test_the_manual_says_it_first_and_over_its_own_pages(server, monkeypatch, tmp_path, section):
    monkeypatch.setattr(sk, "system_dir_from_memory_dir", lambda d: tmp_path)
    monkeypatch.setattr(sk, "not_configured_here", lambda c: "")     # §5BH: a line of its own, tests/test_5bh_rest.py
    monkeypatch.setattr(sk, "manual_overview", lambda d: "My manual (v1).\n\nI run Heron.")
    monkeypatch.setattr(sk, "manual_section", lambda d, s: "My manual (v1).\n\nI run Heron.")
    lines = str(await I._render_self_knowledge("manual", _ctx(tmp_path), section=section)).split("\n")
    assert lines[0] == "My manual (v1)." and TERN in lines[1] and "wins over" in lines[1]
    assert lines[2:] == ["", "I run Heron."]
    server.says = {}
    text = str(await I._render_self_knowledge("manual", _ctx(tmp_path), section=section))
    assert text == "My manual (v1).\n\nI run Heron."
