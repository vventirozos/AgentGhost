"""§4ZR (2026-12-23): a worker-pool job may reason at a level its model's profile names.

Every worker job has run with reasoning off since 2026-07 (the worker was a
4B model that spent its whole token budget thinking). The worker pool now may
point at the main server, a large model, and for one job that is the wrong
setting: on 60 recorded web pages Muse with reasoning off answered "nothing
relevant" on 5 of the 21 pages that held the facts asked for, and at the level
"low" on 2 (the helper model it replaces: 2). So a profile may give a job (its `task_label`) an effort level;
a job it does not name, and every job on a model whose profile names none,
is sent exactly as before.
"""
import asyncio
import json
import os
import sys

import httpx
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from ghost_agent.core import llm as L
from ghost_agent.core import model_profile as M

EFFORT = {"kwarg": "reasoning_effort", "levels": {"low": "low", "medium": "medium", "high": "high"}}
#: a model whose own word for the agent's "low" is "minimal", under its own template variable
OWN_WORDS = {"kwarg": "strength", "levels": {"low": "minimal", "medium": "normal"}}


def _profile(**extra):
    return M.from_dict({"name": "big", "match": ["big"], "effort": EFFORT, **extra})


BIG = _profile(worker_effort={"web summary": "low"})


# --- 1. the profile field ---------------------------------------------------------

def test_no_profile_that_ships_names_a_level():
    """Qwen, Gemma and the generic profile send worker jobs as they always did."""
    assert M.GENERIC.worker_effort == {}
    assert all(p.worker_effort == {} for p in M.BUILTIN.values())


def test_a_profile_file_names_a_level_per_job():
    assert BIG.worker_effort == {"web summary": "low"}
    assert _profile().worker_effort == {}
    assert _profile(worker_effort=None).worker_effort == {}


@pytest.mark.parametrize("bad", [
    "low",                              # not a map
    ["web summary"],
    {"web summary": "none"},            # not one of the agent's levels
    {"web summary": "LOW"},
    {"web summary": 1},
    {"web summary": None},
    {"": "low"},                        # no job
    {" web summary": "low"},            # a label that could never equal a task label
    {"x" * 61: "low"},
    {"web summary": "xhigh"},           # a level this profile's effort does not have
])
def test_a_malformed_map_refuses_the_profile(bad):
    with pytest.raises(M.ProfileError):
        _profile(worker_effort=bad)


def test_a_level_needs_an_effort_to_be_said_in():
    with pytest.raises(M.ProfileError):
        M.from_dict({"name": "big", "effort": None, "worker_effort": {"web summary": "low"}})


def test_the_map_is_inherited_and_checked_against_the_effort_the_child_ends_with():
    known = {**M.BUILTIN, "big": BIG}
    child = M.from_dict({"name": "big-2", "extends": "big", "match": ["big2"]}, known)
    assert child.worker_effort == {"web summary": "low"}
    assert M.from_dict({"name": "big-2", "extends": "big", "worker_effort": {}}, known).worker_effort == {}
    with pytest.raises(M.ProfileError):         # the child's effort has no "low" left for the inherited job
        M.from_dict({"name": "big-2", "extends": "big",
                     "effort": {"kwarg": "reasoning_effort", "levels": {"medium": "medium"}}}, known)
    with pytest.raises(M.ProfileError):
        M.from_dict({"name": "big-2", "extends": "big", "effort": None}, known)


# --- 2. what one job is asked ----------------------------------------------------

def test_a_named_job_gets_its_level_and_room_to_reason():
    p = {"max_tokens": 768, "messages": []}
    assert M.set_worker_thinking(p, BIG, "web summary") == "low"
    assert p["chat_template_kwargs"] == {M.EFFORT_KEY: "low"}          # no thinking-off switch beside it
    assert p["max_tokens"] == 768 + M.WORKER_THINK_ROOM
    assert not M.is_no_think(p)


@pytest.mark.parametrize("label", ["progress", "memory extract", "web summary recheck", "Web Summary", "", None])
def test_any_other_job_does_not_reason(label):
    p = {"max_tokens": 60}
    assert M.set_worker_thinking(p, BIG, label) == ""
    assert M.is_no_think(p) and p["max_tokens"] == 60 and M.EFFORT_KEY not in p["chat_template_kwargs"]


@pytest.mark.parametrize("profile", [None, M.GENERIC, M.BUILTIN["gemma"], _profile()])
def test_a_model_that_names_no_job_is_asked_what_it_always_was(profile):
    p, before = {"max_tokens": 768}, {"max_tokens": 768}
    M.set_no_think(before)
    assert M.set_worker_thinking(p, profile, "web summary") == ""
    assert p == before


@pytest.mark.parametrize("own", [{M.THINK_KEY: False}, {M.THINK_KEY: True}, {M.EFFORT_KEY: "high"}])
def test_the_callers_own_choice_stands(own):
    p, before = {"max_tokens": 768, "chat_template_kwargs": dict(own)}, \
                {"max_tokens": 768, "chat_template_kwargs": dict(own)}
    M.set_no_think(before)                                               # what the worker leg did before §4ZR
    assert M.set_worker_thinking(p, BIG, "web summary") == ""
    assert p == before


def test_other_template_kwargs_are_kept_and_the_callers_dict_is_not_edited():
    kw = {"k": 1}
    caller = {"max_tokens": 100, "chat_template_kwargs": kw}
    node_payload = caller.copy()                                         # the copy the worker leg makes
    M.set_worker_thinking(node_payload, BIG, "web summary")
    assert node_payload["chat_template_kwargs"] == {"k": 1, M.EFFORT_KEY: "low"}
    assert kw == {"k": 1} and caller == {"max_tokens": 100, "chat_template_kwargs": {"k": 1}}


@pytest.mark.parametrize("limit", [None, 0, -1, True, "768", 12.5])
def test_only_a_real_token_limit_is_raised(limit):
    p = {"max_tokens": limit} if limit is not None else {}
    assert M.set_worker_thinking(p, BIG, "web summary") == "low"
    assert p.get("max_tokens") == limit and type(p.get("max_tokens")) is type(limit)


def test_the_level_reaches_the_model_in_its_own_word():
    prof = M.from_dict({"name": "own", "effort": OWN_WORDS, "worker_effort": {"web summary": "low"}})
    p = {"max_tokens": 10}
    M.set_worker_thinking(p, prof, "web summary")
    assert M.shape(p, prof)["chat_template_kwargs"] == {"strength": "minimal"}


# --- 3. the worker leg sends it ---------------------------------------------------

def _worker_client(monkeypatch, node_url, profile):
    sent = []

    async def post(url, content=None, **kw):
        sent.append(json.loads(content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]},
                              request=httpx.Request("POST", node_url))

    c = L.LLMClient(upstream_url="http://main.invalid", worker_nodes=[{"url": node_url, "model": "Big"}])
    c.worker_clients[0]["client"].post = post
    monkeypatch.setattr(M, "profiles", lambda _p={**M.BUILTIN, "big": profile}: _p)
    return c, sent


def _ask(c, label, **payload):
    """The caller's own dict goes in and comes back: a leg that edits it is seen."""
    body = {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 768, **payload}
    asyncio.run(c.chat_completion(body, use_worker=True, off_main_only=True, task_label=label))
    return body


def test_the_worker_leg_asks_a_named_job_to_reason_and_the_rest_not_to(monkeypatch):
    c, sent = _worker_client(monkeypatch, "http://node.invalid", BIG)
    body = _ask(c, "web summary")
    _ask(c, "progress")
    assert sent[0]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert sent[0]["max_tokens"] == 768 + M.WORKER_THINK_ROOM
    assert sent[1]["chat_template_kwargs"] == {"enable_thinking": False} and sent[1]["max_tokens"] == 768
    assert "chat_template_kwargs" not in body and body["max_tokens"] == 768       # the caller's payload is its own


def test_a_worker_whose_profile_names_no_job_is_sent_what_it_always_was(monkeypatch):
    c, sent = _worker_client(monkeypatch, "http://node.invalid", _profile())
    _ask(c, "web summary")
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False} and sent[0]["max_tokens"] == 768


def test_a_pool_that_points_at_the_main_server_uses_the_main_profile(monkeypatch):
    """The live layout: `--worker-nodes` names the main server, whose profile
    is the one chosen at boot (not one matched by the node's label)."""
    c, sent = _worker_client(monkeypatch, "http://main.invalid", _profile())      # the label's profile names no job
    monkeypatch.setattr(M, "main", lambda: BIG)
    _ask(c, "web summary")
    assert sent[0]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    monkeypatch.setattr(M, "main", lambda: M.GENERIC)
    _ask(c, "web summary")
    assert sent[1]["chat_template_kwargs"] == {"enable_thinking": False}


# --- 4. no keepalive ping to the main server -------------------------------------

def _run_keepalive(c):
    async def run():
        task = asyncio.create_task(c.keepalive_workers(interval_s=0.01))
        await asyncio.sleep(0.08)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize("pool_url", ["http://main.invalid", "http://MAIN.invalid/v1/"])
def test_a_pool_on_the_main_server_is_never_pinged(pool_url):
    calls = []

    async def post(*a, **kw):
        calls.append(a)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]},
                              request=httpx.Request("POST", "http://main.invalid"))

    c = L.LLMClient(upstream_url="http://main.invalid",
                    worker_nodes=[{"url": pool_url, "model": "Eva"}],
                    critic_nodes=[{"url": pool_url, "model": "Eva"}])
    c.worker_clients[0]["client"].post = post
    c.critic_clients[0]["client"].post = post
    c.http_client.post = post
    _run_keepalive(c)
    assert calls == []


def test_a_node_of_its_own_is_still_pinged_beside_a_pool_on_the_main_server():
    calls = []

    def poster(name):
        async def post(*a, **kw):
            calls.append(name)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]},
                                  request=httpx.Request("POST", "http://x.invalid"))
        return post

    c = L.LLMClient(upstream_url="http://main.invalid",
                    worker_nodes=[{"url": "http://main.invalid", "model": "Eva"}],
                    critic_nodes=[{"url": "http://node.invalid", "model": "Nova"}])
    c.worker_clients[0]["client"].post = poster("main")
    c.critic_clients[0]["client"].post = poster("node")
    c.http_client.post = poster("main")
    _run_keepalive(c)
    assert calls and set(calls) == {"node"}


# --- 5. review round 1: what else a pool on the main server changes ---------------

from types import SimpleNamespace

from ghost_agent.core import build_gates as G
from ghost_agent.core import engine as E
from ghost_agent.core import progress as P


@pytest.fixture
def splash():
    E.set_main("splash")
    yield
    E.set_main("")


def _llm(main, *urls):
    return SimpleNamespace(upstream_url=main, worker_clients=[{"url": u, "model": "X"} for u in urls])


MAIN = "http://127.0.0.1:8088"


def test_a_shared_main_server_may_narrate_on_splash_only(splash):
    shared = _llm(MAIN + "/", MAIN + "/v1/")
    assert P.worker_shares_main(shared) and P.can_narrate(shared) and not P.worker_is_off_main(shared)
    E.set_main("")                                       # llama-server: the call would displace the conversation
    assert not P.worker_shares_main(shared) and not P.can_narrate(shared)
    E.set_main("llama")
    assert not P.can_narrate(shared)


@pytest.mark.parametrize("llm,shares,narrates", [
    (_llm(MAIN), False, False),                                          # no pool at all
    (_llm("", MAIN), False, True),                                       # main unknown: the old answer stands
    (_llm(MAIN, "http://node.test:8088"), False, True),                  # a node of its own
    (_llm(MAIN, MAIN, "http://node.test:8088"), False, True),            # mixed: the off-main rule, a background call
    (_llm(MAIN, "http://127.0.0.1:8089"), False, True),                  # another server on this machine
    # spelled another way the client holds no background call back for it: off-main there, so off-main here
    (_llm(MAIN, "http://localhost:8088"), False, True),
    (SimpleNamespace(upstream_url=MAIN, worker_clients=["junk", {"url": ""}]), False, False),
    (None, False, False),
])
def test_what_shares_the_main_server(splash, llm, shares, narrates):
    assert P.worker_shares_main(llm) is shares and P.can_narrate(llm) is narrates


class _Narrated:
    def __init__(self, main, *urls):
        self.upstream_url, self.worker_clients, self.kw = main, [{"url": u} for u in urls], None

    async def chat_completion(self, payload, **kw):
        self.kw = kw
        return {"choices": [{"message": {"content": "I read the file."}}]}


@pytest.mark.parametrize("urls,background", [((MAIN,), False), (("http://node.test:8088",), True)])
def test_a_sentence_from_the_main_server_is_part_of_its_turn(splash, urls, background):
    """A background call to a pool on the main server waits for the request to end: the one it narrates."""
    llm = _Narrated(MAIN, *urls)
    n = P.ProgressNarrator.__new__(P.ProgressNarrator)
    n.llm, n.request = llm, "do it"
    line, why = asyncio.run(n._ask({"intent": "", "calls": []}))
    assert llm.kw["is_background"] is background and llm.kw["use_worker"] and llm.kw["off_main_only"]
    assert llm.kw["task_label"] == "progress" and why == ""


def _boot_calls(pool_url):
    calls = []

    async def post(*a, **kw):
        calls.append(a)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]},
                              request=httpx.Request("POST", "http://x.invalid"))

    c = L.LLMClient(upstream_url="http://main.invalid", worker_nodes=[{"url": pool_url, "model": "X"}])
    c.worker_clients[0]["client"].post = post
    c.http_client.post = post
    asyncio.run(c.warm_up_workers())
    return calls


def test_the_boot_warm_up_leaves_a_pool_on_the_main_server_alone():
    assert _boot_calls("http://main.invalid/v1") == []
    assert len(_boot_calls("http://node.invalid")) >= 1


def test_the_log_says_when_a_job_reasons(monkeypatch):
    said = []
    monkeypatch.setattr(L, "pretty_log", lambda title, msg="", **kw: said.append((title, msg)))
    c, _sent = _worker_client(monkeypatch, "http://node.invalid", BIG)
    _ask(c, "web summary")
    _ask(c, "progress")
    lines = [m for t, m in said if t == "Worker Compute" and "reasons at" in m]
    assert lines == ["web summary reasons at 'low' on Big"]


class _GateLLM:
    """A worker that answers "violates"; on the main server or on a node of its own."""
    def __init__(self, on_main):
        self.worker_clients, self.calls, self.on_main = [{"url": "u"}], [], on_main

    def _served_on_main_box(self, served):
        return self.on_main and served == "worker"

    async def chat_completion(self, payload, use_worker=False, **kw):
        self.calls.append(bool(use_worker))
        return {"choices": [{"message": {"content": '{"violates": true, "constraint": "c", "evidence": "e"}'}}],
                "_ghost_leg": {"served_by": "worker" if use_worker else "main", "fell_back_from": ""}}


def _gate(llm):
    ctx = SimpleNamespace(llm_client=llm, args=SimpleNamespace(model="m"))
    return asyncio.run(G.constraint_gate(ctx, ["c"], {"a.md": "body"}))


def test_the_gate_does_not_have_the_main_model_confirm_itself():
    own = _GateLLM(on_main=False)
    assert _gate(own)[0] is False and own.calls == [True, False]        # another model screened: main confirms
    shared = _GateLLM(on_main=True)
    assert _gate(shared)[0] is False and shared.calls == [True]         # the main model screened: one call


@pytest.mark.parametrize("engine,worker,sentences", [
    ("splash", MAIN, True),                          # the live layout: the main server writes the sentences
    ("", MAIN, False),                               # llama-server: steps keep their fixed summaries
    ("splash", "", False),                           # no pool
    ("", "http://node.test:8088", True),             # a node of its own, whatever the engine
])
def test_a_request_gets_sentences_when_some_model_may_write_them(engine, worker, sentences):
    """The decision itself: `for_request` hands the narrator a model, or none."""
    from unittest.mock import MagicMock
    from ghost_agent.core.reply_tap import ReplyTap, reply_tap_context
    ctx = MagicMock()
    ctx.llm_client.upstream_url = MAIN
    ctx.llm_client.worker_clients = [{"url": worker}] if worker else []
    tap = ReplyTap("abc", "m", 1)
    tap.progress_wanted = True
    E.set_main(engine)
    tok = reply_tap_context.set(tap)
    try:
        n = P.ProgressNarrator.for_request(ctx, "x", "abc")
        assert n is not None and (n.llm is ctx.llm_client) is sentences and (n.llm is None) is not sentences
    finally:
        reply_tap_context.reset(tok)
        P._PARENT.set(None)
        E.set_main("")


# --- 6. review round 2: what is SAID about a pool on the main server --------------

def test_health_says_what_each_pool_on_the_main_server_carries():
    """All three were called "picture calls": a failed page summary read as failing pictures."""
    from ghost_agent.tools import introspect as I
    cb = SimpleNamespace(get_status=lambda: {})
    llm = SimpleNamespace(circuit_breaker=cb, upstream_url=MAIN + "/v1/",
                          vision_clients=[{"url": MAIN}], worker_clients=[{"url": MAIN}],
                          critic_clients=[{"url": MAIN}], image_gen_clients=[{"url": "http://x"}])
    h = I._overview_health(SimpleNamespace(llm_client=llm))
    assert "vision (picture calls to the main model's own server)" in h
    assert "worker (side jobs such as page summaries to the main model's own server)" in h
    assert "critic (check calls to the main model's own server)" in h
    assert h.count("picture calls") == 1 and "image node (" not in h


class _ProbeLLM:
    def __init__(self, on_main):
        self.calls, self.on_main = [], on_main

    def _served_on_main_box(self, served):
        return self.on_main and served == "worker"

    async def chat_completion(self, payload, **kw):
        self.calls.append(kw)
        return {"choices": [{"message": {"content": "A"}, "finish_reason": "stop"}],
                "_ghost_leg": {"served_by": "worker" if kw.get("use_worker") else "main"}}


@pytest.mark.parametrize("on_main,node,runs", [(True, "worker", False), (True, "main", True),
                                               (False, "worker", True)])
def test_the_probe_tool_offers_no_second_subject_that_is_the_same_model(tmp_path, on_main, node, runs):
    from ghost_agent.tools.probe_model import tool_probe_model
    (tmp_path / "sb" / "projects" / "p1").mkdir(parents=True)
    llm = _ProbeLLM(on_main)
    ctx = SimpleNamespace(llm_client=llm, args=SimpleNamespace(model="m"), sandbox_dir=tmp_path / "sb",
                          current_project_id="p1", scratchpad=None, conversation_key="c",
                          project_store=SimpleNamespace(memory_dir=tmp_path / "mem"))
    out = str(asyncio.run(tool_probe_model(ctx, prompts=["a"], node=node)))
    assert bool(llm.calls) is runs
    assert ("not a second model here" in out) is not runs and ("Nothing ran" in out) is not runs
