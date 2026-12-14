"""§4WB (2026-12-04): a request that picked an effort level keeps its
conversation across its own side calls.

Req 80278cf6 (Qwen4, xhigh, three `probe_model` calls): after each probe
llama re-read the whole conversation from token 0 (85k, 91k, 95k, 100k
tokens; about two minutes each). What happened, in order:

* the looked-up server level had been dropped (a profile re-made for its
  token ratio counted as "the model changed") and only a Default turn asked
  again;
* `_call_level` answered "unknown" for a call that NAMED its level, because
  it asked for the server's own level first;
* so the slot's booked level stayed the earlier request's ("medium"), the
  conversation was saved under that level's key, and the restore — level
  unknown — looked under the plain key and found nothing, silently;
* the head file put back instead was the default level's. Qwen4's template
  writes the level in the prompt's first block, so it shared nothing.
"""
from __future__ import annotations

import http.server
import json
import pathlib
import threading
import time
from types import SimpleNamespace

import pytest

from ghost_agent.core import effort as E
from ghost_agent.core import head_saves as H
from ghost_agent.core import llm as L
from ghost_agent.core import model_boot as B
from ghost_agent.core import model_profile as M
from ghost_agent.core.agent import GhostAgent, _level_source
from ghost_agent.utils.logging import request_id_context
from tests.test_4ro_head_saves import _store, _switch_env, _turn, _warm_with_file, warm  # noqa: F401
from tests.test_4rv_conv_keep import _conv_env, conv, cwarm  # noqa: F401

PROBE = {"messages": [{"role": "user", "content": "probe prompt 1 of 8"}]}
HEAD_N = 28213


@pytest.fixture
def rid():
    tok = request_id_context.set("req-1")
    yield "req-1"
    request_id_context.reset(tok)


@pytest.fixture
def level_state(monkeypatch):
    """The looked-up server level, restored after the test."""
    for k, v in dict(E._server_default).items():
        monkeypatch.setitem(E._server_default, k, v)
    monkeypatch.setattr(GhostAgent, "_level_lookup_at", float("-inf"))
    return E._server_default


def _xturn(st, text="q", level="xhigh"):
    p = _turn(st, text)
    if level:
        p["chat_template_kwargs"] = {"reasoning_effort": level}
    return p


async def _first_call(agent, llm, st, monkeypatch, level):
    """The request's first call (at ``level``; None = it names none): the
    bare head in the slot, nobody owns it."""
    await _warm_with_file(agent, st, quiet=True)
    payload = _xturn(st, level=level)
    for k in ("order", "restores", "lines"):
        st[k].clear()
    _switch_env(agent, llm, st, monkeypatch, owner=None, key="sess-a", slot=HEAD_N)
    _conv_env(agent, llm, st, monkeypatch, slot=HEAD_N)
    await agent._slot_switch_before(payload)
    L.note_main_slot_prompt(llm, payload, "turn")
    assert llm._slot_session == "sess-a" and llm._slot_request == "req-1"


def _grown(agent, llm, st, monkeypatch, slot=82565):
    """Nine calls later: the conversation is 54k tokens past the head."""
    _switch_env(agent, llm, st, monkeypatch, owner="sess-a", key="sess-a", slot=slot)
    _conv_env(agent, llm, st, monkeypatch, slot=slot)
    llm._slot_request = "req-1"
    for k in ("order", "restores", "lines"):
        st[k].clear()


def _probe_ran(llm):
    """What `note_main_slot_prompt` leaves after a probe prompt (no head)."""
    llm._head_displaced = llm._slot_moved_on = True
    llm._last_main_call_end = llm._slot_session_used = time.monotonic()


# ── the live sequence ───────────────────────────────────────────────────────

async def test_an_xhigh_request_gets_its_conversation_back_after_its_probe(cwarm, monkeypatch, rid, level_state):
    """The request as it ran: the server's own level unknown, the slot booked
    "medium" by an earlier request."""
    agent, llm, st = cwarm
    level_state.update(level="", at=0.0)
    agent._slot_level = "medium"
    await _first_call(agent, llm, st, monkeypatch, "xhigh")
    assert agent._slot_level == "xhigh"                     # booked from what the call names
    _grown(agent, llm, st, monkeypatch)
    await agent._side_call_before(PROBE)
    ckey = H.conv_key("id", "sess-a", "xhigh")
    assert [k for k, _n, _a in st["conv_saves"]] == [ckey] and st["extras"][-1]["effort"] == "xhigh"
    _probe_ran(llm)
    st["restores"].clear(); st["lines"].clear()
    await agent._slot_switch_before(_xturn(st, "after the probe"))
    assert st["restores"] == [ckey]                         # the conversation, not the head
    assert llm._slot_session == "sess-a" and llm._head_displaced is False
    assert not any("restored the head" in m or "nearest saved head" in m for m in st["lines"])


@pytest.mark.parametrize("default", ["", "medium"])
async def test_a_default_request_gets_its_conversation_back_too(cwarm, monkeypatch, rid, level_state, default):
    """A call that names no level. Known ("medium"): that level's file.
    Unknown: booked as unknown — the plain file, whatever an earlier request
    had booked (here "low")."""
    agent, llm, st = cwarm
    level_state.update(level=default, at=time.monotonic())
    agent._slot_level = "low"
    await _first_call(agent, llm, st, monkeypatch, None)
    assert agent._slot_level == (default or None)
    _grown(agent, llm, st, monkeypatch)
    await agent._side_call_before(PROBE)
    ckey = H.conv_key("id", "sess-a", default or None)
    assert [k for k, _n, _a in st["conv_saves"]] == [ckey]
    assert st["extras"][-1].get("effort") == (default or None)
    _probe_ran(llm)
    st["restores"].clear()
    await agent._slot_switch_before(_xturn(st, "after the probe", level=None))
    assert st["restores"] == [ckey]


# ── an unknown level is booked as unknown (review r1) ───────────────────────

def _next_request(agent, llm, st, monkeypatch, new_rid, slot=82565):
    request_id_context.set(new_rid)
    _switch_env(agent, llm, st, monkeypatch, owner="sess-a", key="sess-a", slot=slot)
    _conv_env(agent, llm, st, monkeypatch, slot=slot)
    for k in ("order", "restores", "lines"):
        st[k].clear()


async def _xhigh_then_default_at_an_unknown_level(agent, llm, st, monkeypatch, level_state):
    """req-1 named xhigh; req-2 of the same conversation names none while the
    server's level is unknown: the slot now holds a state at the SERVER's level."""
    level_state.update(level="", at=0.0, leads=False)
    agent._slot_level = None
    await _first_call(agent, llm, st, monkeypatch, "xhigh")
    assert agent._slot_level == "xhigh"
    _next_request(agent, llm, st, monkeypatch, "req-2")
    turn = _xturn(st, "second request", level=None)
    await agent._slot_switch_before(turn)
    L.note_main_slot_prompt(llm, turn, "turn")
    assert st["restores"] == [] and agent._slot_level is None     # not req-1's xhigh


async def test_the_lookup_landing_mid_request_is_not_a_change_of_level(cwarm, monkeypatch, rid, level_state):
    """With req-1's xhigh left booked, the server's level arriving ("medium")
    read as xhigh → medium: the head went over the request's own conversation."""
    agent, llm, st = cwarm
    await _xhigh_then_default_at_an_unknown_level(agent, llm, st, monkeypatch, level_state)
    level_state.update(level="medium", at=time.monotonic())
    _switch_env(agent, llm, st, monkeypatch, owner="sess-a", key="sess-a", slot=83000)
    _conv_env(agent, llm, st, monkeypatch, slot=83000)
    llm._slot_request = "req-2"
    st["restores"].clear(); st["lines"].clear()
    await agent._slot_switch_before(_xturn(st, "second request, call 2", level=None))
    assert st["restores"] == [] and llm._slot_session == "sess-a"   # the request keeps its slot
    assert agent._slot_level == "medium"


async def test_a_default_conversation_displaced_at_an_unknown_level_comes_back(cwarm, monkeypatch, rid,
                                                                              level_state):
    agent, llm, st = cwarm
    await _xhigh_then_default_at_an_unknown_level(agent, llm, st, monkeypatch, level_state)
    request_id_context.set("req-other")                      # another conversation's call: saved first
    _switch_env(agent, llm, st, monkeypatch, owner="sess-a", key="sess-b", slot=83000)
    _conv_env(agent, llm, st, monkeypatch, slot=83000)
    await agent._slot_switch_before(_turn(st, "other conversation"))
    saved_key = st["conv_saves"][-1][0]
    assert saved_key == H.conv_key("id", "sess-a") and "effort" not in st["extras"][-1]   # no level: the plain file
    request_id_context.set("req-3")
    _switch_env(agent, llm, st, monkeypatch, owner=None, key="sess-a", slot=31000)
    llm._last_main_call_end = time.monotonic()
    st["restores"].clear()
    await agent._slot_switch_before(_xturn(st, "third request", level=None))
    assert st["restores"] == [saved_key]


async def test_a_probe_at_an_unknown_level_then_the_lookup_landing(cwarm, monkeypatch, rid, level_state):
    """The incident through the other door: the side call's save at an unknown
    level, the server's level known by the request's next call."""
    agent, llm, st = cwarm
    await _xhigh_then_default_at_an_unknown_level(agent, llm, st, monkeypatch, level_state)
    _switch_env(agent, llm, st, monkeypatch, owner="sess-a", key="sess-a", slot=83000)
    _conv_env(agent, llm, st, monkeypatch, slot=83000)
    llm._slot_request = "req-2"
    await agent._side_call_before(PROBE)
    ckey = H.conv_key("id", "sess-a")
    assert [k for k, _n, _a in st["conv_saves"]] == [ckey] and "effort" not in st["extras"][-1]
    _probe_ran(llm)
    level_state.update(level="medium", at=time.monotonic())
    st["restores"].clear()
    await agent._slot_switch_before(_xturn(st, "after the probe", level=None))
    assert st["restores"] == [ckey]


@pytest.mark.parametrize("call,default,restored", [
    (None, "medium", True),        # built at the server's level, asked for at it
    ("medium", "medium", True),
    ("xhigh", "medium", False),    # built at the server's level (medium): an xhigh call parts from it
    ("xhigh", "", True),           # the server's level unknown: nothing is refused
    (None, "", True)])
async def test_a_file_with_no_level_was_built_at_the_servers_own(cwarm, monkeypatch, rid, level_state,
                                                                 call, default, restored):
    agent, llm, st = cwarm
    level_state.update(level=default, at=time.monotonic())
    await _warm_with_file(agent, st, quiet=True)
    head_key = agent._head_plan_last["key"]
    d = pathlib.Path(H.head_dir())
    ckey = H.conv_key("id", "sess-a")
    _store(d, ckey, 50000)
    turn = _xturn(st, "back again", level=call)
    (d / f"head-{ckey}.json").write_text(json.dumps(
        {"n_tokens": 50000, "kind": H.CONV, "head": L.head_bind_tag(turn), "head_in_slot": True}))
    for k in ("order", "restores", "lines"):
        st[k].clear()
    _switch_env(agent, llm, st, monkeypatch, owner=None, key="sess-a", slot=HEAD_N + 5000)
    await agent._slot_switch_before(turn)
    assert (ckey in st["restores"]) is restored
    if not restored:
        assert any("saved at medium effort, this request runs at xhigh" in m for m in st["lines"])
        assert (d / f"head-{ckey}.bin").exists()             # left on disk, as any other level's file


def _edit_meta(key, **fields):
    path = pathlib.Path(H.head_dir()) / f"head-{key}.json"
    meta = json.loads(path.read_text())
    meta.update(fields)
    path.write_text(json.dumps(meta))


# ── where the template writes the level ─────────────────────────────────────

def _qwen4_render(base_url, timeout, kwargs=None, system="S"):
    word = (kwargs or {}).get("reasoning_effort", "medium")
    return (f"<|im_start|>system\nReasoning effort is set to {word}.<|im_end|>\n"
            f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nU<|im_end|>\n")


def _qwen38_render(base_url, timeout, kwargs=None, system="S"):
    word = (kwargs or {}).get("reasoning_effort", "")
    tail = f"\n\nReasoning effort is set to {word}." if word else ""
    return f"<|im_start|>system\n{system}{tail}<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"


def _no_level_render(base_url, timeout, kwargs=None, system="S"):
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"


def _down(base_url, timeout, kwargs=None, system="S"):
    raise OSError("connection refused")


QWEN4 = M.Effort(levels={"low": "low", "medium": "high", "xhigh": "xhigh"},
                 sentence_re=r"Reasoning effort is set to (low|high|xhigh)\.", unmarked="medium",
                 system_end="<|im_end|>")
SENT = "Reasoning effort is set to {}."


@pytest.mark.parametrize("prompt,want", [
    (SENT.format("low") + "<|im_end|>\n" + E._HEAD_MARK, True),               # Qwen4: its own first block
    (E._HEAD_MARK + "\n\n" + SENT.format("low"), False),                      # Qwen 3.8: it closes the system block
    (SENT.format("low") + " … " + E._HEAD_MARK + " … " + SENT.format("low"), True),   # written twice: the first one
    (E._HEAD_MARK + " … " + SENT.format("low") + " … " + SENT.format("low"), False),
    (SENT.format("xhigh") + " " + E._HEAD_MARK + " " + SENT.format("low"), False),  # another level's sentence is not it
    (SENT.format("low"), None),                                               # the system text is not in the render
    (E._HEAD_MARK, None), ("", None), (None, None)])
def test_where_the_level_is_written_is_read_from_the_probe_render(prompt, want):
    assert E.leads_in_render(prompt, QWEN4, "low") is want


def test_a_rendered_word_counts_as_its_level():
    """Inkling writes "0.2" for its word "low": the sentence found is that level's."""
    spec = M.Effort(levels={"low": "low", "medium": "medium"}, sentence_re=r"Thinking effort level: ([0-9.]+)",
                    unmarked="medium", rendered={"low": "0.2", "medium": "0.7"})
    assert E.leads_in_render("Thinking effort level: 0.2\n" + E._HEAD_MARK, spec, "low") is True
    assert E.leads_in_render("Thinking effort level: 0.7\n" + E._HEAD_MARK, spec, "low") is None


class _Llama:
    """A stand-in for llama's /apply-template that renders what it is SENT
    (the system text and the level), with the level before or after the
    system text."""

    def __init__(self, leads):
        self.bodies = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                outer.bodies.append(body)
                system = body["messages"][0]["content"]
                word = (body.get("chat_template_kwargs") or {}).get("reasoning_effort", "medium")
                sent = SENT.format(word)
                if leads:
                    prompt = f"<|im_start|>system\n{sent}<|im_end|>\n<|im_start|>system\n{system}<|im_end|>\n"
                else:
                    prompt = f"<|im_start|>system\n{system}\n\n{sent}<|im_end|>\n"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"prompt": prompt}).encode())

            def log_message(self, *a):
                pass
        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.mark.parametrize("leads", [True, False])
def test_the_lookup_reads_it_from_the_server_in_the_same_two_renders(level_state, leads):
    """Over HTTP: the probe render carries the mark as its system text, and
    what comes back decides. No third render."""
    level_state.update(level="", at=0.0, leads=not leads)
    srv = _Llama(leads)
    try:
        assert E.refresh_server_default(srv.url) == "medium"
    finally:
        srv.close()
    assert E.level_leads_head() is leads
    assert len(srv.bodies) == 2
    assert srv.bodies[0]["messages"][0]["content"] == E._HEAD_MARK
    assert (srv.bodies[0].get("chat_template_kwargs") or {}).get("reasoning_effort") == "low"


def test_a_render_that_does_not_say_keeps_what_was_read_and_a_forget_drops_it(monkeypatch, level_state):
    level_state.update(level="", at=0.0, leads=False)
    monkeypatch.setattr(E, "_render", _qwen4_render)
    assert E.refresh_server_default("http://x") == "medium" and E.level_leads_head() is True
    # the server drops the system text from its render: the level is read, where it is written is not
    monkeypatch.setattr(E, "_render", lambda b, t, kwargs=None, system="S": _qwen38_render(b, t, kwargs, "S"))
    assert E.refresh_server_default("http://x") == "medium" and E.level_leads_head() is True
    monkeypatch.setattr(E, "_render", _down)                # a failed look-up keeps both
    assert E.refresh_server_default("http://x") == "" and E.level_leads_head() is True
    assert E.known_server_default() == "medium"
    E.forget_server_default()
    assert E.level_leads_head() is False and E.known_server_default() == ""
    monkeypatch.setattr(E, "_render", _qwen38_render)
    assert E.refresh_server_default("http://x") == "medium" and E.level_leads_head() is False
    monkeypatch.setattr(E, "_render", _qwen4_render)        # and a later answer replaces it
    assert E.refresh_server_default("http://x") == "medium" and E.level_leads_head() is True


def test_a_model_whose_level_is_not_in_the_head_never_leads(monkeypatch, level_state):
    level_state.update(level="medium", leads=True)
    assert E.level_leads_head() is True
    monkeypatch.setattr(E, "level_is_in_head", lambda: False)
    assert E.level_leads_head() is False


@pytest.mark.parametrize("leads,near_level,restored", [
    (True, "medium", False),       # Qwen4: the default head shares nothing with an xhigh call
    (False, "medium", True),       # Qwen 3.8: it shares all but its tail
    (True, "xhigh", True),         # an older head of THIS level (the head changed at its tail): as before
    (True, None, True)])           # a head no plan recorded a level for: as before
async def test_another_levels_head_is_put_back_only_when_it_shares_the_head(cwarm, monkeypatch, rid, level_state,
                                                                            leads, near_level, restored):
    """An xhigh call, no xhigh head file for this head yet."""
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic(), leads=leads)
    await _warm_with_file(agent, st, quiet=True)
    near_key = agent._head_plan_last["key"]
    agent._head_plan_last["effort"] = "medium"
    agent._slot_level = "medium"
    # the saved head's file as the real save writes it (the harness's stub keeps the count only)
    _edit_meta(near_key, identity="id", kind=H.OWNER, saved_at=time.time())
    agent._plan_levels = {} if near_level is None else {near_key: near_level}

    async def plan(llm_, level, rid_):
        return {**agent._head_plan_last, "key": "lvlxhigh", "effort": "xhigh", "have": False, "n_tokens": None}
    monkeypatch.setattr(agent, "_head_plan_for_level", plan)
    for k in ("order", "restores", "lines"):
        st[k].clear()
    _switch_env(agent, llm, st, monkeypatch, owner=None, key="sess-a", slot=40000)
    _conv_env(agent, llm, st, monkeypatch, slot=40000)
    await agent._slot_switch_before(_xturn(st))
    assert st["restores"] == ([near_key] if restored else [])
    assert any("the nearest saved head" in m for m in st["lines"]) is restored


async def test_this_levels_own_head_file_is_restored_on_a_leading_template(cwarm, monkeypatch, rid, level_state):
    """The rule is about ANOTHER level's head only: an xhigh call whose xhigh
    head has a file gets it, Qwen4 or not."""
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic(), leads=True)
    await _warm_with_file(agent, st, quiet=True)
    default_key = agent._head_plan_last["key"]
    agent._head_plan_last["effort"] = "medium"
    agent._slot_level = "medium"
    _store(pathlib.Path(H.head_dir()), "lvlxhigh", 28251)
    agent._plan_levels = {default_key: "medium", "lvlxhigh": "xhigh"}

    async def plan(llm_, level, rid_):
        return {**agent._head_plan_last, "key": "lvlxhigh", "effort": "xhigh", "have": True, "n_tokens": 28251}
    monkeypatch.setattr(agent, "_head_plan_for_level", plan)
    for k in ("order", "restores", "lines"):
        st[k].clear()
    _switch_env(agent, llm, st, monkeypatch, owner=None, key="sess-a", slot=40000)
    _conv_env(agent, llm, st, monkeypatch, slot=40000)
    await agent._slot_switch_before(_xturn(st))
    assert st["restores"] == ["lvlxhigh"]


@pytest.mark.parametrize("leads,key_level,level,other", [
    (True, "medium", "xhigh", True), (True, "xhigh", "xhigh", False), (False, "medium", "xhigh", False),
    (True, None, "xhigh", False), (True, "medium", None, False)])
def test_which_saved_head_is_another_levels(level_state, leads, key_level, level, other):
    level_state.update(level="medium", leads=leads)
    me = SimpleNamespace(_plan_levels={} if key_level is None else {"k": key_level})
    assert GhostAgent._other_levels_head(me, "k", level) is other
    assert GhostAgent._other_levels_head(me, None, level) is False
    assert GhostAgent._other_levels_head(SimpleNamespace(), "k", level) is False


@pytest.mark.parametrize("leads,near_level,near_goes_in", [
    (True, "medium", False), (True, "xhigh", True), (True, None, True), (False, "medium", True)])
async def test_the_warm_up_does_not_start_from_another_levels_head_either(cwarm, monkeypatch, level_state, leads,
                                                                          near_level, near_goes_in):
    """A warm-up at a level with no file yet. Qwen 3.8: the newest head goes
    in first and only the tail is read. Qwen4: it shares nothing — the prefill
    alone."""
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic(), leads=leads)
    await _warm_with_file(agent, st, quiet=True)
    default_key = agent._head_plan_last["key"]
    _edit_meta(default_key, identity="id", kind=H.OWNER, saved_at=time.time())
    real_plan = agent._head_save_plan

    async def plan(llm_, payload):
        hs = await real_plan(llm_, payload)
        agent._plan_levels = {} if near_level is None else {default_key: near_level}
        return {**hs, "key": "lvlxhigh", "effort": "xhigh", "have": False, "n_tokens": None}
    monkeypatch.setattr(agent, "_head_save_plan", plan)
    llm._head_displaced = True                               # the head is gone: a restore is due
    st["fresh"] = True
    for k in ("order", "restores", "lines"):
        st[k].clear()
    st["sent"] = 0
    await agent.warm_up_main_prefix(quiet=True)
    assert (default_key in st["restores"]) is near_goes_in


async def test_each_plan_records_the_level_its_head_renders(cwarm, monkeypatch):
    agent, llm, st = cwarm
    monkeypatch.setattr(H, "server_identity", lambda base: "id")
    monkeypatch.setattr(H, "supported", lambda base: True)
    texts = {"a": "S… Reasoning effort is set to low. …", "b": "S…", "c": "S… Reasoning effort is set to xhigh. …"}
    monkeypatch.setattr(H, "render", lambda base, payload: texts[payload["k"]])
    agent._plan_levels = None
    keys = {k: (await agent._head_save_plan(llm, {"messages": [], "k": k}))["key"] for k in "abc"}
    assert agent._plan_levels == {keys["a"]: "low", keys["b"]: "medium", keys["c"]: "xhigh"}
    for i in range(40):                                      # bounded: the newest 32
        texts["n"] = f"S… v{i}"
        await agent._head_save_plan(llm, {"messages": [], "k": "n"})
    assert len(agent._plan_levels) == 32 and keys["a"] not in agent._plan_levels
    texts["n"] = "S… v20"                                    # a key still kept, planned again: the newest
    again = (await agent._head_save_plan(llm, {"messages": [], "k": "n"}))["key"]
    assert list(agent._plan_levels).index(again) == 31 and len(agent._plan_levels) == 32


# ── the server's level: dropped only when it can have changed, and asked again ─

OTHER_EFFORT = M.Effort(levels={"low": "low", "medium": "high", "xhigh": "xhigh"},
                        sentence_re=r"Reasoning effort is set to (low|high|xhigh)\.", unmarked="medium")


def _resync_env(monkeypatch, box):
    monkeypatch.setattr(B, "booted", lambda: True)
    monkeypatch.setattr(B, "last", lambda: dict(box))
    monkeypatch.setattr(B, "sync", lambda args: None)
    asked = []
    monkeypatch.setattr(E, "server_default", lambda base: asked.append(base) or "")
    me = SimpleNamespace(context=SimpleNamespace(args=SimpleNamespace(max_context=0),
                                                 llm_client=SimpleNamespace(upstream_url="http://h:8088/v1")),
                         _context_manager=None)
    return me, asked


@pytest.mark.parametrize("change,forgets", [("token_ratio", False), ("effort", True), ("server_model", True),
                                            ("nothing", False)])
async def test_the_level_is_dropped_only_when_the_model_or_its_effort_changed(monkeypatch, level_state,
                                                                              change, forgets):
    import dataclasses
    old = M.main()
    monkeypatch.setattr(M, "main", lambda: box["profile"])
    box = {"server_model": "Qwen4.gguf", "profile": old}
    me, asked = _resync_env(monkeypatch, box)
    await GhostAgent._model_resync(me)                       # records what is in force
    level_state.update(level="medium", at=1.0, leads=True)
    if change == "token_ratio":
        # the profile object re-made with another measured ratio: the same model, the same levels
        other = dataclasses.replace(old, tokenizer_repo=str(old.tokenizer_repo or "") + "-remeasured")
        assert other != old
        box["profile"] = other
    elif change == "effort":
        box["profile"] = dataclasses.replace(old, effort=OTHER_EFFORT)
    elif change == "server_model":
        box["server_model"] = "Qwen4-v2.gguf"
    await GhostAgent._model_resync(me)
    assert (E.known_server_default() == "") is forgets
    assert E.level_is_in_head()                              # (the default profile's level is in the head)
    assert asked == ([L._node_key("http://h:8088/v1")] if forgets else [])   # asked again at once, of THIS server


def test_level_source_is_the_model_file_and_the_effort_description():
    import dataclasses
    p = M.main()
    assert _level_source((p, "a.gguf")) == _level_source((dataclasses.replace(p, tokenizer_repo="zz"), "a.gguf"))
    assert _level_source((p, "a.gguf")) != _level_source((p, "b.gguf"))
    assert _level_source((p, "a.gguf")) != _level_source((dataclasses.replace(p, effort=OTHER_EFFORT), "a.gguf"))
    assert _level_source((p, "a.gguf")) != _level_source((dataclasses.replace(p, name=p.name + "x"), "a.gguf"))


@pytest.mark.parametrize("booted,known,in_head,asks", [(True, "", True, True), (False, "", True, False),
                                                       (True, "medium", True, False), (True, "", False, False)])
def test_an_unknown_level_starts_one_lookup(monkeypatch, level_state, booted, known, in_head, asks):
    level_state.update(level=known)
    monkeypatch.setattr(B, "booted", lambda: booted)
    monkeypatch.setattr(E, "level_is_in_head", lambda: in_head)
    asked = []
    monkeypatch.setattr(E, "server_default", lambda base: asked.append(base) or "")
    GhostAgent._level_lookup(SimpleNamespace(upstream_url="http://h:8088/v1"))
    assert asked == ([L._node_key("http://h:8088/v1")] if asks else [])


def test_a_level_the_server_never_says_is_not_asked_for_on_every_call(monkeypatch, level_state):
    from ghost_agent.core import agent as A
    level_state.update(level="")
    monkeypatch.setattr(B, "booted", lambda: True)
    asked = []
    monkeypatch.setattr(E, "server_default", lambda base: asked.append(base) or "")
    clock = [1000.0]
    monkeypatch.setattr(A.time, "monotonic", lambda: clock[0])
    llm = SimpleNamespace(upstream_url="http://h:8088/v1")
    for _ in range(5):
        GhostAgent._level_lookup(llm)
    assert len(asked) == 1
    clock[0] += A.LEVEL_LOOKUP_GAP_S - 0.1
    GhostAgent._level_lookup(llm)
    assert len(asked) == 1
    clock[0] += 0.2
    GhostAgent._level_lookup(llm)
    assert len(asked) == 2


async def test_a_call_at_an_unknown_level_asks_for_the_servers(cwarm, monkeypatch, rid, level_state):
    agent, llm, st = cwarm
    level_state.update(level="", at=0.0)
    seen = []
    monkeypatch.setattr(GhostAgent, "_level_lookup", staticmethod(lambda llm_: seen.append(llm_)))
    await _first_call(agent, llm, st, monkeypatch, None)
    assert seen == [llm]
    seen.clear()
    # (review r2) a call that names its level asks too: `_level_lookup` itself returns when the level is known
    await agent._slot_switch_before(_xturn(st, "named"))
    assert seen == [llm]


# ── the save line says who restores it ──────────────────────────────────────

async def test_the_save_line_names_who_restores_it(cwarm, monkeypatch, rid, level_state):
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic())
    await _first_call(agent, llm, st, monkeypatch, None)
    _grown(agent, llm, st, monkeypatch)
    await agent._side_call_before(PROBE)
    line = next(m for m in st["lines"] if "saved to disk before" in m)
    assert "this request's next call restores it" in line and "its next request" not in line


@pytest.mark.parametrize("why,who", [
    ("this request's probe-model call", "this request's next call"),
    ("this request's picture look", "this request's next call"),
    ("this conversation's change to xhigh effort", "its next request"),
    ("another conversation's request", "its next request"), ("the agent's shutdown", "its next request"),
    ("a channel member's request", "its next request"), ("", "its next request")])
def test_who_meets_the_conversation_next(why, who):
    from ghost_agent.core.agent import _conv_next
    assert _conv_next(why) == who


async def test_a_save_that_fails_before_a_side_call_names_the_next_call_too(cwarm, monkeypatch, rid, level_state):
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic())
    await _first_call(agent, llm, st, monkeypatch, None)
    _grown(agent, llm, st, monkeypatch)
    monkeypatch.setattr(H, "save", lambda *a, **k: (False, "HTTPError 500"))
    await agent._side_call_before(PROBE)
    line = next(m for m in st["lines"] if "not saved before" in m)
    assert "this request's next call re-reads it" in line and "its next request" not in line


async def test_a_displaced_conversations_save_line_still_names_its_next_request(cwarm, monkeypatch):
    agent, llm, st = cwarm
    await _warm_with_file(agent, st, quiet=True)
    st["lines"].clear()
    _switch_env(agent, llm, st, monkeypatch, slot=40000)     # sess-b's call over sess-a's conversation
    _conv_env(agent, llm, st, monkeypatch)
    await agent._slot_switch_before(_turn(st))
    line = next(m for m in st["lines"] if "saved to disk before" in m)
    assert "its next request restores it" in line


# ── review r2 ───────────────────────────────────────────────────────────────

async def test_a_request_that_starts_after_an_outside_call_books_its_level(cwarm, monkeypatch, rid, level_state):
    """Fresh process (_slot_level None), server default medium KNOWN. The
    request's first call (xhigh) enters through the outside-call branch: no
    conversation file -> the head, and the level is NOT booked. Its probe then
    saves the conversation level-less; item 3 reads that file as 'medium'."""
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic(), leads=False)
    agent._slot_level = None
    await _warm_with_file(agent, st, quiet=True)
    payload = _xturn(st)
    for k in ("order", "restores", "lines"):
        st[k].clear()
    _switch_env(agent, llm, st, monkeypatch, owner=None, key="sess-a", slot=50000)
    _conv_env(agent, llm, st, monkeypatch, slot=50000)
    llm._outside_slot_dirty = True
    await agent._slot_switch_before(payload)
    L.note_main_slot_prompt(llm, payload, "turn")
    assert llm._slot_session == "sess-a"
    booked = agent._slot_level
    _grown(agent, llm, st, monkeypatch)
    await agent._side_call_before(PROBE)
    saved = [k for k, _n, _a in st["conv_saves"]]
    _probe_ran(llm)
    st["restores"].clear(); st["lines"].clear()
    await agent._slot_switch_before(_xturn(st, "after the probe"))
    assert saved and st["restores"] == saved               # the conversation, not the head


async def test_a_named_level_call_asks_too_while_the_servers_level_is_unknown(cwarm, monkeypatch, rid, level_state):
    """The server's level (and `leads`) dropped/never read; the owner only
    names levels. No call starts a look-up, so `level_leads_head()` stays
    False and a known other-level head is still put back on Qwen4."""
    agent, llm, st = cwarm
    level_state.update(level="", at=0.0, leads=False)       # as after forget_server_default / a failed boot read
    seen = []
    monkeypatch.setattr(GhostAgent, "_level_lookup", staticmethod(lambda llm_: seen.append(llm_)))
    await _warm_with_file(agent, st, quiet=True)
    near_key = agent._head_plan_last["key"]
    agent._head_plan_last["effort"] = "medium"
    _edit_meta(near_key, identity="id", kind=H.OWNER, saved_at=time.time())
    agent._plan_levels = {near_key: "medium"}

    async def plan(llm_, level, rid_):
        return {**agent._head_plan_last, "key": "lvlxhigh", "effort": "xhigh", "have": False, "n_tokens": None}
    monkeypatch.setattr(agent, "_head_plan_for_level", plan)
    for k in ("order", "restores", "lines"):
        st[k].clear()
    _switch_env(agent, llm, st, monkeypatch, owner=None, key="sess-a", slot=40000)
    _conv_env(agent, llm, st, monkeypatch, slot=40000)
    for i in range(3):
        await agent._slot_switch_before(_xturn(st, f"call {i}"))
    assert seen, "no named-level call ever asks the server where the level is written"


@pytest.mark.parametrize("newer", ["plain", "level"])
async def test_the_newer_of_the_levels_file_and_the_plain_one_comes_back(cwarm, monkeypatch, rid, level_state,
                                                                         newer):
    """Default request at an unknown level saves the plain file before its
    probe; the look-up lands; an OLDER medium-keyed file of the conversation
    is on disk (an earlier request's). Which one comes back?"""
    agent, llm, st = cwarm
    await _xhigh_then_default_at_an_unknown_level(agent, llm, st, monkeypatch, level_state)
    d = pathlib.Path(H.head_dir())
    stale = H.conv_key("id", "sess-a", "medium")
    _store(d, stale, 45000)
    (d / f"head-{stale}.json").write_text(json.dumps(
        {"n_tokens": 45000, "kind": H.CONV, "head": L.head_bind_tag(_turn(st)), "head_in_slot": True,
         "effort": "medium", "rid": "req-0", "calls": 2, "start": 30000, "end": 45000}))
    _switch_env(agent, llm, st, monkeypatch, owner="sess-a", key="sess-a", slot=83000)
    _conv_env(agent, llm, st, monkeypatch, slot=83000)
    llm._slot_request = "req-2"
    await agent._side_call_before(PROBE)
    plain = H.conv_key("id", "sess-a")
    assert [k for k, _n, _a in st["conv_saves"]] == [plain]
    _edit_meta(stale, saved_at=time.time() - (600 if newer == "plain" else -600))
    _edit_meta(plain, saved_at=time.time())
    _probe_ran(llm)
    level_state.update(level="medium", at=time.monotonic())
    st["restores"].clear()
    await agent._slot_switch_before(_xturn(st, "after the probe", level=None))
    assert st["restores"] == [plain if newer == "plain" else stale]


async def test_a_failed_plan_for_the_level_does_not_put_another_levels_head_back(cwarm, monkeypatch, rid, level_state):
    """Qwen4 (leads). The plan at the call's level fails (`_head_plan_for_level`
    -> None): `hs` stays the medium plan, whose file exists — restored as "the
    head" without `_other_levels_head` being asked."""
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic(), leads=True)
    await _warm_with_file(agent, st, quiet=True)
    med_key = agent._head_plan_last["key"]
    agent._head_plan_last["effort"] = "medium"
    agent._plan_levels = {med_key: "medium"}

    async def plan(llm_, level, rid_):
        return None
    monkeypatch.setattr(agent, "_head_plan_for_level", plan)
    for k in ("order", "restores", "lines"):
        st[k].clear()
    _switch_env(agent, llm, st, monkeypatch, owner=None, key="sess-a", slot=40000)
    _conv_env(agent, llm, st, monkeypatch, slot=40000)
    await agent._slot_switch_before(_xturn(st))
    assert med_key not in st["restores"]


@pytest.mark.parametrize("why", ["no plan", "no key"])
async def test_a_call_that_leaves_the_hook_early_still_books_its_level(cwarm, monkeypatch, rid, level_state, why):
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic())
    await _warm_with_file(agent, st, quiet=True)
    _switch_env(agent, llm, st, monkeypatch, owner=None, key=(None if why == "no key" else "sess-a"), slot=40000)
    _conv_env(agent, llm, st, monkeypatch, slot=40000)
    agent._slot_level = "low"
    if why == "no plan":
        agent._head_plan_last = None

        async def no_plan(llm_):
            return None
        monkeypatch.setattr(agent, "_head_plan_retry", no_plan)
    await agent._slot_switch_before(_xturn(st))
    assert agent._slot_level == "xhigh"


async def test_a_forget_asks_again_at_once_whatever_was_asked_just_before(monkeypatch, level_state):
    """The 30 s gap is for a server that never says — not for the model that was just swapped in."""
    box = {"server_model": "Qwen4.gguf", "profile": M.main()}
    monkeypatch.setattr(M, "main", lambda: box["profile"])
    me, asked = _resync_env(monkeypatch, box)
    await GhostAgent._model_resync(me)
    level_state.update(level="")
    GhostAgent._level_lookup(me.context.llm_client)           # a call's look-up, a moment before the swap
    assert len(asked) == 1
    level_state.update(level="medium")
    box["server_model"] = "Qwen4-v2.gguf"
    await GhostAgent._model_resync(me)
    assert E.known_server_default() == "" and len(asked) == 2


async def test_a_save_out_of_deadline_before_a_side_call_names_the_next_call(cwarm, monkeypatch, rid, level_state):
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic())
    await _first_call(agent, llm, st, monkeypatch, None)
    _grown(agent, llm, st, monkeypatch)
    from ghost_agent.core import agent as A
    monkeypatch.setattr(A, "CONV_SAVE_MIN_S", 1e6)           # (the harness sets it to 0)
    assert await agent._conv_save(llm, "this request's probe-model call", time.monotonic() + 30) is False
    line = next(m for m in st["lines"] if "left of the deadline" in m)
    assert "this request's next call re-reads it" in line


async def test_a_thinking_off_turn_between_default_calls_at_an_unknown_level_keeps_the_conversation(
        cwarm, monkeypatch, rid, level_state):
    """Qwen 3.8 (a thinking-off switch). Default call → thinking-off turn → probe → Default call, the
    server's level unknown throughout: every call is booked unknown, and the file is found."""
    agent, llm, st = cwarm
    level_state.update(level="", at=0.0)
    monkeypatch.setattr(GhostAgent, "_level_lookup", staticmethod(lambda llm_: None))
    await _first_call(agent, llm, st, monkeypatch, None)
    _grown(agent, llm, st, monkeypatch)
    off = _xturn(st, "report", level=None)
    off.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
    await agent._slot_switch_before(off)
    assert agent._slot_level is None
    _grown(agent, llm, st, monkeypatch)
    await agent._side_call_before(PROBE)
    saved = [k for k, _n, _a in st["conv_saves"]]
    _probe_ran(llm)
    st["restores"].clear()
    await agent._slot_switch_before(_xturn(st, "after the probe", level=None))
    assert saved and st["restores"] == saved


def test_a_lookup_that_began_before_a_forget_keeps_nothing(monkeypatch, level_state):
    """The model changed while the old one's level was being read: neither its
    level nor where it wrote it is kept, and the thread reads once more."""
    level_state.update(level="", at=0.0, leads=False, busy=True)
    calls = []

    def render(base, timeout, kwargs=None, system="S"):
        calls.append(kwargs)
        if len(calls) == 1:
            E.forget_server_default()                         # the swap lands during the first render
        return (_qwen4_render if len(calls) <= 2 else _qwen38_render)(base, timeout, kwargs, system)
    monkeypatch.setattr(E, "_render", render)
    assert E.refresh_server_default("http://x") == ""
    assert E.known_server_default() == "" and E.level_leads_head() is False
    calls.clear()
    calls.extend([None, None])                                # (the next renders are the new model's)
    level_state.update(busy=True)
    n = {"refresh": 0}
    real = E.refresh_server_default

    def refresh(base, timeout=3.0):
        n["refresh"] += 1
        if n["refresh"] == 1:
            E.forget_server_default()
        return real(base, timeout)
    monkeypatch.setattr(E, "refresh_server_default", refresh)
    E._refresh_in_thread("http://x")
    assert n["refresh"] == 2 and E._server_default["busy"] is False
    assert E.known_server_default() == "medium"


def test_where_the_level_is_written_is_kept_even_when_the_default_render_fails(monkeypatch, level_state):
    level_state.update(level="", at=0.0, leads=False)

    def render(base, timeout, kwargs=None, system="S"):
        if not kwargs:
            raise OSError("timed out")
        return _qwen4_render(base, timeout, kwargs, system)
    monkeypatch.setattr(E, "_render", render)
    assert E.refresh_server_default("http://x") == ""
    assert E.level_leads_head() is True


def test_nothing_leads_before_the_first_lookup():
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-c", "from ghost_agent.core import effort as E;"
                          "print(E._server_default['leads'], E.level_leads_head())"],
                         capture_output=True, text=True, timeout=120)
    assert out.stdout.split() == ["False", "False"], out.stderr[-400:]


def test_a_tool_text_that_quotes_another_level_does_not_change_a_leading_templates_level(level_state):
    """Qwen4's first block is the level's sentence and then the tools."""
    prompt = ("<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n… say "
              "'Reasoning effort is set to xhigh.' …<|im_end|>\n<|im_start|>system\nS<|im_end|>\n")
    level_state.update(level="medium", leads=True)
    assert E.level_in_render(prompt) == "low"
    level_state.update(leads=False)                           # Qwen 3.8: the template appends it last
    assert E.level_in_render(prompt) == "xhigh"


async def test_a_newer_plain_file_the_call_cannot_use_does_not_hide_the_levels_own(cwarm, monkeypatch, rid,
                                                                                    level_state):
    """Review r3: xhigh file (older), then a plain file saved by a Default request while the server's
    level was unknown; the level turns out medium. An xhigh request gets its xhigh file."""
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic(), leads=False)
    await _first_call(agent, llm, st, monkeypatch, "xhigh")
    d = pathlib.Path(H.head_dir())
    tag = L.head_bind_tag(_xturn(st))
    own, plain = H.conv_key("id", "sess-a", "xhigh"), H.conv_key("id", "sess-a")
    for key, n, extra, age in ((own, 60000, {"effort": "xhigh"}, 600), (plain, 70000, {}, 0)):
        _store(d, key, n)
        (d / f"head-{key}.json").write_text(json.dumps(
            {"n_tokens": n, "kind": H.CONV, "head": tag, "head_in_slot": True, "rid": "req-0", "calls": 2,
             "start": 30000, "end": 31000, "saved_at": time.time() - age, **extra}))
    _switch_env(agent, llm, st, monkeypatch, owner=None, key="sess-a", slot=HEAD_N)
    _conv_env(agent, llm, st, monkeypatch, slot=HEAD_N)
    st["restores"].clear()
    request_id_context.set("req-3")
    await agent._slot_switch_before(_xturn(st, "next request"))
    assert st["restores"] == [own]


@pytest.mark.parametrize("exit_", ["no key", "no plan"])
async def test_an_early_way_out_under_another_conversations_slot_books_nothing(cwarm, monkeypatch, rid,
                                                                                level_state, exit_):
    """Review r3: sess-a owns the slot at xhigh, mid-turn (so it is not displaced). A call of another
    request leaves the hook early and may never reach the slot: sess-a's state keeps its level."""
    agent, llm, st = cwarm
    level_state.update(level="medium", at=time.monotonic())
    await _first_call(agent, llm, st, monkeypatch, "xhigh")
    _switch_env(agent, llm, st, monkeypatch, owner="sess-a", key=(None if exit_ == "no key" else "sess-b"),
                slot=60000)
    _conv_env(agent, llm, st, monkeypatch, slot=60000)
    monkeypatch.setattr(agent, "_turn_holder_ok", lambda: False)
    if exit_ == "no plan":
        agent._head_plan_last = None

        async def no_plan(llm_):
            return None
        monkeypatch.setattr(agent, "_head_plan_retry", no_plan)
    assert agent._slot_level == "xhigh"
    await agent._slot_switch_before(_xturn(st, "other", level=None))
    assert agent._slot_level == "xhigh"
