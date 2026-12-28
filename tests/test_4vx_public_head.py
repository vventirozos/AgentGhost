"""§4VX — the owner's public-reply head, and the save floor counted from the
head a state really opens with.

Live slack-ce (12-02): the owner's follow-up in a member's Slack thread
(`reply_is_public`: the profile cut to the owner's name + the public notice)
parted from the owner's head ~500 tokens before its end — the profile closes
the system text — where the head file has no checkpoint. Inkling 2 Mini
(n_swa 1024) cannot resume there: 34,158 tokens from token 0 (171 s). The
request's picture look then displaced the slot; its state was "1107 tokens past
the head, under the 3072 floor" — counted from the owner's head it never
opened with — so it was not saved, and the next call re-read 34,948 tokens
from 0 (176 s).

The agent-level tests run the REAL `head_saves` against the fake llama of
`test_4ud_head_saves` (`real`).
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import head_saves as H
from ghost_agent.core import llm as L
from ghost_agent.core.prompts import SYSTEM_PROMPT
from ghost_agent.utils.logging import (SURFACE_PUBLIC, reply_surface_context, request_id_context,
                                       slot_session_context)
from tests.test_4ro_head_saves import _clean  # noqa: F401 — autouse: GHOST_HOME = tmp_path, no network
from tests.test_4ud_head_saves import real  # noqa: F401 — the fixture

PROFILE = "## Root:\n- name: Elena Markou\n- city: Kos\n- health: a private fact\n"


@pytest.fixture
def pub(real, monkeypatch):  # noqa: F811
    agent, llm, st, fake = real
    agent.context.profile_memory = SimpleNamespace(get_context_string=lambda: PROFILE)
    agent.context.args.native_tools = True                       # the heads carry the tool block
    return agent, llm, st, fake


def _with(payload, text="its message"):
    p = dict(payload)
    p["messages"] = [payload["messages"][0], {"role": "user", "content": text}]
    return p


async def _public_payload(agent):
    p = await agent._public_head_payload()
    assert p is not None
    return p


async def _make_public_file(agent, st, n=33158):
    """The quiet tick makes the public-reply head file (real save)."""
    agent._public_head_wanted = True
    agent._idle_s = lambda: 9999.0
    owner_n = st["head_n"]
    st["head_n"] = n
    assert await agent._public_head_refresh() is True
    st["head_n"] = owner_n


async def _switch(agent, payload, key="slack-thread", rid="slack-ce", public=True):
    t = [slot_session_context.set(key), request_id_context.set(rid),
         reply_surface_context.set(SURFACE_PUBLIC if public else "")]
    try:
        await agent._slot_switch_before(payload)
    finally:
        for var, tok in zip((slot_session_context, request_id_context, reply_surface_context), t):
            var.reset(tok)


def _kinds(d):
    return sorted(json.loads(p.read_text()).get("kind") for p in d.glob("head-*.json"))


# ════════ the payload ════════

async def test_the_public_head_is_the_owners_head_with_the_public_profile(pub):
    """Byte for byte what `handle_chat` sends for an owner turn replying in a
    shared channel: `_public_profile` in the {{PROFILE}} slot, the owner's
    tools — and the private facts are not in it."""
    agent, llm, st, fake = pub
    assert await agent._public_head_payload() is None             # no warm-up yet: nothing to build on
    owner, _, _ = await agent._head_payload(agent._RequestState(agent))
    base = agent._head_payload_base
    public = await _public_payload(agent)
    assert agent._head_payload_base is base                      # never the owner's warm-up base
    assert public["tools"] is base["tools"]                       # the warm-up's own tool block, not rebuilt
    want = (A.model_wording(SYSTEM_PROMPT).replace("{{PROFILE}}", A._public_profile(PROFILE.replace("\r", "")))
            + A._STABLE_SKILL_INSTRUCTION).replace("\r", "")
    sys_pub = public["messages"][0]["content"]
    assert sys_pub == want
    assert "- name: Elena Markou" in sys_pub and A._PUBLIC_REPLY_NOTICE in sys_pub
    assert "a private fact" not in sys_pub and "a private fact" in owner["messages"][0]["content"]
    assert public["tools"] == owner["tools"]
    assert L.shares_head_tools(_with(public), L.head_shape(owner))
    assert not L.opens_with_head(_with(public), L.head_shape(owner))


async def test_the_public_head_carries_the_warm_ups_level(pub, monkeypatch):
    agent, llm, st, fake = pub
    monkeypatch.setattr(A.GhostAgent, "_warm_up_effort",
                        lambda self, p: {**p, "chat_template_kwargs": {"reasoning_effort": "xhigh"}})
    await agent._head_payload(agent._RequestState(agent))
    assert (await _public_payload(agent))["chat_template_kwargs"] == {"reasoning_effort": "xhigh"}
    assert "chat_template_kwargs" not in agent._head_payload_base


# ════════ the file, made at a quiet tick ════════

async def test_a_quiet_tick_makes_the_public_file_then_puts_the_owners_head_back(pub):
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    owner_key = agent._head_plan_last["key"]
    assert await agent._public_head_refresh() is False           # nobody asked: nothing sent
    sent = st["sent"]
    assert st["sent"] == sent and _kinds(fake.d) == [H.OWNER]
    fake.restores.clear()
    await _make_public_file(agent, st)
    assert st["kw"]["task_label"] == "main-prefix-public"
    assert st["kw"]["timeout"] == A.PUBLIC_HEAD_MAKE_S and A.PUBLIC_HEAD_MAKE_S > 300.0
    assert A._PUBLIC_REPLY_NOTICE in st["payload"]["messages"][0]["content"]
    assert _kinds(fake.d) == [H.OWNER, H.PUBLIC]
    assert fake.restores == [f"head-{owner_key}.bin"] and llm._head_displaced is False
    hs = await agent._public_head_plan(llm)
    assert hs["have"] and hs["n_tokens"] == 33158
    assert await agent._public_head_refresh() is False           # made once


async def test_the_members_file_is_still_its_own_kind(pub):
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    agent._member_head_wanted = True
    agent._idle_s = lambda: 9999.0
    assert await agent._member_head_refresh() is True
    assert st["kw"]["task_label"] == "main-prefix-members" and st["kw"]["timeout"] == 300.0
    assert _kinds(fake.d) == [H.MEMBER, H.OWNER]
    assert any("saved the members' head" in x for x in st["lines"])


def test_a_public_file_never_pushes_out_an_owner_head_and_is_never_restored_at_llama_start(tmp_path):
    d = tmp_path
    now = time.time()
    for i, kind in enumerate([H.OWNER, H.MEMBER, H.PUBLIC, H.PUBLIC, H.PUBLIC, H.PUBLIC]):
        key = f"{i:016x}"
        (d / f"head-{key}.bin").write_bytes(b"x" * 10)
        (d / f"head-{key}.json").write_text(json.dumps(
            {"n_tokens": 100 + i, "bytes": 10, "identity": "I", "saved_at": now + i, "kind": kind}))
    H.prune(d, identity="I")
    kinds = _kinds(d)
    assert kinds.count(H.OWNER) == 1 and kinds.count(H.MEMBER) == 1 and kinds.count(H.PUBLIC) == H.KEEP
    assert len({H.OWNER, H.MEMBER, H.PUBLIC, H.CONV}) == 4
    assert H.newest_head_for(d, "I") == f"{0:016x}"               # the owner's, though older
    assert H.MAX_AGE_S[H.PUBLIC] <= H.MAX_AGE_S[H.OWNER]


# ════════ the switch ════════

async def test_the_owners_public_call_gets_its_own_head_back(pub):
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    owner_key = agent._head_plan_last["key"]
    await _make_public_file(agent, st)
    pub_key = agent._public_head_last["key"]
    fake.slot_n, fake.restores = 41000, []                       # another conversation's state
    st["lines"].clear()
    llm._slot_request, llm._slot_head_tag, llm._slot_changed_at = "old", "old-tag", 0.0
    meta = fake.d / f"head-{pub_key}.json"
    import os
    os.utime(meta, (1.0, 1.0))
    call = _with(await _public_payload(agent))
    await _switch(agent, call)
    assert fake.restores == [f"head-{pub_key}.bin"] and pub_key != owner_key
    assert meta.stat().st_mtime > 1000.0                          # used: the age cap counts from now
    assert llm._slot_request is None and llm._slot_head_tag is None and llm._slot_changed_at > 0.0
    assert any("restored the owner's public-reply head before this request in" in x
               and "replaced 41,000 tokens of the previous conversation" in x for x in st["lines"])
    assert llm._restore_check["payload"] is call and llm._restore_check["n"] == 33158
    assert llm._restore_check["what"] == "head"


async def test_the_same_call_off_a_public_surface_restores_the_owners_head_as_before(pub):
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    owner_key = agent._head_plan_last["key"]
    await _make_public_file(agent, st)
    fake.slot_n, fake.restores = 41000, []
    await _switch(agent, _with(await _public_payload(agent)), public=False)
    assert fake.restores == [f"head-{owner_key}.bin"]
    assert any("tools only, not the system text" in x for x in st["lines"])


async def test_no_public_file_yet_asks_the_tick_and_restores_the_owners_head_as_before(pub):
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    owner_key = agent._head_plan_last["key"]
    fake.slot_n, fake.restores = 41000, []
    await _switch(agent, _with(await _public_payload(agent)))
    assert agent._public_head_wanted is True
    assert fake.restores == [f"head-{owner_key}.bin"]
    assert any("public-reply head: no file yet" in x for x in st["info"])


async def test_a_public_call_that_does_not_open_with_the_public_head_falls_back(pub):
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    owner_key = agent._head_plan_last["key"]
    await _make_public_file(agent, st)
    fake.slot_n, fake.restores = 41000, []
    p = await _public_payload(agent)
    other = dict(p)
    other["messages"] = [{"role": "system", "content": "Elena changed her name meanwhile."}]
    await _switch(agent, _with(other))
    assert fake.restores == [f"head-{owner_key}.bin"]
    assert any("does not open with it" in x for x in st["info"])


async def test_a_public_head_at_another_level_falls_back(pub, monkeypatch):
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    owner_key = agent._head_plan_last["key"]
    await _make_public_file(agent, st)
    real_plan = agent._public_head_plan

    async def plan_at_medium(llm_):
        hs = await real_plan(llm_)
        return {**hs, "effort": "medium"}
    agent._public_head_plan = plan_at_medium
    monkeypatch.setattr(A.GhostAgent, "_call_level", staticmethod(lambda payload: "xhigh"))
    monkeypatch.setattr(A.GhostAgent, "_slot_level_now", lambda self, cur: None)
    monkeypatch.setattr(A.GhostAgent, "_head_plan_for_level", lambda self, *a: _none())
    fake.slot_n, fake.restores = 41000, []
    await _switch(agent, _with(await _public_payload(agent)))
    assert fake.restores == [f"head-{owner_key}.bin"]
    assert any("planned at medium effort, this call runs at xhigh" in x for x in st["info"])


async def _none():
    return None


async def test_a_slot_that_holds_the_public_head_is_left_alone(pub):
    """Nothing posted — and the owner's head is not put over it either."""
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    await _make_public_file(agent, st)
    fake.slot_n, fake.restores = 33158, []
    await _switch(agent, _with(await _public_payload(agent)))
    assert fake.restores == []


# ════════ the save floor (fix 2) ════════

def _note(llm, payload, key="slack-thread", rid="slack-ce"):
    t1, t2 = slot_session_context.set(key), request_id_context.set(rid)
    try:
        L.note_main_slot_prompt(llm, payload, "turn", usage=(34158, 50))
    finally:
        slot_session_context.reset(t1)
        request_id_context.reset(t2)


async def _look_save(agent, llm, n, public_file):
    """slack-ce: the owner's public call built `n` tokens, then its picture
    look is about to displace it."""
    await agent.warm_up_main_prefix(quiet=True)
    if public_file:
        await _make_public_file(agent, agent._st)
    call = _with(await _public_payload(agent))
    await agent._public_head_plan(llm)                # (the request's switch made it)
    _note(llm, call)
    assert llm._head_displaced is True and llm._slot_moved_on is False
    agent._fake.slot_n = n
    return await agent._conv_save(llm, "this request's picture look", time.monotonic() + 60)


@pytest.fixture
def floor(pub):
    agent, llm, st, fake = pub
    agent._st, agent._fake = st, fake
    st["head_n"] = 33158                                        # the owner's head
    return agent, llm, st, fake


async def test_a_public_state_with_no_public_head_file_is_saved_before_the_look(floor):
    """slack-ce: 34,158 tokens, none of them from a head file — saved."""
    agent, llm, st, fake = floor
    ok = await _look_save(agent, llm, 34158, public_file=False)
    assert ok is True
    conv = [p for p in fake.d.glob("head-*.json") if json.loads(p.read_text()).get("kind") == H.CONV]
    assert len(conv) == 1 and json.loads(conv[0].read_text())["n_tokens"] == 34158
    assert not any("under the" in x for x in st["info"])


async def test_a_public_state_on_its_own_head_file_keeps_the_floor(floor):
    """With the public-reply head on disk the 1k tail re-reads faster than a
    save — the floor counts from THAT head."""
    agent, llm, st, fake = floor
    ok = await _look_save(agent, llm, 34158, public_file=True)
    assert ok is False
    assert any("1000 tokens past the head, under the 3072 floor" in x for x in st["info"])


async def test_an_owner_state_on_the_owners_head_keeps_the_floor(floor):
    agent, llm, st, fake = floor
    await agent.warm_up_main_prefix(quiet=True)
    _note(llm, _with(st["payload"]), key="web", rid="r1")
    assert llm._head_displaced is False
    fake.slot_n = 33158 + 1107
    assert await agent._conv_save(llm, "this request's picture look", time.monotonic() + 60) is False
    assert any("1107 tokens past the head, under the 3072 floor" in x for x in st["info"])


@pytest.mark.parametrize("displaced,tag,pub_file,identity,want", [
    (False, "x", False, "same", "owner"),       # opens with the owner's head
    (True, "pub", True, "same", "public"),      # opens with the public head, file there
    (True, "pub", False, "same", 0),            # its head has no file
    (True, "other", True, "same", 0),           # opens with neither
    (True, None, True, "same", 0),              # no record of what it opens with
    (True, None, True, "none", 0),              # …and a public plan with no tag either
    (True, "pub", True, "other", 0),            # the public plan is another server's
])
def test_what_a_head_file_gives_back_of_the_state(tmp_path, displaced, tag, pub_file, identity, want):
    d = tmp_path

    def put(key, n, kind):
        (d / f"head-{key}.bin").write_bytes(b"x" * 10)
        (d / f"head-{key}.json").write_text(json.dumps(
            {"n_tokens": n, "bytes": 10, "identity": "I", "saved_at": time.time(), "kind": kind}))
    put("0" * 16, 33158, H.OWNER)
    if pub_file:
        put("1" * 16, 33100, H.PUBLIC)
    agent = SimpleNamespace(_public_head_last={"dir": d, "key": "1" * 16,
                                               "tag": None if identity == "none" else "pub",
                                               "identity": "J" if identity == "other" else "I"})
    llm = SimpleNamespace(_head_displaced=displaced, _slot_head_tag=None if tag is None else tag)
    hs = {"dir": d, "key": "0" * 16, "identity": "I"}
    got = A.GhostAgent._state_head_tokens(agent, llm, hs)
    assert got == {"owner": 33158, "public": 33100}.get(want, want)


# ════════ the tick, and the class (R1) ════════

async def test_the_tick_makes_the_public_file_after_the_members_and_then_warms_nothing(pub):
    """A tick that sent the public head's prefill is that tick's one prefill."""
    agent, llm, st, fake = pub
    ticks, warms, order = [], [], []

    async def wait(period, sleep, early=True):
        ticks.append(1)
        if len(ticks) > 1:
            raise RuntimeError("stop")
        return ""

    async def warm(**kw):
        warms.append(1)

    async def metrics():
        return 0, 100

    async def member():
        order.append("member")
        return False

    async def public():
        order.append("public")
        return True
    agent._rewarm_wait, agent.warm_up_main_prefix = wait, warm
    agent._member_head_refresh, agent._public_head_refresh = member, public
    with pytest.raises(RuntimeError):
        await agent.rewarm_main_prefix_loop(60, metrics=metrics)
    assert order == ["member", "public"] and warms == []


def _uses(node, kind: str) -> bool:
    import ast
    if kind == "fill":                                  # the "{{PROFILE}}" placeholder, filled
        return isinstance(node, ast.Constant) and node.value == "{{PROFILE}}"
    if kind == "public":                                # the profile cut for a shared channel
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "_public_profile")
    return isinstance(node, ast.Name) and node.id == "_MEMBER_PROFILE_PLACEHOLDER"


def _sites(tree, kind: str):
    """The innermost enclosing function of every use of ``kind``, one per use."""
    import ast
    out = []

    def walk(node, fn):
        for ch in ast.iter_child_nodes(node):
            inner = ch.name if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            if _uses(ch, kind) and fn is not None:
                out.append(fn)
            walk(ch, inner)
    walk(tree, None)
    return sorted(out)


def _agent_module():
    import ast
    import pathlib
    return ast.parse(pathlib.Path(A.__file__).read_text(encoding="utf-8"))


PROFILE_SITES = {"fill": ["_head_system_text", "handle_chat"],
                 # (`_request_too_long_reply` only counts its size: nothing is sent)
                 "public": ["_public_head_payload", "_request_too_long_reply", "handle_chat"],
                 "member": ["_head_payload", "handle_chat"]}


def test_every_profile_variant_of_the_system_text_has_its_head():
    """R1: the system text's {{PROFILE}} is filled in exactly two places — the
    live request and the head builder — and each cut of the profile (the
    member placeholder, the public profile) appears in both. A third variant
    added to `handle_chat` alone opens with no saved head (from token 0 on a
    sliding-window model: slack-ce)."""
    tree = _agent_module()
    assert {k: _sites(tree, k) for k in PROFILE_SITES} == PROFILE_SITES


@pytest.mark.parametrize("extra", [
    'async def _side_prompt(self, p):\n    return SYSTEM_PROMPT.replace("{{PROFILE}}", p)\n',
    'def _quiet(self, p):\n    return _public_profile(p)\n',
    'def _members(self):\n    return _MEMBER_PROFILE_PLACEHOLDER\n',
])
def test_the_enumeration_fires_on_a_new_site(extra):
    """R6: the instrument can fail — a new method filling or cutting the profile."""
    import ast
    tree = _agent_module()
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GhostAgent"][0]
    cls.body.append(ast.parse(extra).body[0])
    assert {k: _sites(tree, k) for k in PROFILE_SITES} != PROFILE_SITES


async def test_a_members_file_does_not_start_the_public_refresh(pub):
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    agent._member_head_wanted = True
    agent._idle_s = lambda: 9999.0
    assert await agent._member_head_refresh() is True
    agent._member_head_wanted = False
    sent = st["sent"]
    assert await agent._public_head_refresh() is False and st["sent"] == sent


async def test_after_its_own_look_the_public_call_gets_its_head_back_and_re_reads_only_its_part(pub):
    """slack-ce's second read: the look displaced the slot, nothing was saved
    (its tail is under the floor once the public head is on disk) — the
    public head comes back, not the owner's."""
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    await _make_public_file(agent, st)
    pub_key = agent._public_head_last["key"]
    call = _with(await _public_payload(agent))
    t1, t2 = slot_session_context.set("slack-thread"), request_id_context.set("slack-ce")
    try:
        L.note_main_slot_prompt(llm, call, "turn", usage=(34158, 50))   # its first call
    finally:
        slot_session_context.reset(t1)
        request_id_context.reset(t2)
    agent._side_call_rid, agent._side_call_what_last = "slack-ce", "this request's picture look"
    llm._slot_moved_on = True                                        # the look ran on the slot
    agent._switch_done = {"slack-ce": {"tools"}}                     # its first call decided already
    fake.slot_n, fake.restores = 576, []
    st["lines"].clear()
    await _switch(agent, _with(await _public_payload(agent), "after the look"))
    assert fake.restores == [f"head-{pub_key}.bin"]
    assert any("restored the owner's public-reply head before this request after its own picture look"
               in x and "it re-reads its part past the head" in x for x in st["lines"])


# ════════ review r1 ════════

@pytest.mark.parametrize("native", [False, True])
async def test_a_real_public_owner_request_opens_with_the_public_head(monkeypatch, tmp_path, native):
    """Not the head builder's own recipe: the payload `handle_chat` really
    sends for an owner turn replying in a shared channel opens with
    `_public_head_payload` (system text byte for byte, the same tool block),
    and does NOT open with the owner's head."""
    from unittest.mock import AsyncMock
    from tests.helpers import FakeBgTasks
    from tests.test_requester_role import _agent, _resp as _r
    agent, ctx, _ = _agent(monkeypatch, tmp_path)
    ctx.args.native_tools = native
    owner, _, _ = await agent._head_payload(agent._RequestState(agent))      # the warm-up's
    ctx.llm_client.chat_completion = AsyncMock(side_effect=[_r("Hello there."), _r("(unreachable)")])
    t = reply_surface_context.set(SURFACE_PUBLIC)
    try:
        await agent.handle_chat({"messages": [{"role": "user", "content": "hi all"}]},
                                FakeBgTasks(), request_id="slack-vx", requester_role="owner")
    finally:
        reply_surface_context.reset(t)
    first = ctx.llm_client.chat_completion.call_args_list[0]
    sent = first.args[0] if first.args and isinstance(first.args[0], dict) else first.kwargs
    head = await agent._public_head_payload()
    assert sent["messages"][0]["content"] == head["messages"][0]["content"]
    assert "- name: Dora" in head["messages"][0]["content"] and "Testopoulou" not in head["messages"][0]["content"]
    assert L.opens_with_head(sent, L.head_shape(head))
    assert not L.opens_with_head(sent, L.head_shape(owner))
    assert bool(sent.get("tools")) is native


async def test_the_same_public_conversations_follow_up_is_left_alone(pub):
    """The slot holds this Slack thread's own state (public head + its part):
    its next call resumes from it — no head goes over it."""
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    await _make_public_file(agent, st)
    call = _with(await _public_payload(agent))
    t1, t2 = slot_session_context.set("slack-thread"), request_id_context.set("slack-ce")
    try:
        L.note_main_slot_prompt(llm, call, "turn", usage=(34158, 50))
    finally:
        slot_session_context.reset(t1)
        request_id_context.reset(t2)
    fake.slot_n, fake.restores = 34600, []
    await _switch(agent, _with(await _public_payload(agent), "a second call"), rid="slack-ce")
    assert fake.restores == []


async def test_a_public_call_after_an_outside_call_gets_its_own_head(pub):
    """The outside branch took every call and restored only head-opening ones:
    a public call got nothing and was read from token 0."""
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    await _make_public_file(agent, st)
    pub_key = agent._public_head_last["key"]
    L.note_outside_call(llm, "start", "eva")
    fake.slot_n, fake.restores = 3300, []
    await _switch(agent, _with(await _public_payload(agent)))
    assert fake.restores == [f"head-{pub_key}.bin"]


@pytest.mark.parametrize("who", ["request", "stream", "outside call"])
async def test_a_request_arriving_during_the_prefill_drops_it(pub, monkeypatch, who):
    """Review r1: a ~170 s prefill a request would wait behind, then find a
    head that is not its own — dropped; the next quiet tick makes the file.
    Review r2: an outside call queued behind it too (its state would replace
    the head before the save, and the key was never tried again); and the
    slot's marks say a background call left part of a head in it."""
    import asyncio
    agent, llm, st, fake = pub
    monkeypatch.setattr(A, "SIDE_HEAD_POLL_S", 0.01)
    await agent.warm_up_main_prefix(quiet=True)
    agent._public_head_wanted = True
    agent._idle_s = lambda: 9999.0
    cancelled = []

    async def slow(payload, **kw):
        try:
            if who == "request":
                llm.foreground_requests = 1                       # the owner writes meanwhile
            elif who == "stream":
                llm._main_streams_open = 1
            else:
                L.note_outside_call(llm, "start", "eva")
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(kw.get("task_label"))
            raise
    llm.chat_completion = slow
    fake.restores = []
    assert await asyncio.wait_for(agent._public_head_refresh(), 5) is True
    assert cancelled == ["main-prefix-public"]
    assert _kinds(fake.d) == [H.OWNER] and fake.restores == []    # nothing saved; the request restores
    assert agent._public_head_tried is None                       # the next quiet tick tries again
    assert any("public-reply head prefill dropped" in x for x in st["info"])
    assert llm._slot_moved_on is True and llm._head_displaced is True
    assert "public-reply head prefill (dropped)" in llm._head_displaced_by


async def test_a_miss_is_said_once_per_public_head(pub):
    """Review r2: once per process hid every later miss, a real divergence too."""
    agent, llm, st, fake = pub
    await agent.warm_up_main_prefix(quiet=True)
    await _make_public_file(agent, st)
    other = dict(await _public_payload(agent))
    other["messages"] = [{"role": "system", "content": "not the public head"}]
    for _ in range(2):
        await agent._public_head_before(llm, _with(other), time.monotonic() + 30, None, "this request", False)
    agent.context.profile_memory = SimpleNamespace(get_context_string=lambda: "## Root:\n- name: Elena M.\n")
    await agent._public_head_before(llm, _with(other), time.monotonic() + 30, None, "this request", False)
    assert sum("does not open with it" in x for x in st["info"]) == 2
