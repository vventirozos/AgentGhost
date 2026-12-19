"""§4YH: `X-Ghost-Arm: plain` — the model benchmark's machine-neutral prompt. What belongs to one installation
(profile, owner rules, scrapbook, memory, mood, pitch, self-image, configured services, acquired skills) stays
out, so two hosts give two models the same words. A probe's arm only: an owner's turn never loses anything."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import owner_rules as R
from ghost_agent.tools import registry as T
from ghost_agent.utils import logging as L


class req:
    def __init__(self, rid, arm):
        self.v = [(L.request_id_context, rid), (L.requester_role_context, ""), (L.reply_surface_context, ""),
                  (L.request_origin_context, ""), (L.prompt_arm_context, arm)]

    def __enter__(self):
        self.t = [(var, var.set(val)) for var, val in self.v]

    def __exit__(self, *exc):
        for var, tok in reversed(self.t):
            var.reset(tok)


CTX = SimpleNamespace(turn_origin_label=None, owner_memory_isolated=False, _replay_forbidden_tools=None)

GATES = [
    lambda: A.mood_is_heard_on_this_request(CTX),
    lambda: A.self_image_is_heard_on_this_request(CTX),
    lambda: not A._owner_context_hidden(CTX),
    lambda: not R.rules_withheld(),
]


@pytest.mark.parametrize("shown", GATES)
@pytest.mark.parametrize("rid,arm,want", [("probe-1", "plain", False), ("probe-1", "", True),
                                          ("web-1", "plain", True)])
def test_private_sections_leave_only_a_plain_probe(shown, rid, arm, want):
    with req(rid, arm):
        assert shown() is want


@pytest.mark.parametrize("rid,arm,want", [("probe-1", "plain", False), ("probe-1", "", True),
                                          ("web-1", "plain", True)])
def test_the_pitch_line(monkeypatch, rid, arm, want):
    monkeypatch.setattr(A, "_intent_mod", lambda: SimpleNamespace(acts=lambda what: True))
    monkeypatch.setattr(A, "_intent_mode", lambda: "1")
    monkeypatch.setattr(A, "_register_audience_ok", lambda ctx, it: True)
    with req(rid, arm):
        assert A.register_is_heard_on_this_request(CTX) is want


def test_the_header_value_is_known():
    assert L.parse_prompt_arm("Plain") == L.PLAIN_ARM


def _defs(monkeypatch, rid, arm):
    names = ["execute", "image_generation", "lab", "portfolio"]
    monkeypatch.setattr(T, "get_active_tool_definitions",
                        lambda *a, **k: [{"type": "function", "function": {"name": n}} for n in names])
    state = A.GhostAgent._RequestState(SimpleNamespace(context=CTX, disabled_tools=None))
    with req(rid, arm):
        return [d["function"]["name"] for d in state.get_active_tool_defs("q")]


def test_tools_of_configured_services(monkeypatch):
    assert _defs(monkeypatch, "probe-1", "plain") == ["execute"]
    assert len(_defs(monkeypatch, "probe-1", "")) == 4
    assert len(_defs(monkeypatch, "web-1", "plain")) == 4


@pytest.mark.parametrize("rid,arm,want", [("probe-1", "plain", False), ("probe-1", "", True),
                                          ("web-1", "plain", True)])
def test_acquired_skills(monkeypatch, tmp_path, rid, arm, want):
    asked = []

    class Manager:
        def get_all_skills(self):
            asked.append(1)
            return {}
    monkeypatch.setattr(T.AcquiredSkillManager, "get_shared", classmethod(lambda cls, *a, **k: Manager()))
    ctx = MagicMock(sandbox_dir=str(tmp_path), memory_dir=str(tmp_path))
    with req(rid, arm):
        T.get_active_tool_definitions(ctx, serve_tuned=False)
    assert bool(asked) is want


TREE = ast.parse(Path(A.__file__).read_text(encoding="utf-8"))


def _calls(node, name):
    return any(isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) == name for n in ast.walk(node))


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _ifs(inside):
    """Every `if` whose own body holds a node `inside` accepts, innermost last."""
    return [n for n in ast.walk(TREE) if isinstance(n, ast.If) and any(inside(x) for b in n.body for x in ast.walk(b))]


def test_the_turn_gives_a_plain_probe_the_empty_profile():
    hits = [n for n in ast.walk(TREE) if isinstance(n, ast.If) and _calls(n.test, "plain_arm")
            and any(isinstance(b, ast.Assign) and "PLAIN_PROFILE" in _names(b.value) for b in n.body)]
    assert len(hits) == 1
    assert A.PLAIN_PROFILE == "## Root:\n- name: User\n"


def test_the_turn_takes_no_recall_for_a_plain_probe():
    hits = [n for n in ast.walk(TREE) if isinstance(n, ast.If) and _calls(n.test, "plain_arm")
            and any(isinstance(b, ast.Assign) and getattr(b.targets[0], "id", "") == "bus"
                    and isinstance(b.value, ast.Constant) and b.value.value is None for b in n.body)]
    assert len(hits) == 1


@pytest.mark.parametrize("callee", ["project_name_hint", "own_age_conflict_note"])
def test_owner_notes_are_not_made_for_a_plain_probe(callee):
    """A message with the word "inventory" named the owner's project of that name; an age named their birth date."""
    def made(x):
        return (isinstance(x, ast.Call) and getattr(x.func, "attr", getattr(x.func, "id", "")) == callee
                or isinstance(x, ast.Attribute) and x.attr == callee)
    gates = [n for n in _ifs(made) if any(isinstance(u, ast.UnaryOp) and isinstance(u.op, ast.Not) and _calls(u, "plain_arm")
                                          for u in (n.test.values if isinstance(n.test, ast.BoolOp) else [n.test]))]
    assert len(gates) == 1


def test_both_file_listings_the_model_reads_are_gated():
    """The state block's listing and the one after a missing file (`_RequestState.get_sandbox_state` has no caller
    in the turn: gating that one alone left 98 of the owner's file names in the prompt, 12-19)."""
    hits = [n for n in ast.walk(TREE) if isinstance(n, ast.IfExp) and _calls(n.test, "plain_arm")
            and _names(n.body) == {"PLAIN_SANDBOX"} and _calls(n.orelse, "tool_list_files")]
    assert len(hits) == 2


def test_a_plain_probe_does_not_use_up_the_warm_up_check():
    hits = [n for n in ast.walk(TREE) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_iso"
            and isinstance(n.value, ast.BoolOp) and isinstance(n.value.op, ast.Or)]
    assert hits and all(any(_calls(v, "plain_arm") and not isinstance(v, ast.UnaryOp) for v in n.value.values) for n in hits
                        if _calls(n.value, "reply_is_public"))
    assert any(_calls(n.value, "reply_is_public") for n in hits)


@pytest.mark.parametrize("rid,arm,sent", [("probe-1", "plain", True), ("probe-1", "", False),
                                          ("probe-1", "look_owned", False), ("sched-1", "plain", False)])
def test_only_a_plain_probe_may_name_a_thinking_level(monkeypatch, rid, arm, sent):
    """… and it never moves the owner's warm-up."""
    from ghost_agent.core import model_profile as mp
    monkeypatch.setenv("GHOST_REASONING_EFFORT", "1")
    monkeypatch.setattr(mp, "_main", mp.QWEN38, raising=False)
    agent = A.GhostAgent.__new__(A.GhostAgent)
    agent.context = SimpleNamespace()
    pay = {"messages": [{"role": "user", "content": "hi"}]}
    tok = L.effort_override_context.set("low")
    try:
        with req(rid, arm):
            out = agent._with_turn_effort(pay, rid)
    finally:
        L.effort_override_context.reset(tok)
    assert ((out.get("chat_template_kwargs") or {}).get("reasoning_effort") == "low") is sent
    assert not getattr(agent, "_main_effort_level", "")
