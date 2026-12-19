"""§4YF (2026-12-19, req a3b20091): `checklist` called with items and NO action.

The model sent four items and no `action`; the tool read that as `view`,
answered "Checklist: empty." and kept nothing. The closing `checklist check`
then failed on the empty list and the whole turn — a build that worked — was
booked failed. Items with no action are the list to keep.
"""
import asyncio
import types

import pytest

from ghost_agent.tools import checklist as K

ITEMS = [{"title": "Desktop and dock", "check": "python3 pass.py"},
         {"title": "Terminal works", "check": "python3 pass.py"}]


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def ctx(tmp_path):
    from ghost_agent.utils.logging import conversation_key_context
    tok = conversation_key_context.set("conv-4yf")
    yield types.SimpleNamespace(memory_dir=str(tmp_path / "sys" / "memory"), current_project_id=None)
    conversation_key_context.reset(tok)


async def _ex(command):
    return f"EXIT CODE: {0 if 'pass' in command else 1}\n--- STDOUT ---\nran {command}"


def test_items_without_action_are_saved_and_the_close_check_passes(ctx, tmp_path):
    """The recorded sequence. Fails where a missing action is `view`."""
    out = str(run(K.tool_checklist(ctx, items=ITEMS)))
    assert "Checklist saved" in out and "taken as `set`" in out
    assert "#1 Desktop and dock" in out and "#2 Terminal works" in out
    out = str(run(K.tool_checklist(ctx, action="check", run_execute=_ex, sandbox_dir=tmp_path)))
    assert "CHECKLIST ERROR" not in out and "✓ #1" in out and "✓ #2" in out


def test_items_without_action_never_replace_an_existing_list(ctx, tmp_path):
    """A guess must not destroy state: on a list that exists the items are ADDED.
    Fails where the inferred action is always `set`."""
    run(K.tool_checklist(ctx, action="set", items=[{"title": "first", "check": "python3 pass.py"}]))
    run(K.tool_checklist(ctx, action="check", run_execute=_ex, sandbox_dir=tmp_path))
    out = str(run(K.tool_checklist(ctx, items=[{"title": "second", "check": "python3 pass.py"}])))
    assert "taken as `add`" in out
    assert "✓ #1 first" in out and "○ #2 second" in out


def test_no_action_and_no_items_is_still_a_view(ctx):
    for kw in ({}, {"items": None}, {"items": []}, {"items": ""}):
        assert "empty" in str(run(K.tool_checklist(ctx, **kw))).lower(), kw
    run(K.tool_checklist(ctx, action="set", items=ITEMS))
    out = str(run(K.tool_checklist(ctx)))
    assert "#1 Desktop and dock" in out and "saved" not in out.lower()


def test_an_explicit_action_is_never_overridden(ctx):
    """`view` with stray items stays a view; `set` says nothing about a guess."""
    assert "empty" in str(run(K.tool_checklist(ctx, action="view", items=ITEMS))).lower()
    out = str(run(K.tool_checklist(ctx, action="set", items=ITEMS)))
    assert "Checklist saved" in out and "No action was given" not in out
    out = str(run(K.tool_checklist(ctx, operation="add", items=[{"title": "x", "check": "python3 pass.py"}])))
    assert "No action was given" not in out and "#3 x" in out


def test_bad_items_without_action_are_refused_with_the_items_error(ctx):
    out = run(K.tool_checklist(ctx, items=[{"title": "no check"}]))
    assert "CHECKLIST ERROR" in str(getattr(out, "text", out))
    assert "empty" in str(run(K.tool_checklist(ctx))).lower()          # nothing was kept


# ── review round ─────────────────────────────────────────────────────────────

def test_the_same_items_sent_again_do_not_double_the_list(ctx):
    for _ in range(3):
        out = str(run(K.tool_checklist(ctx, items=ITEMS)))
    assert "0/2" in out and "#3" not in out
    out = str(run(K.tool_checklist(ctx, action="add", items=ITEMS)))    # an explicit add is as it was
    assert "0/4" in out


def test_an_unchecked_list_is_not_replaced_either(ctx):
    """Fails for "add only when something has passed"."""
    run(K.tool_checklist(ctx, action="set", items=[{"title": "first", "check": "python3 pass.py"}]))
    out = str(run(K.tool_checklist(ctx, items=[{"title": "second", "check": "python3 pass.py"}])))
    assert "#1 first" in out and "#2 second" in out and "taken as `add`" in out


@pytest.mark.parametrize("empty", [None, "", "  ", "[]", "null", [], {}, (), 0, False, 5])
def test_no_real_items_is_a_view_not_a_rejection(ctx, empty):
    out = run(K.tool_checklist(ctx, items=empty))
    assert str(out).strip() == "Checklist: empty.", (empty, out)
    run(K.tool_checklist(ctx, action="set", items=ITEMS))
    out = str(run(K.tool_checklist(ctx, items=empty)))
    assert "#1 Desktop and dock" in out and "0/2" in out and "saved" not in out.lower()


def test_blank_and_cased_actions_are_as_before(ctx):
    out = run(K.tool_checklist(ctx, action="  "))
    assert "action must be" in str(getattr(out, "text", out))
    out = run(K.tool_checklist(ctx, action="  ", items=ITEMS))
    assert "action must be" in str(getattr(out, "text", out))
    assert "Checklist saved" in str(run(K.tool_checklist(ctx, action=" SET ", items=ITEMS)))


def test_string_items_without_action(ctx):
    import json
    out = str(run(K.tool_checklist(ctx, items=json.dumps(ITEMS))))
    assert "taken as `set`" in out and "0/2" in out


def test_inferred_add_respects_the_cap(ctx):
    full = [{"title": f"t{i}", "check": "python3 pass.py"} for i in range(K.MAX_ITEMS)]
    run(K.tool_checklist(ctx, action="set", items=full))
    out = run(K.tool_checklist(ctx, items=ITEMS))
    assert "at most" in str(getattr(out, "text", out))
    assert f"0/{K.MAX_ITEMS}" in str(run(K.tool_checklist(ctx)))


def test_the_loop_and_the_narration_read_the_call_as_the_tool_does():
    """One reader (`call_action`): a no-action call with items WRITES."""
    import ghost_agent.core.agent as A
    from ghost_agent.core import progress as P
    assert K.call_action({"items": ITEMS}) == "set" and A._checklist_call_writes({"items": ITEMS})
    assert P.tool_key("checklist", {"items": ITEMS}) == "checklist.set"
    for args in ({}, {"items": []}, {"items": "[]"}, {"action": "view", "items": ITEMS}, {"ids": [1]}, None):
        assert K.call_action(args) == "view" and not A._checklist_call_writes(args), args
    assert P.tool_key("checklist", {}) == "checklist"
    assert K.call_action({"operation": "CHECK"}) == "check" and A._checklist_call_writes({"action": "clear"})
