"""§4XP P0 (operator 12-14): the final-reply steers BEFORE the arbiter refactor.

Every steer that fires writes one `Final Steer` line naming its kind (the baseline the refactor is measured
against, and the hook its shadow mode reads). The pins below also hold today's behaviour where a steer had no
test, INCLUDING the quirks the refactor had to preserve. §5AU removed notify, image_markdown and meta_task: that they
no longer cost a call is asserted in tests/test_5au_steer.py.
"""
from __future__ import annotations

import pytest

from ghost_agent.core import agent as A

SEARCH = ("call", "web_search", {"query": "x"})


async def _run(monkeypatch, tmp_path, script, *, request, tools=("web_search",), role="owner"):
    from tests import test_4kv_slack12_fixes as K
    return await K._drive(monkeypatch, tmp_path, script, request=request, tools=tools, role=role)


def _kinds(logged):
    return [c.split(" · ")[0] for t, c, _ in logged if t == "Final Steer"]


def _users(model, i):
    from tests.test_4kv_slack12_fixes import _user_texts
    return _user_texts(model.payloads[i])


# --- one line per kind -------------------------------------------------------------------------------------

CASES = {
    "announced_work": dict(request="what are the latest GDP figures?",
                           script=[("say", "I'll start by searching the web for the latest figures."),
                                   ("say", "The latest figures are not available to me."), ("say", "x")]),
    "filler": dict(request="what is the weather in Kos?",
                   script=[("say", "Let me use `web_search` to look that up for you."),
                           ("say", "I cannot tell."), ("say", "x")]),
    "promise": dict(request="summarise the page about Kos",
                    script=[SEARCH, ("say", "I fetched the page. I will now summarise it for you."),
                            ("say", "Kos is an island."), ("say", "x")]),
}


@pytest.mark.parametrize("kind", sorted(CASES))
async def test_each_steer_that_fires_writes_one_final_steer_line_with_its_kind(monkeypatch, tmp_path, kind):
    c = CASES[kind]
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, c["script"], request=c["request"],
                                        tools=c.get("tools", ("web_search",)))
    assert _kinds(logged) == [kind], [(t, x[:90]) for t, x, _ in logged if t in ("Final Steer", "Agent Parser")]
    line = [x for t, x, _ in logged if t == "Final Steer"][0]
    assert " · turn " in line and line.endswith("owner request")


def _loop_tree():
    import ast
    import inspect
    import textwrap
    return ast.parse(textwrap.dedent(inspect.getsource(A.GhostAgent._turn_final_reply)))   # §4XP P5


def test_the_kinds_list_is_the_order_the_arbiter_tries_them():
    """§4XP P4: the loop's inline blocks are gone — the order lives in the module. §5AU: four kinds, one call."""
    from ghost_agent.core import final_steers as FS
    assert A.FINAL_STEER_KINDS == FS.FINAL_STEER_KINDS == ("announced_work", "filler", "promise", "look")


def test_every_steer_that_fires_continues_the_loop():
    """The call is followed by: a proposal applied → `final_ai_content` replaced, `return "continue"`."""
    import ast
    seen = 0
    for node in ast.walk(_loop_tree()):
        for field in ("body", "orelse"):
            stmts = getattr(node, field, None)
            if not isinstance(stmts, list):
                continue
            for i, st in enumerate(stmts):
                if (isinstance(st, ast.Assign) and isinstance(st.value, ast.Await)
                        and getattr(st.value.value.func, "id", "") == "_final_reply_steer"):
                    nxt = stmts[i + 1]
                    assert ast.unparse(nxt.test) == f"{st.targets[0].id} is not None"
                    assert [ast.unparse(x) for x in nxt.body] == [f"final_ai_content = {st.targets[0].id}",
                                                                  "return 'continue'"]
                    seen += 1
    assert seen == 1


# --- pins for steers that had none -------------------------------------------------------------------------

async def test_filler_is_steered_once_per_request(monkeypatch, tmp_path):
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        ("say", "Let me use `web_search` to look that up for you."),
        ("say", "Let me use `web_search` to look that up for you."), ("say", "x")],
        request="what is the weather in Kos?")
    assert _kinds(logged) == ["filler"]


# --- r1 (fresh-eye review) ---------------------------------------------------------------------------------

def test_the_note_never_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("log sink down")
    monkeypatch.setattr(A, "pretty_log", boom)
    A._final_steer_note("look", 3)                    # no exception
