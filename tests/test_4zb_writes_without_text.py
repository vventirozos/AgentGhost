"""§4ZB (req 96653946): on Splash a strict tool's fields can only be written in schema order, so a file write that said
`more_parts` first could never add its `content`; six such misses then ended a turn that was making progress."""
import asyncio
import importlib
from unittest.mock import AsyncMock

from ghost_agent.core import agent as A
from ghost_agent.core import engine as E
from ghost_agent.core.strikes import StrikeLedger

H = importlib.import_module("tests.test_synthetic_strike_ledger")


def _tool(name, required=(), optional=(), **kw):
    props = {k: {"type": "string"} for k in (*required, *optional)}
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": props, "required": list(required)}, **kw}}


def _strict(*tools):
    E.set_main("splash")
    try:
        return {t["function"]["name"]: t["function"]["strict"] for t in E.shape({"messages": [], "tools": list(tools)})["tools"]}
    finally:
        E.set_main("")


def test_only_a_tool_whose_order_can_cost_a_field_is_freed():
    got = _strict(_tool("files", ["path"], ["content", "more_parts"]), _tool("one", ["q"], ["n"]), _tool("req", ["a", "b", "c"]),
                  _tool("none"))
    assert got == {"files": False, "one": True, "req": True, "none": True}


def test_one_tool_always_stays_strict_so_that_names_stay_right():
    files, lab = _tool("files", ["path"], ["content", "more_parts"]), _tool("lab", [], ["a", "b"])
    assert _strict(files) == {"files": True}
    assert _strict(files, lab) == {"files": True, "lab": True}
    assert _strict(files, _tool("own", ["q"], strict=False)) == {"files": True, "own": False}
    assert _strict(files, _tool("own", [], ["a", "b"], strict=True)) == {"files": False, "own": True}


def test_odd_tool_definitions_are_not_a_crash():
    for p in (None, [], {"properties": None}, {"properties": []}, {"properties": {"a": {}, "b": {}}, "required": None}):
        assert _strict({"type": "function", "function": {"name": "x", "parameters": p}}, _tool("one", ["q"]))["one"] is True


def test_the_live_tools_file_tool_is_freed_and_some_tool_is_strict():
    from ghost_agent.tools.registry import TOOL_DEFINITIONS
    got = _strict(*TOOL_DEFINITIONS)
    assert got["file_system"] is False and got["introspect"] is False and any(got.values())


# --- the guard, through the real dispatch loop -------------------------------------

def _run(calls, strikes, failures=0, result="SUCCESS: Wrote 10 chars to 'a.html'."):
    from ghost_agent.tools.outcome import ToolOutcome
    res = ToolOutcome.ok(result, world_changed=True) if result.startswith("SUCCESS") else ToolOutcome.failed(result, reason_code="x")
    agent = H._make_agent({"file_system": AsyncMock(return_value=res)})
    ts = H._make_ts([H._call(f"c{i}", "file_system", a) for i, a in enumerate(calls)], strikes, failures)
    asyncio.run(agent._dispatch_and_process_tool_batch(ts))
    return ts


def _said(ts):
    return "\n".join(str(m["content"]) for m in ts.messages if m.get("role") == "tool")


MISS = {"operation": "write", "path": "a.html", "more_parts": True}
EMPTY = {"operation": "write", "path": "a.html", "append": True, "content": ""}
GOOD = {"operation": "write", "path": "a.html", "content": "<p>x</p>"}


def test_a_write_that_lands_gives_the_misses_back():
    st, n = StrikeLedger(), 0
    for i in range(5):
        n = _run([MISS], st, n).execution_failure_count
    assert n == 5 and st.decay_frozen
    n = _run([GOOD], st, n).execution_failure_count
    assert n == 0 and not st.decay_frozen and st.empty_write_strikes == 0
    assert _run([MISS], st, n).execution_failure_count == 1


def test_without_a_landed_write_they_still_reach_the_cap():
    st, n = StrikeLedger(), 0
    for i in range(6):
        n = _run([MISS], st, n).execution_failure_count
    assert n == 6 and st.empty_write_strikes == 6


def test_other_failures_are_not_given_back():
    st = StrikeLedger()
    for _ in range(3):
        st.note_failure("execute", "boom")
    n = _run([MISS], st, 3).execution_failure_count
    assert n == 4
    assert _run([GOOD], st, n).execution_failure_count == 3 and st.decay_frozen
    st2 = StrikeLedger()
    n = _run([MISS], st2, 0).execution_failure_count
    assert _run([{"operation": "delete", "path": "a.html"}], st2, 3, "SUCCESS: deleted").execution_failure_count == 2
    assert st2.empty_write_strikes == 0                         # (the ordinary decay took it: not given back twice)


def test_a_landed_write_without_new_text_gives_nothing_back():
    """Review: a miss and then an empty append, or the same text again, ran without end."""
    st, n, seen = StrikeLedger(), 0, []
    for _ in range(9):
        n = _run([MISS], st, n).execution_failure_count
        n = _run([EMPTY], st, n, "SUCCESS: Finished 'a.html'.").execution_failure_count
        seen.append(n)
    assert max(seen) >= 6, seen
    st, n, seen = StrikeLedger(), 0, []
    for _ in range(9):
        n = _run([MISS], st, n).execution_failure_count
        n = _run([GOOD], st, n).execution_failure_count
        seen.append(n)
    assert max(seen) >= 6, seen


def test_the_first_empty_write_gives_nothing_back_either():
    for text in ("", " \n"):
        st, n = StrikeLedger(), 0
        for _ in range(4):
            n = _run([MISS], st, n).execution_failure_count
        assert _run([{**EMPTY, "content": text}], st, n, "SUCCESS: Finished 'a.html'.").execution_failure_count == 4


def test_a_miss_beside_a_good_write_is_a_new_one():
    st = StrikeLedger()
    n = _run([MISS], st).execution_failure_count
    n = _run([GOOD, MISS, MISS], st, n).execution_failure_count
    assert n == 2 and st.empty_write_strikes == 2


def test_the_advice_counts_misses_not_strikes():
    st = StrikeLedger()
    _run([MISS], st)
    _run([{"operation": "delete", "path": "x"}], st, 1, "SUCCESS: deleted")      # (the decay takes the strike)
    assert st.empty_write_strikes == 0 and "number 2 in a row" in _said(_run([MISS], st))


def test_a_failed_write_gives_nothing_back():
    st = StrikeLedger()
    n = _run([MISS], st, 0).execution_failure_count
    _run([GOOD], st, n, "Error: disk full")
    assert st.empty_write_strikes == 1


def test_the_second_miss_is_told_another_way():
    st = StrikeLedger()
    first, second = (_said(_run([MISS], st)) for _ in range(2))
    assert "DIRECTLY after 'path'" not in first and "empty or missing 'content'" in first
    assert "number 2 in a row" in second and "DIRECTLY after 'path'" in second and "useless" not in first + second


def test_the_finish_hint_stays():
    out = _said(_run([{**MISS, "append": True}], StrikeLedger()))
    assert "send content='' (an empty string) with append=true" in out


def test_the_end_note_names_our_fault_only_for_these_misses():
    st = StrikeLedger()
    assert "failed steps" in A._strike_cap_note("", st)
    for _ in range(3):
        st.note_empty_write()
    note = A._strike_cap_note("", st)
    assert note.startswith("[ATTEMPT_ABORTED_STRIKE_CAP]") and "fault on my side" in note and "rephrase" not in note
    assert "fault on my side" in A._strike_cap_note("", st, 5) and "failed steps" in A._strike_cap_note("", st, 6)
    assert "failed steps" in A._strike_cap_note("", None)
    assert A._strike_cap_note("some_wall", st) == A._wall_cap_note("some_wall")
