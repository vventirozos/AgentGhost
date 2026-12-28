"""§4XP P1: `core/final_steers.py` — the final-reply steers as pure functions behind one arbiter, still UNWIRED.

Each steer is driven from a dict of facts (no turn-loop harness). The spec they reproduce is
docs/reference/reliability/final_steers.html; the shadow mode (P2) then compares them with the loop itself.
"""
from __future__ import annotations

import dataclasses

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import final_steers as FS
from ghost_agent.tools.outcome import ToolOutcome

ROW = {"name": "web_search", "args": {"query": "x"}, "content": ToolOutcome.ok("### 1. a page")}
DRAWS = "import * as THREE from 'three';\nconst r = new THREE.WebGLRenderer({antialias: true});\n"


def facts(**kw) -> FS.TurnFacts:
    base = dict(clean_ui="", ui_content="", request="hello", turn=1, max_turns=40, is_final=False, forced=False,
                stop=False, member=False, task_turn=False, tool_rows_request=(),
                available_tools=("web_search",), messages=())
    if "clean_ui" in kw and "ui_content" not in kw:
        kw["ui_content"] = kw["clean_ui"]
    base.update(kw)
    return FS.TurnFacts(**base)


@pytest.fixture
def look_root(tmp_path):
    (tmp_path / "game.js").write_text(DRAWS)
    return tmp_path


def _look_facts(root, **kw):
    w = {"name": "file_system", "args": {"operation": "write", "path": "game.js"}, "content": ToolOutcome.ok("written")}
    base = dict(clean_ui="Built game.js.", tool_rows_request=(w,),
                available_tools=("file_system", "browser", "vision_analysis", "run"),
                look_roots=lambda: (str(root), str(root)))
    base.update(kw)
    return facts(**base)


# one firing case per kind (facts, latch) — every gate test starts from these
def FIRING(kind, root):
    return {
        "announced_work": facts(clean_ui="I'll start by searching the web for the latest figures.",
                                request="what are the latest GDP figures?"),
        "filler": facts(clean_ui="Let me use `web_search` to look that up for you.",
                        request="what is the weather in Kos?"),
        "promise": facts(clean_ui="I fetched the page. I will now summarise it for you.", tool_rows_request=(ROW,)),
        "look": _look_facts(root),
    }[kind]


@pytest.mark.parametrize("kind", FS.FINAL_STEER_KINDS)
async def test_each_steer_fires_on_its_case_and_the_arbiter_returns_it(kind, look_root):
    f = FIRING(kind, look_root)
    p = FS.STEERS[kind](f, FS.Latch())
    assert p is not None and p.kind == kind and p.text
    assert (await FS.arbitrate(f, FS.Latch())).kind == kind


def test_the_kinds_match_the_loop():
    assert FS.FINAL_STEER_KINDS == A.FINAL_STEER_KINDS
    assert FS.LOOK_STEER_MIN_S == A.LOOK_STEER_MIN_S
    assert set(FS.GATES) == set(FS.STEERS) == set(FS.FINAL_STEER_KINDS)


# --- the gate table, every flag, every kind ----------------------------------------------------------------

FLAG_FACT = {"final": "is_final", "forced": "forced", "stop": "stop"}


@pytest.mark.parametrize("kind", FS.FINAL_STEER_KINDS)
@pytest.mark.parametrize("flag", ["final", "forced", "stop"])
def test_final_forced_stop_block_exactly_the_steers_the_spec_says(kind, flag, look_root):
    f = dataclasses.replace(FIRING(kind, look_root), **{FLAG_FACT[flag]: True})
    blocked = FS.STEERS[kind](f, FS.Latch()) is None
    assert blocked == getattr(FS.GATES[kind], flag), (kind, flag)


def test_the_gate_table_is_the_spec_table():
    """Spec page row by row. §4XP P7 (operator 12-14): every kind blocked on final/forced/stop; promise needs a
    turn left."""
    G = FS.GATES
    assert all(G[k].final and G[k].forced and G[k].stop for k in G)
    assert {k: G[k].turns_left for k in G if G[k].turns_left} == {"announced_work": 1, "promise": 1, "look": 5}


@pytest.mark.parametrize("kind", FS.FINAL_STEER_KINDS)
def test_an_empty_reply_is_never_steered_by_the_reply_steers(kind, look_root):
    f = dataclasses.replace(FIRING(kind, look_root), clean_ui="")
    assert FS.STEERS[kind](f, FS.Latch()) is None


@pytest.mark.parametrize("kind", ["filler"])
@pytest.mark.parametrize("flag", ["forced", "is_final", "stop"])
def test_p7_the_one_that_lacked_stop_gates_now_stops(kind, flag, look_root):
    f = FIRING(kind, look_root)
    assert FS.STEERS[kind](f, FS.Latch()) is not None
    assert FS.STEERS[kind](dataclasses.replace(f, **{flag: True}), FS.Latch()) is None


@pytest.mark.parametrize("kind,max_turns,fires", [
    ("announced_work", 3, True), ("announced_work", 2, False),     # turn 1 < max-1
    ("look", 7, True), ("look", 6, False),                         # turn 1 < max-5
    ("promise", 3, True), ("promise", 2, False),   # §4XP P7: turn room
    ("filler", 2, True)])
def test_turn_room(kind, max_turns, fires, look_root):
    f = dataclasses.replace(FIRING(kind, look_root), max_turns=max_turns)
    assert (FS.STEERS[kind](f, FS.Latch()) is not None) == fires


@pytest.mark.parametrize("kind", FS.FINAL_STEER_KINDS)
def test_members(kind, look_root):
    f = dataclasses.replace(FIRING(kind, look_root), member=True)
    blocked = FS.STEERS[kind](f, FS.Latch()) is None
    # look needs browser+vision+run, none of which a member has
    assert blocked == (kind == "look"), kind


# --- latches ------------------------------------------------------------------------------------------------

ONCE = ("work_nudge_used", "promise_fired", "look_fired")       # the once-flags (§5AU D-4 added the carry fields)


@pytest.mark.parametrize("kind,attrs", [
    ("announced_work", ("promise_fired", "work_nudge_used")),
    ("promise", ("promise_fired", "work_nudge_used")),
    ("look", ("promise_fired", "work_nudge_used", "look_fired"))])
def test_latch_attributes_block(kind, attrs, look_root):
    f = FIRING(kind, look_root)
    for a in attrs:
        assert FS.STEERS[kind](f, FS.Latch(**{a: True})) is None, (kind, a)
    others = [x for x in ONCE if x not in attrs]
    for a in others:
        assert FS.STEERS[kind](f, FS.Latch(**{a: True})) is not None, (kind, a)


def test_mark_sets_the_kinds_own_flag():
    for kind, attr in FS._LATCH_OF.items():
        L = FS.Latch()
        L.mark(kind)
        assert getattr(L, attr) and sum(getattr(L, x) for x in ONCE) == 1
    L = FS.Latch()
    L.mark("filler")                                     # message-scan latches: nothing to set
    assert L == FS.Latch()


def test_filler_latches_by_scanning_messages(look_root):
    f = FIRING("filler", look_root)
    nudged = ({"role": "user", "content": "q", "_request": True},
              {"role": "user", "content": A._FILLER_ALERT_HEAD + " `web_search`…"})
    assert FS.STEERS["filler"](dataclasses.replace(f, messages=nudged), FS.Latch()) is None
    earlier = ({"role": "user", "content": A._FILLER_ALERT_HEAD + " `web_search`…"},
               {"role": "user", "content": "q", "_request": True})
    assert FS.STEERS["filler"](dataclasses.replace(f, messages=earlier), FS.Latch()) is not None   # request-scoped


# --- per-steer details --------------------------------------------------------------------------------------

def test_announced_tail_carries_the_answer_part():
    f = facts(clean_ui="Kos has about 33,000 people. Next, I'll look up the weather there.",
              request="how many people live on Kos?")
    p = FS.STEERS["announced_work"](f, FS.Latch())
    assert p is not None and p.carry == "Kos has about 33,000 people."
    assert p.text == A._TRAILING_ANNOUNCED_DIRECTIVE % repr(A._announced_tail(f.clean_ui, request=f.request)[:160])
    whole = FS.STEERS["announced_work"](facts(clean_ui="I'll start by searching the web for the latest figures.",
                                              request="latest GDP figures?"), FS.Latch())
    assert whole.text == A._ANNOUNCED_WORK_DIRECTIVE and whole.carry is None


def test_announced_tail_needs_no_real_tool_row():
    t = "Kos has about 33,000 people. Next, I'll look up the weather there."
    with_tool = facts(clean_ui=t, request="how many people live on Kos?", tool_rows_request=(ROW,))
    assert FS.STEERS["announced_work"](with_tool, FS.Latch()) is None          # the tail case needs NO real row
    assert FS.STEERS["announced_work"](dataclasses.replace(with_tool, tool_rows_request=()), FS.Latch()).carry


@pytest.mark.parametrize("kind", ["filler"])
@pytest.mark.parametrize("extra", [" DONE", " ```x```"])
def test_a_valid_final_is_not_steered(kind, extra, look_root):
    f = FIRING(kind, look_root)
    f = dataclasses.replace(f, clean_ui=f.clean_ui + extra)
    assert FS.STEERS[kind](f, FS.Latch()) is None


def test_filler_limits(look_root):
    f = FIRING("filler", look_root)
    assert FS.STEERS["filler"](dataclasses.replace(f, tool_rows_request=(ROW,)), FS.Latch()) is None
    long = f.clean_ui + " word" * 100
    assert FS.STEERS["filler"](dataclasses.replace(f, clean_ui=long), FS.Latch()) is None
    p = FS.STEERS["filler"](f, FS.Latch())
    assert p.text == A.model_wording(f"{A._FILLER_ALERT_HEAD} `web_search{FS.FILLER_STEER_TAIL}")
    assert "web_search" in p.log_text


def test_filler_member_tool_names_are_filtered(look_root):
    f = facts(clean_ui="Let me use `manage_projects` to set that up.", member=True,
              available_tools=("manage_projects", "web_search"))
    assert "manage_projects" not in A._MEMBER_ALLOWED_TOOLS
    assert FS.STEERS["filler"](f, FS.Latch()) is None
    assert FS.STEERS["filler"](dataclasses.replace(f, member=False), FS.Latch()) is not None


def test_promise_needs_a_tool_row_and_skips_a_confirm_wait(monkeypatch, look_root):
    f = FIRING("promise", look_root)
    assert FS.STEERS["promise"](dataclasses.replace(f, tool_rows_request=()), FS.Latch()) is None
    monkeypatch.setattr(A, "_awaits_new_message_confirm", lambda rows: True)
    assert FS.STEERS["promise"](f, FS.Latch()) is None
    monkeypatch.undo()
    p = FS.STEERS["promise"](f, FS.Latch())
    assert p.text == A._promise_alert_text("I will now summarise it for you.", [ROW], task_turn=False)


def test_look_time_tools_task_and_lazy_roots(look_root):
    f = FIRING("look", look_root)
    assert FS.STEERS["look"](f, FS.Latch()).detail == {"file": "game.js"}
    assert FS.STEERS["look"](dataclasses.replace(f, look_time_left=lambda: 599.0), FS.Latch()) is None
    assert FS.STEERS["look"](dataclasses.replace(f, look_time_left=lambda: 600.0), FS.Latch()) is not None
    assert FS.STEERS["look"](dataclasses.replace(f, look_time_left=lambda: None), FS.Latch()) is not None

    def late():
        raise RuntimeError("deadline store gone")
    assert FS.STEERS["look"](dataclasses.replace(f, look_time_left=late), FS.Latch()) is None
    asked = []
    closed = dataclasses.replace(f, task_turn=True, look_time_left=lambda: asked.append(1) or None)
    FS.STEERS["look"](closed, FS.Latch())
    assert asked == []                                           # the floor (side effect) only behind an open gate
    assert FS.STEERS["look"](dataclasses.replace(f, task_turn=True), FS.Latch()) is None
    assert FS.STEERS["look"](dataclasses.replace(f, available_tools=("file_system", "browser", "vision_analysis")),
                             FS.Latch()) is None
    called = []
    lazy = dataclasses.replace(f, available_tools=("file_system",), look_roots=lambda: called.append(1) or ("", ""))
    FS.STEERS["look"](lazy, FS.Latch())
    assert called == []                                          # roots are not computed when a gate is closed

    def boom():
        raise OSError("sandbox gone")
    assert FS.STEERS["look"](dataclasses.replace(f, look_roots=boom), FS.Latch()) is None
    assert FS.STEERS["look"](f, FS.Latch()).text.startswith(A.model_wording("[LOOK]")[:6])


async def test_the_arbiter_does_not_mark_the_latch(look_root):
    L = FS.Latch()
    await FS.arbitrate(FIRING("promise", look_root), L)
    assert L == FS.Latch()


def test_the_module_does_not_import_the_agent_at_load():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(FS))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not any(getattr(n, "module", "") and "agent" in (n.module or "") for n in top)
    assert not any(isinstance(n, ast.ImportFrom) and n.level and any(a.name == "agent" for a in n.names) for n in top)


# --- r0 battery survivors: pin against independent truth, not the module's own constants ---------------------

def test_the_latch_map_is_the_spec():
    assert FS._LATCH_OF == {"announced_work": "work_nudge_used", "promise": "promise_fired", "look": "look_fired"}


def test_promise_text_follows_the_task_turn(monkeypatch, look_root):
    """The task-turn variant differs only while a background job of the turn is open."""
    monkeypatch.setattr(A, "_open_promoted_jobs", lambda rows: ["job-abc123"])
    f = FIRING("promise", look_root)
    t = FS.STEERS["promise"](dataclasses.replace(f, task_turn=True), FS.Latch()).text
    assert t == A._promise_alert_text("I will now summarise it for you.", [ROW], task_turn=True)
    assert t != FS.STEERS["promise"](f, FS.Latch()).text


@pytest.mark.parametrize("kind", ["filler", "announced_work", "promise"])
async def test_the_text_is_what_the_turn_loop_sends(monkeypatch, tmp_path, kind):
    """The loop (still the old inline code until P3) is the truth: drive it with the P0 case and compare the
    user message it appended with the proposal the module makes from the same situation."""
    from tests import test_4kv_slack12_fixes as K
    from tests.test_4xp_final_steers_p0 import CASES
    c = CASES[kind]
    tools = c.get("tools", ("web_search",))
    _, model, logged, _, _ = await K._drive(monkeypatch, tmp_path, c["script"], request=c["request"], tools=tools)
    i = 2 if c["script"][0][0] == "call" else 1                # the payload after the steer
    sent = [str(m.get("content")) for m in model.payloads[i]["messages"] if m.get("role") == "user"][-1]
    draft = [s for a, s in [x[:2] for x in c["script"]] if a == "say"][0]
    rows = (ROW,) if c["script"][0][0] == "call" else ()
    f = facts(clean_ui=draft.strip("` \n\r"), ui_content=draft, request=c["request"], tool_rows_request=rows,
              available_tools=tools)
    p = FS.STEERS[kind](f, FS.Latch())
    assert p is not None
    assert sent.endswith(p.text) or sent == p.text, (sent[-200:], p.text[-200:])


# --- r1 review ----------------------------------------------------------------------------------------------

def test_facts_are_snapshots():
    live = [{"role": "user", "content": "q"}]
    f = facts(messages=live, tool_rows_request=[ROW])
    live.append({"role": "user", "content": "the loop's own steer row"})
    assert len(f.messages) == 1 and isinstance(f.tool_rows_request, tuple)


def test_the_look_tools_are_the_old_loops_literals():
    assert FS.LOOK_TOOLS == frozenset({"browser", "vision_analysis", "run"})


async def test_order_is_priority(look_root):
    """A drawing written and a promise at the end: the promise is asked about, not the look."""
    f = dataclasses.replace(_look_facts(look_root), clean_ui="Built game.js. I will now test it in the browser.")
    assert FS.STEERS["look"](f, FS.Latch()) is not None
    assert (await FS.arbitrate(f, FS.Latch())).kind == "promise"


async def test_the_look_steer_runs_off_the_event_loop(monkeypatch, look_root):
    import threading
    from ghost_agent.core import project_turns as PT
    seen = []
    real = PT.unlooked_drawing
    monkeypatch.setattr(PT, "unlooked_drawing", lambda *a: seen.append(threading.current_thread().name) or real(*a))
    p = await FS.arbitrate(_look_facts(look_root), FS.Latch())
    assert p.kind == "look" and seen and seen[0] != threading.main_thread().name


async def test_look_and_the_draft_and_log_match_the_loop(monkeypatch, tmp_path):
    """The loop is the truth for look too, and for the draft and the log line of every kind."""
    from tests import test_4kv_slack12_fixes as K
    sbx = tmp_path / "sbx"
    sbx.mkdir()
    (sbx / "game.js").write_text(DRAWS)
    monkeypatch.setattr(A.GhostAgent, "_scoped_sandbox_for", lambda self, pid: str(sbx))
    tools = ("file_system", "browser", "vision_analysis", "run")
    w = ("call", "file_system", {"operation": "write", "path": "game.js", "content": "x"})
    _, model, logged, _, _ = await K._drive(monkeypatch, tmp_path, [w, ("say", "Built game.js."), ("say", "ok"),
                                                                      ("say", "x")],
                                            request="build me a small 3D scene in game.js", tools=tools)
    sent = [str(m.get("content")) for m in model.payloads[2]["messages"] if m.get("role") == "user"][-1]
    rows = ({"name": "file_system", "args": {"operation": "write", "path": "game.js"},
             "content": ToolOutcome.ok("written")},)
    p = FS.STEERS["look"](facts(clean_ui="Built game.js.", tool_rows_request=rows, available_tools=tools,
                                look_roots=lambda: (str(sbx), str(sbx))), FS.Latch())
    assert sent.endswith(p.text)
    assert (p.log_title, p.log_text) in [(t, c) for t, c, _ in logged]


@pytest.mark.parametrize("kind", ["filler", "announced_work", "promise"])
async def test_the_draft_is_kept_and_the_log_line_matches_the_loop(monkeypatch, tmp_path, kind):
    from tests import test_4kv_slack12_fixes as K
    from tests.test_4xp_final_steers_p0 import CASES
    from ghost_agent.utils.logging import Icons
    c = CASES[kind]
    tools = c.get("tools", ("web_search",))
    _, model, logged, _, _ = await K._drive(monkeypatch, tmp_path, c["script"], request=c["request"], tools=tools)
    i = 2 if c["script"][0][0] == "call" else 1
    draft = [x[1] for x in c["script"] if x[0] == "say"][0]
    rows = (ROW,) if c["script"][0][0] == "call" else ()
    p = FS.STEERS[kind](facts(clean_ui=draft.strip("` \n\r"), ui_content=draft, request=c["request"],
                              tool_rows_request=rows, available_tools=tools), FS.Latch())
    kept = any(draft.strip() in str(m.get("content")) for m in model.payloads[i]["messages"]
               if m.get("role") == "assistant")
    assert kept, kind
    assert (p.log_title, p.log_text, p.log_icon) in logged, [x for x in logged if x[0] == p.log_title]


# --- P3 review: the look's loop/thread split -----------------------------------------------------------------

async def test_the_look_roots_are_resolved_on_the_event_loop(monkeypatch, look_root):
    import threading
    where = []
    f = dataclasses.replace(_look_facts(look_root),
                            look_roots=lambda: where.append(threading.current_thread().name) or
                            (str(look_root), str(look_root)))
    p = await FS.arbitrate(f, FS.Latch())
    assert p.kind == "look" and where == [threading.current_thread().name]


@pytest.mark.parametrize("closed", ["time", "tools"])
async def test_no_thread_hop_when_the_look_cannot_fire(monkeypatch, look_root, closed):
    import asyncio
    hops = []
    real = asyncio.to_thread

    async def spy(fn, *a, **k):
        hops.append(fn)
        return await real(fn, *a, **k)
    monkeypatch.setattr(FS.asyncio, "to_thread", spy)
    f = _look_facts(look_root)
    f = (dataclasses.replace(f, look_time_left=lambda: 100.0) if closed == "time"
         else dataclasses.replace(f, available_tools=("file_system", "browser")))
    assert await FS.arbitrate(f, FS.Latch()) is None and hops == []
