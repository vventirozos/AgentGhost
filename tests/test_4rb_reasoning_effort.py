"""§4RB: a reasoning effort the operator picks per request in the web UI, for
the 27B, behind GHOST_REASONING_EFFORT=1. The agent never picks a level
itself (operator 2026-10-24 — each change of level re-processes the whole
prompt, 190 s), so without a pick no payload is ever touched and the 27B
thinks at the llama server's own level. The one automatic part: the first
failure in a request appends the template's xhigh sentence as a note at the end
of the history (operator 2026-10-24: "xhigh switching after a failure") — a
cache-free append, never a level change."""
import ast
import json
import pathlib
import shutil
import subprocess

import pytest

from ghost_agent.core import effort as E
from ghost_agent.utils import logging as L

ROOT = pathlib.Path(__file__).resolve().parents[1]
RID = "4rb0test"


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("GHOST_REASONING_EFFORT", "1")
    return monkeypatch


# ── the module ─────────────────────────────────────────────────────────────── #

@pytest.mark.parametrize("v,on_", [("1", True), ("0", False), ("", False), ("yes", False)])
def test_the_switch(monkeypatch, v, on_):
    monkeypatch.setenv("GHOST_REASONING_EFFORT", v)
    assert E.enabled() is on_


def test_the_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv("GHOST_REASONING_EFFORT", raising=False)
    assert E.enabled() is False


@pytest.mark.parametrize("v,want", [("low", "low"), ("Medium", "medium"), ("x-high", "xhigh"), ("XHIGH", "xhigh"),
                                    ("", ""), ("auto", ""), ("max", ""), (None, "")])
def test_override_parsing(v, want):
    assert E.parse_override(v) == want


def test_apply_sets_a_copy_and_a_callers_value_wins():
    p = {"messages": [], "chat_template_kwargs": {"x": 1}}
    out = E.apply(p, "low")
    assert out is not p and out["chat_template_kwargs"] == {"x": 1, "reasoning_effort": "low"}
    assert p["chat_template_kwargs"] == {"x": 1}
    mine = {"chat_template_kwargs": {"reasoning_effort": "xhigh"}}
    assert E.apply(mine, "low")["chat_template_kwargs"]["reasoning_effort"] == "xhigh"


@pytest.mark.parametrize("payload,level", [({"chat_template_kwargs": {"enable_thinking": False}}, "low"),
                                           ({"messages": []}, "max"), ({"messages": []}, ""), ("not a dict", "low")])
def test_apply_leaves_it_alone(payload, level):
    assert E.apply(payload, level) is payload


# ── the per-turn hook on the agent ─────────────────────────────────────────── #

class _Ctx:
    pass


def _agent():
    from ghost_agent.core.agent import GhostAgent
    a = GhostAgent.__new__(GhostAgent)
    a.context = _Ctx()
    return a


_PAY = {"messages": [{"role": "user", "content": "hi"}]}


def _with(level):
    tok = L.effort_override_context.set(level)
    try:
        return _agent()._with_turn_effort(_PAY, RID)
    finally:
        L.effort_override_context.reset(tok)


def test_off_a_pick_changes_nothing(monkeypatch):
    monkeypatch.setenv("GHOST_REASONING_EFFORT", "0")
    assert _with("low") is _PAY


def test_on_without_a_pick_nothing_is_sent(on):
    # the server's own level — and the cached prompt prefix — stay as they are
    assert _with("") is _PAY


@pytest.mark.parametrize("level", ["low", "medium", "xhigh"])
def test_on_a_pick_is_sent(on, level):
    assert _with(level)["chat_template_kwargs"]["reasoning_effort"] == level


def test_a_thinking_off_turn_keeps_the_picked_level(on):
    """§4VW (was: left alone): the template decides what a level does on a
    thinking-off call — Inkling 2 writes it after the head whatever the
    switch, so dropping it re-read the whole history on the report turn."""
    p = {"chat_template_kwargs": {"enable_thinking": False}}
    tok = L.effort_override_context.set("low")
    try:
        out = _agent()._with_turn_effort(p, RID)
    finally:
        L.effort_override_context.reset(tok)
    assert out["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "low"}
    assert p == {"chat_template_kwargs": {"enable_thinking": False}}


def test_a_probe_arm_sets_the_effort_itself(on):
    tok = L.prompt_arm_context.set("effort_low")
    rtok = L.request_id_context.set(L.PROBE_REQUEST_PREFIX + "4rb")
    try:
        assert _with("medium") is _PAY
    finally:
        L.request_id_context.reset(rtok)
        L.prompt_arm_context.reset(tok)


def test_an_arm_on_a_production_request_is_ignored(on):
    tok = L.prompt_arm_context.set("effort_low")
    try:
        assert _with("medium")["chat_template_kwargs"]["reasoning_effort"] == "medium"
    finally:
        L.prompt_arm_context.reset(tok)


def test_the_pick_is_recorded_by_request_id(on):
    # the streamed trajectory is written after the next request took the context
    from ghost_agent.core import turn_facts
    a = _agent()
    tok = L.effort_override_context.set("low")
    try:
        a._with_turn_effort(_PAY, RID)
    finally:
        L.effort_override_context.reset(tok)
    assert turn_facts.facts_for(a.context, RID)["reasoning_effort"] == "low"


def test_the_warm_up_follows_the_last_turns_level(on):
    a = _agent()
    head = {"messages": [], "tools": [1]}
    assert a._warm_up_effort(head) is head                       # nothing picked yet
    _ = _with_on(a, "low")
    assert a._warm_up_effort(head)["chat_template_kwargs"]["reasoning_effort"] == "low"
    _ = _with_on(a, "")                                          # back to the default
    assert a._warm_up_effort(head) is head


def test_a_thinking_off_turn_or_a_probe_does_not_move_the_warm_up(on):
    a = _agent()
    _with_on(a, "low")
    tok = L.effort_override_context.set("")
    try:
        a._with_turn_effort({"chat_template_kwargs": {"enable_thinking": False}}, RID)
    finally:
        L.effort_override_context.reset(tok)
    tok = L.prompt_arm_context.set("effort_medium")
    rtok = L.request_id_context.set(L.PROBE_REQUEST_PREFIX + "4rb")
    try:
        _with_on(a, "")
    finally:
        L.request_id_context.reset(rtok)
        L.prompt_arm_context.reset(tok)
    assert a._warm_up_effort({"m": 1})["chat_template_kwargs"]["reasoning_effort"] == "low"


def test_a_members_pick_is_ignored_and_does_not_move_the_warm_up(on):
    a = _agent()
    _with_on(a, "medium")
    tok = L.requester_role_context.set("member")
    try:
        assert _with_on(a, "low") is _PAY
    finally:
        L.requester_role_context.reset(tok)
    assert a._warm_up_effort({"m": 1})["chat_template_kwargs"]["reasoning_effort"] == "medium"


def test_a_delegated_sub_agent_keeps_the_pick_but_not_the_warm_up(on):
    a = _agent()
    _with_on(a, "medium")
    tok = L.effort_override_context.set("xhigh")
    try:
        for rid in ("sub-job1", "sub-leaf-3"):
            assert a._with_turn_effort(_PAY, rid)["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
    finally:
        L.effort_override_context.reset(tok)
    assert a._warm_up_effort({"m": 1})["chat_template_kwargs"]["reasoning_effort"] == "medium"


@pytest.mark.parametrize("ctxvar,value", [("requester_role_context", "member"), ("request_origin_context", "probe")])
def test_a_members_or_probes_sub_agent_ignores_a_pick(on, ctxvar, value):
    var = getattr(L, ctxvar)
    tok, etok = var.set(value), L.effort_override_context.set("xhigh")
    try:
        assert _agent()._with_turn_effort(_PAY, "sub-x") is _PAY
    finally:
        L.effort_override_context.reset(etok)
        var.reset(tok)


@pytest.mark.parametrize("rid", ["sched-1", "sim-1", "job-1"])
def test_other_background_turns_ignore_an_inherited_pick(on, rid):
    tok = L.effort_override_context.set("xhigh")
    try:
        assert _agent()._with_turn_effort(_PAY, rid) is _PAY
    finally:
        L.effort_override_context.reset(tok)


def test_the_selectors_options():
    from html.parser import HTMLParser

    class P(HTMLParser):
        def __init__(self):
            super().__init__(); self.inside = False; self.sel = None; self.opts = []
        def handle_starttag(self, tag, attrs):
            d = dict(attrs)
            if tag == "select" and d.get("id") == "effort-select":
                self.inside, self.sel = True, d
            elif tag == "option" and self.inside:
                self.opts.append([d.get("value"), ""])
        def handle_endtag(self, tag):
            if tag == "select":
                self.inside = False
        def handle_data(self, data):
            if self.inside and self.opts and data.strip():
                self.opts[-1][1] += data.strip()
    def parse(html):                                            # an HTML tree walk, not a text match
        tree = P()
        tree.feed(html)
        return tree
    p = parse((ROOT / "interface/static/index.html").read_text())
    assert p.sel is not None and "hidden" in p.sel.get("class", "").split()
    # r4 M1: every level is reachable. §4WD (operator): no "Default" entry — the selector
    # starts on the server's own level and sends nothing on it (test_4wd_effort_names.py)
    assert p.opts == [["xhigh", "X-high"], ["high", "High"], ["medium", "Med"], ["low", "Low"]]


@pytest.mark.parametrize("rid", [L.PROBE_REQUEST_PREFIX + "fr-1", "sched-1", "job-1", "sub-1", "replay-1"])
def test_background_turns_do_not_move_the_warm_up(on, rid):
    a = _agent()
    _with_on(a, "low")
    tok = L.effort_override_context.set("")
    try:
        assert a._with_turn_effort(_PAY, rid) is _PAY
    finally:
        L.effort_override_context.reset(tok)
    assert a._warm_up_effort({"m": 1})["chat_template_kwargs"]["reasoning_effort"] == "low"


def test_switch_off_the_warm_up_is_untouched(monkeypatch):
    a = _agent()
    a._main_effort_level = "low"
    monkeypatch.setenv("GHOST_REASONING_EFFORT", "0")
    head = {"messages": []}
    assert a._warm_up_effort(head) is head


def test_the_line_is_logged_once_per_request(on, monkeypatch):
    from ghost_agent.core import agent as A
    seen = []
    monkeypatch.setattr(A, "pretty_log", lambda title, *a, **k: seen.append(title))
    a = _agent()
    for _ in range(3):
        _with_on(a, "low")
    assert seen.count("Reasoning Effort") == 1


def _with_on(a, level):
    tok = L.effort_override_context.set(level)
    try:
        return a._with_turn_effort(_PAY, RID)
    finally:
        L.effort_override_context.reset(tok)


def test_the_warm_up_payload_goes_through_the_level():
    """§4RU: the head is built by `_head_payload` (the owner's goes through
    the level; the members' head does not), and the warm-up sends what it
    returns."""
    tree = _agent_tree()
    # (§4VX split its second half out: the tools and the level are set in `_head_payload_tools`)
    build = [f for f in ast.walk(tree) if isinstance(f, ast.AsyncFunctionDef) and f.name == "_head_payload_tools"][0]
    sets = [n for n in ast.walk(build) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
            and getattr(n.value.func, "attr", "") == "_warm_up_effort"]
    assert len(sets) == 1
    tgt, arg = sets[0].targets[0], sets[0].value.args[0]
    assert isinstance(tgt, ast.Name) and tgt.id == "payload" and isinstance(arg, ast.Name) and arg.id == "payload"
    fn = [f for f in ast.walk(tree) if isinstance(f, ast.AsyncFunctionDef) and f.name == "_warm_up_main_prefix_once"][0]
    built = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Await)
             and getattr(n.value.value.func, "attr", "") == "_head_payload"]
    assert len(built) == 1 and built[0].targets[0].elts[0].id == "payload"
    # and the request that goes out is that payload
    sends = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and any(
        isinstance(a, ast.Name) and a.id == "payload" for a in n.args) and n.lineno > built[0].lineno]
    assert sends


# ── wiring (AST) ──────────────────────────────────────────────────────────── #

def _agent_tree():
    return ast.parse((ROOT / "src/ghost_agent/core/agent.py").read_text())


def test_one_hook_per_turn_and_no_automatic_level():
    tree = _agent_tree()
    sends = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "_with_turn_effort"]
    assert len(sends) == 1
    uses = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name) and n.value.id == "_effort"}
    # the automatic part is the appended note, never a template level (each level change re-processes)
    # (§4RC: server_default / refresh_server_default only READ the server's level, for the record;
    # §4RW-f: known_server_default, level_in_render and LEVELS read the level a call or a head
    # renders, to tell a change of level — none of them picks one)
    # "shown" (§4WD) only words a log line: the level in the model's own word
    assert uses - {"shown"} == {"enabled", "parse_override", "apply", "thinking_off",
                    "server_default", "refresh_server_default", "known_server_default",
                    "level_in_render", "LEVELS",
                    # §4VM: none of these picks a level either — which level a thinking-off call
                    # renders, and dropping a looked-up level
                    "thinking_off_level", "forget_server_default",
                    # §4VP: whether the level is written in the head at all (it picks none)
                    "level_is_in_head",
                    # §4WB: whether the level is written BEFORE the head (it picks none either)
                    "level_leads_head"}


def test_routes_and_autonomous_turns():
    routes = ast.parse((ROOT / "src/ghost_agent/api/routes.py").read_text())
    hdr = [n for n in ast.walk(routes) if isinstance(n, ast.Constant) and n.value == "X-Ghost-Effort"]
    assert len(hdr) == 1
    main = ast.parse((ROOT / "src/ghost_agent/main.py").read_text())
    resets = [t for t in ast.walk(main) if isinstance(t, ast.Tuple) and len(t.elts) == 2
              and isinstance(t.elts[0], ast.Name) and t.elts[0].id == "effort_override_context"]
    assert resets and isinstance(resets[0].elts[1], ast.Constant) and resets[0].elts[1].value == ""


def test_the_health_body_carries_the_switch():
    routes = ast.parse((ROOT / "src/ghost_agent/api/routes.py").read_text())
    vals = [v for d in ast.walk(routes) if isinstance(d, ast.Dict) for k, v in zip(d.keys, d.values)
            if isinstance(k, ast.Constant) and k.value == "reasoning_effort"]
    assert len(vals) == 1 and isinstance(vals[0], ast.Call) and getattr(vals[0].func, "id", "") == "_effort_enabled"


def test_health_reports_the_switch(monkeypatch):
    from ghost_agent.api.routes import _effort_enabled
    monkeypatch.setenv("GHOST_REASONING_EFFORT", "1")
    assert _effort_enabled() is True
    monkeypatch.setenv("GHOST_REASONING_EFFORT", "0")
    assert _effort_enabled() is False


# ── the interface ─────────────────────────────────────────────────────────── #

@pytest.mark.parametrize("v,want", [("xhigh", {"X-Ghost-Effort": "xhigh"}), ("X-High", {"X-Ghost-Effort": "xhigh"}),
                                    ("low", {"X-Ghost-Effort": "low"}), ("", {}), (None, {}), ("max", {}), (3, {})])
def test_the_interface_header(monkeypatch, v, want):
    import sys
    if not (__import__("os").environ.get("GHOST_API_KEY") or "").strip():
        monkeypatch.setenv("GHOST_API_KEY", "4rb-test-key")
    monkeypatch.syspath_prepend(str(ROOT))
    if "interface.server" not in sys.modules:
        import interface.server  # noqa: F401
    assert sys.modules["interface.server"]._effort_header(v) == want


def test_the_interface_forwards_it_on_both_paths_and_strips_the_body_field():
    tree = ast.parse((ROOT / "interface/server.py").read_text())
    fn = [f for f in ast.walk(tree) if isinstance(f, ast.AsyncFunctionDef) and f.name == "chat_proxy"][0]
    pops = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
            and c.func.attr == "pop" and c.args and isinstance(c.args[0], ast.Constant)
            and c.args[0].value == "reasoning_effort"]
    assert len(pops) == 1
    spreads = [d for d in ast.walk(fn) if isinstance(d, ast.Dict)
               and any(k is None and isinstance(v, ast.Name) and v.id == "_effort" for k, v in zip(d.keys, d.values))]
    assert len(spreads) == 2                                     # streamed + non-streamed


_NODE = shutil.which("node")


@pytest.mark.skipif(_NODE is None, reason="node not installed")
def test_the_selector_in_the_page(tmp_path):
    mod = (ROOT / "interface/static/effort.js").as_uri()
    script = tmp_path / "t.mjs"
    script.write_text(f"""
import {{ applyEffortSelector, effortForPayload, initEffortSelector }} from '{mod}';
const cls = () => {{ const s = new Set(['hidden']); return {{ contains: c => s.has(c),
  toggle: (c, on) => (on ? s.add(c) : s.delete(c)) }}; }};
const sel = {{ value: '', classList: cls() }};
const out = [];
sel.value = 'low';
out.push(effortForPayload(sel));                        // hidden, even holding a pick → ''
sel.value = 'medium';
applyEffortSelector(sel, {{ reasoning_effort: true }});
out.push(sel.classList.contains('hidden'));             // shown
sel.value = 'xhigh'; sel.ghostPicked = true;            // §4WD: a pick is the user's `change`
out.push(effortForPayload(sel));                        // 'xhigh'
sel.value = 'bogus'; out.push(effortForPayload(sel));   // ''
sel.value = 'low';
applyEffortSelector(sel, null);                         // agent down: unchanged
out.push(effortForPayload(sel));                        // 'low'
applyEffortSelector(sel, {{ reasoning_effort: false }});
out.push(sel.classList.contains('hidden'), sel.value);  // hidden, reset
const listeners = {{}};
const win = {{ addEventListener: (n, f) => (listeners[n] = f), __ghostHealth: {{ reasoning_effort: true }} }};
const s2 = {{ value: '', classList: cls() }};
initEffortSelector({{ getElementById: () => s2 }}, win);
out.push(s2.classList.contains('hidden'));              // a poll that landed first
listeners['ghost-health']({{ detail: {{ reasoning_effort: false }} }});
out.push(s2.classList.contains('hidden'));
console.log(JSON.stringify(out));
""")
    r = subprocess.run([_NODE, str(script)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    # §4WD: hidden, the selector goes back to the server's own level (the middle one here)
    assert json.loads(r.stdout) == ["", False, "xhigh", "", "low", True, "medium", False, True]


# ── §4XO (2026-12-12, operator): the automatic xhigh after a failure is REMOVED ── #

def test_nothing_escalates_the_effort_on_its_own():
    """The note after a request's first failure (§4RB) is gone: no booking, no placement, no reset, no
    stuck reading — a request thinks at the picked or default level throughout."""
    import ghost_agent.core.effort as _E
    from ghost_agent.core.agent import GhostAgent
    for name in ("_effort_escalate", "_effort_note_due", "_effort_reset"):
        assert not hasattr(GhostAgent, name), name
    for name in ("stuck_reason", "escalation_note", "escalation_sentence", "WRONG_EDIT_CODES"):
        assert not hasattr(_E, name), name


def test_the_selector_is_a_bars_icon_that_follows_the_select():
    """2026-10-24 (operator): grey bars icon, hollow = Default, 1/2/3/4 filled =
    Low/Med/High/X-high; the select sits invisibly on top and the icon reads it in CSS."""
    import asyncio
    pw = pytest.importorskip("playwright.async_api")

    async def render():
        async with pw.async_playwright() as p:
            try:
                b = await p.chromium.launch()
            except Exception as e:                       # no browser installed
                pytest.skip(f"no Chromium: {e}")
            try:
                page = await b.new_page()
                # the page links /static/…: serve that folder; the page's own
                # scripts need the server, and the CSS alone drives the icon
                static = ROOT / "interface/static"

                async def serve(route):
                    path = route.request.url.split("?", 1)[0].split("ghost.test", 1)[1]
                    f = static / "index.html" if path == "/" else static / path.removeprefix("/static/")
                    if f.suffix == ".js" or not f.is_file():
                        return await route.abort()
                    await route.fulfill(path=str(f))
                await page.route("http://ghost.test/**", serve)
                await page.goto("http://ghost.test/")
                return await page.evaluate("""() => {
                  const sel = document.getElementById('effort-select');
                  const wrap = document.getElementById('effort-wrap');
                  const bars = () => ['b1', 'b2', 'b3', 'b4'].map(c =>
                    getComputedStyle(wrap.querySelector('rect.' + c)).fillOpacity);
                  const out = {hidden_wrap: getComputedStyle(wrap).display};
                  sel.classList.remove('hidden');
                  out.shown_wrap = getComputedStyle(wrap).display;
                  out.initial = sel.value;
                  for (const v of ['low', 'medium', 'high', 'xhigh']) { sel.value = v; out[v] = bars(); }
                  out.select_opacity = getComputedStyle(sel).opacity;
                  const a = sel.getBoundingClientRect(), i = document.getElementById('effort-icon').getBoundingClientRect();
                  out.select_covers_icon = a.left <= i.left && a.right >= i.right && a.top <= i.top && a.bottom >= i.bottom;
                  return out;
                }""")
            finally:
                await b.close()

    got = asyncio.run(render())
    assert got["hidden_wrap"] == "none" and got["shown_wrap"] != "none"
    assert got["initial"] == "medium"                        # §4WD: no Default entry; starts on the middle level
    assert got["low"] == ["1", "0", "0", "0"]
    assert got["medium"] == ["1", "1", "0", "0"]
    assert got["high"] == ["1", "1", "1", "0"]
    assert got["xhigh"] == ["1", "1", "1", "1"]
    assert got["select_opacity"] == "0" and got["select_covers_icon"]
