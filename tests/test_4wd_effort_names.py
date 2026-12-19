"""§4WD (operator 2026-12-04): the effort levels are named as the live model
names them (Qwen4: Low / High / X-high — it has no "medium"), in the web page
and the CLI, and there is no "Default" entry: the selector starts on the model
server's own level and sends nothing on it. The handheld has no selector."""
import importlib.machinery
import importlib.util
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
QWEN4 = {"low": "low", "medium": "high", "xhigh": "xhigh"}


def _load_cli():
    path = str(ROOT / "interface/externals/cli/ghost")
    loader = importlib.machinery.SourceFileLoader("ghost_cli_4wd", path)
    spec = importlib.util.spec_from_loader("ghost_cli_4wd", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


cli = _load_cli()
_THEME = dict(cli.console._theme_stack._entries[0])


# ── the agent: health carries the model's words ──────────────────────────── #

def _profile(levels):
    from ghost_agent.core import model_profile as mp
    return mp.ModelProfile(name="t", effort=mp.Effort(levels=levels)) if levels is not None else mp.ModelProfile(name="t")


@pytest.mark.parametrize("levels,want", [
    (QWEN4, QWEN4),
    ({"low": "low", "medium": "medium", "xhigh": "xhigh"}, {"low": "low", "medium": "medium", "xhigh": "xhigh"}),
    ({"low": "0.2", "xhigh": "0.99"}, {"low": "0.2", "xhigh": "0.99"}),       # a model without a middle level
    (None, {}),                                                               # its template takes no effort
])
def test_level_names_are_the_profiles_words(monkeypatch, levels, want):
    from ghost_agent.core import effort, model_profile as mp
    monkeypatch.setattr(mp, "main", lambda: _profile(levels))
    assert effort.level_names() == want


def test_health_names_follow_the_profile_and_never_raise(monkeypatch):
    from ghost_agent.api import routes
    from ghost_agent.core import effort, model_profile as mp
    monkeypatch.setattr(mp, "main", lambda: _profile(QWEN4))
    assert routes._effort_names() == QWEN4
    monkeypatch.setattr(effort, "level_names", lambda: 1 / 0)
    assert routes._effort_names() == {}


def test_health_route_reports_the_names():
    import ast
    tree = ast.parse((ROOT / "src/ghost_agent/api/routes.py").read_text())
    vals = {k.value: v for n in ast.walk(tree) if isinstance(n, ast.Dict)
            for k, v in zip(n.keys, n.values) if isinstance(k, ast.Constant)}
    v = vals.get("reasoning_effort_names")
    assert isinstance(v, ast.Call) and getattr(v.func, "id", "") == "_effort_names" and not v.args
    assert "reasoning_effort_default" in vals


# ── the CLI ──────────────────────────────────────────────────────────────── #

def test_cli_names_from_health():
    assert cli.effort_names({"reasoning_effort_names": QWEN4}) == QWEN4
    assert cli.effort_names({"reasoning_effort_names": {"low": " Low ", "bogus": "x", "xhigh": 3, "medium": ""}}) == {"low": "low"}
    for junk in (None, {}, {"reasoning_effort_names": "high"}, {"reasoning_effort_names": ["low"]}, "x"):
        assert cli.effort_names(junk) == {}


@pytest.mark.parametrize("typed,names,want", [
    ("high", QWEN4, "medium"),            # Qwen4's middle level is called high
    ("HIGH", QWEN4, "medium"),
    ("xhigh", QWEN4, "xhigh"), ("x-high", QWEN4, "xhigh"),
    ("low", QWEN4, "low"),
    ("med", QWEN4, "medium"),             # the old word still reaches the same level
    ("high", {}, "high"),                 # no names yet: the level of that name (§4YK)
    ("high", {"low": "low", "medium": "medium", "xhigh": "xhigh"}, "xhigh"),
    ("med", {"low": "0.2", "xhigh": "0.99"}, None),       # a level the model does not have
    ("0.99", {"low": "0.2", "xhigh": "0.99"}, "xhigh"),
    ("turbo", QWEN4, None), ("", QWEN4, None),
])
def test_cli_typed_word_to_level(typed, names, want):
    assert cli.effort_level(typed, names) == want


@pytest.mark.parametrize("level,names,default,want", [
    ("medium", QWEN4, "", "High"), ("xhigh", QWEN4, "", "X-high"), ("low", QWEN4, "", "Low"),
    ("", QWEN4, "medium", "High"),        # nothing sent = the server's own level, named
    ("", QWEN4, "xhigh", "X-high"),
    ("", QWEN4, "", "High"),              # not yet known: the middle level
    ("", {}, "", "Med"), ("medium", {}, "", "Med"),
    ("low", {"low": "0.2"}, "", "0.2"),
])
def test_cli_label(level, names, default, want):
    assert cli.effort_label(level, names, default) == want
    assert "default" not in cli.effort_label(level, names, default).lower()


def test_cli_choices_have_no_default():
    assert cli.effort_choices(QWEN4) == "low|high|xhigh"
    assert cli.effort_choices({}) == "low|med|high|xhigh"
    offered = _completion_words()
    assert "high" in offered and "low" in offered and "xhigh" in offered
    assert "default" not in offered                                 # the completion offers the levels only


def _completion_words():
    return set(cli.COMPLETER.options["/effort"].options)


def _cli(monkeypatch, health):
    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", cli.Console(file=buf, width=120, highlight=False, theme=cli.Theme(_THEME)))
    api = cli.GhostAPI("http://localhost:9", "k")
    sent = []

    class _SSE:
        status_code = 200
        headers = {"content-type": "text/event-stream"}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_lines(self, **k): return iter([b'data: {"choices":[{"delta":{"content":"ok"}}]}', b"data: [DONE]"])
        def close(self): pass

    monkeypatch.setattr(api.http, "post", lambda *a, **k: (sent.append(dict(k.get("headers") or {})), _SSE())[1])
    monkeypatch.setattr(api, "health", lambda timeout=(10, 30): (200, health))
    return cli.GhostCLI(api), sent, buf


_Q4_HEALTH = {"status": "ok", "reasoning_effort": True, "reasoning_effort_default": "medium",
              "reasoning_effort_names": QWEN4}


def test_cli_effort_on_qwen4(monkeypatch):
    g, sent, buf = _cli(monkeypatch, _Q4_HEALTH)
    g.dispatch("/effort xhigh")
    assert g.effort == "xhigh" and "✓ effort: X-high" in buf.getvalue()
    g.chat_turn("q")
    assert sent[-1]["X-Ghost-Effort"] == "xhigh"
    g.dispatch("/effort high")                       # the server's own level → nothing is sent
    assert g.effort == "medium" and "✓ effort: High (the model server's own level)" in buf.getvalue()
    g.chat_turn("q")
    assert "X-Ghost-Effort" not in sent[-1]
    g.dispatch("/effort")
    assert "effort: High  ·  levels: low, high, xhigh" in buf.getvalue()
    g.dispatch("/effort turbo")
    assert "usage: /effort [low|high|xhigh]" in buf.getvalue()
    assert "Default" not in buf.getvalue() and "default|" not in buf.getvalue()


def test_cli_high_is_sent_when_the_server_runs_another_level(monkeypatch):
    g, sent, buf = _cli(monkeypatch, {**_Q4_HEALTH, "reasoning_effort_default": "xhigh"})
    g.dispatch("/effort high")
    g.chat_turn("q")
    assert g.effort == "medium" and sent[-1]["X-Ghost-Effort"] == "medium"   # wire level of Qwen4's "high"
    g.dispatch("/effort xhigh")
    g.chat_turn("q")
    assert g.effort == "xhigh" and "X-Ghost-Effort" not in sent[-1]          # xhigh is the server's own


def test_cli_pick_survives_the_servers_level_moving(monkeypatch):
    # review r2-3: "/effort high" on a server at high sent nothing — and kept sending
    # nothing after the server moved to xhigh (the banner then read x-high)
    g, sent, buf = _cli(monkeypatch, _Q4_HEALTH)
    g.dispatch("/effort high")
    g.chat_turn("q")
    assert "X-Ghost-Effort" not in sent[-1]
    g.api.health = lambda timeout=(2, 5): (200, {**_Q4_HEALTH, "uptime_s": 5, "reasoning_effort_default": "xhigh"})
    g._probe()
    g._effort_switch = True
    assert "effort ▂▄▆█ high" in g._banner_line(120, probe_text=cli.Text("online")).plain
    g.chat_turn("q")
    assert sent[-1]["X-Ghost-Effort"] == "medium"
    g.api.health = lambda timeout=(2, 5): (200, {**_Q4_HEALTH, "uptime_s": 5, "reasoning_effort_default": ""})
    g._probe()
    g.chat_turn("q")
    assert sent[-1]["X-Ghost-Effort"] == "medium"                            # unknown: sent as picked


def test_cli_no_reprocess_note_when_the_level_does_not_change(monkeypatch):
    g, sent, buf = _cli(monkeypatch, _Q4_HEALTH)
    g.dispatch("/effort high")                       # already the server's level
    assert "re-processes" not in buf.getvalue()
    g.dispatch("/effort low")
    assert buf.getvalue().count("re-processes") == 1


def test_cli_banner_icon_follows_the_shown_level():
    two = {"low": "0.2", "xhigh": "0.99"}
    assert cli.effort_shown("", two, "") == "xhigh" and cli.effort_shown("", QWEN4, "") == "medium"
    assert cli.effort_shown("low", two, "xhigh") == "low"
    assert cli.effort_to_send("medium", "medium") == "" and cli.effort_to_send("medium", "") == "medium"
    assert cli.effort_to_send("medium", "xhigh") == "medium" and cli.effort_to_send("", "medium") == ""


def test_cli_unknown_server_level_never_swallows_a_pick(monkeypatch):
    # review 2: right after a restart health knows no level — "high" must be SENT, not
    # filed as "the server's own level" (the server might run another one)
    g, sent, buf = _cli(monkeypatch, {**_Q4_HEALTH, "reasoning_effort_default": ""})
    g._effort_default = "xhigh"                      # last known, from an earlier probe
    g.dispatch("/effort high")
    g.chat_turn("q")
    assert g.effort == "medium" and sent[-1]["X-Ghost-Effort"] == "medium"
    assert "own level" not in buf.getvalue()
    g.dispatch("/effort xhigh")
    g.chat_turn("q")
    assert sent[-1]["X-Ghost-Effort"] == "xhigh"


def test_cli_probe_keeps_the_last_known_level_on_show(monkeypatch):
    g, _, _ = _cli(monkeypatch, {**_Q4_HEALTH, "uptime_s": 5, "reasoning_effort_default": "xhigh"})
    g._probe()
    assert g._effort_default == "xhigh" and g._effort_known == "xhigh"
    g.api.health = lambda timeout=(2, 5): (200, {**_Q4_HEALTH, "uptime_s": 5, "reasoning_effort_default": ""})
    g._probe()
    assert g._effort_default == "xhigh" and g._effort_known == "" and g._effort_names == QWEN4


def test_cli_label_on_a_model_without_a_middle_level():
    two = {"low": "0.2", "xhigh": "0.99"}
    assert cli.effort_label("", two, "") == "0.99" and cli.effort_label("", two, "medium") == "0.99"
    assert cli.effort_label("", two, "low") == "0.2"


@pytest.mark.parametrize("flag,default,want_header", [
    ("high", "medium", None),          # the server's own level: nothing
    ("high", "xhigh", "medium"), ("xhigh", "medium", "xhigh"), ("low", "medium", "low"),
    ("high", "", "medium"),            # unknown: sent as picked
])
def test_cli_effort_flag(monkeypatch, flag, default, want_header):
    # review 1: `ghost --effort …` crashed (health was asked before the API object existed)
    sent = {}
    monkeypatch.setattr(cli.GhostAPI, "health", lambda self, timeout=(10, 30): (
        200, {**_Q4_HEALTH, "reasoning_effort_default": default}))
    monkeypatch.setattr(cli, "one_shot", lambda api, prompt, session, effort="": sent.update(effort=effort) or 0)
    monkeypatch.setattr(cli.sys, "argv", ["ghost", "--key", "k", "--effort", flag, "-p", "q"])
    assert cli.main() == 0
    assert sent["effort"] == (want_header or "")


def test_cli_effort_flag_refuses_a_word_the_model_lacks(monkeypatch, capsys):
    monkeypatch.setattr(cli.GhostAPI, "health", lambda self, timeout=(10, 30): (200, _Q4_HEALTH))
    monkeypatch.setattr(cli.sys, "argv", ["ghost", "--key", "k", "--effort", "turbo", "-p", "q"])
    assert cli.main() == 2
    assert "low, high, xhigh" in capsys.readouterr().err


def test_cli_banner_names_the_level(monkeypatch):
    g, _, _ = _cli(monkeypatch, _Q4_HEALTH)
    g._effort_switch, g._effort_default, g._effort_names = True, "medium", dict(QWEN4)
    g.session_id = "a1b2c3d4e5f6"
    for effort, want in (("", "▂▄▆█ high"), ("medium", "▂▄▆█ high"), ("xhigh", "▂▄▆█ x-high"), ("low", "▂▄▆█ low")):
        g.effort = effort
        line = g._banner_line(120, probe_text=cli.Text("online")).plain
        assert f"effort {want}" in line and "default" not in line, line


# ── the web page ─────────────────────────────────────────────────────────── #

_NODE = shutil.which("node")
_JS = """
import { applyEffortSelector, applyEffortNames, effortForPayload, effortLabel, pickEffort, initEffortSelector } from '%s';
const cls = () => { const s = new Set(['hidden']); return { contains: c => s.has(c),
  toggle: (c, on) => (on ? s.add(c) : s.delete(c)) }; };
const mk = () => ({ value: 'medium', classList: cls(), options: [
  { value: 'xhigh', textContent: 'X-high' }, { value: 'medium', textContent: 'Med' }, { value: 'low', textContent: 'Low' }] });
const labels = s => s.options.filter(o => !o.hidden).map(o => o.textContent);
const pick = (s, v) => { s.value = v; pickEffort(s); };
const H = (d, names) => ({ reasoning_effort: true, reasoning_effort_default: d, reasoning_effort_names: names });
const out = {};
const q4 = { low: 'low', medium: 'high', xhigh: 'xhigh' };
let s = mk();
applyEffortSelector(s, H('medium', q4));
out.q4 = labels(s); out.q4_start = s.value; out.q4_start_sends = effortForPayload(s);
pick(s, 'xhigh'); out.q4_xhigh = effortForPayload(s);
pick(s, 'low'); out.q4_low = effortForPayload(s);
pick(s, 'medium'); out.q4_own = effortForPayload(s);           // the server's known level: nothing
// the server's level moves while the user holds a pick: the pick stays
pick(s, 'low'); applyEffortSelector(s, H('xhigh', q4));
out.kept_pick = [s.value, effortForPayload(s)];
pick(s, 'xhigh'); out.new_own_sends = effortForPayload(s);
pick(s, 'medium'); out.old_own_now_sends = effortForPayload(s);
// review 3: a pick survives the server's level moving onto it and off again
s = mk(); applyEffortSelector(s, H('medium', q4)); pick(s, 'xhigh');
applyEffortSelector(s, H('xhigh', q4)); out.onto = [s.value, effortForPayload(s)];
applyEffortSelector(s, H('medium', q4)); out.off_again = [s.value, effortForPayload(s)];
// not picked → follows the server's level, sends nothing
s = mk(); applyEffortSelector(s, H('medium', q4)); applyEffortSelector(s, H('low', q4));
out.follows = [s.value, effortForPayload(s)];
// review 2: the level becomes UNKNOWN (agent restart)
applyEffortSelector(s, H('', q4)); out.unknown_keeps_last = [s.value, effortForPayload(s)];
s = mk(); applyEffortSelector(s, H('xhigh', q4)); pick(s, 'medium'); applyEffortSelector(s, H('', q4));
out.unknown_pick_is_sent = [s.value, effortForPayload(s)];
pick(s, 'xhigh'); out.unknown_last_own_is_sent = effortForPayload(s);
s = mk(); applyEffortSelector(s, H('', q4)); out.never_known = [s.value, effortForPayload(s)];
pick(s, 'medium'); out.never_known_pick = effortForPayload(s);
// an older agent: no names → the page's own labels stay
s = mk(); applyEffortSelector(s, { reasoning_effort: true }); out.no_names = labels(s);
for (const junk of [null, 'high', ['low'], {}, { bogus: 'x' }, { low: 3 }, { low: '  ' }]) { applyEffortNames(s, junk); }
out.junk = labels(s);
// a model without a middle level
const two = { low: '0.2', xhigh: '0.99', medium: ' ' };
s = mk(); pick(s, 'medium'); applyEffortSelector(s, H('xhigh', two));
out.two = [labels(s), s.value, s.options[1].disabled, effortForPayload(s)];
s = mk(); applyEffortSelector(s, H('', two)); out.two_unknown = [s.value, effortForPayload(s)];
s = mk(); applyEffortSelector(s, H('medium', two)); out.two_bad_default = [s.value, effortForPayload(s)];
// switch off: hidden, back on the server's level, the pick forgotten
s = mk(); applyEffortSelector(s, H('medium', q4)); pick(s, 'low'); applyEffortSelector(s, { reasoning_effort: false });
out.off = [s.classList.contains('hidden'), s.value, effortForPayload(s)];
applyEffortSelector(s, H('medium', q4)); out.on_again = [s.value, effortForPayload(s)];
// the page: a `change` on the select is the pick
const L = {}; const ls = {};
const s3 = Object.assign(mk(), { addEventListener: (n, f) => (ls[n] = f) });
initEffortSelector({ getElementById: () => s3 }, { addEventListener: (n, f) => (L[n] = f), __ghostHealth: H('medium', q4) });
s3.value = 'xhigh'; out.before_change = effortForPayload(s3); ls.change(); out.after_change = effortForPayload(s3);
out.words = ['low', 'medium', 'high', 'xhigh', 'XHIGH', 'max', '', null].map(effortLabel);
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(_NODE is None, reason="node not installed")
def test_web_selector_names_and_no_default(tmp_path):
    script = tmp_path / "t.mjs"
    script.write_text(_JS % (ROOT / "interface/static/effort.js").as_uri())
    r = subprocess.run([_NODE, str(script)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["q4"] == ["X-high", "High", "Low"]
    assert got["q4_start"] == "medium" and got["q4_start_sends"] == ""      # High, and nothing is sent
    assert got["q4_xhigh"] == "xhigh" and got["q4_low"] == "low" and got["q4_own"] == ""
    assert got["kept_pick"] == ["low", "low"]
    assert got["new_own_sends"] == "" and got["old_own_now_sends"] == "medium"
    assert got["onto"] == ["xhigh", ""] and got["off_again"] == ["xhigh", "xhigh"]
    assert got["follows"] == ["low", ""]
    assert got["unknown_keeps_last"] == ["low", ""]                        # no jump to the middle level
    assert got["unknown_pick_is_sent"] == ["medium", "medium"]             # never swallowed as "the default"
    assert got["unknown_last_own_is_sent"] == "xhigh"
    assert got["never_known"] == ["medium", ""] and got["never_known_pick"] == "medium"
    assert got["no_names"] == ["X-high", "Med", "Low"] and got["junk"] == ["X-high", "Med", "Low"]
    assert got["two"] == [["0.99", "0.2"], "xhigh", True, ""]
    assert got["two_unknown"] == ["xhigh", ""] and got["two_bad_default"] == ["xhigh", ""]   # never the hidden level
    assert got["off"] == [True, "medium", ""] and got["on_again"] == ["medium", ""]
    assert got["before_change"] == "" and got["after_change"] == "xhigh"
    assert got["words"] == ["Low", "Med", "High", "X-high", "X-high", "Max", "", ""]


# The page's option list itself (no empty-value "Default" entry) is pinned by
# tests/test_4rb_reasoning_effort.py::test_the_selectors_options.
