"""§4YK (operator 12-19: "ui should now have 4 levels with medium as default"): low / medium / high / xhigh. A model
with three keeps its three, and what is sent to it does not change."""
import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from ghost_agent.core import effort as E
from ghost_agent.core import model_profile as mp
from tests.test_4wd_effort_names import cli

ROOT = Path(__file__).resolve().parents[1]
FOUR = {"low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh"}
QWEN4 = {"low": "low", "medium": "high", "xhigh": "xhigh"}
QWEN38 = {"low": "low", "medium": "medium", "xhigh": "xhigh"}


def use(monkeypatch, levels, **kw):
    prof = mp.ModelProfile(name="t", effort=mp.Effort(levels=levels, **kw) if levels else None)
    monkeypatch.setattr(mp, "main", lambda: prof)
    return prof


@pytest.mark.parametrize("levels, picked, kept, sent", [
    (FOUR, "low", "low", "low"), (FOUR, "medium", "medium", "medium"), (FOUR, "high", "high", "high"), (FOUR, "X-High", "xhigh", "xhigh"),
    # Qwen4: what goes out is what went out before, and "high" is its middle level under one name
    (QWEN4, "medium", "medium", "high"), (QWEN4, "high", "medium", "high"), (QWEN4, "xhigh", "xhigh", "xhigh"),
    (QWEN38, "high", "", None), (QWEN38, "medium", "medium", "medium"),
])
def test_a_pick_reaches_the_model_in_its_own_word(monkeypatch, levels, picked, kept, sent):
    prof = use(monkeypatch, levels)
    level = E.parse_override(picked)
    assert level == kept
    out = mp.shape(E.apply({"messages": []}, level), prof)
    assert (out.get("chat_template_kwargs") or {}).get("reasoning_effort") == sent


def test_the_probe_arm_and_the_icon_know_the_level():
    from ghost_agent.core.llm import EFFORT_ARMS
    from ghost_agent.utils import logging as L
    assert set(EFFORT_ARMS.values()) == set(E.LEVELS) and set(EFFORT_ARMS) <= L.PROMPT_ARMS
    assert len({L.effort_icon(x) for x in E.LEVELS}) == 4
    assert {x: L.effort_icon(x) for x in E.LEVELS} == cli.EFFORT_ICONS


def test_the_page_server_forwards_it():
    import ast
    tree = ast.parse((ROOT / "interface/server.py").read_text(encoding="utf-8"))
    val = next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and getattr(n.targets[0], "id", "") == "_EFFORT_LEVELS")
    assert val == E.LEVELS


@pytest.mark.parametrize("typed, names, want", [
    ("med", FOUR, "medium"), ("medium", FOUR, "medium"), ("high", FOUR, "high"), ("x-high", FOUR, "xhigh"),
    ("high", QWEN4, "medium"), ("high", QWEN38, "xhigh"), ("high", {}, "high")])
def test_the_word_typed_in_the_terminal(typed, names, want):
    assert cli.effort_level(typed, names) == want
    assert cli.effort_choices(FOUR) == "low|medium|high|xhigh" and cli.effort_choices(QWEN4) == "low|high|xhigh"
    assert cli.effort_label("", FOUR, "medium") == "Med" and cli.effort_label("high", FOUR) == "High"


@pytest.mark.skipif(not shutil.which("node"), reason="no node")
@pytest.mark.parametrize("names, default, shown, bars", [
    (FOUR, "medium", ["Low", "Med", "High", "X-high"], [1, 2, 3, 4]),
    (QWEN4, "medium", ["Low", "High", "X-high"], [1, 3, 4]),
    ({"low": "0.2", "medium": "0.7", "xhigh": "0.99"}, "medium", ["0.2", "0.7", "0.99"], [1, 2, 4]),
])
def test_what_the_pages_offer(tmp_path, names, default, shown, bars):
    js = tmp_path / "t.mjs"
    js.write_text(f"""
import {{ applyEffortSelector, effortBars, effortForPayload, pickEffort }} from {json.dumps((ROOT / 'interface/static/effort.js').as_uri())};
const cls = new Set(['hidden']);
const sel = {{ value: 'medium', classList: {{ toggle: (c, on) => on ? cls.add(c) : cls.delete(c), contains: c => cls.has(c) }},
  options: ['low', 'medium', 'high', 'xhigh'].map(v => ({{ value: v, textContent: v, dataset: {{}} }})) }};
applyEffortSelector(sel, {{ reasoning_effort: true, reasoning_effort_default: {json.dumps(default)}, reasoning_effort_names: {json.dumps(names)} }});
const on = sel.options.filter(o => !o.hidden), first = [sel.value, effortForPayload(sel)], n = [];
for (const o of on) {{ sel.value = o.value; n.push(effortBars(sel)); }}
sel.value = 'high'; pickEffort(sel);
console.log(JSON.stringify([on.map(o => o.textContent), n, first, effortForPayload(sel), sel.options.filter(o => o.hidden).map(o => o.textContent)]));
""")
    out = json.loads(subprocess.run(["node", str(js)], capture_output=True, text=True, check=True).stdout)
    assert out == [shown, bars, ["medium", ""], "high" if "high" in names else "", [] if "high" in names else [""]]


class _Options(HTMLParser):
    """The level picker's options, out of a page."""
    def __init__(self):
        super().__init__()
        self.inside, self.values, self.chosen = False, [], []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == "select":
            self.inside = d.get("id") in ("effort", "effort-select")
        elif tag == "option" and self.inside:
            self.values.append(d.get("value"))
            if "selected" in d:
                self.chosen.append(d.get("value"))


@pytest.mark.parametrize("page", ["index.html", "dash/index.html"])
def test_both_pages_list_four_levels_with_medium_chosen(page):
    def parse(html):                                            # an HTML tree walk, not a text match
        t = _Options()
        t.feed(html)
        return t
    tree = parse((ROOT / "interface/static" / page).read_text(encoding="utf-8"))
    assert sorted(tree.values) == sorted(E.LEVELS) and tree.chosen == ["medium"]


def test_a_level_picked_on_one_model_follows_to_the_other():
    assert cli.effort_shown("high", QWEN4) == "medium" and cli.effort_label("high", QWEN4) == "High"
    assert cli.effort_to_send("high", "medium", QWEN4) == "" and cli.effort_to_send("high", "low", QWEN4) == "medium"
    assert cli.effort_to_send("high", "medium", FOUR) == "high" and cli.effort_to_send("", "medium", FOUR) == ""


@pytest.mark.parametrize("levels, want", [(FOUR, "high"), (QWEN4, "medium"), (QWEN38, None)])
def test_the_probe_arm_names_the_level_as_an_owner_turn_does(monkeypatch, levels, want):
    from ghost_agent.core import llm
    from ghost_agent.utils import logging as L
    use(monkeypatch, levels)
    monkeypatch.setattr(L, "prompt_arm", lambda: "effort_high")
    assert (llm.with_probe_effort({}).get("chat_template_kwargs") or {}).get("reasoning_effort") == want
