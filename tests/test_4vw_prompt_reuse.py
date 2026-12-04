"""§4VW — a long request re-reads only what is new.

Measured on req 06f7f76a (Inkling 2 Mini, 36 calls, 78 % of the time spent
reading the prompt):

1. The project briefing (13k chars) appeared at turn 3, after a project
   switch. It was not in the request's first state block, so it went WHOLE in
   the trailing message of every later turn — a message dropped and re-sent
   each turn (~5k tokens re-read on each of 32 turns). Now a long section that
   first appears mid-request is kept once where it appeared (as the sandbox
   listing already was, §4UI r1 m1), and a section whose copy shown earlier is
   long goes as its changed lines when it changes.
2. The report turn (thinking off) dropped the request's reasoning level
   (xhigh), so the template wrote the server's level instead: Inkling writes
   that line right after the head, and the call re-read 47k tokens (611 s).
   Now a thinking-off turn keeps the level and the model's template decides
   what it renders (Qwen's writes nothing then: the same prompt as before).
3. A main call whose prompt changed before the previous call's last message,
   or whose template settings changed, logs why ("Prompt Reuse").

The properties are in the server's vocabulary: the server keeps its cache up
to the first differing token.
"""
import json
import pathlib
import random

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import effort as E
from ghost_agent.core import model_profile as M
from ghost_agent.core.agent import GhostAgent
from ghost_agent.utils import logging as L

ROOT = pathlib.Path(__file__).resolve().parents[1]
REQ = "retouch the UI"
BIG = A.STATE_KEEP_MIN_CHARS


def _secs(**over):
    s = {"final_directive": "",
         "time": "### DYNAMIC SYSTEM STATE\nCURRENT TIME: 2026-12-01 13:03 (Day: Tuesday)\n\n",
         "scrapbook": "SCRAPBOOK:\nnothing yet\n\n",
         "task_state": "### TASK STATE\nturn 1\n\n",
         "owner_rules": ""}
    s.update(over)
    return s


def _briefing(files=("index.html", "css/style.css"), goal="a webOS desktop"):
    lines = ["### CURRENT PROJECT", "NAME: webos", f"GOAL: {goal}", "FILES:"]
    lines += [f"  {f}" for f in files]
    lines += ["JOURNAL:"] + [f"  entry {i}: " + "built and checked the page layout " * 3 for i in range(40)]
    return "\n".join(lines) + "\n\n"


def _turn(history, secs, anchor):
    rm = [dict(m) for m in history]
    return GhostAgent._compose_injection(rm, "STABLE", "".join(secs.values()), True,
                                         pending_request=REQ, first_user_is_request=True,
                                         sections=secs, anchor=anchor)


def _start():
    return [{"role": "system", "content": "SYS"}, {"role": "user", "content": REQ}]


def _tool_turn(history, n):
    history += [{"role": "assistant", "content": f"<tool_call>call {n}</tool_call>"},
                {"role": "user", "content": f"<tool_response>\nresult {n}\n</tool_response>"}]


def _count(msgs, text):
    return sum(text in str(m.get("content")) for m in msgs)


# ── 1. a long section that first appears mid-request is kept once ───────────

def test_the_briefing_after_a_switch_is_kept_once_and_not_resent():
    anchor, h = {}, _start()
    _turn(h, _secs(), anchor)                                   # free chat: no briefing
    _tool_turn(h, 1)
    br = _briefing()
    assert len(br) >= BIG
    r = _turn(h, _secs(briefing=br), anchor)                    # the switch
    assert len(anchor["blocks"]) == 2 and "NAME: webos" in r[-2]["content"]
    assert "NAME: webos" not in r[-1]["content"]                # the trailing message does not repeat it
    for n in range(2, 8):
        _tool_turn(h, n)
        r = _turn(h, _secs(briefing=br, task_state=f"### TASK STATE\nturn {n}\n\n"), anchor)
        assert _count(r, "NAME: webos") == 1 and len(anchor["blocks"]) == 2
        assert anchor["sent_chars"] < len(br) / 4


def test_the_kept_briefing_is_framed_as_state_not_as_the_user():
    anchor, h = {}, _start()
    _turn(h, _secs(), anchor)
    _tool_turn(h, 1)
    r = _turn(h, _secs(briefing=_briefing()), anchor)
    kept = r[-2]["content"]
    assert kept.startswith(A._VOLATILE_BLOCK_OPEN) and "NOT a message from the user" in kept


def test_a_section_empty_in_the_first_block_is_kept_when_it_grows():
    anchor, h = {}, _start()
    _turn(h, _secs(briefing=""), anchor)
    _tool_turn(h, 1)
    _turn(h, _secs(briefing=_briefing()), anchor)
    _tool_turn(h, 2)
    r = _turn(h, _secs(briefing=_briefing()), anchor)
    assert _count(r, "NAME: webos") == 1 and A._STATE_NO_CHANGE in r[-1]["content"]


def test_a_short_new_section_still_goes_whole_and_is_not_kept():
    anchor, h = {}, _start()
    _turn(h, _secs(), anchor)
    _tool_turn(h, 1)
    note = "### PROJECT NAMED\nwebos\n\n"
    r = _turn(h, _secs(project_hint=note), anchor)
    assert len(anchor["blocks"]) == 1 and "webos" in r[-1]["content"]


def test_kept_blocks_are_bounded_by_the_section_names():
    """r2/r3 of §4RC: keeping changes piled up a copy per turn. A key is kept
    at most once — then it is in the base."""
    rnd = random.Random(7)
    anchor, h = {}, _start()
    longs = {f"long{i}" for i in range(3)}
    for n in range(1, 40):
        secs = _secs(task_state=f"### TASK STATE\nturn {n}\n\n")
        for k in longs:
            if rnd.random() < 0.6:
                secs[k] = f"### {k.upper()}\n" + f"line {rnd.randint(0, 5)}\n" * (BIG // 6)
        _turn(h, secs, anchor)
        assert len(anchor["blocks"]) <= 1 + len(longs)
        old = len(A._render_volatile_block("".join(secs.values()), REQ))
        assert anchor["sent_chars"] <= old + len(A._STATE_CHANGES_INTRO) + 400
        _tool_turn(h, n)


# ── 1b. a long kept section that changes goes as its changed lines ───────────

def test_a_new_file_in_the_briefing_goes_as_that_line_under_its_heading():
    anchor, h = {}, _start()
    _turn(h, _secs(briefing=_briefing()), anchor)
    _tool_turn(h, 1)
    r = _turn(h, _secs(briefing=_briefing(files=("index.html", "css/style.css", "js/kernel.js"))), anchor)
    last = r[-1]["content"]
    assert "+   js/kernel.js" in last
    assert "=   css/style.css" in last                         # the line before it, for where it sits
    assert "JOURNAL" not in last and len(last) < len(_briefing()) / 3


def test_a_changed_line_names_what_no_longer_holds():
    anchor, h = {}, _start()
    _turn(h, _secs(briefing=_briefing()), anchor)
    _tool_turn(h, 1)
    last = _turn(h, _secs(briefing=_briefing(goal="a retouched webOS")), anchor)[-1]["content"]
    assert "+ GOAL: a retouched webOS" in last and "− GOAL: a webOS desktop" in last
    assert "not by itself untrue" in last


def test_a_rewritten_section_goes_whole():
    anchor, h = {}, _start()
    _turn(h, _secs(briefing=_briefing()), anchor)
    _tool_turn(h, 1)
    other = "### CURRENT PROJECT\n" + "".join(f"other line {i}\n" for i in range(400)) + "\n"
    last = _turn(h, _secs(briefing=other), anchor)[-1]["content"]
    assert "other line 399" in last and "Now reads:" not in last


def test_the_diff_is_against_the_kept_copy_not_the_last_turn():
    anchor, h = {}, _start()
    _turn(h, _secs(briefing=_briefing()), anchor)
    _tool_turn(h, 1)
    _turn(h, _secs(briefing=_briefing(goal="g2")), anchor)
    _tool_turn(h, 2)
    last = _turn(h, _secs(briefing=_briefing()), anchor)[-1]["content"]
    assert A._STATE_NO_CHANGE in last                           # back to what the kept copy says


def test_short_sections_and_the_mood_line_are_never_diffed():
    base = {"task_state": "### TASK STATE\nturn 1\nfiles: a\n\n", "mood_tone": "MOOD " + "x" * BIG + "\n"}
    out = A._state_changes(base, {"task_state": "### TASK STATE\nturn 2\nfiles: a\n\n",
                                  "mood_tone": "MOOD " + "x" * BIG + "y\n"})
    assert "Now reads" not in out and "turn 2\nfiles: a" in out and A.MOOD_LINE_UPDATED in out


@pytest.mark.parametrize("base,cur,want", [
    ("A\nB\nC\n", "A\nB\n\nC\n", ""),                                       # blank lines only
    ("H\n  a\n", "H\n  a\n  b\n", "=   a\n+   b"),                          # the line before rides along
    ("H\n  a\n  b\n", "H\n  a\n", "=   a\n−   b"),
])
def test_line_changes(base, cur, want):
    out = A._section_line_changes(base, cur)
    assert (out == "") if not want else (want in out and out.startswith('The "H" section'))


# ── the prompt the server reads: a template render ───────────────────────────

def _template():
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda v, indent=None: json.dumps(v, ensure_ascii=False, indent=indent)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
    parse = env.from_string                                   # compiles the template: a parsed read, not text
    return parse((ROOT / "scripts/effort_tpl/tpl_moved.jinja").read_text())


def _agree(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return i


def _reread_after_a_switch(keep):
    """Characters re-read per turn after a project switch at turn 2."""
    tpl, anchor, h, out = _template(), {}, _start(), []
    saved = A.STATE_KEEP_MIN_CHARS
    A.STATE_KEEP_MIN_CHARS = BIG if keep else 10 ** 9
    try:
        prev = None
        for n in range(1, 7):
            files = ("index.html",) + tuple(f"js/f{i}.js" for i in range(n))
            secs = _secs(task_state=f"### TASK STATE\nturn {n}\n\n",
                         **({"briefing": _briefing(files=files)} if n >= 2 else {}))
            text = tpl.render(messages=_turn(h, secs, anchor), tools=None, add_generation_prompt=True,
                              reasoning_effort="medium")
            if prev is not None:
                out.append(len(text) - _agree(prev, text))
            prev = text
            _tool_turn(h, n)
    finally:
        A.STATE_KEEP_MIN_CHARS = saved
    return out


def test_after_a_switch_each_turn_re_reads_a_fraction_of_before():
    new, old = _reread_after_a_switch(True), _reread_after_a_switch(False)
    assert all(a < b / 2 for a, b in zip(new[2:], old[2:])), (new, old)


# ── 2. the report turn keeps the request's level ─────────────────────────────

class _Ctx:
    pass


def _agent():
    a = GhostAgent.__new__(GhostAgent)
    a.context = _Ctx()
    return a


@pytest.fixture
def effort_on(monkeypatch):
    monkeypatch.setenv("GHOST_REASONING_EFFORT", "1")
    yield
    M.set_main(None)


def _turn_effort(a, payload, level, rid="4vw0test"):
    tok = L.effort_override_context.set(level)
    try:
        return a._with_turn_effort(payload, rid)
    finally:
        L.effort_override_context.reset(tok)


def test_a_thinking_off_turn_keeps_the_picked_level(effort_on):
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    out = _turn_effort(_agent(), off, "xhigh")
    assert out["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "xhigh"}
    assert off == {"chat_template_kwargs": {"enable_thinking": False}}        # the caller's is untouched


def test_the_report_turn_carries_the_level_through_the_real_report_payload(effort_on):
    a = _agent()
    pay = {"messages": [{"role": "user", "content": "x"}]}
    thinking = _turn_effort(a, pay, "xhigh")
    report = _turn_effort(a, A.report_turn_payload(pay), "xhigh")
    assert report["chat_template_kwargs"]["reasoning_effort"] == thinking["chat_template_kwargs"]["reasoning_effort"]


def test_a_thinking_off_turn_still_does_not_move_the_warm_up(effort_on):
    a = _agent()
    _turn_effort(a, {"messages": []}, "low")
    _turn_effort(a, {"chat_template_kwargs": {"enable_thinking": False}}, "xhigh")
    assert a._main_effort_level == "low"


INKLING2 = {"name": "inkling2", "match": ["inkling"], "think_off": None,
            "effort": {"kwarg": "reasoning_effort",
                       "levels": {"low": "low", "medium": "medium", "xhigh": "xhigh"},
                       "rendered": {"low": "0.2", "medium": "0.7", "xhigh": "0.99"},
                       "sentence_re": r"<\|message_system\|><\|content_text\|>Thinking effort level: ([0-9.]+)<\|end_message\|>",
                       "unmarked": "medium", "system_end": "<|message_user|>", "in_head": False},
            "think_off_request": {"reasoning_budget_tokens": 16}}


def test_inkling_gets_the_level_and_the_thinking_cap_on_the_report_turn(effort_on):
    p = M.from_dict(INKLING2)
    out = M.shape(_turn_effort(_agent(), A.report_turn_payload({"messages": [{"role": "user", "content": "x"}]}),
                               "xhigh"), p)
    assert out["chat_template_kwargs"] == {"reasoning_effort": "xhigh"}
    assert out["reasoning_budget_tokens"] == 16                               # thinking stays capped


def _inkling_like_render(kw, messages):
    """The Inkling 2 shape (the live template, 2026-12-01): the level is written
    after the system messages, whatever the thinking switch says."""
    lvl = {"low": "0.2", "medium": "0.7", "xhigh": "0.99"}[kw.get("reasoning_effort", "medium")]
    out = "<sys>TOOLS<end>"
    shown = False
    for m in messages:
        if not shown and m["role"] != "system":
            out += f"<sys>Thinking effort level: {lvl}<end>"
            shown = True
        out += f"<{m['role']}>{m['content']}<end>"
    return out


def test_on_an_inkling_like_template_the_report_reads_only_its_last_message(effort_on):
    p = M.from_dict(INKLING2)
    a = _agent()
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "do it"},
            {"role": "assistant", "content": "x" * 5000}, {"role": "user", "content": "state"}]
    step = M.shape(_turn_effort(a, {"messages": msgs}, "xhigh"), p)
    report = M.shape(_turn_effort(a, A.report_turn_payload({"messages": msgs}), "xhigh"), p)
    r1 = _inkling_like_render(step["chat_template_kwargs"], step["messages"])
    r2 = _inkling_like_render(report["chat_template_kwargs"], report["messages"])
    assert _agree(r1, r2) > len(r1) - len("state<end>") - len("<user>")


def test_on_the_qwen_template_a_thinking_off_level_renders_nothing():
    """Qwen's template ignores the level when thinking is off: carrying it
    changes no prompt (Qwen 4 is expected to keep this shape)."""
    tpl = _template()
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]
    plain = tpl.render(messages=msgs, tools=None, add_generation_prompt=True, enable_thinking=False)
    with_level = tpl.render(messages=msgs, tools=None, add_generation_prompt=True, enable_thinking=False,
                            reasoning_effort="xhigh")
    assert plain == with_level


def test_a_model_whose_thinking_off_is_a_level_still_wins_over_the_pick(effort_on):
    p = M.from_dict({**INKLING2, "think_off": {"reasoning_effort": "none"}})
    out = M.shape(_turn_effort(_agent(), {"chat_template_kwargs": {"enable_thinking": False}}, "xhigh"), p)
    assert out["chat_template_kwargs"] == {"reasoning_effort": "none"}


def test_without_a_pick_nothing_is_added(effort_on, monkeypatch):
    monkeypatch.setattr(E, "server_default", lambda *_a, **_k: "")
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    assert _turn_effort(_agent(), off, "") is off


# ── 3. an avoidable re-read is named ─────────────────────────────────────────

def _pay(msgs, **kw):
    return {"messages": msgs, **({"chat_template_kwargs": kw} if kw else {}), "tools": [{"n": 1}]}


def _hist(n):
    return [{"role": "system", "content": "S"}] + [{"role": "user", "content": f"m{i}"} for i in range(n)]


def test_the_floor_is_silent():
    a = _hist(4)
    b = a[:-1] + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "tool"},
                  {"role": "user", "content": "new state"}]
    assert A._prompt_change_note(None, A._prompt_prints(_pay(a))) == ""
    assert A._prompt_change_note(A._prompt_prints(_pay(a)), A._prompt_prints(_pay(b))) == ""


def test_a_level_change_is_named():
    a = _hist(4)
    note = A._prompt_change_note(A._prompt_prints(_pay(a, reasoning_effort="xhigh")), A._prompt_prints(_pay(a)))
    assert "template settings" in note


def test_an_earlier_message_that_changed_is_named_with_its_place():
    a = _hist(5)
    b = [dict(m) for m in a]
    b[2]["content"] = "rewritten"
    note = A._prompt_change_note(A._prompt_prints(_pay(a)), A._prompt_prints(_pay(b)))
    assert note.startswith("message 3 of 6 (user)")


def test_a_shorter_history_is_named():
    note = A._prompt_change_note(A._prompt_prints(_pay(_hist(6))), A._prompt_prints(_pay(_hist(2))))
    assert note.startswith("the history is shorter: 7 → 3 messages")


def test_the_note_is_logged_per_request_and_reset(monkeypatch):
    logged = []
    monkeypatch.setattr(A, "pretty_log", lambda title, msg="", **kw: logged.append((title, msg, kw.get("level"))))
    a = _agent()
    assert a._note_prompt_reuse(_pay(_hist(3), reasoning_effort="xhigh"), "rq1") == ""
    assert "template settings" in a._note_prompt_reuse(_pay(_hist(3)), "rq1")
    assert a._note_prompt_reuse(_pay(_hist(3)), "rq2") == ""                  # another request: its own first call
    a._state_anchor_reset("rq1")
    assert a._note_prompt_reuse(_pay(_hist(1)), "rq1") == ""                  # a reused id starts fresh
    assert [(t, lv) for t, _m, lv in logged] == [("Prompt Reuse", "WARNING")]


def test_a_bad_payload_never_raises():
    assert _agent()._note_prompt_reuse("not a payload", "rq") == ""


# ── review r1 and battery survivors ──────────────────────────────────────────

def test_a_switch_from_one_project_to_another_keeps_the_new_briefing_once():
    """r1 MAJOR: one "briefing" key for every project sent B whole every turn."""
    anchor, h = {}, _start()
    a = _briefing(goal="project A")
    b = _briefing(files=("main.py",), goal="project B").replace("built and checked the page layout",
                                                                 "wrote and ran the solver")
    _turn(h, _secs(**{"briefing:pa": a}), anchor)
    _tool_turn(h, 1)
    r = _turn(h, _secs(**{"briefing:pb": b}), anchor)
    assert "GOAL: project B" in r[-2]["content"] and "GOAL: project B" not in r[-1]["content"]
    assert 'section no longer applies' in r[-1]["content"]
    for n in range(2, 5):
        _tool_turn(h, n)
        r = _turn(h, _secs(**{"briefing:pb": b}), anchor)
        assert _count(r, "GOAL: project B") == 1 and anchor["sent_chars"] < len(b) / 4


def test_a_moved_line_is_not_reported_as_a_change():
    base = "H\n  a.py\n  b.py\n  c.py\n"
    assert A._section_line_changes(base, "H\n  c.py\n  a.py\n  b.py\n") == ""


def test_one_copy_fewer_says_the_line_still_appears():
    out = A._section_line_changes("H\n- [ ] test\n- [ ] test\n- [x] build\n", "H\n- [ ] test\n- [x] build\n")
    assert "- [ ] test   (one copy fewer" in out and "Now reads" not in out


def test_a_line_added_and_another_removed_elsewhere():
    out = A._section_line_changes("H\n  a\n  b\nJ\n  x\n", "H\n  a\n  b\n  new\nJ\n")
    assert "=   b\n+   new" in out and "= J\n−   x" in out          # each under the line before it, in order
    assert out.index("+   new") < out.index("−   x")


def test_blank_line_changes_in_a_long_section_send_nothing():
    br = _briefing()
    out = A._state_changes({"briefing:p": br}, {"briefing:p": br.replace("FILES:\n", "FILES:\n\n")})
    assert out == A._STATE_NO_CHANGE


def test_a_long_mood_block_always_goes_whole():
    mood = "MOOD\n" + "".join(f"dial {i}: steady\n" for i in range(BIG // 14 + 5))
    out = A._state_changes({"mood_tone": mood}, {"mood_tone": mood.replace("dial 3: steady", "dial 3: warm")})
    assert A.MOOD_LINE_UPDATED in out and "Now reads" not in out and "dial 40: steady" in out


def test_a_kept_block_has_no_pending_request_line():
    anchor, h = {}, _start()
    _turn(h, _secs(), anchor)
    _tool_turn(h, 1)
    kept = _turn(h, _secs(briefing=_briefing()), anchor)[-2]["content"]
    assert "PENDING REQUEST" not in kept and "first appeared during this request" in kept


def test_the_listing_that_no_longer_applies_is_named_by_its_root():
    base = {"sandbox_state:p1": "CURRENT SANDBOX STATE:\n3 entries under /projects/one (files):\n  a\n\n"}
    out = A._state_changes(base, {"sandbox_state:p2": "CURRENT SANDBOX STATE:\n1 entries under /projects/two:\n  b\n\n"})
    assert '"CURRENT SANDBOX STATE: 3 entries under /projects/one (files):" section no longer applies' in out


def test_the_note_is_silent_over_a_real_anchored_request():
    """r1: no false note on ordinary turns, a kept block's turn included."""
    a, anchor, h = _agent(), {}, _start()
    notes = []
    for n in range(1, 9):
        secs = _secs(task_state=f"### TASK STATE\nturn {n}\n\n",
                     **({"briefing:p": _briefing(files=("index.html",) + tuple(f"f{i}" for i in range(n)))}
                        if n >= 3 else {}),
                     **({"sandbox_state:p": "CURRENT SANDBOX STATE:\n2 entries under /w:\n  x\n  y\n\n"}
                        if n >= 5 else {}))
        notes.append(a._note_prompt_reuse({"messages": _turn(h, secs, anchor), "tools": [{"t": 1}]}, "rqa"))
        _tool_turn(h, n)
    assert notes == [""] * 8


def test_a_report_turn_is_not_flagged_for_its_thinking_switch():
    a = _agent()
    msgs = _hist(3)
    a._note_prompt_reuse({"messages": msgs, "tools": [1]}, "rqr")
    assert a._note_prompt_reuse(A.report_turn_payload({"messages": msgs, "tools": [1]}), "rqr") == ""


def test_the_message_right_before_the_trailing_one_is_named():
    a = _hist(5)
    b = [dict(m) for m in a] + [{"role": "user", "content": "next"}]
    b[4]["content"] = "rewritten"                                # len(prev) - 2
    note = A._prompt_change_note(A._prompt_prints(_pay(a)), A._prompt_prints(_pay(b)))
    assert note.startswith("message 5 of 7 (user)")


def test_the_note_names_each_cause_once_per_request(monkeypatch):
    logged = []
    monkeypatch.setattr(A, "pretty_log", lambda title, msg="", **kw: logged.append(msg))
    a = _agent()
    for n in (7, 5, 3):                                          # compaction-like: shorter each call
        a._note_prompt_reuse(_pay(_hist(n)), "rqo")
    assert len(logged) == 1 and logged[0].startswith("the history is shorter: 8 → 6")
    a._note_prompt_reuse(_pay(_hist(3), reasoning_effort="low"), "rqo")
    assert len(logged) == 2 and "template settings" in logged[1]


def test_the_prints_registry_is_bounded():
    a = _agent()
    for i in range(A._STATE_ANCHOR_MAX_REQUESTS + 10):
        a._note_prompt_reuse(_pay(_hist(1)), f"rq{i}")
    assert len(a.context._prompt_prints) == A._STATE_ANCHOR_MAX_REQUESTS
    assert "rq0" not in a.context._prompt_prints and f"rq{A._STATE_ANCHOR_MAX_REQUESTS + 9}" in a.context._prompt_prints


async def test_an_isolate_starts_without_the_parents_prints():
    """r1 m7: a replay wrote into the live registry."""
    from unittest.mock import MagicMock
    from ghost_agent.core.isolation import isolated_replay_context, REPLAY_NULLED_ATTRS
    ctx = type("C", (), {})()
    for attr in REPLAY_NULLED_ATTRS:
        setattr(ctx, attr, MagicMock(name=attr))
    ctx.sandbox_dir = "/nonexistent/live-workspace"
    ctx.memory_system, ctx.graph_memory, ctx.llm_client = (MagicMock() for _ in range(3))
    ctx.args = MagicMock()
    ctx.args.native_tools = False
    ctx._prompt_prints = {"live-req": (("s", ()), frozenset())}
    async with isolated_replay_context(ctx, with_sandbox=False) as run:
        assert len(run.context._prompt_prints) == 0
    assert "live-req" in ctx._prompt_prints


async def test_a_real_request_keys_the_briefing_notes_each_sent_payload_and_reports_at_its_level(
        monkeypatch, tmp_path):
    """Through handle_chat (replaces two source-structure pins, review r2):
    the turn loop keys the briefing by project, the note sees each main
    payload as it is sent, and the forced report keeps the request's level."""
    from unittest.mock import AsyncMock, MagicMock
    from tests.test_4km_open_items import _member_agent, _search_call, _resp, _N, FakeBgTasks
    import ghost_agent.core.prompts as P
    monkeypatch.setenv("GHOST_REASONING_EFFORT", "1")
    monkeypatch.setenv(A.STATE_ANCHOR_ENV, "1")
    agent, ctx, _ = _member_agent(monkeypatch, tmp_path)
    def _search(**kw):
        ctx.current_project_id = "pa"            # a project switch mid-request, as in req 06f7f76a
        return f"### 1. hit {kw} {next(_N)}"
    agent.available_tools = {"web_search": AsyncMock(side_effect=_search)}
    replies = iter([_search_call() for _ in range(3)] + [_resp("Here is the report.")] + [_resp("x")] * 6)
    sent = []

    async def _cc(*a, **k):
        sent.append(a[0] if a and isinstance(a[0], dict) else k.get("payload"))
        return next(replies)
    ctx.llm_client.chat_completion = _cc
    noted = []
    real_note = GhostAgent._note_prompt_reuse

    def _spy(self, payload, req_id):
        noted.append(payload)
        return real_note(self, payload, req_id)
    monkeypatch.setattr(GhostAgent, "_note_prompt_reuse", _spy)
    ctx.project_store = MagicMock()
    monkeypatch.setattr(P, "build_project_briefing", lambda *a, **k: _briefing().rstrip("\n"))
    seen = []
    real_sections = A._state_sections

    def _sections(parts, root):
        out = real_sections(parts, root)
        seen.append(set(out))
        return out
    monkeypatch.setattr(A, "_state_sections", _sections)
    tok = L.effort_override_context.set("xhigh")
    try:
        await agent.handle_chat({"messages": [{"role": "user", "content": "decrypt linear a"}]},
                                FakeBgTasks(), request_id="web-4vw-real", requester_role="owner")
    finally:
        L.effort_override_context.reset(tok)
    assert any("briefing:pa" in keys for keys in seen) and not any("briefing" in keys for keys in seen)
    main = [p for p in sent if any(p.get("messages") == n.get("messages") for n in noted)]
    assert len(noted) >= 4 and len(main) == len(noted)             # every noted payload is one that was sent
    report = noted[-1]
    assert report["chat_template_kwargs"].get("enable_thinking") is False
    assert {n["chat_template_kwargs"].get("reasoning_effort") for n in noted} == {"xhigh"}


def test_after_a_switch_the_retired_briefing_is_named_by_its_title():
    """Review r2 MAJOR: every briefing opens "### CURRENT PROJECT"."""
    def br(title):
        return _briefing(goal=title).replace("NAME: webos", f"TITLE: {title}  (code · ACTIVE)")
    anchor, h = {}, _start()
    _turn(h, _secs(**{"briefing:pa": br("Alpha")}), anchor)
    _tool_turn(h, 1)
    last = _turn(h, _secs(**{"briefing:pb": br("Beta")}), anchor)[-1]["content"]
    assert '"### CURRENT PROJECT — Alpha" section no longer applies' in last and "Beta" not in last
    _tool_turn(h, 2)
    last = _turn(h, _secs(**{"briefing:pa": br("Alpha")}), anchor)[-1]["content"]      # back to A
    assert '"### CURRENT PROJECT — Beta" section no longer applies' in last
    _tool_turn(h, 3)
    changed = br("Alpha").replace("  css/style.css", "  css/style.css\n  js/new.js")
    last = _turn(h, _secs(**{"briefing:pa": changed}), anchor)[-1]["content"]
    assert 'The "### CURRENT PROJECT — Alpha" section shown earlier' in last and "  js/new.js" in last


def test_a_second_cause_is_logged_though_the_first_was(monkeypatch):
    logged = []
    monkeypatch.setattr(A, "pretty_log", lambda title, msg="", **kw: logged.append(msg))
    a = _agent()
    a._note_prompt_reuse(_pay(_hist(5)), "rqc")
    a._note_prompt_reuse(_pay(_hist(5), reasoning_effort="low"), "rqc")       # settings
    a._note_prompt_reuse(_pay(_hist(2)), "rqc")                               # settings AND history
    assert len(logged) == 2 and "history is shorter" in logged[1]


def test_a_moved_line_beside_a_real_change_is_not_reported():
    """Battery R3: only the real change is named, not the line that moved."""
    out = A._section_line_changes("H\n  a.py\n  b.py\n  c.py\n", "H\n  c.py\n  a.py\n  b.py\n  d.py\n")
    assert "  d.py" in out and out.count("c.py") == 0 and "No longer holds" not in out


def test_settings_are_compared_as_the_model_receives_them(effort_on):
    """Battery R8: a model whose thinking-off switch is a level renders the
    report turn at that level — a real change the note must see."""
    M.set_main(M.from_dict({**INKLING2, "think_off": {"reasoning_effort": "none"}}))
    a = _agent()
    msgs = _hist(3)
    a._note_prompt_reuse(_turn_effort(a, {"messages": msgs, "tools": [1]}, "xhigh"), "rqs")
    note = a._note_prompt_reuse(_turn_effort(a, A.report_turn_payload({"messages": msgs, "tools": [1]}), "xhigh"),
                                "rqs")
    assert "template settings" in note


def test_a_list_window_dropping_its_oldest_line_is_not_called_untrue():
    """Review r3 MAJOR: "No longer holds" denied a task still done when the
    DONE list (5 most recent) dropped its oldest line."""
    def br(done):
        return ("### CURRENT PROJECT\nTITLE: webos  (code)\nOPEN TASKS:\n" + "".join(
            f"  - [t{i}] task {i}  (PENDING)\n" for i in range(9, 6, -1) if i not in done)
            + f"DONE SO FAR — {len(done)} task(s) complete (showing the 5 most recent):\n"
            + "".join(f"  - [t{i}] task {i} → built and verified\n" for i in sorted(done)[-5:])
            + "LEDGER:\n" + "".join(f"  fact {i}: the dock uses css grid with gaps\n" for i in range(60)))
    out = A._state_changes({"briefing:p": br([1, 2, 3, 4, 5, 6])}, {"briefing:p": br([1, 2, 3, 4, 5, 6, 7])})
    assert "−   - [t2] task 2 → built and verified" in out and "not by itself untrue" in out
    assert '"−" = gone from it' in out
    assert "no longer holds" not in out.lower() and "still holds" not in out.lower()


def test_the_place_line_is_shown_once_and_an_added_copy_says_so():
    out = A._section_line_changes("T\nSTATUS: a\n\nNEXT: x\nFILES:\n  a.py\n",
                                  "T\nSTATUS: done\n\nNEXT: js\nFILES:\n  a.py\n  a.py\n")
    assert out.count("STATUS: done") == 1
    assert "+   a.py   (one more copy of a line it already had)" in out


def test_a_profile_switch_other_than_enable_thinking_is_not_a_settings_change(effort_on):
    """Review r3: a profile whose thinking-off switch is its own kwarg."""
    M.set_main(M.from_dict({**INKLING2, "think_off": {"thinking_mode": "off"}}))
    a = _agent()
    msgs = _hist(3)
    a._note_prompt_reuse({"messages": msgs, "tools": [1]}, "rqk")
    assert a._note_prompt_reuse(A.report_turn_payload({"messages": msgs, "tools": [1]}), "rqk") == ""


def test_a_tool_rows_name_or_call_id_is_part_of_the_print():
    a = _hist(3) + [{"role": "tool", "content": "r", "name": "web_search", "tool_call_id": "c1"}, {"role": "user", "content": "s"}]
    b = [dict(m) for m in a]
    b[3]["tool_call_id"] = "c2"
    assert A._prompt_change_note(A._prompt_prints(_pay(a)), A._prompt_prints(_pay(b))).startswith("message 4")
