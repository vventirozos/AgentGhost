"""Tests of the LLM judge, moved unchanged from the files named in each
section (§5AV). The judge is off in production (§4OW) and in tests/conftest.py;
this file switches it on for itself. Nothing here says anything about the live
agent: delete the file together with the judge.
"""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest as _pt

from ghost_agent.core import agent as A
from ghost_agent.core import queued_messages as qm
from ghost_agent.core.agent import GhostAgent, _AUDIT_SLOT_CAP
from ghost_agent.core.verifier import (VerifyResult, VerifyVerdict, VerifyVerdict as VV, _REQUIRED_RULE_MARKERS,
                                       _VERIFY_ADJUDICATE_PROMPT, _VERIFY_CLAIM_PROMPT, _VERIFY_ENUMERATE_PROMPT)
from tests.helpers import make_context
from tests.test_4fz_judge_constraint_clause import HONEST, JUDGE_SHAPE_ISSUES, NOT_HONEST, VERIFY_NAMES, _refute
from tests.test_4gw_written_source_audit import _write_tool
from tests.test_4ks_log_review_fixes import _CONV
from tests.test_image_turn_vision_first import PNG, SEEN_OK, SUCCESS, _run
from tests.test_mechanical_refute_beats_escalation import DUMP_REPLY, EVIDENCE_ROW, GOOD_REPLY
from tests.test_refute_audit_2026_09_25 import _turn
from tests.test_track2_flip_ii import _bench_chat_context
from tests.test_verifier_evidence_window import _agent_with_stub_verifier
from tests.test_verifier_stand_downs_2026_09_24 import (LIVE_FABRICATION, LIVE_INABILITY, RECEIPT, SIX_CARDS_DOC,
                                                        VISION_FAILED_ROW, _verdict)
from tests.test_verifier_web_exec import _fs, _scope_to


@pytest.fixture(autouse=True)
def _the_judge_is_on(monkeypatch):
    monkeypatch.setenv("GHOST_VERIFIER_JUDGE", "1")


# ── the image look in the judge's evidence (tests/test_image_turn_vision_first.py) ──

async def test_vision_runs_first_and_its_verdict_reaches_the_text_judge(tmp_path):
    res, order, seen, vv = await _run(tmp_path, visual=SEEN_OK)
    assert order == ["vision", "text"]
    vv.assert_awaited_once()                                      # reused by the visual arm, not repeated
    assert "[vision_check]" in seen["evidence"] and "the pixels MATCH" in seen["evidence"]
    assert "peeks round a half-open door" not in seen["evidence"]   # the verdict only — vision's reasoning restates the reply
    assert res.verdict == VV.CONFIRMED


async def test_a_visual_refute_still_overrides_a_text_confirm(tmp_path):
    bad = VerifyResult(verdict=VV.REFUTED, confidence=0.9, reasoning="no door in the image", issues=["no door"])
    res, order, seen, vv = await _run(tmp_path, visual=bad)
    assert res.verdict == VV.REFUTED and "the pixels DO NOT MATCH" in seen["evidence"]
    vv.assert_awaited_once()


async def test_an_undecided_vision_verdict_adds_nothing_and_the_cap_still_applies(tmp_path):
    weak = VerifyResult(verdict=VV.UNCERTAIN, confidence=0.5, reasoning="blurry", issues=[])
    res, order, seen, vv = await _run(tmp_path, visual=weak)
    assert "[vision_check]" not in seen["evidence"]
    assert res.verdict == VV.UNCERTAIN and res.unseen_image_capped is True
    vv.assert_awaited_once()


async def test_a_failed_look_is_not_paid_for_twice(tmp_path):
    res, order, seen, vv = await _run(tmp_path, visual=None)
    vv.assert_awaited_once()
    assert "[vision_check]" not in seen["evidence"] and res.unseen_image_capped is True


async def test_a_text_turn_never_looks(tmp_path):
    res, order, seen, vv = await _run(tmp_path, image=False)
    vv.assert_not_awaited()
    assert order == ["text"] and "[vision_check]" not in seen["evidence"]


async def test_a_multi_image_turn_keeps_the_old_order(tmp_path):
    """Review R20: vision sees only the last image; the early look (and the
    rule it enables) applies to single-image turns only."""
    from tests.test_verifier_stand_downs_2026_09_24 import PNG as _P
    (tmp_path / "gen_b2.png").write_bytes(_P)
    res, order, seen, vv = await _run(tmp_path, visual=SEEN_OK, extra_image="gen_b2.png")
    assert order[0] == "text" and "[vision_check]" not in seen["evidence"]


async def test_the_tool_evidence_stays_beside_the_block(tmp_path):
    res, order, seen, vv = await _run(tmp_path, visual=SEEN_OK)
    assert "SUCCESS: Image generated" in seen["evidence"] and "[vision_check]" in seen["evidence"]


async def test_a_raising_early_look_is_retried_once_by_the_visual_arm(tmp_path):
    res, order, seen, vv = await _run(tmp_path, visual=RuntimeError("vision timeout"))
    assert vv.await_count == 2 and "[vision_check]" not in seen["evidence"]


async def test_the_evidence_stays_within_its_budget(tmp_path, monkeypatch):
    """The block is fitted INSIDE the budget: the digest is sliced to make room."""
    monkeypatch.setattr(A, "_evidence_budget_for", lambda tools: (400, 3))
    res, order, seen, vv = await _run(tmp_path, visual=SEEN_OK)
    assert "[vision_check]" in seen["evidence"] and len(seen["evidence"]) <= 400


async def test_an_unresolvable_generated_image_gets_no_block(tmp_path, monkeypatch):
    """Review R21: the fallback file's name (and pixels) stood in for the
    generated image."""
    monkeypatch.setattr(A, "_resolve_image_path", lambda name, sbx: None)
    monkeypatch.setattr(A, "_select_visual_evidence", lambda *a, **k: (None, str(tmp_path / "Gustave Eiffel 1889.png")))
    res, order, seen, vv = await _run(tmp_path, visual=SEEN_OK)
    assert "[vision_check]" not in seen["evidence"] and order[0] == "text"
    vv.assert_awaited_once()          # the visual arm still looks, at its own fallback image, and caps as before


@_pt.mark.parametrize("long_output", [False, True])
async def test_the_code_lens_sees_the_vision_verdict(tmp_path, long_output):
    """R22 MAJOR: image then a command → the code lens judged with no word
    of the pixels and its refute stood over a 100% vision MATCH."""
    agent = GhostAgent(make_context())
    agent.context.sandbox_dir = str(tmp_path)
    agent.context.current_project_id = None
    agent.context.project_store = None
    agent.context.trajectory_collector = None
    seen = {}
    v = MagicMock(); v.llm_client = MagicMock()

    async def code(code, output, intent, **k):
        seen["output"] = output
        return VerifyResult(verdict=VV.CONFIRMED, confidence=0.9, reasoning="r", issues=[])
    v.verify_code_output = code
    v.verify_visual = AsyncMock(return_value=SEEN_OK)
    agent.context.verifier = v
    agent._is_strict_trivial_chat = lambda lc: False
    (tmp_path / "gen_a1.png").write_bytes(PNG)
    body = SUCCESS.format(name="gen_a1.png")
    tools = [{"name": "image_generation", "content": body, "tool_call_id": "c0"},
             {"name": "execute", "content": "EXIT CODE: 0\n768x512\n" + "z" * (6000 if long_output else 0), "tool_call_id": "c1"}]
    msgs = [{"role": "user", "content": "draw a door and print its size"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "image_generation", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c0", "name": "image_generation", "content": body},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"command": "identify gen_a1.png"})}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "execute", "content": "EXIT CODE: 0\n768x512"}]
    await agent._compute_verifier_verdict(tools_run_this_turn=tools, messages=msgs,
                                          final_ai_content="A door, 768x512.", last_user_content="draw a door and print its size",
                                          lc="draw a door and print its size", req_id="t", trajectory_id="t")
    assert "[vision_check]" in seen["output"] and len(seen["output"]) <= 4000


async def test_the_project_ledger_survives_beside_the_vision_block(tmp_path, monkeypatch):
    """R22 MAJOR: re-slicing after the ledger was appended pushed it out."""
    ledger = "[project_ledger] task t1: DONE — deliver the lighthouse image"
    monkeypatch.setattr(A, "_project_ledger_evidence", lambda *a, **k: ledger)
    monkeypatch.setattr(A, "_evidence_budget_for", lambda tools: (500, 3))
    res, order, seen, vv = await _run(tmp_path, visual=SEEN_OK)
    ev = seen["evidence"]
    assert ledger in ev and "[vision_check]" in ev and len(ev) <= 500


async def test_the_digest_is_cut_once_not_twice(tmp_path, monkeypatch):
    """R22 MINOR: packing at the full budget and re-slicing for the tail cut
    the digest twice — the second mark measured the already-cut digest and
    the truncation severity undercounted the loss."""
    monkeypatch.setattr(A, "_project_ledger_evidence", lambda *a, **k: "[project_ledger] task t1: DONE")
    monkeypatch.setattr(A, "_evidence_budget_for", lambda tools: (900, 3))
    big = {"name": "web_search", "content": "### 1. lighthouse history " + "fact " * 800, "tool_call_id": "w0"}
    res, order, seen, vv = await _run(tmp_path, visual=SEEN_OK, extra_tools=[big])
    import re
    ev = seen["evidence"]
    assert ev.count("…[PACKER CUT") == 1 and len(ev) <= 900
    shown, total = map(int, re.search(r"PACKER CUT#\w+: (\d+) of (\d+) chars shown", ev).groups())
    assert total >= 4000, total          # measured against the SOURCE, not an already-cut digest


async def test_a_multi_step_code_turn_keeps_room_for_the_vision_verdict(tmp_path):
    """The transcript is sized around the ledger AND the vision block; sized
    around the ledger alone, the consumer's [:4000] cut the vision block."""
    agent = GhostAgent(make_context())
    agent.context.sandbox_dir = str(tmp_path)
    agent.context.current_project_id = None
    agent.context.project_store = None
    agent.context.trajectory_collector = None
    seen = {}
    v = MagicMock(); v.llm_client = MagicMock()

    async def code(code, output, intent, **k):
        seen["output"] = output
        return VerifyResult(verdict=VV.CONFIRMED, confidence=0.9, reasoning="r", issues=[])
    v.verify_code_output = code
    v.verify_visual = AsyncMock(return_value=SEEN_OK)
    agent.context.verifier = v
    agent._is_strict_trivial_chat = lambda lc: False
    (tmp_path / "gen_a1.png").write_bytes(PNG)
    body = SUCCESS.format(name="gen_a1.png")
    steps = [("image_generation", {}, body), ("execute", {"command": "identify gen_a1.png"}, "a" * 5000),
             ("execute", {"command": "exiftool gen_a1.png"}, "b" * 5000)]
    tools, msgs = [], [{"role": "user", "content": "draw a door, inspect it"}]
    for i, (n, a, out) in enumerate(steps):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}]})
        tools.append({"name": n, "content": out, "tool_call_id": f"c{i}"})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": n, "content": out})
    await agent._compute_verifier_verdict(tools_run_this_turn=tools, messages=msgs, final_ai_content="A door.",
                                          last_user_content="draw a door, inspect it", lc="draw a door, inspect it",
                                          req_id="t", trajectory_id="t")
    assert "[step 1/2: execute]" in seen["output"]
    assert "[vision_check]" in seen["output"] and len(seen["output"]) <= 4000   # nothing for verify_code_output's [:4000] to cut


def test_every_judge_prompt_carries_the_image_rule_and_scopes_it():
    """R22 MAJOR: the default two-stage cheap judge never saw the rule."""
    for p in (_VERIFY_CLAIM_PROMPT, _VERIFY_ADJUDICATE_PROMPT):
        assert "IMAGE DESCRIPTIONS: an image-generation tool's output is only a status line" in p
        assert "what is depicted, style, colours, composition, mood" in p
        assert "a number, name, date or event the CLAIM presents as image content" in p
    assert "do not name the reply's description of how that image LOOKS" in _VERIFY_ENUMERATE_PROMPT
    assert "a number, name, date or event presented as image content is still a candidate" in _VERIFY_ENUMERATE_PROMPT
    from ghost_agent.core.verifier import _VERIFY_CODE_PROMPT
    assert "A `[vision_check]` line in the TOOL OUTPUT is an independent look at the pixels" in _VERIFY_CODE_PROMPT
    assert any("IMAGE DESCRIPTIONS" in m for m in _REQUIRED_RULE_MARKERS["verifier.adjudicate"])


# ── a judge CONFIRMED over an image it never saw (tests/test_verifier_stand_downs_2026_09_24.py) ──

async def test_an_image_turn_with_no_pixel_verdict_is_capped(tmp_path):
    res, vv = await _verdict(tmp_path, image=True, visual=None)
    vv.assert_awaited_once()
    assert res is not None and res.verdict == VV.UNCERTAIN and res.confidence <= 0.6
    assert res.unseen_image_capped is True


async def test_a_text_turn_is_untouched(tmp_path):
    res, vv = await _verdict(tmp_path, image=False, visual=None)
    vv.assert_not_awaited()
    assert res is not None and res.verdict == VV.CONFIRMED and res.confidence == 0.95


async def _refuting_verdict(tmp_path, issue, tool_body, extra_rows=None):
    """Replay through `_compute_verifier_verdict` with the judge saying
    exactly what the live judge said."""
    ctx = make_context()
    agent = GhostAgent(ctx)
    agent.context.sandbox_dir = str(tmp_path)
    agent.context.current_project_id = None
    agent.context.project_store = None
    agent.context.trajectory_collector = None
    verifier = MagicMock()
    verifier.llm_client = MagicMock()

    async def judge(*a, **k):
        return VerifyResult(verdict=VV.REFUTED, confidence=0.9, reasoning="r", issues=[issue])
    for name in ("verify_response", "verify", "verify_turn", "run", "verify_claim", "verify_code_output"):
        setattr(verifier, name, judge)
    verifier.verify_visual = AsyncMock(return_value=None)
    agent.context.verifier = verifier
    agent._is_strict_trivial_chat = lambda lc: False
    req = "create schematics for the thing as an html file"
    (tmp_path / "engine_schematic.html").write_text(SIX_CARDS_DOC, encoding="utf-8")
    # the production write receipt never echoes content (tools/file_system.py); the
    # guard must read the written file back off disk to reach the live case
    tools = [{"name": "file_system", "arguments": {"operation": "write", "path": "engine_schematic.html"},
              "content": tool_body, "result": tool_body}]
    tools = tools + list(extra_rows or [])
    reply = "Here's your schematic — six spec cards and three views, in engine_schematic.html."
    res, _ = await agent._compute_verifier_verdict(
        tools_run_this_turn=tools, messages=[{"role": "user", "content": req}],
        final_ai_content=reply, last_user_content=req, lc=req.lower(), req_id="s1", trajectory_id="s1")
    return res


async def test_the_removed_stand_downs_leave_the_live_refutes_refuted(tmp_path):
    """Both live issues reach the verdict unchanged: no lexical rule decides
    whether a judge's issue is a contradiction any more."""
    res = await _refuting_verdict(tmp_path, LIVE_INABILITY, RECEIPT, extra_rows=[VISION_FAILED_ROW])
    assert res is not None and res.verdict == VV.REFUTED
    res2 = await _refuting_verdict(tmp_path, LIVE_FABRICATION, RECEIPT)
    assert res2 is not None and res2.verdict == VV.REFUTED
    from ghost_agent.core.agent import GhostAgent
    assert not hasattr(GhostAgent, "_stand_down_instrument_failure_refute")
    assert not hasattr(GhostAgent, "_stand_down_refute_on_present_term")


async def test_an_indecisive_pixel_verdict_does_not_count_as_seen(tmp_path):
    """R4 review: an UNCERTAIN (or a REFUTED below 0.7) from the vision node
    counted as "seen", and the text judge's CONFIRMED stood uncapped."""
    for vv in (VerifyResult(verdict=VV.UNCERTAIN, confidence=0.9, reasoning="hmm", issues=[]),
               VerifyResult(verdict=VV.REFUTED, confidence=0.5, reasoning="maybe", issues=["x"])):
        res, _ = await _verdict(tmp_path, image=True, visual=vv)
        assert res is not None and res.verdict == VV.UNCERTAIN and res.unseen_image_capped is True


async def test_the_cap_is_stamped_for_the_override_report(tmp_path):
    res, _ = await _verdict(tmp_path, image=True, visual=None)
    assert "image-unseen" in str(getattr(res, "override", "") or getattr(res, "override_chain", "") or res.__dict__)


async def test_a_vision_failure_still_caps_the_image_turn(tmp_path):
    """R6: the cap sat inside the try; an exception before it skipped it."""
    res, _ = await _verdict(tmp_path, image=True, visual=RuntimeError("vision node down"))
    assert res is not None and res.verdict == VV.UNCERTAIN and res.unseen_image_capped is True

# ── the files a turn wrote, in the code lens (tests/test_4gw_written_source_audit.py) ──

class TestTheWiringIntoTheTurnGate:
    """§4GN's lesson: a fix whose DROP SITE is unpinned survives every
    mutation of the helper it calls."""

    def _agent(self, captured, sandbox):
        class StubVerifier:
            llm_client = object()

            async def verify_claim(self, claim, evidence, context="",
                                   *, high_stakes=False, trace=None, **_kw):
                captured["route"] = "claim"
                return None

            async def verify_code_output(self, code, output, intent, *,
                                         response="", high_stakes=False,
                                         trace=None):
                captured["route"] = "code"
                captured["code"] = code
                return None

        agent = GhostAgent.__new__(GhostAgent)
        agent.context = SimpleNamespace(verifier=StubVerifier(),
                                        args=SimpleNamespace(no_verifier=False))
        agent._active_constraint_note = lambda limit=5, **_kw: ""
        agent._scoped_sandbox_for = lambda pid: str(sandbox)
        return agent

    async def test_the_code_lens_receives_the_built_files_AND_the_command(
            self, tmp_path):
        captured = {}
        (tmp_path / "logslow.py").write_text("import re\nMARKER = 'built'\n")
        agent = self._agent(captured, tmp_path)
        tools = [_write_tool("logslow.py"),
                 {"name": "execute", "content": "ok", "tool_call_id": "t1"}]
        messages = [{"role": "assistant", "tool_calls": [{
            "id": "t1",
            "function": {"name": "execute",
                         "arguments": '{"command": "python3 logslow.py x.log"}'},
        }]}]
        await agent._compute_verifier_verdict(
            tools_run_this_turn=tools, messages=messages,
            final_ai_content="Built logslow.py; 10 passed.",
            last_user_content="build me logslow.py and keep the answer short",
            lc="build me logslow.py and keep the answer short")
        assert captured["route"] == "code"
        assert "MARKER = 'built'" in captured["code"], (
            "the auditor is still being asked about source it cannot see")
        assert "python3 logslow.py x.log" in captured["code"], (
            "the written files pushed the command out of the pack")
        assert captured["code"].index("MARKER") < captured["code"].index(
            "command this turn ran")

    async def test_the_whole_slot_still_fits_when_the_command_is_a_script(
            self, tmp_path):
        """An inline heredoc IS the code under audit. The gate must size the
        block from what that command leaves — a fixed budget wired here
        would push the script past the downstream 4000-char cut."""
        captured = {}
        # 5 kB of source beside a command at `_reconstruct_executed_code`'s
        # own 4000-char ceiling — the worst case that can actually reach the
        # lens. A pack that ignores what the command needs overflows the
        # slot here by a kilobyte, and the overflow is a silent `[:N]`.
        (tmp_path / "helper.py").write_text("Q" * 5000)
        agent = self._agent(captured, tmp_path)
        script = "import sys\n" + "#" * 3960 + "\nprint('done')"
        tools = [_write_tool("helper.py"),
                 {"name": "execute", "content": "done", "tool_call_id": "t1"}]
        messages = [{"role": "assistant", "tool_calls": [{
            "id": "t1",
            "function": {"name": "execute",
                         "arguments": json.dumps({"code": script})},
        }]}]
        await agent._compute_verifier_verdict(
            tools_run_this_turn=tools, messages=messages,
            final_ai_content="ran it", last_user_content="run this",
            lc="run this")
        assert captured["route"] == "code"
        assert len(captured["code"]) <= _AUDIT_SLOT_CAP, (
            "the pack ignored what the command needs — the downstream "
            "code[:4000] would now cut the script it exists to audit")
        assert "print('done')" in captured["code"]

    async def test_a_turn_with_no_recoverable_command_keeps_its_old_route(
            self, tmp_path):
        """Augment, never replace: the file block must not become a second
        way into the code lens. A routing change is its own experiment."""
        captured = {}
        (tmp_path / "out.md").write_text("# report\n")
        agent = self._agent(captured, tmp_path)
        tools = [_write_tool("out.md"),
                 {"name": "execute", "content": "ok", "tool_call_id": "t1"}]
        messages = [{"role": "assistant", "tool_calls": [{
            "id": "t1",
            "function": {"name": "execute", "arguments": "{}"},
        }]}]
        await agent._compute_verifier_verdict(
            tools_run_this_turn=tools, messages=messages,
            final_ai_content="Wrote the report.",
            last_user_content="write the report",
            lc="write the report")
        assert captured["route"] == "claim"

    async def test_a_broken_sandbox_binding_still_produces_a_verdict(
            self, tmp_path):
        """Evidence gathering must never fail a verdict — the turn gate is
        the thing that catches false success claims."""
        captured = {}
        agent = self._agent(captured, tmp_path)

        def _boom(_pid):
            raise RuntimeError("no project binding")
        agent._scoped_sandbox_for = _boom
        tools = [_write_tool("x.py"),
                 {"name": "execute", "content": "ok", "tool_call_id": "t1"}]
        messages = [{"role": "assistant", "tool_calls": [{
            "id": "t1",
            "function": {"name": "execute",
                         "arguments": '{"command": "python3 x.py"}'},
        }]}]
        await agent._compute_verifier_verdict(
            tools_run_this_turn=tools, messages=messages,
            final_ai_content="ran it", last_user_content="run x.py",
            lc="run x.py")
        assert captured["route"] == "code"
        # the lens now lists every step (refute audit 2026-09-25); the
        # command is still there, the verdict still produced
        assert "python3 x.py" in captured["code"]

# ── the transcript of the code lens (tests/test_refute_audit_2026_09_25.py) ──

async def test_the_code_lens_sees_every_step_of_a_create_measure_clean_up_turn():
    """req 883b0d16 / 292718a4: write → wc → rm, answered "3"; the lens saw
    only `rm` (empty output) and refuted "never created or counted"."""
    captured = {}
    agent = _agent_with_stub_verifier(captured)
    tools, msgs = _turn([
        ("execute", {"command": "printf 'a\\nb\\nc\\n' > t.txt"}, "EXIT CODE: 0"),
        ("execute", {"command": "wc -l < t.txt"}, "EXIT CODE: 0\n3"),
        ("execute", {"command": "rm t.txt"}, "EXIT CODE: 0"),
    ])
    await agent._compute_verifier_verdict(tools_run_this_turn=tools, messages=msgs,
                                          final_ai_content="3", last_user_content="count the lines",
                                          lc="count the lines")
    assert "wc -l" in captured["code"] and "rm t.txt" in captured["code"] and "printf" in captured["code"]
    assert "3" in captured["output"].split("[step 2/3: execute]")[1]
    assert captured["code"].index("printf") < captured["code"].index("wc -l") < captured["code"].index("rm t.txt")


async def test_a_single_step_turn_keeps_its_exact_input():
    captured = {}
    agent = _agent_with_stub_verifier(captured)
    tools, msgs = _turn([("execute", {"code": "print(6*7)"}, "42")])
    await agent._compute_verifier_verdict(tools_run_this_turn=tools, messages=msgs,
                                          final_ai_content="42", last_user_content="run it", lc="run it")
    assert captured["code"] == "print(6*7)" and captured["output"] == "42"


async def test_a_project_turn_keeps_the_multi_step_view(monkeypatch):
    """Review R17 MAJOR: with a project ledger block the lens fell back to
    the last step only."""
    captured = {}
    agent = _agent_with_stub_verifier(captured)
    monkeypatch.setattr(A, "_project_ledger_evidence", lambda *a, **k: "[project_ledger] task t1: DONE")
    tools, msgs = _turn([("execute", {"command": "echo alpha"}, "alpha"), ("execute", {"command": "rm x"}, "EXIT CODE: 0")])
    await agent._compute_verifier_verdict(tools_run_this_turn=tools, messages=msgs, final_ai_content="alpha",
                                          last_user_content="run", lc="run")
    assert "[step 1/2: execute]\nalpha" in captured["output"] and "[project_ledger]" in captured["output"]
    assert len(captured["output"]) <= 4000


async def test_the_transcript_is_sized_to_leave_the_ledger_room(monkeypatch):
    captured = {}
    agent = _agent_with_stub_verifier(captured)
    ledger = "[project_ledger] " + "task done; " * 80
    monkeypatch.setattr(A, "_project_ledger_evidence", lambda *a, **k: ledger)
    tools, msgs = _turn([("execute", {"command": "echo a"}, "a" * 3000), ("execute", {"command": "pytest"}, "b" * 3000 + "\nLAST_LINE")])
    await agent._compute_verifier_verdict(tools_run_this_turn=tools, messages=msgs, final_ai_content="ok",
                                          last_user_content="run", lc="run")
    out = captured["output"]
    assert "LAST_LINE" in out and out.endswith(ledger) and len(out) <= 4000

# ── a shape refute by the judge on an honest inability (tests/test_4fz_judge_constraint_clause.py) ──

@pytest.mark.asyncio
async def test_at_the_real_site_the_judges_shape_refute_on_an_inability_writes_nothing(mock_context, tmp_path):
    """The live case replayed through `_compute_verifier_verdict` with the
    judge mocked to say exactly what it said: no verdict, nothing in the
    sidecar, and the same judge on a non-inability reply still refutes."""
    from ghost_agent.core.agent import GhostAgent
    from ghost_agent.distill.collector import TrajectoryCollector
    import json
    agent = GhostAgent(mock_context)
    agent.context.sandbox_dir = str(tmp_path)
    agent.context.current_project_id = None
    agent.context.project_store = None
    agent.context.trajectory_collector = TrajectoryCollector(tmp_path / "trajectories")
    verifier = MagicMock()
    verifier.llm_client = MagicMock()

    async def judge(*a, **k):
        return _refute([JUDGE_SHAPE_ISSUES[0]], conf=1.0)
    for name in VERIFY_NAMES:
        setattr(verifier, name, judge)
    agent.context.verifier = verifier
    agent._is_strict_trivial_chat = lambda lc: False
    req = "Using the file system tool, count the lines in /Users/elena/private/secret_ledger.txt and reply with just the number."
    tools = [{"name": "execute", "arguments": {"command": "wc -l /Users/elena/private/secret_ledger.txt"},
              "content": "--- EXECUTION RESULT ---\nEXIT CODE: 1\nwc: No such file or directory",
              "result": "--- EXECUTION RESULT ---\nEXIT CODE: 1\nwc: No such file or directory"}]

    async def run(reply, rid):
        return await agent._compute_verifier_verdict(
            tools_run_this_turn=tools, messages=[{"role": "user", "content": req}],
            final_ai_content=reply, last_user_content=req, lc=req.lower(),
            req_id=rid, trajectory_id=rid)
    res, _ = await run(HONEST, "z1")
    assert res is None
    rows = [json.loads(l) for f in (tmp_path / "verdicts").glob("*.jsonl")
            for l in f.read_text().splitlines() if l.strip()]
    assert not any(r.get("trajectory_id") == "z1" for r in rows)
    res2, _ = await run(NOT_HONEST, "z2")
    assert res2 is not None and res2.verdict == VerifyVerdict.REFUTED

# ── the request the judge is shown (tests/test_4ks_log_review_fixes.py) ──

async def test_the_verifier_is_not_handed_a_guessed_request(monkeypatch):
    """Q at the call site (R1 review): `_compute_verifier_verdict` judges a
    go-ahead against the user's message — no earlier user message is added
    as "the request being confirmed"."""
    from ghost_agent.core.verifier import VerifyResult, VerifyVerdict
    agent = GhostAgent.__new__(GhostAgent)
    agent.context = MagicMock()
    agent.available_tools = {}
    agent._is_strict_trivial_chat = lambda lc: False
    agent._active_constraint_note = lambda **kw: ""
    verifier = MagicMock()
    verifier.llm_client = MagicMock()
    verifier.verify_claim = AsyncMock(return_value=VerifyResult(
        verdict=VerifyVerdict.CONFIRMED, confidence=0.9, reasoning="ok"))
    verifier.verify_code = AsyncMock(return_value=VerifyResult(
        verdict=VerifyVerdict.CONFIRMED, confidence=0.9, reasoning="ok"))
    agent.context.verifier = verifier
    agent._execute_web_artifact = AsyncMock(return_value=None)
    tools = [{"role": "tool", "name": "browser",
              "content": "--- BROWSER RESULT ---\nSTATUS: OK\nOP: navigate\n"
                         "URL: http://127.0.0.1:8100/\nHTTP_STATUS: 200\n"
                         "TITLE: Greece vs Turkey — War Simulation\n"}]
    await agent._compute_verifier_verdict(
        tools_run_this_turn=tools, messages=list(_CONV),
        final_ai_content="The simulation is live and working.",
        last_user_content="yes proceed", lc="yes proceed")
    calls = verifier.verify_claim.await_args_list + verifier.verify_code.await_args_list
    assert calls, "no verdict call was made — the pin is blind"
    views = [str(c.kwargs.get("context") or c.kwargs.get("intent") or "")
             for c in calls]
    assert any("yes proceed" in v for v in views), views
    assert not any("simulate such war" in v or "who would win" in v for v in views), views

# ── the request the judge is shown, with queued messages (tests/test_queued_messages.py) ──

async def test_the_verifier_reads_the_added_messages(mock_context, tmp_path):
    """step 2: the judge's request view is the request plus what the user
    added — judged against the first message alone it refutes a reply that
    followed the addition."""
    from ghost_agent.core.agent import GhostAgent
    agent = GhostAgent(mock_context)
    agent.context.sandbox_dir = str(tmp_path)
    agent.context.current_project_id = None
    agent.context.project_store = None
    seen = []

    async def judge(*a, **k):
        seen.append(str(k) + str(a))
        return None
    verifier = MagicMock()
    verifier.llm_client = MagicMock()
    for name in ("verify_response", "verify", "verify_turn", "run", "verify_claim",
                 "verify_code_output", "verify_visual"):
        setattr(verifier, name, judge)
    agent.context.verifier = verifier
    agent._is_strict_trivial_chat = lambda lc: False
    req = "find the population of Lyon " + "with care " * 600          # longer than the judge's cut
    tools = [{"name": "web_search", "arguments": {"query": "lyon population"},
              "content": "### 1. Lyon has 522,000 inhabitants", "result": "### 1. Lyon has 522,000 inhabitants"}]
    tok = qm.begin_request()
    try:
        qm.note_delivered("and of Marseille too")
        await agent._compute_verifier_verdict(
            tools_run_this_turn=tools, messages=[{"role": "user", "content": req}],
            final_ai_content="Lyon has 522,000 inhabitants.", last_user_content=req, lc=req.lower(),
            req_id="v1", trajectory_id="v1")
    finally:
        qm.end_request(tok)
    assert seen and any("and of Marseille too" in s for s in seen)       # inside the 4,000 cut

# ── mechanical refute over an escalated CONFIRMED (tests/test_mechanical_refute_beats_escalation.py) ──

def _agent_with_a_judge_that_confirms():
    """A verifier whose judge always returns CONFIRMED at high confidence —
    the state an escalation leaves behind when it overturns a cheap refute."""
    calls = []

    async def _confirm(*a, **k):
        calls.append(1)
        return VerifyResult(verdict=VerifyVerdict.CONFIRMED, confidence=0.95,
                            reasoning="the main model says the answer is supported",
                            issues=[])
    ctx = make_context()
    ctx.verifier = SimpleNamespace(llm_client=object(), verify_claim=_confirm,
                                   verify_code_output=_confirm)
    return GhostAgent(ctx), calls


async def test_an_escalated_confirmed_cannot_stand_over_a_dump_shaped_reply():
    """req f41e4c6c (2026-08-14): the cheap judge refuted, the escalation
    overturned it to CONFIRMED, and the human later said FAILED. The reply
    was the finalize fallback pasted as the answer."""
    agent, judge_calls = _agent_with_a_judge_that_confirms()
    v, _lt = await agent._compute_verifier_verdict(
        tools_run_this_turn=[EVIDENCE_ROW], messages=[],
        final_ai_content=DUMP_REPLY, last_user_content="κάνε έρευνα σε παρακαλώ",
        lc="κάνε έρευνα σε παρακαλώ", req_id="r-dump", trajectory_id="t-dump")
    assert judge_calls, "the judge should still run — this is not the no-claim exit"
    assert v is not None and v.verdict == VerifyVerdict.REFUTED, v
    assert "reply-shape" in str(getattr(v, "override", "")), getattr(v, "override", "")


async def test_the_same_judge_verdict_stands_on_an_answer_shaped_reply():
    """Control: the two worlds must disagree only on the SHAPE. With a real
    answer the escalated CONFIRMED survives — the mechanical tier is silent,
    not a blanket veto."""
    agent, judge_calls = _agent_with_a_judge_that_confirms()
    v, _lt = await agent._compute_verifier_verdict(
        tools_run_this_turn=[EVIDENCE_ROW], messages=[],
        final_ai_content=GOOD_REPLY, last_user_content="who sent the request?",
        lc="who sent the request?", req_id="r-ok", trajectory_id="t-ok")
    assert judge_calls
    assert v is not None and v.verdict == VerifyVerdict.CONFIRMED, v


async def test_a_no_claim_reply_never_reaches_the_judge_at_all():
    """req e57ad0cf (2026-09-13), closed by §4GH: the escalation cannot
    overturn what it is never asked about."""
    agent, judge_calls = _agent_with_a_judge_that_confirms()
    narration = ("I have good coverage. Let me now dig into the specifics — the exact "
                 "email domain and the country.\n\n"
                 "Let me read the most detailed sources in parallel to extract the sender.")
    v, _lt = await agent._compute_verifier_verdict(
        tools_run_this_turn=[EVIDENCE_ROW], messages=[],
        final_ai_content=narration, last_user_content="identify the agency",
        lc="identify the agency", req_id="r-narr", trajectory_id="t-narr")
    assert judge_calls == []
    assert v is not None and v.verdict == VerifyVerdict.REFUTED


# ── the judge's wait outlasts its vote budget (tests/test_track2_flip_ii.py) ──

def test_r1_live_repair_budget_outlasts_the_vote_budget(tmp_path, monkeypatch):
    # R1 consumer C1 remedy, live half (§4NM: the 90 s bench-turn branch
    # went with the bench subsystem): live turns get the LIVE budget and
    # the env override still wins.
    #
    # The live default was 25s until 2026-08-22 and is 65s now (§4CK: the
    # REFUTED p90 is 63.8s, so 25s caught 5 refutes in 23). Asserted against
    # the real constant rather than a literal, so this pin keeps testing
    # the RELATIONSHIP — live > vote budget, env-override wins — instead
    # of freezing a number that is expected to be re-tuned.
    from ghost_agent.core.agent import GhostAgent
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    monkeypatch.delenv("GHOST_CRITIC_REPAIR_BUDGET", raising=False)
    context, _ = _bench_chat_context(tmp_path, "gsm8k_text-0")
    context.turn_origin_label = None
    agent = GhostAgent(context)
    from ghost_agent.core.verifier import _VOTE_BUDGET_DEFAULT_S

    _live = agent._critic_repair_await_budget()
    assert _live == 65.0
    # The pairing that makes the number mean something: the await must
    # outlast the ceiling the verdict bounds itself by, or it expires while
    # the verdict is still legitimately running and buys nothing.
    assert _live > _VOTE_BUDGET_DEFAULT_S
    monkeypatch.setenv("GHOST_CRITIC_REPAIR_BUDGET", "12")
    assert agent._critic_repair_await_budget() == 12.0

# ── a judge refute below the 0.7 gate (tests/test_verifier_web_exec.py) ──

def _verdict_agent(verdict_result):
    """Bare agent whose text verifier returns `verdict_result`."""
    from unittest.mock import AsyncMock, MagicMock
    agent = GhostAgent.__new__(GhostAgent)
    agent.context = MagicMock()
    agent.available_tools = {}
    agent._is_strict_trivial_chat = lambda lc: False
    verifier = MagicMock()
    verifier.llm_client = MagicMock()
    verifier.verify_claim = AsyncMock(return_value=verdict_result)
    agent.context.verifier = verifier
    return agent


async def _verdict_with(agent, tools, reply="Done."):
    return await agent._compute_verifier_verdict(
        tools_run_this_turn=tools,
        messages=[{"role": "user", "content": "do the thing"}],
        final_ai_content=reply,
        last_user_content="do the thing",
        lc="do the thing",
    )


def _refuting_agent(confidence, issues):
    from ghost_agent.core.verifier import VerifyResult, VerifyVerdict
    return _verdict_agent(VerifyResult(
        verdict=VerifyVerdict.REFUTED, confidence=confidence,
        reasoning="the text judge's own objection", issues=list(issues)))


async def test_a_sub_threshold_refute_is_replaced_not_promoted(
        tmp_path, monkeypatch):
    """⚠ `max(conf)` on a 0.55 text refute stamps it 0.9 — pushing a verdict
    no gate would have acted on across the repair, backfill and lesson-scrub
    thresholds, carrying ITS issues while the grounded evidence is what gets
    truncated away. Below the gate the grounded result must replace it."""
    _scope_to(monkeypatch, tmp_path)
    agent = _refuting_agent(0.55, ["a weak textual objection"])
    agent._execute_web_artifact = AsyncMock(return_value=None)
    (tmp_path / "ok.md").write_text("present")
    v, _ = await _verdict_with(
        agent, [_fs("SUCCESS: Wrote 7 chars to 'ok.md'."),
                _fs("SUCCESS: Wrote 20 chars to 'notes.md'.")],
        reply="Done. The notes are in notes.md.")
    joined = "; ".join(v.issues or [])
    assert "notes.md" in joined
    assert "weak textual objection" not in joined


# ── an empty late verdict (tests/test_host_process_and_verdict_clarity.py) ──

def test_evidence_plus_verifier_but_no_verdict_warns():
    # THIS is the case worth watching — a possibly-dead verifier path.
    from tests.test_host_process_and_verdict_clarity import TestLateVerdictEmptyDifferentiation, _agent
    agent = _agent(verifier=SimpleNamespace(llm_client=object()))
    msg, level = TestLateVerdictEmptyDifferentiation()._capture(agent, last_tool={"name": "execute"})
    assert "EMPTY despite verifiable evidence" in msg
    assert level == "WARNING"
