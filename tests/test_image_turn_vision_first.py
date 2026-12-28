"""A generated image is judged by its pixels FIRST (2026-09-25, req slack-5e).

Live: the cheap text judge refuted "Dendias popping his head around a door"
because the image tool's output — a status line — "does not confirm the
action"; the strong model overturned it (a WARNING and a main-model call on
every image turn), and the vision check then CONFIRMED at 100%. A wrong refute
the escalation upheld was never lifted by that visual CONFIRMED. Now the vision
verdict runs before the text judge and joins its evidence as an independent
check; the visual arm reuses it instead of looking twice.
"""
import json
from unittest.mock import AsyncMock, MagicMock

from ghost_agent.core import agent as A
from ghost_agent.core.agent import GhostAgent
from ghost_agent.core.verifier import VerifyResult, VerifyVerdict as VV
from tests.helpers import make_context
from tests.test_verifier_stand_downs_2026_09_24 import PNG, SUCCESS


async def _run(tmp_path, *, image=True, visual=None, text=None, extra_image=None, extra_tools=()):
    order, seen = [], {}
    agent = GhostAgent(make_context())
    agent.context.sandbox_dir = str(tmp_path)
    agent.context.current_project_id = None
    agent.context.project_store = None
    agent.context.trajectory_collector = None
    verifier = MagicMock()
    verifier.llm_client = MagicMock()
    text = text or VerifyResult(verdict=VV.CONFIRMED, confidence=0.95, reasoning="fine", issues=[])

    async def judge(claim, evidence, context="", **k):
        order.append("text")
        seen["evidence"] = evidence
        return text

    async def look(**k):
        order.append("vision")
        if isinstance(visual, BaseException):
            raise visual
        return visual
    verifier.verify_claim = judge
    verifier.verify_visual = AsyncMock(side_effect=look)
    agent.context.verifier = verifier
    agent._is_strict_trivial_chat = lambda lc: False
    if image:
        (tmp_path / "gen_a1.png").write_bytes(PNG)
        body = SUCCESS.format(name="gen_a1.png")
        name, args, req = "image_generation", {"prompt": "a man peeking round a door"}, "make an image of a man peeking round a door"
        reply = "![generated image](/api/download/gen_a1.png)\n\nHere he is, peeking round the door."
    else:
        body, name, args = "### 1. Lighthouse\nBuilt 1873.\n", "web_search", {"query": "lighthouse"}
        req, reply = "when was the lighthouse built", "It was built in 1873."
    tools = [{"name": name, "content": body, "tool_call_id": "c0"}]
    if extra_image:
        tools.insert(0, {"name": "image_generation", "content": SUCCESS.format(name=extra_image), "tool_call_id": "c9"})
    tools = list(extra_tools) + tools
    messages = [{"role": "user", "content": req},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c0", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                {"role": "tool", "tool_call_id": "c0", "name": name, "content": body}]
    res, _ = await agent._compute_verifier_verdict(
        tools_run_this_turn=tools, messages=messages, final_ai_content=reply,
        last_user_content=req, lc=req.lower(), req_id="t1", trajectory_id="t1")
    return res, order, seen, verifier.verify_visual


SEEN_OK = VerifyResult(verdict=VV.CONFIRMED, confidence=1.0, reasoning="a man peeks round a half-open door", issues=[])


def test_a_confident_uncertain_is_not_a_vision_verdict():
    assert A._vision_evidence_block(VerifyResult(verdict=VV.UNCERTAIN, confidence=0.9, reasoning="r", issues=[]), "x") == ""



def test_the_block_carries_no_reply_text_for_either_verdict():
    """Review R20 CRIT: vision's reasoning AND a refute's issues restate the
    reply; in the evidence they made its figures and names "supported"."""
    ok = VerifyResult(verdict=VV.CONFIRMED, confidence=0.95, reasoning="the sign reads OPEN 24/7 and 3 people stand there", issues=[])
    bad = VerifyResult(verdict=VV.REFUTED, confidence=0.9, reasoning="claims 330 m", issues=["the response claims 330 m, built 1889"])
    for vv in (ok, bad):
        blk = A._vision_evidence_block(vv, "g.png")
        assert blk and not any(t in blk for t in ("24/7", "3 people", "330", "1889"))


async def test_the_block_leaves_the_binders_audit_unmoved(tmp_path):
    from ghost_agent.core import claim_binding as CB
    reply = "The Eiffel Tower, built by Gustave Eiffel in 1889, is 330 metres tall."
    blk = A._vision_evidence_block(VerifyResult(verdict=VV.CONFIRMED, confidence=0.95,
                                                reasoning="Eiffel Tower 1889 330 metres Gustave Eiffel", issues=[]), "g.png")
    base = {a.text: a.status for a in CB.audit_numbers(reply, "[image_generation] SUCCESS", "")}
    withb = {a.text: a.status for a in CB.audit_numbers(reply, "[image_generation] SUCCESS\n" + blk, "")}
    assert base == withb


# ── review R22 (two fresh reviewers) ──

def test_the_block_names_the_image_and_carries_no_digits():
    """R22 MAJOR: "(90%)" supported a reply's "90%" in the number audit."""
    blk = A._vision_evidence_block(SEEN_OK, "/sbx/gen_a1.png")
    assert blk == ("[vision_check] (an independent look at the pixels of gen_a1.png; it covers ONLY what that image "
                   "shows, never the reply's other facts) clearly: the pixels MATCH the reply's description of this image")
    at = A._vision_evidence_block(VerifyResult(verdict=VV.CONFIRMED, confidence=0.70, reasoning="r", issues=[]), "g.png")
    assert at.endswith("probably: the pixels MATCH the reply's description of this image")
    assert not any(ch.isdigit() for ch in at.replace("g.png", ""))
    assert A._vision_evidence_block(VerifyResult(verdict=VV.CONFIRMED, confidence=0.69, reasoning="r", issues=[]), "x") == ""


def test_the_confidence_does_not_support_a_percentage_in_the_reply():
    from ghost_agent.core import claim_binding as CB
    reply = "About 90% of orange tabby cats are male."
    blk = A._vision_evidence_block(VerifyResult(verdict=VV.CONFIRMED, confidence=0.90, reasoning="r", issues=[]), "g.png")
    st = {a.text: a.status for a in CB.audit_numbers(reply, "[image_generation] SUCCESS\n" + blk, "")}
    assert st.get("90%") != "supported", st


# ── the live setting (§5AV): the LLM judge is off, the pixels alone decide ──
# The versions in which the look joins the judge's evidence are in
# tests/test_judge_only.py. "text" in `order` would mean the judge was asked.

async def test_the_look_is_taken_once_and_is_the_verdict(tmp_path):
    res, order, seen, vv = await _run(tmp_path, visual=SEEN_OK)
    assert order == ["vision"] and seen == {}
    vv.assert_awaited_once()                                      # reused by the visual arm, not repeated
    assert res is SEEN_OK and res.verdict == VV.CONFIRMED and res.override == "visual"


async def test_a_visual_refute_is_the_verdict(tmp_path):
    bad = VerifyResult(verdict=VV.REFUTED, confidence=0.9, reasoning="no door in the image", issues=["no door"])
    res, order, _seen, vv = await _run(tmp_path, visual=bad)
    assert res.verdict == VV.REFUTED and res.issues == ["no door"] and order == ["vision"]
    vv.assert_awaited_once()


async def test_an_undecided_look_is_no_verdict(tmp_path):
    weak = VerifyResult(verdict=VV.UNCERTAIN, confidence=0.5, reasoning="blurry", issues=[])
    res, _order, _seen, vv = await _run(tmp_path, visual=weak)
    assert res is None
    vv.assert_awaited_once()


async def test_a_failed_look_is_taken_once_and_is_no_verdict(tmp_path):
    res, _order, _seen, vv = await _run(tmp_path, visual=None)
    vv.assert_awaited_once()
    assert res is None


async def test_a_text_turn_is_not_looked_at(tmp_path):
    res, order, _seen, vv = await _run(tmp_path, image=False)
    vv.assert_not_awaited()
    assert order == [] and res is None


async def test_with_several_images_the_last_one_is_looked_at_once(tmp_path):
    (tmp_path / "gen_b2.png").write_bytes(PNG)
    res, order, _seen, vv = await _run(tmp_path, visual=SEEN_OK, extra_image="gen_b2.png")
    assert order == ["vision"] and res.verdict == VV.CONFIRMED
    assert str(vv.await_args.kwargs["after_image"]).endswith("gen_a1.png")


async def test_a_look_that_raises_is_retried_once(tmp_path):
    res, _order, _seen, vv = await _run(tmp_path, visual=RuntimeError("vision timeout"))
    assert vv.await_count == 2 and res is None


async def test_an_unresolvable_image_is_looked_at_once(tmp_path, monkeypatch):
    """The early look refuses another file's pixels under this image's name
    (review R21); only the visual arm looks, at its own fallback image."""
    monkeypatch.setattr(A, "_resolve_image_path", lambda name, sbx: None)
    monkeypatch.setattr(A, "_select_visual_evidence", lambda *a, **k: (None, str(tmp_path / "Gustave Eiffel 1889.png")))
    _res, order, _seen, vv = await _run(tmp_path, visual=SEEN_OK)
    assert order == ["vision"]
    vv.assert_awaited_once()
