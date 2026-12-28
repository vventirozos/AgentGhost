"""A generated image is checked by its pixels (2026-09-25, req slack-5e): one
look, whose verdict is the turn's; no text call judges an image turn."""
import json
from unittest.mock import AsyncMock, MagicMock

from ghost_agent.core import agent as A
from ghost_agent.core.agent import GhostAgent
from ghost_agent.core.verifier import VerifyResult, VerifyVerdict as VV
from tests.helpers import make_context
from tests.test_verifier_stand_downs_2026_09_24 import PNG, SUCCESS


async def _run(tmp_path, *, image=True, visual=None, extra_image=None, extra_tools=()):
    order, seen = [], {}
    agent = GhostAgent(make_context())
    agent.context.sandbox_dir = str(tmp_path)
    agent.context.current_project_id = None
    agent.context.project_store = None
    agent.context.trajectory_collector = None
    verifier = MagicMock()
    verifier.llm_client = MagicMock()

    async def look(**k):
        order.append("vision")
        if isinstance(visual, BaseException):
            raise visual
        return visual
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
