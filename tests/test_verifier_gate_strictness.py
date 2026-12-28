"""Regression: the verifier gate must use the STRICT trivial-chat
check, not the loose `is_trivial_greeting` flag.

Pre-fix the gate condition was:

    if verifier is not None
       and last_tool is not None
       and final_ai_content
       and not is_trivial_greeting:

`is_trivial_greeting` is the loose 5-word-conversational check used
to identify "this might be a greeting". The fast-path at the top of
`handle_chat` (around line 2164) AND-combines it with
`_is_strict_trivial_chat(lc)` precisely because the loose flag is
too broad: it fires on correction-shaped prompts like:

    "thanks but wrong answer"     # 4 words, conversational
    "no try harder"               # 3 words, conversational
    "ok do it again"              # 4 words, conversational
    "yeah keep going"             # 3 words, conversational

Those are exactly the highest-leverage cases to verify — the user
just told us we got it wrong. With the loose flag, the verifier
silently skipped them all once the strict-fast-path rejected them
and the full loop ran with tools.

Fix: at the verifier gate, use ``not self._is_strict_trivial_chat(lc)``
so only ACTUAL greetings ("hi", "thanks") skip verification.
"""
from unittest.mock import MagicMock

import pytest

from ghost_agent.core.agent import GhostAgent
from ghost_agent.core.verifier import VerifyVerdict


DUMP = "Process finished successfully.\n\n### Final Output:\n```text\nEXIT CODE: 0\n```"


@pytest.mark.parametrize("said, refuted", [("thanks but wrong", True), ("thanks", False)])
async def test_the_gate_checks_a_correction_and_not_a_greeting(tmp_path, said, refuted):
    """World where it fails: the gate asks the loose greeting flag, and the
    answer to "thanks but wrong" is never checked."""
    agent = GhostAgent.__new__(GhostAgent)
    agent.context = MagicMock()
    agent.context.args.no_verifier = False
    agent.available_tools = {}
    agent._scoped_sandbox_for = lambda pid: tmp_path
    v, _ = await agent._compute_verifier_verdict(
        tools_run_this_turn=[],
        messages=[{"role": "user", "content": said}], final_ai_content=DUMP,
        last_user_content=said, lc=said)
    assert (v is not None and v.verdict == VerifyVerdict.REFUTED) is refuted, v


# Behavioural test of the strict check itself: the prompts that
# previously slipped past must now be classified as NON-trivial.
@pytest.mark.parametrize("correction_prompt", [
    "thanks but wrong",
    "no try again",
    "ok do it again",
    "yeah keep going",
    "no try harder",
    "thanks but that's wrong",
    "ok but the answer is wrong",
])
def test_correction_prompts_are_not_strictly_trivial(correction_prompt):
    """Correction-shaped prompts must NOT be classified as trivial
    by the strict check, so the verifier gate doesn't skip them."""
    assert not GhostAgent._is_strict_trivial_chat(correction_prompt.lower()), (
        f"{correction_prompt!r} was classified as trivial — verifier "
        "would skip and miss a high-leverage correction."
    )


@pytest.mark.parametrize("real_greeting", [
    "hi",
    "hello",
    "thanks",
    "ok",
    "thank you",
    "good morning",
    "got it",
    "no worries",
    "sounds good",
])
def test_actual_greetings_are_strictly_trivial(real_greeting):
    """The strict check must still catch actual greetings — those
    SHOULD bypass verification (no tool output, no claim to verify)."""
    assert GhostAgent._is_strict_trivial_chat(real_greeting.lower()), (
        f"{real_greeting!r} should be classified as trivial, "
        "but the strict check rejected it."
    )
