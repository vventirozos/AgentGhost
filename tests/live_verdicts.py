"""Verdicts fed to a test the way the LIVE code makes them (§5AV).

The LLM judge is off in production (§4OW), so `verify_claim` and
`verify_code_output` decide nothing: a test that feeds its verdict through
them exercises a path that does not run. What decides live:

* the request's own mechanical limits — ask with `CAP`, answer with more
  words than it allows (REFUTED, turn-state) or fewer (no verdict);
* a source the reply cites as read that no tool opened — `READ_ASK`,
  `UNREAD_REPLY` (REFUTED, reply-shape), search turns only;
* the pixels of an image made this turn — `drawn()` + `live_verifier(result)`,
  the only arm that can CONFIRM;
* the page that throws, the written file that is missing — see
  tests/test_verifier_web_exec.py.
"""
from unittest.mock import AsyncMock, MagicMock

from ghost_agent.core.agent import GhostAgent
from ghost_agent.core.verifier import VerifyResult, VerifyVerdict

#: The limit the request sets, and the issue the turn-state check writes for a reply over it.
CAP = "Answer in at most 6 words."
CAP_ISSUE = "the request allowed at most 6 word(s)"

#: The one refute of a channel member's research turn that is about CONTENT,
#: not shape (a shape refute queues no later correction, §4FY): the request
#: asks for a source that was read, the reply cites a page nothing opened.
READ_ASK = "Cite a source you actually read."
UNREAD_REPLY = "It launched in 2016 (https://example.org/launch)."
UNREAD_ISSUE = "no page was opened this turn"

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def live_verifier(visual=None):
    """An attached verifier: `visual` is what the pixel check returns (or
    raises). The two judge entries are there to be counted, never to decide."""
    v = MagicMock()
    v.llm_client = MagicMock()
    boom = AssertionError("the LLM judge was asked although it is off")
    v.verify_claim = AsyncMock(side_effect=boom)
    v.verify_code_output = AsyncMock(side_effect=boom)
    v.verify_visual = (AsyncMock(side_effect=visual) if isinstance(visual, BaseException)
                       else AsyncMock(return_value=visual))
    return v


def pixels(verdict=VerifyVerdict.CONFIRMED, confidence=0.95, issues=(), reasoning="the pixels show it"):
    return VerifyResult(verdict=verdict, confidence=confidence, reasoning=reasoning, issues=list(issues))


def drawn(sandbox, name="gen_a1.png"):
    """An image generated this turn: the file on disk, and the tool's row."""
    (sandbox / name).write_bytes(PNG)
    return {"role": "tool", "name": "image_generation",
            "content": "SUCCESS: Image generated and saved to sandbox.\n\n"
                       f"![generated image](/api/download/{name})\n"}


def record_verdicts(monkeypatch):
    """[(judged reply, verdict or None)] of every verdict computed from here
    on, by the real `_compute_verifier_verdict`."""
    seen = []
    real = GhostAgent._compute_verifier_verdict

    async def spy(self, **kw):
        out = await real(self, **kw)
        seen.append((kw.get("final_ai_content"), out[0]))
        return out
    monkeypatch.setattr(GhostAgent, "_compute_verifier_verdict", spy)
    return seen
