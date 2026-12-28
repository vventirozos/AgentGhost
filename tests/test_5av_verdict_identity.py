"""§5AV: every check of an answer knows its request and its record, on every way out, and the order to write an answer
again keeps the check itself out of the new answer. Drives the real chat route with a scripted model."""
import sys

import pytest

from ghost_agent.core.agent import GhostAgent
from tests.test_5au_ending import shown, text
from tests.test_5av_effect import WRITE, env, report_env
from tests.test_5av_length_limits import ASK, LONG, SHORT


WROTE = (WRITE, text("I wrote tool.py. It was not run."), text("I wrote tool.py. It was not run."))


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("live, budget, request_, replies, last_turn", [
    ("1", "15", ASK, (text(LONG), text(SHORT)), False),          # before the answer goes out
    ("1", "0", ASK, (text(LONG),), False),                       # after it
    ("0", "15", "Write tool.py.", WROTE, False),                 # the reply waits for it
    ("1", "15", ASK, (text(SHORT),), True),                      # the reserved last turn, streamed word by word
    ("0", "15", ASK, (text(SHORT),), True),
    ("1", "0", ASK, (text(SHORT),), True),
])
async def test_every_check_knows_its_request_and_record(tmp_path, monkeypatch, stream, live, budget, request_, replies, last_turn):
    """World where it fails: a verdict is stored without the request or the record it belongs to."""
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", live)
    monkeypatch.setenv("GHOST_MECHANICAL_REPAIR_BUDGET", budget)
    seen, real = [], GhostAgent._compute_verifier_verdict

    def spy(self, *a, **k):
        seen.append((k.get("req_id"), k.get("trajectory_id"), sys._getframe(1).f_lineno))
        return real(self, *a, **k)
    monkeypatch.setattr(GhostAgent, "_compute_verifier_verdict", spy)
    E = report_env(tmp_path, *replies) if last_turn else env(tmp_path, list(replies))
    r = E.req(request_, stream=stream)
    await r.task
    assert seen and all(q and t for q, t, _ in seen)


@pytest.mark.parametrize("stream", [True, False])
async def test_the_order_to_write_again_keeps_the_check_out_of_the_answer(tmp_path, monkeypatch, stream):
    """World where it fails: the owner reads "you are right, the verifier says my answer was too long"."""
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    E = env(tmp_path, [text(LONG), text(SHORT)])
    r = E.req(ASK, stream=stream)
    await r.task
    assert shown(r)[0].strip() == SHORT
    order = str(E.llm.payloads[1]["messages"][-1]["content"])
    assert "standalone" in order.lower(), order
