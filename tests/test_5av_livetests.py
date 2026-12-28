"""§5AV: the live setting in the verdict tests, and four small faults found
beside the switched-off judge (learning report row, the correction judge's
answer shape, the pixel check's view of the reply, a confidence in words).
"""
import json
import logging

import pytest

from ghost_agent.core.agent import verifier_judge_enabled
from ghost_agent.core.learning_health import collect_learning_health, render_learning_health
from ghost_agent.core.verifier import Verifier, VerifyVerdict as VV
from tests.live_verdicts import drawn
from tests.test_4vt_correction_judge import WRONG, _agent, _chat


def test_the_suite_runs_with_the_live_setting():
    """World where it fails: conftest switches the LLM judge on again, and the
    verdict tests exercise a path production does not run."""
    assert verifier_judge_enabled() is False


# ── the learning report ──

def test_the_learning_report_has_no_row_for_the_switched_off_judge(tmp_path):
    """World where it fails: an old escalation ledger is shown as a current
    "false-positive watch" though nothing writes it any more."""
    md = tmp_path / "memory"
    md.mkdir()
    ledger = tmp_path / "verifier" / "escalations.jsonl"
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"route": "claim", "kind": "refute", "outcome": "overturned"}) + "\n")
    out = render_learning_health(md)
    assert "ESCALATION" not in out and "escalations" not in out
    assert "verifier_escalation" not in collect_learning_health(md)
    ledger.unlink()
    assert "ESCALATION" not in render_learning_health(md)


# ── the correction judge ──

class _LineModel:
    """Answers like a server: the text ends at the first stop string."""
    def __init__(self, text, *, critic=True):
        self.critic_clients = [{"url": "http://critic.invalid", "model": "judge"}] if critic else []
        self.text, self.payloads = text, []

    async def chat_completion(self, payload, **kw):
        self.payloads.append(payload)
        text = self.text
        for stop in payload.get("stop") or []:
            text = text.split(stop)[0]
        return _chat(text)


@pytest.mark.parametrize("critic", [True, False], ids=["critic pool", "main model"])
@pytest.mark.parametrize("answer", [
    '```json\n{"corrects": true}\n```',
    '{\n  "corrects": true\n}',
    '<think>\nHe gives another distance.\n</think>\n\n{"corrects": true}',
    '\n{"corrects": true}',
], ids=["fenced", "pretty", "thinking", "blank line first"])
async def test_a_ruling_on_several_lines_is_read_the_first_time(tmp_path, caplog, answer, critic):
    """World where it fails: the call ends the answer at its first line break,
    so a fence or a lone brace parses to nothing and the same model is asked
    again with the same limit."""
    client = _LineModel(answer, critic=critic)
    with caplog.at_level(logging.WARNING):
        assert await _agent(tmp_path, client)._adjudicate_correction(WRONG, WRONG[-1]["content"]) is True
    assert len(client.payloads) == 1
    assert "no ruling" not in caplog.text


@pytest.mark.parametrize("answer", ["", "I think so", '{"is_correct": true}'])
async def test_a_judge_that_gives_no_ruling_is_logged(tmp_path, caplog, answer):
    """World where it fails: a correction the judge never ruled on leaves no
    line, and a dead judge looks like an owner who never corrects."""
    with caplog.at_level(logging.WARNING):
        assert await _agent(tmp_path, _LineModel(answer))._adjudicate_correction(WRONG, WRONG[-1]["content"]) is None
    lines = [r for r in caplog.records if "no ruling" in r.getMessage()]
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING


async def test_a_judge_call_that_fails_is_logged(tmp_path, caplog):
    """World where it fails: a timeout or an error of the judge's call is
    swallowed at debug level."""
    agent = _agent(tmp_path, _LineModel(""))

    async def _broken(*a, **k):
        raise TimeoutError("judge call timed out")
    agent.context.verifier._call_llm = _broken
    with caplog.at_level(logging.WARNING):
        assert await agent._adjudicate_correction(WRONG, WRONG[-1]["content"]) is None
    assert [r.levelno for r in caplog.records if "no ruling (TimeoutError" in r.getMessage()] == [logging.WARNING]


async def test_an_ordinary_message_is_not_logged_as_a_missing_ruling(tmp_path, caplog):
    """World where it fails: every turn prints "no ruling" because the line
    does not wait for a message that reads like a correction."""
    client = _LineModel("")
    with caplog.at_level(logging.WARNING):
        assert await _agent(tmp_path, client)._adjudicate_correction(WRONG, "thanks, and by train?") is None
    assert client.payloads == [] and "no ruling" not in caplog.text


# ── the pixel check reads the whole reply ──

LONG = "HEAD-FACT. " + "The page keeps its layout on small screens. " * 60 + "The header is blue now."


def _seeing(monkeypatch, answer):
    v, prompts = Verifier(object()), []

    async def _look(prompt, images, **k):
        prompts.append(prompt)
        return answer
    monkeypatch.setattr(v, "_call_llm_vision", _look)
    return v, prompts


@pytest.mark.parametrize("extra", [
    {}, {"before_image": "before.png"}, {"before_image": "ref.png", "likeness_subjects": "Elena"},
], ids=["after only", "before and after", "likeness"])
async def test_the_pixel_check_reads_the_end_of_a_long_reply(monkeypatch, extra):
    """World where it fails: the claim is cut at 1,500 characters, mid-word,
    and the sentence the pixels should confirm is never compared."""
    v, prompts = _seeing(monkeypatch, {"verdict": "CONFIRMED", "confidence": 0.9})
    assert len(LONG) > 2400
    await v.verify_visual(symptom="make the header blue", claim=LONG, after_image="after.png", **extra)
    assert len(prompts) == 1 and LONG in prompts[0]


async def test_a_very_long_reply_keeps_both_ends_and_says_what_was_left_out(monkeypatch):
    """World where it fails: the whole of a 60,000-character reply is sent, or
    its end is dropped with no mark."""
    v, prompts = _seeing(monkeypatch, {"verdict": "CONFIRMED", "confidence": 0.9})
    await v.verify_visual(symptom="x", after_image="after.png",
                          claim="HEAD-FACT. " + "Filler sentence here. " * 3000 + "The header is blue now.")
    assert "HEAD-FACT." in prompts[0] and "The header is blue now." in prompts[0]
    assert "omitted" in prompts[0] and len(prompts[0]) < 12000


async def test_the_check_against_the_pictures_own_look_reads_the_end_too():
    """World where it fails: the text comparison (the image tool already looked
    at these bytes) still reads only the first 1,500 characters."""
    client = _LineModel('{"verdict": "REFUTED", "confidence": 0.9, "issues": ["the header is red"]}')
    res = await Verifier(client)._verify_against_look(symptom="make the header blue", claim=LONG,
                                                      look="A page with a red header.")
    assert res.verdict == VV.REFUTED
    assert LONG in client.payloads[0]["messages"][0]["content"]


# ── a confidence written as text ──

@pytest.mark.parametrize("written,read", [
    ("90%", 0.9), (" 85 % ", 0.85), ("high", 0.9), ("High", 0.9), ("medium", 0.5), ("low", 0.2), ("5%", 0.05),
    ("0.8", 0.8), (0.8, 0.8), (95, 1.0), ("very sure", 0.5), ("%", 0.5), ("nan%", 0.5), (None, 0.5),
])
async def test_a_confidence_in_words_is_read(monkeypatch, written, read):
    """World where it fails: "90%" and "high" become 0.5, below the 0.7 bar,
    and a REFUTED picture is ignored."""
    v, _ = _seeing(monkeypatch, {"verdict": "REFUTED", "confidence": written, "issues": ["no door"]})
    res = await v.verify_visual(symptom="a house with a door", claim="A house with a door.", after_image="after.png")
    assert res.verdict == VV.REFUTED and res.confidence == pytest.approx(read)


async def test_a_refute_at_90_percent_reaches_the_turn(tmp_path, monkeypatch):
    """World where it fails: the same, seen from the turn: no verdict at all."""
    from ghost_agent.core.agent import GhostAgent
    from tests.helpers import make_context
    v, prompts = _seeing(monkeypatch, {"verdict": "REFUTED", "confidence": "90%", "issues": ["no door"]})
    ctx = make_context()
    ctx.verifier = v
    agent = GhostAgent(ctx)
    agent._scoped_sandbox_for = lambda *a, **k: tmp_path
    res, _ = await agent._compute_verifier_verdict(
        tools_run_this_turn=[drawn(tmp_path)], messages=[],
        final_ai_content="Here is the house with its door.", last_user_content="draw a house with a door",
        lc="draw a house with a door", req_id="r1", trajectory_id="t1")
    assert prompts and res is not None and res.verdict == VV.REFUTED and res.issues == ["no door"]
