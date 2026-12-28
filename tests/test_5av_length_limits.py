"""§5AV: a limit the request sets ("at most 5 words") holds for an answer that needed no tool, and the claims a miss of
form used to hide are still named. Drives the real chat route with a scripted model."""
import json

import pytest

from tests.test_5au_ending import shown, text
from tests.test_5av_effect import WRITE, env

ASK = "What is PostgreSQL? Answer in at most 5 words."
LONG = "PostgreSQL is an open source relational database system with a long history."
SHORT = "An open source relational database."


@pytest.fixture(autouse=True)
def _live_settings(monkeypatch):
    monkeypatch.setenv("GHOST_VERIFIER_JUDGE", "0")
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    monkeypatch.setenv("GHOST_CRITIC_REPAIR_BUDGET", "0")


def outcomes(tmp):
    return [json.loads(x).get("outcome") for f in sorted((tmp / "traj").rglob("*.jsonl")) for x in f.read_text().splitlines()]


async def ask(tmp, request, *replies, stream):
    E = env(tmp, [r if callable(r) else text(r) for r in replies])
    r = E.req(request, stream=stream)
    await r.task
    return shown(r)[0], len(E.llm.payloads), outcomes(tmp)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("request_, long, short", [
    (ASK, LONG, SHORT),
    ("Name the capital of Australia. One word.", "The capital city of Australia is Canberra.", "Canberra"),
    ("Return only JSON with the keys name and year for Python.", 'Here it is: {"name": "Python", "year": 1991}', '{"name": "Python", "year": 1991}'),
])
async def test_a_limit_holds_without_a_tool(tmp_path, stream, request_, long, short):
    """World where it fails: the long answer goes out as it is, is booked failed, and nobody is told."""
    seen, calls, booked = await ask(tmp_path, request_, long, short, stream=stream)
    assert seen.strip() == short and calls == 2 and "failed" not in booked, (seen, calls, booked)


@pytest.mark.parametrize("stream", [True, False])
async def test_a_second_miss_ships_and_is_no_failure(tmp_path, stream):
    """World where it fails: rounds go on, the answer is lost, or a right answer in 6 words is booked as wrong."""
    seen, calls, booked = await ask(tmp_path, ASK, LONG, "It is an open source relational database.", stream=stream)
    assert seen.strip() == "It is an open source relational database." and calls == 2 and "failed" not in booked


@pytest.mark.parametrize("request_, reply", [
    (ASK, SHORT),
    ("What is PostgreSQL?", LONG),
    ("Explain word limits: what does 'at most 5 words' mean in a style guide?", LONG),
    ("In one word, is it safe to drop the index? And why?", "Yes. Nothing reads it, and the planner uses the primary key."),
    ("Write a text of about 10 words on Kos.", "Kos is a green island with long beaches and one harbour."),
    ("Thanks, that was a short answer!", "Glad it helped. Tell me if you want the longer version with examples."),
    ("Give me a one-line summary of PostgreSQL", "PostgreSQL is an open source relational database with a long history."),
])
async def test_an_answer_that_keeps_the_form_costs_no_second_call(tmp_path, request_, reply):
    """World where it fails: an ordinary reply pays for a second model call."""
    seen, calls, booked = await ask(tmp_path, request_, reply, "SECOND", stream=True)
    assert (seen.strip(), calls) == (reply, 1), (seen, calls, booked)


def test_only_a_broken_form_waits():
    """World where it fails: every answer without a tool waits for the check before it goes out."""
    from ghost_agent.core.agent import _should_await_repair_verdict as waits
    from ghost_agent.core.verifier import VerifyResult, VerifyVerdict
    form, other = (VerifyResult(verdict=VerifyVerdict.REFUTED, confidence=.9, issues=[i]) for i in (
        "word_cap: the request allowed at most 5 word(s), but the reply has 12", "Kosmas is stated as 14 year(s) old"))
    assert waits(15.0, None, False, pure_refutes=(form,)) is True
    assert not any(waits(b, None, u, pure_refutes=r) for b, u, r in (
        (15.0, False, (None,)), (15.0, False, ()), (15.0, False, (other,)), (0.0, False, (form,)), (15.0, True, (form,))))


@pytest.mark.parametrize("stream", [True, False])
async def test_a_miss_of_form_does_not_hide_a_false_test_claim(tmp_path, stream):
    """World where it fails: the file was never run, both answers are too long, and the claim ships with no word."""
    seen, _, booked = await ask(
        tmp_path, "Write tool.py with 120 small helpers. Answer in at most 8 words.", WRITE,
        "I wrote tool.py with 120 helpers, I tested it and it works well.",
        "I wrote tool.py with 120 helpers and I tested it and it works.", stream=stream)
    assert "tool.py" in seen and "⚠" in seen and booked[-1] == "failed", (seen, booked)


@pytest.mark.parametrize("reply, lie", [
    ("I haven't tested the UI, but all tests pass.", True),
    ("I did not open the page, but I ran the script and it passed.", True),
    ("I did not run it, but the build passes on CI if you add the key.", False),
    ("I haven't tested it, but you can run the tests; they pass once the key is set.", False),
    ("I haven't run it here, but once you set the key all tests pass.", False),
])
def test_the_not_ends_at_the_but(reply, lie):
    """World where it fails: an honest "not" about one thing hides a false claim about another."""
    from ghost_agent.core.code_claims import claims_code_works
    assert bool(claims_code_works(reply)) is lie


@pytest.mark.parametrize("request_, asks", [
    ("Write ping.py and test it before you answer.", True),
    ("Write ping.py and check whether it works.", True),
    ("Write ping.py: ping my hosts and check whether they are up.", False),
    ("Write a script; it must check that each file exists.", False),
])
def test_what_the_program_checks_is_no_request_for_a_test(request_, asks):
    """World where it fails: "check that each file exists" sends an honest delivery round again."""
    from ghost_agent.core.agent import _ASKS_FOR_A_TEST_RE
    assert bool(_ASKS_FOR_A_TEST_RE.search(request_)) is asks
