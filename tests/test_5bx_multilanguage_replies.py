"""§5BX: `--multilanguage-replies off` = replies always in English (operator 12-31), by the prompt alone."""
import sys

import pytest

from ghost_agent.core.prompts import (LANGUAGE_RULE_ENGLISH, LANGUAGE_RULE_USERS, SYSTEM_PROMPT,
                                      reply_language_wording)
from ghost_agent.core.reply_language import multilanguage_replies, reply_language_mismatch
from tests.test_reply_language_rule_2026_09_21 import _system_text

VAR = "GHOST_MULTILANGUAGE_REPLIES"
GREEK_ASK = "Τι καιρό θα κάνει αύριο στη Θεσσαλονίκη το πρωί;"
ENGLISH_REPLY = "Tomorrow morning in Thessaloniki will be cloudy with light rain, around eleven degrees and little wind."


def _parse(monkeypatch, argv, env=None):
    import ghost_agent.main as gm
    monkeypatch.setenv(VAR, "on")           # restored afterwards: parse_args writes the variable
    if env is None:
        monkeypatch.delenv(VAR)
    else:
        monkeypatch.setenv(VAR, env)
    monkeypatch.setattr(sys, "argv", ["ghost", *argv])
    return gm.parse_args()


@pytest.mark.parametrize("argv, env, on", [
    ([], None, True),
    (["--multilanguage-replies", "off"], None, False),
    (["--multilanguage_replies", "off"], None, False),
    ([], "off", False),
    ([], "0", False),
    (["--multilanguage-replies", "on"], "off", True),       # the flag wins
])
def test_the_flag_and_its_variable(monkeypatch, argv, env, on):
    args = _parse(monkeypatch, argv, env)
    assert args.multilanguage_replies == ("on" if on else "off")
    assert multilanguage_replies() is on


def test_a_misspelled_value_is_refused(monkeypatch):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, ["--multilanguage-replies", "maybe"])


@pytest.mark.parametrize("value, there, gone", [
    ("off", LANGUAGE_RULE_ENGLISH, LANGUAGE_RULE_USERS),
    ("on", LANGUAGE_RULE_USERS, LANGUAGE_RULE_ENGLISH),
])
async def test_the_model_gets_the_rule_of_the_option(monkeypatch, value, there, gone):
    monkeypatch.setenv(VAR, value)
    system = await _system_text(monkeypatch, GREEK_ASK)
    assert there in system and gone not in system
    assert "NEVER translate a proper name" in system        # the search half of the rule stays


def test_the_warmed_head_and_the_request_carry_the_same_rule(monkeypatch):
    """A head warmed with the other wording would be prefilled for nothing."""
    from ghost_agent.core.agent import GhostAgent
    from tests.helpers import make_context
    monkeypatch.setenv(VAR, "off")
    agent = GhostAgent(make_context())
    base, warmed = agent._head_system_text("P")
    assert LANGUAGE_RULE_ENGLISH in warmed
    assert agent._select_system_prompt({}).replace("{{PROFILE}}", "P") == base


def test_on_leaves_the_prompt_as_it_is(monkeypatch):
    monkeypatch.setenv(VAR, "on")
    assert reply_language_wording(SYSTEM_PROMPT) == SYSTEM_PROMPT


def test_an_english_answer_to_a_greek_message_is_not_a_fault_when_off(monkeypatch):
    monkeypatch.setenv(VAR, "on")
    assert reply_language_mismatch(GREEK_ASK, ENGLISH_REPLY) == ("Greek", "English")
    monkeypatch.setenv(VAR, "off")
    assert reply_language_mismatch(GREEK_ASK, ENGLISH_REPLY) is None
