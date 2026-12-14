"""2026-12-14 (operator-approved fixes 1 and 2): the system prompt lets the agent hold a conversation.

The live model closed chat turns with service offers ("Anything you want from me tonight?") and rarely asked a real
question. Two rules caused it: rule 3b ("no confirmations", §4UK) said "Ask a question ONLY when you cannot tell
WHAT they want", which read as a ban on every question, and rule 1 (conversation mode) capped greetings at one or
two sentences and asked for a "neutral, helpful" assistant. These tests pin the new wording of both rules and that
the task-side rules (rule 2, the §4UK no-approval rule) did not move.
"""
import re

from ghost_agent.core.prompts import SYSTEM_PROMPT, without_call_markup, without_think_tags


def _rule(prefix: str) -> str:
    rows = [ln for ln in SYSTEM_PROMPT.splitlines() if ln.startswith(prefix)]
    assert len(rows) == 1, f"expected exactly one line starting {prefix!r}, got {len(rows)}"
    return rows[0]


RULE1 = _rule("1. ADAPTIVE PERSONA (CONVERSATIONAL MODE):")
RULE2 = _rule("2. ADAPTIVE PERSONA (EXECUTION MODE):")
RULE3B = _rule("3b. NO CONFIRMATIONS:")


# ---------------------------------------------------------------- fix 2: conversation mode

def test_conversation_mode_asks_to_engage_with_what_was_shared():
    assert "ENGAGE with what they told you" in RULE1
    assert "ask a genuine follow-up question about them or the people and things they mentioned" in RULE1
    assert "offer your own opinion or a thought that gives them something to answer" in RULE1
    assert "telling you about their day" in RULE1


def test_conversation_mode_forbids_service_offers_and_send_offs_as_the_ending():
    assert "Do NOT end a chat reply with a service offer or a send-off" in RULE1
    for closer in ('"anything else?"', '"let me know if…"', '"anything you want from me?"', '"say the word"',
                   '"rest up"'):
        assert closer in RULE1, closer
    assert "end on the engagement itself" in RULE1


def test_conversation_mode_has_no_hard_sentence_cap_but_still_no_padding():
    assert "one or two sentences for greetings" not in SYSTEM_PROMPT
    assert "a short paragraph for ideas" not in SYSTEM_PROMPT
    assert "Keep replies concise" not in RULE1
    assert "Length follows the conversation" in RULE1
    assert "never pad" in RULE1
    assert "a greeting can be a line or two that still engages" in RULE1


def test_a_goodbye_or_plain_thanks_is_not_forced_into_a_question():
    assert 'A goodbye or a plain thanks gets a warm short reply that ends there, without "I\'m here if you need me".' in RULE1


def test_conversation_mode_hands_task_requests_to_execution_mode():
    assert "A task request, even inside a chat, is EXECUTION MODE." in RULE1


def test_the_old_neutral_assistant_persona_is_gone_from_conversation_mode():
    assert "neutral, friendly, and helpful" not in SYSTEM_PROMPT
    assert "Pleasantries are fine" not in SYSTEM_PROMPT
    assert "friendly, engaged conversation partner" in RULE1


# ---------------------------------------------------------------- fix 1: rule 3b

def test_rule_3b_still_forbids_every_approval_question():
    assert "the user does not want to be asked for permission" in RULE3B
    assert "do it in this turn" in RULE3B
    for ask in ('"shall I?"', '"say yes and I\'ll…"', '"do you want me to…"'):
        assert ask in RULE3B, ask
    assert "a clarifying question, never a request for approval" in RULE3B


def test_rule_3b_limits_questions_on_requests_only_not_in_conversation():
    assert "Ask a question ONLY when" not in SYSTEM_PROMPT
    assert "On a request, ask only when you cannot tell WHAT they want" in RULE3B
    assert "This rule is about permission, not curiosity" in RULE3B
    assert "in conversation, genuine questions about what they shared are welcome (rule 1)" in RULE3B


def test_no_other_prompt_line_bans_questions_outright():
    # a blanket "ask ONLY when" anywhere in the head would undo fix 1
    assert not re.search(r"\bask (a question )?ONLY when\b", SYSTEM_PROMPT)


# ---------------------------------------------------------------- unchanged neighbours

def test_execution_mode_is_unchanged():
    assert '"high-level executive assistant" persona' in RULE2
    assert "Be silent, efficient, concise, and strictly objective." in RULE2
    assert "Do not narrate your actions or provide conversational filler WHILE EXECUTING tools" in RULE2


def test_rule_order_is_kept():
    i1, i2, i3b = (SYSTEM_PROMPT.index(r) for r in (RULE1, RULE2, RULE3B))
    assert SYSTEM_PROMPT.index("### COGNITIVE ARCHITECTURE") < i1 < i2 < i3b


def test_model_rewordings_leave_both_rules_intact():
    # profiles without call markup / think tags reword the head; the two rules name neither
    for fn in (without_call_markup, without_think_tags):
        out = fn(SYSTEM_PROMPT)
        assert RULE1 in out and RULE3B in out
