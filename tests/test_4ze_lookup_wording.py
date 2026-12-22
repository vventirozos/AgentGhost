"""§4ZE: which questions are looked up first (measured by replay; docs/reference/infrastructure/prompts.html#4ze)."""
from ghost_agent.core.prompts import SYSTEM_PROMPT as S


def _line(head):
    return next(x for x in S.splitlines() if x.startswith(head))


def test_specific_facts_are_searched_and_explanations_are_not():
    web = _line("- WEB FACTS:")
    assert "ALWAYS use `web_search` FIRST" in web and "a date, number, name, place, price, version" in web
    assert "supports or is limited to" in web                                   # (§4YI: product facts stay searched)
    assert "How or why something works in general" in web and "without a search" in web


def test_a_greeting_is_conversation_and_how_are_you_is_not():
    own = _line("- SELF SURFACE:")
    assert "YOU MUST call `introspect` BEFORE answering" in own and '"how are you"' in own
    assert 'A bare greeting ("hello")' in own


def test_the_arithmetic_line_names_what_goes_to_execute():
    rule = _line("3. LOGICAL AUTONOMY")
    assert "a power, compound interest, a weekday from a date" in rule and "`execute`" in rule
