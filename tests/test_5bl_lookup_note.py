"""§5BL: the note about the last web lookup, as the model reads it with the next questions."""
from __future__ import annotations

import pytest

from ghost_agent.core import step_memory as SM
from tests.test_5bl_sourcing import LOOK, NEWS, Talk, _empty, model, talk  # noqa: F401  (fixtures)
from tests.test_5bl_sourcing import call


async def test_the_next_questions_are_shown_query_and_address(talk):
    """Fails where "where did you get that?" finds only "web_search() → 548 characters", or only the very next question
    knows it."""
    from ghost_agent.core import model_profile as M
    look = LOOK if M.main().name == "muse-like" else ("<tool_call>\n<function=web_search>\n<parameter=query>\ntallow latest version\n"
                                                      "</parameter>\n</function>\n</tool_call>")
    await talk.say("Latest version of Tallow? Only the number.", look, "9.4.1")
    for ask in ("Where did you get that?", "Thanks.", "And the page again?"):
        await talk.say(ask, "From the release news.")
        assert '"tallow latest version"' in talk.prompt and NEWS in talk.prompt, ask
        assert talk.prompt.count("LAST WEB LOOKUP") == 1 and "fixes 14 bugs" not in talk.prompt
    await talk.say("Hello", "Hi.", sid="other")
    assert "LAST WEB LOOKUP" not in talk.prompt


async def test_a_member_has_no_record(model, monkeypatch, tmp_path):
    """Fails where what the owner looked up is shown to a channel member, or a member's search is kept."""
    talk = Talk(monkeypatch, tmp_path)
    SM.note_lookup("talk", "Asked: OWNER QUESTION")
    talk.role = "member"
    await talk.say("Hello", "Hi.", stream=False)
    assert "OWNER QUESTION" not in talk.prompt and "LAST WEB LOOKUP" not in talk.prompt
    await talk.say("Latest version of Tallow?", call("web_search", query="tallow latest version"), "It is 9.4.1.", stream=False)
    assert SM.recall_lookup("talk") == "Asked: OWNER QUESTION"




@pytest.mark.parametrize("wall", ["requester_is_member", "reply_is_public"])
async def test_a_reply_others_read_leaves_and_shows_no_record(model, monkeypatch, tmp_path, wall):
    """Fails where a search answered in a public channel replaces the owner's record, or the record is shown there."""
    import ghost_agent.core.agent as A
    talk = Talk(monkeypatch, tmp_path)
    SM.note_lookup("talk", "Asked: OWNER QUESTION")
    monkeypatch.setattr(A, wall, lambda *a, **k: True)
    from ghost_agent.core import model_profile as M
    look = LOOK if M.main().name == "muse-like" else ("<tool_call>\n<function=web_search>\n<parameter=query>\ntallow latest version\n"
                                                      "</parameter>\n</function>\n</tool_call>")
    await talk.say("Latest version of Tallow?", look, 'It is 9.4.1. [src: "fixes 14 bugs"]', stream=False)
    assert "OWNER QUESTION" not in talk.prompt and "9.4.1 fixes" in talk.prompt        # the search ran
    assert SM.recall_lookup("talk") == "Asked: OWNER QUESTION" and not SM._QUOTES
