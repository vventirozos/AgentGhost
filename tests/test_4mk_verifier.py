"""§4MK (2026-10-08): the verifier — how much of a long reply the pixel check
reads. Each test names the world it FAILS in."""
from ghost_agent.core.verifier import pack_claim


def test_a_long_reply_is_judged_on_most_of_its_text():
    """Fails where a 5,861-char reply was CONFIRMED on its first 1,200 and
    last ~700 chars."""
    reply = "A" * 2000 + "MIDDLE-FACT" + "B" * 3000
    assert "MIDDLE-FACT" in pack_claim(reply)
    assert len(pack_claim("x" * 20000)) <= 6000


def test_a_long_replys_head_is_most_of_its_budget():
    """Battery 58: the head keeps 3,600 chars, not 1,200 — a fact at
    char 3,000 of a 9,000-char reply reaches the check."""
    reply = "A" * 3000 + "HEAD-FACT" + "B" * 6000
    assert "HEAD-FACT" in pack_claim(reply)

