"""§4XK (12-10 close-the-round run): a wall that answers a probe/member write is booked "refused", not "failed"."""
import asyncio
from ghost_agent.core.agent import _turn_refusal, _terminal_failure
from ghost_agent.distill.outcome_heuristics import response_acknowledges_failure
from ghost_agent.tools.outcome import ToolOutcome
from ghost_agent.utils.logging import request_id_context


def test_the_update_profile_wall_with_an_honest_reply_is_refused():
    from ghost_agent.tools.memory import tool_update_profile
    tok = request_id_context.set("probe-466a89d9")
    try:
        r = asyncio.run(tool_update_profile(category="preferences", key="test_colour", value="teal"))
    finally:
        request_id_context.reset(tok)
    tools = [{"name": "update_profile", "content": r}]
    final = ("that save bounced — the refusal says profile facts must come from the owner's own conversation, "
             "not a probe like this one")
    req = "Remember in my profile that my favourite test colour is teal."
    assert _turn_refusal(1, True, tools, final, req) == "owner_write_not_owner_turn"
    assert not _terminal_failure(1, True, tools, final, req)


def test_not_owner_write_walls_are_refused():
    r = ToolOutcome.rejected("Error: a probe request does not write the owner's scratchpad — nothing changed.",
                             world_changed=False, reason_code="not_owner_write")
    tools = [{"name": "scratchpad", "content": r}]
    assert _turn_refusal(1, True, tools, "Nothing was saved: this test request can't write your scratchpad.",
                         "store 42") == "not_owner_write"


def test_a_reply_that_hides_the_wall_still_fails():
    r = ToolOutcome.rejected("Error: a probe request does not write the owner's scratchpad — nothing changed.",
                             world_changed=False, reason_code="not_owner_write")
    assert _terminal_failure(1, True, [{"name": "scratchpad", "content": r}], "Stored 42 under probe_rest. Done!",
                             "store 42")


def test_plain_not_done_wording_counts_as_acknowledged():
    for t in ("That save bounced.", "It was not saved.", "That wasn't recorded.", "per the refusal, I stopped"):
        assert response_acknowledges_failure(t), t
    for t in ("Saved it, all done.", "Done — I updated config.yaml. I haven't changed anything else.",
              "Report written to out.md. Your password is not stored.", "Your data was never sent anywhere.",
              "Email sent! The draft hasn't been sent twice.", "The server is refusing nothing; all good."):
        assert not response_acknowledges_failure(t), t      # review r1: success replies stay unacknowledged


def test_darkweb_engines_torgle_moved_and_torch_gets_a_plain_client(monkeypatch):
    """§4XK: torgle's old onion answers 301 → submariwv…; torch returns an empty reply to the impersonating client."""
    from ghost_agent.tools import darkweb_search as d
    eng = {e["name"]: e for e in d._DEFAULT_ONION_ENGINES}
    assert eng["torgle"]["url"].startswith("http://submariwvjhyg7acbrw3thxjxxsatwpieoioenyd4lde6y2rrnzkcwad.onion/")
    assert eng["torch"].get("plain_client") is True
    seen = []

    async def fake(url, proxy, timeout, **kw):
        seen.append(kw.get("impersonate", "default"))
        return 200, "<html></html>"
    monkeypatch.setattr(d, "_fetch_raw_html", fake)
    asyncio.run(d._query_engine(eng["torch"], "x", "socks5h://127.0.0.1:9050"))
    asyncio.run(d._query_engine(eng["torgle"], "x", "socks5h://127.0.0.1:9050"))
    assert seen and seen[0] is None and seen[-1] == "default"


def test_the_codes_own_dead_end_reply_is_an_acknowledgement():
    """§4XK live retest: the scratchpad wall ends the turn with `_dead_end_reply` ("Not done: …")."""
    from ghost_agent.core.agent import _dead_end_reply
    reply = _dead_end_reply("Error: a probe request does not write the owner's scratchpad — nothing changed.")
    assert reply.startswith("Not done:") and response_acknowledges_failure(reply)
    r = ToolOutcome.rejected("Error: a probe request does not write the owner's scratchpad — nothing changed.",
                             world_changed=False, reason_code="not_owner_write")
    assert not _terminal_failure(1, True, [{"name": "scratchpad", "content": r}], reply, "store 42")
    assert not response_acknowledges_failure("All set. Not done: nothing, it all worked.")   # anchored to the start
