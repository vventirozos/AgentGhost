"""§4UK (operator 2026-11-12: "i want all confirmations, everywhere to be removed. i don't wanna be asked for
anything. that's why everything is sandboxed"): knowledge_base forget and reset_all run in the call that asks.
Only the walls on WHO may act stay. Each test names the world it fails in.

§4YB (operator 2026-12-18: "i don't want the agent to ask any permission for anything"): what the user's own
request has READ is no wall any more — it sent him back to ask a second time."""
import asyncio
from unittest.mock import MagicMock

import pytest

from ghost_agent.tools import memory as M
from ghost_agent.utils.logging import request_id_context
from tests.test_forget_confirm_r8 import _family, _token, _wipe_store
from tests.test_memory_producers_rereview import _Vec, _edges


def _kb(pm, gm, vec=None, **kw):
    return asyncio.run(M.tool_knowledge_base(memory_system=vec or _Vec(), sandbox_dir=None, profile_memory=pm,
                                             graph_memory=gm, episodic_memory=None, **kw))


@pytest.fixture
def as_rid():
    toks = []

    def _set(rid):
        toks.append(request_id_context.set(rid))
    yield _set
    for t in reversed(toks):
        request_id_context.reset(t)


def test_forget_deletes_at_once_in_the_users_turn(tmp_path, as_rid):
    """Fails in the world where forget still returned a PREVIEW and waited for a yes."""
    as_rid("req-the-user")
    pm, gm = _family(tmp_path)
    out = _kb(pm, gm, action="forget", target="ektoras")
    assert "PREVIEW" not in str(out) and "done" in str(out)
    e = _edges(gm)
    assert ("ektoras", "WORKS_AT", "acme") not in e and ("user", "WORKS_AT", "orbitdata") in e


def test_kept_items_are_listed_and_removable_by_their_token(tmp_path, as_rid):
    """Fails in the world where a related item (an owner fact) went with the default list, or could not be
    removed afterwards."""
    as_rid("req-the-user")
    pm, gm = _family(tmp_path)
    out = _kb(pm, gm, action="forget", target="pista gp rr")
    assert "nothing was deleted" in str(out) and "1. graph user OWNS pista gp rr" in str(out)
    assert ("user", "OWNS", "pista gp rr") in _edges(gm)
    done = _kb(pm, gm, action="forget", confirm=_token(out), items="1")      # same turn: no wait
    assert "✅" in str(done) and ("user", "OWNS", "pista gp rr") not in _edges(gm)


def test_reset_all_wipes_at_once(as_rid):
    """Fails in the world where reset_all still answered with a preview and a token."""
    as_rid("req-the-user")
    vec, gm = _wipe_store(), MagicMock()
    out = _kb(None, gm, vec=vec, action="reset_all")
    assert "Wiped" in str(out) and vec.collection.delete.called and gm.wipe_all.called


@pytest.mark.parametrize("rid", ["job-1", "sched-2", "probe-3", "SYSTEM", ""])
def test_a_turn_that_is_not_the_user_deletes_nothing(tmp_path, as_rid, monkeypatch, rid):
    """Fails in the world where removing the confirmation also let a background, scheduled or probe turn
    forget or wipe the owner's memory."""
    as_rid(rid)
    pm, gm = _family(tmp_path)
    out = _kb(pm, gm, action="forget", target="ektoras")
    assert ("ektoras", "WORKS_AT", "acme") in _edges(gm), out
    vec, gm2 = _wipe_store(), MagicMock()
    out = _kb(None, gm2, vec=vec, action="reset_all")
    assert str(out).startswith("NOT executed") and not vec.collection.delete.called and not gm2.wipe_all.called


@pytest.fixture
def page_read(monkeypatch):
    """`page_read(rid, …)`: those requests have read a web page (the real table, cleared afterwards)."""
    import ghost_agent.utils.provenance as PV
    PV._reset_for_tests()

    def _read(*rids):
        for rid in rids:
            PV.note_untrusted_content("web page", req_id=rid)
            assert PV.untrusted_seen(rid) == ["web page"]
    yield _read
    PV._reset_for_tests()


def test_the_users_request_that_read_outside_content_still_deletes(tmp_path, as_rid, page_read):
    """§4YB. Fails in the world where the user's own forget or wipe is refused because his request read a page
    first ("a deletion runs only in a request that did not") and he has to ask again."""
    page_read("req-the-user")
    as_rid("req-the-user")
    pm, gm = _family(tmp_path)
    out = _kb(pm, gm, action="forget", target="ektoras")
    assert "outside content" not in str(out) and "PREVIEW" not in str(out) and "done" in str(out)
    e = _edges(gm)
    assert ("ektoras", "WORKS_AT", "acme") not in e and ("user", "WORKS_AT", "orbitdata") in e
    vec, gm2 = _wipe_store(), MagicMock()
    out = _kb(None, gm2, vec=vec, action="reset_all")
    assert "outside content" not in str(out) and "Wiped" in str(out)
    assert vec.collection.delete.called and gm2.wipe_all.called


@pytest.mark.parametrize("rid", ["job-1", "sched-2", "probe-3", "bench-4"])
def test_a_turn_that_is_not_the_user_and_read_outside_content_deletes_nothing(tmp_path, as_rid, page_read, rid):
    """§4YB. Fails in the world where lifting the outside-content wall let a background, scheduled or test turn
    that read a page forget or wipe the owner's memory."""
    page_read(rid)
    as_rid(rid)
    pm, gm = _family(tmp_path)
    out = _kb(pm, gm, action="forget", target="ektoras")
    assert ("ektoras", "WORKS_AT", "acme") in _edges(gm), out
    vec, gm2 = _wipe_store(), MagicMock()
    out = _kb(None, gm2, vec=vec, action="reset_all")
    assert str(out).startswith("NOT executed") and not vec.collection.delete.called and not gm2.wipe_all.called


def test_the_kept_token_after_a_deletion_removes_only_its_own_list(tmp_path, as_rid):
    """Review CRIT: the kept-items token printed after a deletion was the spent one, and the fallback then picked
    ANOTHER forget's kept list — "items='1'" deleted the owner's "user OWNS pista gp rr". Fails in that world."""
    from ghost_agent.utils.logging import conversation_key_context
    ct = conversation_key_context.set("conv-A")
    try:
        pm, gm = _family(tmp_path)
        gm.add_triplets([{"subject": "orbitdata", "predicate": "LOCATED_IN", "object": "athens"}])
        as_rid("req-one")
        _kb(pm, gm, action="forget", target="pista gp rr")                  # leaves a kept list in conv-A
        as_rid("req-two")
        out = str(_kb(pm, gm, action="forget", target="orbitdata"))
        assert "done" in out and "KEPT" in out
        kept_head = out.split("KEPT", 1)[1]
        first = next(l for l in kept_head.splitlines() if l.startswith("1. "))[3:]
        done = str(_kb(pm, gm, action="forget", confirm=_token(kept_head), items="1"))
        assert "✅" in done and first.split(" ", 1)[1] in done
        assert ("user", "OWNS", "pista gp rr") in _edges(gm)                 # the other list is untouched
        spent = str(_kb(pm, gm, action="forget", confirm=_token(kept_head), items="1"))
        assert "✅" not in spent and ("user", "OWNS", "pista gp rr") in _edges(gm)
    finally:
        conversation_key_context.reset(ct)


def test_items_list_only_lists_and_its_token_deletes_the_pick(tmp_path, as_rid):
    """Fails in the world where the only forget deleted the whole default list (a document's file with its
    stored copy) and the "forget the stored copy first" advice could not be followed."""
    as_rid("req-the-user")
    pm, gm = _family(tmp_path)
    out = str(_kb(pm, gm, action="forget", target="ektoras", items="list"))
    assert out.startswith("LIST — nothing was deleted") and ("ektoras", "WORKS_AT", "acme") in _edges(gm)
    assert "No confirmation is needed" in out and "USER confirms" not in out
    done = str(_kb(pm, gm, action="forget", confirm=_token(out), items="all"))
    assert "✅" in done and ("ektoras", "WORKS_AT", "acme") not in _edges(gm)


def test_a_refused_forget_cannot_run_later_with_a_placeholder_token(tmp_path, as_rid, page_read):
    """Review r2 MAJOR: a refused forget stayed planned, and a later clean turn's confirm='yes' ran it. Fails in
    that world. (§4YB: the refusal then was "its request read a page"; that one is gone, so the refused forget
    here is a job wake's — which also read a page.)"""
    from ghost_agent.utils.logging import conversation_key_context
    ct = conversation_key_context.set("conv-B")
    try:
        pm, gm = _family(tmp_path)
        page_read("job-page")
        as_rid("job-page")
        refused = _kb(pm, gm, action="forget", target="ektoras")
        assert getattr(refused, "reason_code", None) == "forget_not_confirmed", refused
        assert "made outside a conversation with the user" in str(refused) and "withdrawn" in str(refused)
        assert ("ektoras", "WORKS_AT", "acme") in _edges(gm)
        as_rid("req-clean")
        for tok in ("yes", "all", "", "deadbeef"):
            out = str(_kb(pm, gm, action="forget", confirm=tok or None, target=None if tok else "x-none"))
            assert "✅" not in out, (tok, out)
        assert ("ektoras", "WORKS_AT", "acme") in _edges(gm)
    finally:
        conversation_key_context.reset(ct)


@pytest.mark.parametrize("runner", ["req-page", "req-clean"])
def test_a_list_the_user_made_after_reading_a_page_runs_from_its_token(tmp_path, as_rid, page_read, runner):
    """§4YB. Fails in the world where a list made in the user's own request is "tainted" by the page that request
    read, and its token is refused — in that request, or in his next one — until he runs the forget again."""
    page_read("req-page")
    pm, gm = _family(tmp_path)
    as_rid("req-page")
    listed = str(_kb(pm, gm, action="forget", target="ektoras", items="list"))
    assert listed.startswith("LIST") and ("ektoras", "WORKS_AT", "acme") in _edges(gm)
    as_rid(runner)
    out = str(_kb(pm, gm, action="forget", confirm=_token(listed), items="all"))
    assert "outside content" not in out and "✅" in out and ("ektoras", "WORKS_AT", "acme") not in _edges(gm)


def test_a_list_a_background_turn_made_after_reading_a_page_never_runs_even_from_the_users_request(
        tmp_path, as_rid, page_read):
    """Review r3 MAJOR, as it stands after §4YB: a list is still bound to WHO made it. items='list' in a job wake
    that read a page stores no token the user's later request can run. Fails in the world where it does."""
    page_read("job-page")
    pm, gm = _family(tmp_path)
    as_rid("job-page")
    listed = str(_kb(pm, gm, action="forget", target="ektoras", items="list"))
    assert listed.startswith("LIST")
    as_rid("req-clean")
    out = _kb(pm, gm, action="forget", confirm=_token(listed), items="all")
    assert getattr(out, "reason_code", None) == "forget_not_confirmed"
    assert "made outside a conversation with the user" in str(out) and "outside content" not in str(out)
    assert "✅" not in str(out) and ("ektoras", "WORKS_AT", "acme") in _edges(gm)


def test_a_wrong_number_keeps_the_list_and_shows_its_token(tmp_path, as_rid):
    """Review r3 m1: "the token still works" was said about a dropped, never-shown token. Fails in that world."""
    as_rid("req-the-user")
    pm, gm = _family(tmp_path)
    out = str(_kb(pm, gm, action="forget", target="ektoras", items="99"))
    assert "not on the list" in out and "The list (token " in out and ("ektoras", "WORKS_AT", "acme") in _edges(gm)
    tok = out.split("The list (token ", 1)[1].split(")", 1)[0]
    done = str(_kb(pm, gm, action="forget", confirm=tok, items="1"))
    assert "✅" in done


def test_a_token_refused_by_a_wall_is_withdrawn(tmp_path, as_rid, page_read):
    """Review r4: a confirm refused by a wall left the list live, and a clean later request ran it. Fails in that
    world. (§4YB: the wall then was "the request read a page"; the one left is who acts — a job wake that read a
    page presents the user's token.)"""
    pm, gm = _family(tmp_path)
    as_rid("req-one")
    listed = str(_kb(pm, gm, action="forget", target="ektoras", items="list"))
    page_read("job-wake")
    as_rid("job-wake")
    refused = _kb(pm, gm, action="forget", confirm=_token(listed), items="all")
    assert getattr(refused, "reason_code", None) == "forget_not_confirmed" and "withdrawn" in str(refused)
    assert "only the user's own conversation can delete memory" in str(refused)
    as_rid("req-two")
    out = str(_kb(pm, gm, action="forget", confirm=_token(listed), items="all"))
    assert "✅" not in out and ("ektoras", "WORKS_AT", "acme") in _edges(gm)


def test_a_page_read_after_the_list_does_not_withdraw_the_users_token(tmp_path, as_rid, page_read):
    """§4YB. Fails in the world where a page read between the list and its token ("the page is read after the
    list") refuses the user's own confirm and withdraws the list."""
    pm, gm = _family(tmp_path)
    as_rid("req-one")
    listed = str(_kb(pm, gm, action="forget", target="ektoras", items="list"))
    page_read("req-one")
    out = str(_kb(pm, gm, action="forget", confirm=_token(listed), items="all"))
    assert "outside content" not in out and "withdrawn" not in out
    assert "✅" in out and ("ektoras", "WORKS_AT", "acme") not in _edges(gm)
