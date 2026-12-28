"""§4KX r8 (2026-10-03): forget is PREVIEW → CONFIRM, reset_all likewise (§4UK 11-12: both now run in
the call that asks — what stays pinned here is the sweep's list, the executor and the walls),
and the matching fixes from the re-review of the §4KX deploy. Each test names
the world it fails in."""
import asyncio
import json
import sqlite3
from unittest.mock import MagicMock

import pytest

from ghost_agent.memory.episodes import EpisodicMemory
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.profile import ProfileMemory, mentions
from ghost_agent.tools import memory as M
from ghost_agent.utils.logging import request_id_context
from tests.test_memory_producers_rereview import _Vec, _edges, _forget, _owner


def _kb(pm, gm, ep=None, sandbox=None, vec=None, **kw):
    """§4UK: the model-facing forget deletes at once (tests/test_4uj_no_confirmations_memory.py). These tests
    pin the sweep's LIST and the executor behind a token, so a forget with a target and no token runs the
    list step alone (`forget_preview`); everything else goes through the tool."""
    if kw.get("action") == "forget" and kw.get("target") and not kw.get("confirm"):
        return asyncio.run(M.forget_preview(M._norm_doc_name(kw["target"]), sandbox, vec or _Vec(), pm, gm,
                                            episodic_memory=ep))
    return asyncio.run(M.tool_knowledge_base(memory_system=vec or _Vec(), sandbox_dir=sandbox, profile_memory=pm,
                                             graph_memory=gm, episodic_memory=ep, **kw))


def _token(out) -> str:
    return str(out).split("confirm='")[1].split("'")[0]


def _as_request(rid):
    """Run the next calls as request ``rid`` (another turn)."""
    return request_id_context.set(rid)


@pytest.fixture(autouse=True)
def _turn_one():
    tok = request_id_context.set("req-preview")
    yield
    request_id_context.reset(tok)


def _family(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Vasilis")
    pm.update("root", "company", "Orbitdata")
    pm.update("relationships", "wife_name", "Elena")
    pm.update("relationships", "elena_birthday", "3 March")
    pm.update("relationships", "elena_description", "kind, loves the sea")
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "MARRIED_TO", "object": "elena"},
                     {"subject": "elena", "predicate": "HAS_BIRTHDAY", "object": "3 march"},
                     {"subject": "kosmas", "predicate": "IS_SON_OF", "object": "elena"},
                     {"subject": "user", "predicate": "WORKS_AT", "object": "orbitdata"},
                     {"subject": "ektoras", "predicate": "WORKS_AT", "object": "acme"},
                     {"subject": "user", "predicate": "OWNS", "object": "pista gp rr"},
                     {"subject": "project", "predicate": "USES", "object": "node.js"}])
    return pm, gm


# ── preview → confirm ────────────────────────────────────────────────────────
def test_the_preview_deletes_nothing_and_numbers_what_it_would(tmp_path):
    """Fails in the world where forget deleted in the call that asked."""
    pm, gm = _family(tmp_path)
    sb = tmp_path / "sb"
    sb.mkdir()
    (sb / "elena.txt").write_text("x")
    ep = EpisodicMemory(tmp_path)
    ep.record_episode("what did Elena say", context="", outcome="ok", lesson="")
    before_e, before_p = _edges(gm), pm.load()
    out = _kb(pm, gm, ep, sb, action="forget", target="Elena")
    assert str(out).startswith("LIST") and "1. " in out and "confirm='" in out
    assert _edges(gm) == before_e and pm.load() == before_p and (sb / "elena.txt").exists()
    assert ep.count_mentions("elena") == 1


def test_the_turn_that_listed_may_delete(tmp_path):
    """§4UK (operator 11-12: no confirmations): the token works in the turn that made the list."""
    pm, gm = _family(tmp_path)
    tok = _token(_kb(pm, gm, action="forget", target="ektoras"))
    out = _kb(pm, gm, action="forget", confirm=tok)
    assert "✅" in str(out) and ("ektoras", "WORKS_AT", "acme") not in _edges(gm)


def test_the_users_next_turn_deletes_exactly_the_default_items(tmp_path):
    pm, gm = _family(tmp_path)
    tok = _token(_kb(pm, gm, action="forget", target="ektoras"))
    t = _as_request("req-next")
    try:
        out = _kb(pm, gm, action="forget", confirm=tok, items="all")
    finally:
        request_id_context.reset(t)
    e = _edges(gm)
    assert ("ektoras", "WORKS_AT", "acme") not in e and "✅" in out
    assert ("user", "WORKS_AT", "orbitdata") in e and len(e) == 6


def test_a_listed_owner_fact_is_deleted_only_when_picked_by_number(tmp_path):
    """Fails in the world where some owner facts could be removed by NO tool
    (a sold car's `user OWNS`)."""
    pm, gm = _family(tmp_path)
    out = _kb(pm, gm, action="forget", target="pista gp rr")
    assert "(nothing by default)" in out and "1. graph user OWNS pista gp rr" in out
    tok = _token(out)
    t = _as_request("req-next")
    try:
        assert "NOT deleted" in str(_kb(pm, gm, action="forget", confirm=tok, items="all"))
        _kb(pm, gm, action="forget", confirm=tok, items="1")
    finally:
        request_id_context.reset(t)
    assert ("user", "OWNS", "pista gp rr") not in _edges(gm)


def test_a_token_works_once_and_an_unknown_one_is_refused(tmp_path):
    pm, gm = _family(tmp_path)
    tok = _token(_kb(pm, gm, action="forget", target="ektoras"))
    t = _as_request("req-next")
    try:
        _kb(pm, gm, action="forget", confirm=tok)
        again = _kb(pm, gm, action="forget", confirm=tok)
        bogus = _kb(pm, gm, action="forget", confirm="deadbeef")
    finally:
        request_id_context.reset(t)
    assert "unknown or expired" in str(again) and "unknown or expired" in str(bogus)


@pytest.mark.parametrize("rid", ["job-1234", "sched-9", "sub-abc"])
def test_an_autonomous_turn_cannot_confirm(tmp_path, rid):
    """Fails in the world where a background job said yes for the user."""
    pm, gm = _family(tmp_path)
    tok = _token(_kb(pm, gm, action="forget", target="ektoras"))
    t = _as_request(rid)
    try:
        out = _kb(pm, gm, action="forget", confirm=tok)
    finally:
        request_id_context.reset(t)
    assert "NOT deleted" in str(out) and ("ektoras", "WORKS_AT", "acme") in _edges(gm)


def test_the_file_executor_rechecks_the_path_at_delete_time(tmp_path):
    """Fails in the world where a file swapped for a link between preview and
    confirm was deleted THROUGH the link."""
    sb = tmp_path / "sb"
    sb.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me")
    (sb / "notes.txt").write_text("x")
    pm, gm = _family(tmp_path)
    tok = _token(_kb(pm, gm, sandbox=sb, action="forget", target="notes.txt"))
    (sb / "notes.txt").unlink()
    (sb / "notes.txt").symlink_to(outside)
    t = _as_request("req-next")
    try:
        out = _kb(pm, gm, sandbox=sb, action="forget", confirm=tok)
    finally:
        request_id_context.reset(t)
    assert "Refused" in out and outside.read_text() == "keep me"


def test_the_file_executor_honours_the_released_lock(tmp_path, monkeypatch):
    sb = tmp_path / "sb"
    sb.mkdir()
    (sb / "notes.txt").write_text("x")
    pm, gm = _family(tmp_path)
    tok = _token(_kb(pm, gm, sandbox=sb, action="forget", target="notes.txt"))
    import ghost_agent.tools.file_system as fs
    monkeypatch.setattr(fs, "_released_write_block", lambda *a, **k: "released")
    t = _as_request("req-next")
    try:
        out = _kb(pm, gm, sandbox=sb, action="forget", confirm=tok)
    finally:
        request_id_context.reset(t)
    assert "RELEASED" in out and (sb / "notes.txt").exists()


# ── reset_all ────────────────────────────────────────────────────────────────
def _wipe_store():
    vec = MagicMock()
    vec.collection.count.return_value = 3
    vec.collection.get.return_value = {"ids": ["a", "b", "c"], "metadatas": [{}, {}, {}]}
    vec.library_file = None
    return vec


def test_reset_all_wipes_in_the_call_that_asks(tmp_path):
    """§4UK: one call in the user's request wipes; no preview, no token."""
    vec, gm = _wipe_store(), MagicMock()
    done = _kb(None, gm, vec=vec, action="reset_all")
    assert "Wiped" in str(done) and vec.collection.delete.called and gm.wipe_all.called


# ── matching ─────────────────────────────────────────────────────────────────
def test_elenas_birthday_takes_only_the_birthday(tmp_path):
    """Fails in the world where "forget Elena's birthday" deleted the
    marriage, the son's edge and the wife-name field."""
    pm, gm = _family(tmp_path)
    _forget(tmp_path, "Elena's birthday", pm, gm)
    e, rel = _edges(gm), pm.load()["relationships"]
    assert ("elena", "HAS_BIRTHDAY", "3 march") not in e and "elena_birthday" not in rel
    assert ("user", "MARRIED_TO", "elena") in e and ("kosmas", "IS_SON_OF", "elena") in e
    assert rel["wife_name"] == "Elena" and "elena_description" in rel


def test_a_category_before_the_name_is_not_a_qualifier(tmp_path):
    assert M._qualifiers_of("my old car Tesla") == [] and M._qualifiers_of("the birthday of Elena") == ["birthday"]


def test_a_greek_name_is_found_in_every_store(tmp_path):
    """Fails in the world where Greek names were found in no store (ASCII
    split, SQLite's ASCII-only LIKE, no accent folding)."""
    pm = ProfileMemory(tmp_path)
    pm.update("relationships", "wife_name", "Έλενα")
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "MARRIED_TO", "object": "Έλενα"},
                     {"subject": "Έλενα", "predicate": "LIKES", "object": "sea"}])
    ep = EpisodicMemory(tmp_path)
    ep.record_episode("τι είπε η ΕΛΕΝΑ;", context="", outcome="ok", lesson="")
    out = _kb(pm, gm, ep, action="forget", target="ελενα")
    assert "wife_name" in out and "MARRIED_TO" in out and "LIKES" in out and "episode #" in out


@pytest.mark.parametrize("value,target,hit", [("Έλενα", "ελενα", True), ("Ελένη και Νίκος", "ελενη", True),
                                              ("language", "age", False), ("node.js 20", "node.js", True),
                                              ("my tesla model 3", "tesla model", True),
                                              ("teslamodel", "tesla model", False),
                                              ("tesla modelling", "tesla model", False),
                                              ("Ελενα", "Έλενα", True)])
def test_the_shared_mention_rule(value, target, hit):
    assert mentions(value, target) is hit


@pytest.mark.parametrize("target,edge", [("node.js", ("project", "USES", "node.js")),
                                         ("pista-gp rr", ("user", "OWNS", "pista gp rr"))])
def test_dotted_and_hyphenated_names_reach_the_graph(tmp_path, target, edge):
    """Fails in the world where "node.js" became one U+2024 token and
    "pista-gp" two words, so neither ever reached the graph."""
    pm, gm = _family(tmp_path)
    out = _kb(pm, gm, action="forget", target=target)
    assert "graph " + " ".join(edge) in out


def test_another_persons_durable_fact_is_theirs_not_yours(tmp_path):
    """Fails in the world where a public person's WORKS_AT could not be
    forgotten and was reported as a fact about the owner."""
    pm, gm = _family(tmp_path)
    out = _forget(tmp_path, "ektoras", pm, gm)
    assert ("ektoras", "WORKS_AT", "acme") not in _edges(gm) and "facts about you" not in out


def test_forgetting_a_family_person_takes_the_fields_named_after_them(tmp_path):
    """Fails in the world where `elena_description` outlived the graph."""
    pm, gm = _family(tmp_path)
    _forget(tmp_path, "Elena", pm, gm)
    rel = pm.load().get("relationships", {})
    assert "elena_description" not in rel and "elena_birthday" not in rel


def test_an_owner_field_and_its_graph_fact_agree(tmp_path):
    """Fails in the world where `forget Orbitdata` deleted root.company while
    the graph kept `user WORKS_AT orbitdata`."""
    pm, gm = _family(tmp_path)
    _forget(tmp_path, "Orbitdata", pm, gm)
    assert pm.load()["root"]["company"] == "Orbitdata" and ("user", "WORKS_AT", "orbitdata") in _edges(gm)


def test_the_episode_leg_searches_the_entity_not_the_phrase(tmp_path):
    """Fails in the world where "my wife Elena" searched episodes for the
    whole phrase while the graph leg searched "elena"."""
    pm, gm = _family(tmp_path)
    ep = EpisodicMemory(tmp_path)
    ep.record_episode("what did Elena say about the trip", context="", outcome="ok", lesson="")
    _forget(tmp_path, "my wife Elena", pm, gm, ep)
    assert ep.count_mentions("elena") == 0


def test_a_degraded_profile_says_it_was_not_searched(tmp_path):
    pm, gm = _family(tmp_path)
    pm._degraded = True
    pm.load = lambda: {}
    out = _forget(tmp_path, "ektoras", pm, gm)
    assert "could not be read" in out


# ── expansion guards, behind ALIAS edges ─────────────────────────────────────
@pytest.mark.parametrize("alias,extra", [
    ("ghost", []),                                                     # stoplisted hub
    ("bigdog", [{"subject": "bigdog", "predicate": f"R{i}", "object": f"n{i}"} for i in range(9)]),   # degree
    ("mortimers pal", []),                                             # contains the target
])
def test_the_expansion_never_follows_an_alias_into_a_hub(tmp_path, alias, extra):
    """Fails in the world where the hub stoplist, the degree cap or the
    substring guard of the alias expansion was gone."""
    pm = ProfileMemory(tmp_path)
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "mortimer", "predicate": "ALSO_KNOWN_AS", "object": alias},
                     {"subject": alias, "predicate": "RUNS_ON", "object": "mac studio"}] + extra)
    _forget(tmp_path, "mortimer", pm, gm)
    assert (alias, "RUNS_ON", "mac studio") in _edges(gm)


def test_a_true_alias_is_followed(tmp_path):
    pm = ProfileMemory(tmp_path)
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "mortimer", "predicate": "ALSO_KNOWN_AS", "object": "morty"},
                     {"subject": "morty", "predicate": "EATS", "object": "lettuce"}])
    _forget(tmp_path, "mortimer", pm, gm)
    assert ("morty", "EATS", "lettuce") not in _edges(gm)


# ── graph primitives ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("node,entity,hit", [("tesla model 3", "tesla", True), ("teslamotors", "tesla", False),
                                             ("athens, greece", "athens", False),
                                             ("postgresql services company", "postgresql", False),
                                             ("Έλενα", "ελενα", True), ("pista-gp rr", "pista gp rr", True)])
def test_a_node_is_the_entity_or_its_version(node, entity, hit):
    assert GraphMemory._node_is(node, entity) is hit


def test_forget_entity_archives_before_it_deletes(tmp_path):
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "ektoras", "predicate": "WORKS_AT", "object": "acme"}])
    gm.forget_entity("ektoras")
    rows = [json.loads(x) for x in open(tmp_path / "graph_pruned_archive.jsonl")]
    assert rows[-1]["reason"] == "forget_entity" and rows[-1]["subject"] == "ektoras"


def test_delete_edge_touches_only_the_row_it_names(tmp_path):
    """§5AS (G6) changed this pin. It said "an EXPIRED (history) row is never
    deleted by the executor" — true while the forget preview listed live rows
    only; the preview now lists the superseded rows that name the target, and
    a delete that skipped them left them on disk. What still holds: the
    executor deletes the one row it names and no other."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "OWNS", "object": "volvo"}])
    with sqlite3.connect(gm.db_path) as c:
        c.execute("INSERT INTO triplets (subject, predicate, object, valid_until) VALUES ('user','OWNS','bmw', 1)")
        c.execute("INSERT INTO triplets (subject, predicate, object, valid_until) VALUES ('user','OWNS','fiat', 1)")
    assert gm.delete_edge("user", "OWNS", "bmw") == 1
    with sqlite3.connect(gm.db_path) as c:
        assert sorted(c.execute("SELECT object FROM triplets").fetchall()) == [("fiat",), ("volvo",)]
    assert gm.delete_edge("user", "OWNS", "volvo") == 1 and gm.delete_edge("user", "OWNS", "volvo") == 0
    with sqlite3.connect(gm.db_path) as c:
        assert c.execute("SELECT object FROM triplets").fetchall() == [("fiat",)]


# ── decay ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("edge,kept", [(("user", "HAS_CONDITION", "asthma"), True),
                                       (("user", "HAS_MEDICATION", "ventolin"), True),
                                       (("user", "HAS_PROFESSION", "doctor"), True),
                                       (("user", "LIVES_IN", "athens, greece"), True),
                                       (("user", "LOCATED_IN", "paralia"), False),   # §4KZ: presence decays
                                       (("subscription", "LOCATED_IN", "different database"), False),
                                       (("user", "IS_AT", "paralia"), False),
                                       (("user", "HAS_TEST_COLOUR", "teal"), False),
                                       (("user", "ALLERGIC_TO", "penicillin"), True),
                                       (("elena", "HAS_PROFESSION", "teacher"), True),
                                       (("user", "HAS_COMPANION", "elena"), True)])
def test_decay_keeps_health_and_place_facts_and_drops_probe_noise(tmp_path, edge, kept):
    """Fails in the world where decay pruned the owner's health condition and
    medication, or kept a probe's HAS_TEST_COLOUR forever."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([dict(zip(("subject", "predicate", "object"), edge))])
    with sqlite3.connect(gm.db_path) as c:
        c.execute("UPDATE triplets SET timestamp = '2020-01-01 00:00:00'")
    gm.prune_stale_edges(max_age_days=30)
    assert (edge in _edges(gm)) is kept


class _FactStore:
    """A vector store holding one conversational fact that names Ektoras."""
    def __init__(self):
        self.deleted, self.docs_deleted = [], []
        store = self

        class _C:
            def query(self, **k):
                return {"ids": [["f1"]], "documents": [["Ektoras works at Acme"]], "metadatas": [[{"type": "auto"}]],
                        "distances": [[0.9]]}

            def delete(self, ids=None, **k):
                store.deleted += list(ids or [])

            def count(self):
                return 1
        self.collection = _C()

    def get_library(self):
        return ["ektoras.pdf"]

    def delete_document_by_name(self, n):
        self.docs_deleted.append(n)


def test_the_preview_never_touches_the_vector_store(tmp_path):
    """Fails in the world where the preview deleted vector facts and
    documents while saying "nothing was deleted"."""
    pm, gm = _family(tmp_path)
    vec = _FactStore()
    out = _kb(pm, gm, vec=vec, action="forget", target="ektoras")
    assert vec.deleted == [] and vec.docs_deleted == []
    assert "fact 'Ektoras works at Acme'" in out and "document 'ektoras.pdf'" in out
    t = _as_request("req-next")
    try:
        _kb(pm, gm, vec=vec, action="forget", confirm=_token(out))
    finally:
        request_id_context.reset(t)
    assert vec.deleted == ["f1"] and vec.docs_deleted == ["ektoras.pdf"]


def test_a_qualified_forget_keeps_the_family_members_episodes(tmp_path):
    """Fails in the world where "Elena's birthday" deleted every episode
    naming her."""
    pm, gm = _family(tmp_path)
    ep = EpisodicMemory(tmp_path)
    ep.record_episode("what did Elena say about the trip", context="", outcome="ok", lesson="")
    _forget(tmp_path, "Elena's birthday", pm, gm, ep)
    assert ep.count_mentions("elena") == 1


def test_a_qualifier_matches_its_stem(tmp_path):
    """birthdate ~ HAS_BIRTHDAY: fails where only the exact word matched."""
    pm, gm = _family(tmp_path)
    _forget(tmp_path, "Elena birthdate", pm, gm)
    assert ("elena", "HAS_BIRTHDAY", "3 march") not in _edges(gm) and ("user", "MARRIED_TO", "elena") in _edges(gm)


def test_a_greek_family_member_is_family(tmp_path):
    """Fails where the family check compared unfolded names, so a Greek
    wife's episodes were only listed, never in the default list."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "MARRIED_TO", "object": "Έλενα"}])
    assert gm.is_owner_family("ελενα") and gm.is_owner_family("ΕΛΕΝΑ")


def test_no_episode_is_deleted_when_the_archive_cannot_be_written(tmp_path):
    ep = EpisodicMemory(tmp_path)
    ep.record_episode("what did Elena say", context="", outcome="ok", lesson="")
    (tmp_path / "episodes_forgotten.jsonl").mkdir()
    assert ep.delete_episodes([i for i, _ in ep.mention_previews("elena")]) == 0
    assert ep.count_mentions("elena") == 1


def test_a_later_default_wins_over_an_earlier_listing():
    """Fails where an item first LISTED by one leg stayed out of "all" after
    another leg chose to delete it."""
    pl = M._Plan()
    pl.add("profile_field", {"category": "a", "key": "b"}, "x", default=False)
    pl.add("profile_field", {"category": "a", "key": "b"}, "x")
    assert M._pick(pl.items, "all")[0] == pl.items


# ── r8 fresh-eye review ──────────────────────────────────────────────────────
def test_the_preview_keeps_the_sweeps_warnings_and_partial_names(tmp_path):
    """Fails where the preview dropped ambiguous/partial file names and said
    "Nothing stored matches"."""
    sb = tmp_path / "sb"
    (sb / "a").mkdir(parents=True)
    (sb / "b").mkdir()
    (sb / "a" / "index.html").write_text("x")
    (sb / "b" / "index.html").write_text("x")
    (sb / "atlas_notes.md").write_text("x")
    pm, gm = _family(tmp_path)
    out = _kb(pm, gm, sandbox=sb, action="forget", target="index.html")
    assert "Nothing stored matches" not in out and "file a/index.html" in out and "(nothing by default)" in out
    class _Lib(_Vec):
        def get_library(self):
            return ["atlas_manual.pdf"]
    out2 = _kb(pm, gm, sandbox=sb, vec=_Lib(), action="forget", target="atlas")
    assert "file atlas_notes.md" in out2 and "document 'atlas_manual.pdf'" in out2.split("Also found")[1]


def test_the_preview_reports_a_store_error(tmp_path):
    pm, gm = _family(tmp_path)

    class _Broken(_Vec):
        def get_library(self):
            raise RuntimeError("chroma down")
    out = _kb(pm, gm, vec=_Broken(), action="forget", target="ektoras")
    assert "chroma down" in out


@pytest.mark.parametrize("old,typed", [("José Silva", "jose"), ("Θεσσαλονίκη", "θεσσαλονικη")])
def test_the_preview_finds_an_accented_previous_value(tmp_path, old, typed):
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", old)
    pm.update("root", "name", "Vasilis")
    out = _kb(pm, GraphMemory(tmp_path), action="forget", target=typed)
    assert "previous value" in out


def test_the_executor_says_when_a_field_was_already_gone(tmp_path):
    pm, gm = _family(tmp_path)
    tok = _token(_kb(pm, gm, action="forget", target="relationships.elena_description"))
    pm.delete("relationships", "elena_description")
    t = _as_request("req-next")
    try:
        out = _kb(pm, gm, action="forget", confirm=tok)
    finally:
        request_id_context.reset(t)
    assert "already gone" in out and "✅" not in out


def test_the_executor_deletes_the_field_it_showed(tmp_path):
    """Fails where a legacy `root.car` was shown and `assets.car` deleted
    (the canonical map)."""
    pm = ProfileMemory(tmp_path)
    pm.update("assets", "car", "Tesla Model 3")
    raw = pm.load_raw()
    raw.setdefault("root", {})["car"] = "BMW 320d"
    pm.save(raw)
    pl = M._Plan()
    pl.add("profile_field", {"category": "root", "key": "car"}, "profile root.car = 'BMW 320d'")
    M._execute_item(pl.items[0], None, pm, None, None, None)
    d = pm.load()
    assert "car" not in d.get("root", {}) and d["assets"]["car"] == "Tesla Model 3"


def test_an_expired_token_is_refused_at_confirm(tmp_path):
    pm, gm = _family(tmp_path)
    tok = _token(_kb(pm, gm, action="forget", target="ektoras"))
    M._FORGET_PLANS[tok]["ts"] -= 2 * M._PLAN_TTL_S
    t = _as_request("req-next")
    try:
        out = _kb(pm, gm, action="forget", confirm=tok)
    finally:
        request_id_context.reset(t)
    assert "expired" in str(out) and ("ektoras", "WORKS_AT", "acme") in _edges(gm)


@pytest.mark.parametrize("rid", ["SYSTEM", "bench-1a2b3c", "replay-1-a"])
def test_no_request_and_bench_or_replay_traffic_cannot_confirm(tmp_path, rid):
    pm, gm = _family(tmp_path)
    tok = _token(_kb(pm, gm, action="forget", target="ektoras"))
    t = _as_request(rid)
    try:
        out = _kb(pm, gm, action="forget", confirm=tok)
    finally:
        request_id_context.reset(t)
    assert "NOT deleted" in str(out)


def test_a_preview_the_user_never_saw_cannot_be_confirmed(tmp_path):
    pm, gm = _family(tmp_path)
    t = _as_request("job-77")
    try:
        tok = _token(_kb(pm, gm, action="forget", target="ektoras"))
    finally:
        request_id_context.reset(t)
    t = _as_request("req-next")
    try:
        out = _kb(pm, gm, action="forget", confirm=tok)
    finally:
        request_id_context.reset(t)
    assert "NOT deleted" in str(out) and ("ektoras", "WORKS_AT", "acme") in _edges(gm)


@pytest.mark.parametrize("items,ok", [([1], True), (1, True), ("1,7", False), ("x", False)])
def test_a_selection_is_parsed_or_refused_whole(tmp_path, items, ok):
    pm, gm = _family(tmp_path)
    tok = _token(_kb(pm, gm, action="forget", target="ektoras"))
    t = _as_request("req-next")
    try:
        out = _kb(pm, gm, action="forget", confirm=tok, items=items)
    finally:
        request_id_context.reset(t)
    assert (("ektoras", "WORKS_AT", "acme") not in _edges(gm)) is ok
    if not ok:
        assert "not on the list" in str(out)


# ── r8 fresh-eye review: matching ────────────────────────────────────────────
def test_a_qualified_target_never_defaults_an_owner_fact(tmp_path):
    """Fails where "Orbitdata work" put `user WORKS_AT orbitdata` in the
    default list."""
    pm, gm = _family(tmp_path)
    out = _kb(pm, gm, action="forget", target="Orbitdata work")
    assert "(nothing by default)" in out and "graph user WORKS_AT orbitdata" in out


def test_company_is_not_companion(tmp_path):
    pm, gm = _family(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_COMPANION", "object": "elena"}])
    _forget(tmp_path, "Elena's company", pm, gm)
    assert ("user", "HAS_COMPANION", "elena") in _edges(gm)


@pytest.mark.parametrize("target", ["Kosmas birthdate", "the birthday of Kosmas"])
def test_a_birthday_reaches_born_edges(tmp_path, target):
    pm, gm = _family(tmp_path)
    gm.add_triplets([{"subject": "kosmas", "predicate": "BORN_ON", "object": "2010-05-01"}])
    _forget(tmp_path, target, pm, gm)
    assert ("kosmas", "BORN_ON", "2010-05-01") not in _edges(gm) and ("kosmas", "IS_SON_OF", "elena") in _edges(gm)


def test_a_family_forget_takes_the_owner_field_edges_named_after_her(tmp_path):
    """Fails where `user HAS_ELENA_DESCRIPTION …` outlived the forget and was
    not even listed."""
    pm, gm = _family(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_ELENA_DESCRIPTION", "object": "kind, loves the sea"}])
    _forget(tmp_path, "my wife Elena", pm, gm)
    assert not any(e[1] == "HAS_ELENA_DESCRIPTION" for e in _edges(gm))
    assert "elena_description" not in pm.load().get("relationships", {})


def test_someone_elses_owner_field_edge_is_only_listed(tmp_path):
    pm, gm = _family(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_EKTORAS_OPINION", "object": "smart"}])
    out = _kb(pm, gm, action="forget", target="ektoras")
    assert "graph user HAS_EKTORAS_OPINION smart (a fact about you)" in out.split("Also found")[1]


@pytest.mark.parametrize("stored,typed", [("rené lacoste", "rene lacoste"), ("panerithraikos g.o.", "panerithraikos g.o."),
                                          ("vale of tempe", "the vale of tempe")])
def test_names_with_accents_dots_and_inner_words_are_found(tmp_path, stored, typed):
    pm = ProfileMemory(tmp_path)
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": stored, "predicate": "IS_IN", "object": "somewhere"}])
    out = _kb(pm, gm, action="forget", target=typed)
    assert "IS_IN somewhere" in out


def test_an_accented_owner_name_is_the_owner(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Βασίλης")
    assert M._is_owner_name(pm, "βασιλης")


def test_a_blind_profile_holds_the_graph_back(tmp_path):
    """Fails where an unreadable profile hid the owner's name and the graph
    leg defaulted the owner's own edges."""
    pm, gm = _family(tmp_path)
    gm.add_triplets([{"subject": "vasilis", "predicate": "HAS_BIRTHDATE", "object": "1980"}])
    pm._degraded = True
    pm.load = lambda: {}
    _forget(tmp_path, "Vasilis", pm, gm)
    assert ("vasilis", "HAS_BIRTHDATE", "1980") in _edges(gm)


def test_a_dotted_list_item_is_pruned(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.update("interests", "stack", ["node.js", "postgres"])
    _forget(tmp_path, "node.js", pm, GraphMemory(tmp_path))
    v = pm.load()["interests"]["stack"]
    assert "node.js" not in (v if isinstance(v, list) else [v])


def test_a_qualifier_in_a_node_name_is_not_the_attribute(tmp_path):
    """Fails where "Elena's birthday" took `elena VISITED birthday party`
    (the attribute word in a NODE, not the predicate)."""
    pm, gm = _family(tmp_path)
    gm.add_triplets([{"subject": "elena", "predicate": "VISITED", "object": "birthday party"}])
    _forget(tmp_path, "Elena's birthday", pm, gm)
    assert ("elena", "VISITED", "birthday party") in _edges(gm)


