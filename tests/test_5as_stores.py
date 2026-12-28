"""§5AS — the stores slice of the memory review (findings G1-G7, G10-G12, V3-V8, V10).

Every test names the world in which it fails. All names, places and files are invented.
"""
import asyncio
import gc
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ghost_agent.memory import store_watch
from ghost_agent.memory.episodes import EpisodicMemory
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.scratchpad import RUNTIME_RESERVE, Scratchpad, is_runtime_key
from ghost_agent.memory.vector import VectorMemory

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _vm():
    return VectorMemory(Path(tempfile.mkdtemp()), "http://mock-url")


def _rows(gm, where="1=1"):
    with sqlite3.connect(gm.db_path) as c:
        out = c.execute(f"select subject, predicate, object, valid_from, valid_until from triplets where {where}").fetchall()
    c.close()
    return out


# ═════════════════════════════════════════════════════════════════════════════
# G1 — forget_mentions: a Latin name matches a Latin word only whole
# ═════════════════════════════════════════════════════════════════════════════
G1_MUST_NOT = [
    ("tony", "see you tonight at eight"), ("chris", "the crisis meeting ran long"),
    ("alex", "Alexis sent the invoice"), ("mark", "the market was closed"),
    ("carl", "Carlos booked the table"), ("mary", "Marina called about the boat"),
    ("tony", "the toni brand of shampoo"), ("chris", "cris wrote the report"),
    ("anna", "Annabel went out"), ("elena", "the elenas of this world"),
    ("john", "Jon has the keys"), ("rose", "the roses need water"),
    ("theo", "teo is a short name"), ("kosmas", "kosmashop has a sale"),
]
G1_MUST = [
    ("tony", "lunch with Tony tomorrow"), ("tony", "this is Tony's car"), ("tony", "TONY, call me"),
    ("chris", "ask Chris about it"), ("alex", "Alex: yes"), ("mark", "(Mark) said no"),
    ("elena", "Η Έλενα έρχεται αύριο"), ("Έλενα", "ήρθε της Έλενας η μάνα"), ("Έλενα", "Elena said hi"),
    ("elena", "της Έλενας το βιβλίο"), ("rene", "René arrived"), ("elena papadopoulou", "met Elena Papadopoulou today"),
    ("kosmas", "ο Κοσμάς κοιμάται"), ("Χρήστος", "Christos called"),
]


@pytest.mark.parametrize("target,stored", G1_MUST_NOT)
def test_g1_a_name_does_not_take_another_word(tmp_path, target, stored):
    """World where it fails: the Greek-ending allowance (two more letters) and the cross-script letter folding
    (h dropped, y→i) run over every Latin word, so "forget Tony" deletes the episode that says "tonight"."""
    em = EpisodicMemory(tmp_path)
    em.record_episode(stored, outcome="ok", success=True)
    assert em.count_mentions(target) == 0
    assert em.forget_mentions(target) == 0 and em.count() == 1


@pytest.mark.parametrize("target,stored", G1_MUST)
def test_g1_the_name_itself_still_matches(tmp_path, target, stored):
    """World where it fails: the narrowing drops a whole-word, possessive, other-script or Greek-inflected
    mention, and "forget Elena" leaves her episodes."""
    em = EpisodicMemory(tmp_path)
    em.record_episode(stored, outcome="ok", success=True)
    assert em.count_mentions(target) == 1


def test_g1_forget_deletes_the_named_episode_and_keeps_the_near_word(tmp_path):
    """World where it fails: both episodes go (or neither)."""
    em = EpisodicMemory(tmp_path)
    em.record_episode("dinner with Tony on friday", outcome="ok", success=True)
    em.record_episode("remind me tonight about the tonic water", outcome="ok", success=True)
    assert em.forget_mentions("tony") == 1
    assert em.count() == 1 and em.count_mentions("tonight") == 1


# ═════════════════════════════════════════════════════════════════════════════
# G2 / G7 — scratchpad capacity and lifetime
# ═════════════════════════════════════════════════════════════════════════════
RUNTIME_WRITES = [  # (key, namespace) — every shape the runtime writes
    ("_state_of_work:sess-{i}", None), ("_checkpoint_t{i}", "req:r{i}"), ("_swarm_task_id::job{i}", None),
    ("proj::thing{i}", None), ("_session_counter_{i}", None), ("_promotion_seen_{i}", None), ("sim-note-{i}", "bg"),
]


@pytest.mark.parametrize("shape,ns", RUNTIME_WRITES)
def test_g2_runtime_keys_never_push_out_an_owner_note(tmp_path, shape, ns):
    """World where it fails: eviction is oldest-first over every entry, so 50 runtime keys of any one kind delete
    the owner's note, on disk too, without a word."""
    db = tmp_path / "scratchpad.db"
    sp = Scratchpad(max_entries=10, persist_path=db)
    sp.set("wifi password", "pelican-42")
    sp.set("todo", "call Elena", namespace="proj-a")
    for i in range(40):
        sp.set(shape.format(i=i), f"v{i}", namespace=ns)
    assert sp.get("wifi password") == "pelican-42" and sp.get("todo") == "call Elena"
    assert sp.count() <= 10 + RUNTIME_RESERVE          # r2 (S2-m4): the runtime's own room above the cap
    again = Scratchpad(max_entries=10, persist_path=db)             # …and on disk
    assert again.get("wifi password") == "pelican-42" and again.get("todo") == "call Elena"


def test_g2_every_runtime_shape_is_known_to_the_rule():
    """World where it fails: a runtime key shape the tool refuses to change is an "owner note" to the capacity
    rule (two lists that drift), so it is never evicted and fills the pad."""
    from ghost_agent.tools import memory as M
    from ghost_agent.core.agent import request_checkpoint_namespace
    for shape, ns in RUNTIME_WRITES:
        assert is_runtime_key(shape.format(i=1), ns), shape
    for key in ("__current_project__", "_swarm_task_id::x", "_checkpoint_t15", "proj::a", "_session_x",
                "_promotion_y", "_state_of_work:abc"):
        assert M._scratch_reserved(key) and is_runtime_key(key), key
    assert is_runtime_key("anything", M.SCRATCH_BACKGROUND_NS)
    assert is_runtime_key("anything", request_checkpoint_namespace("r1"))
    for key in ("todo", "wifi password", "shopping list", "project idea", "_private thought"):
        assert not is_runtime_key(key) and not is_runtime_key(key, "proj-a"), key


def test_g2_a_full_pad_refuses_the_new_note_and_loses_nothing(tmp_path, caplog):
    """World where it fails: the 11th note is stored and the oldest note is silently deleted (or the refusal
    reports "Stored:")."""
    db = tmp_path / "scratchpad.db"
    sp = Scratchpad(max_entries=10, persist_path=db)
    for i in range(10):
        assert sp.set(f"note{i}", f"value {i}").startswith("Stored:")
    with caplog.at_level("WARNING", logger="GhostAgent"):
        out = sp.set("note10", "one too many")
    assert out.startswith("Error:") and "full" in out and "NOT stored" in out
    assert "note10" in caplog.text
    assert sp.get("note10") is None
    assert [sp.get(f"note{i}") for i in range(10)] == [f"value {i}" for i in range(10)]
    again = Scratchpad(max_entries=10, persist_path=db)
    assert again.count() == 10 and again.get("note0") == "value 0" and again.get("note10") is None
    # an existing note can still be changed, and a delete makes room
    assert sp.set("note3", "changed").startswith("Stored:") and sp.get("note3") == "changed"
    assert sp.delete("note0") and sp.set("note10", "fits now").startswith("Stored:")


def test_g2_the_tool_shows_the_refusal(tmp_path):
    """World where it fails: the scratchpad tool answers "Stored" for a note that was not kept."""
    from ghost_agent.tools import memory as M
    sp = Scratchpad(max_entries=3)
    for i in range(3):
        sp.set(f"n{i}", "x")
    out = asyncio.run(M.tool_scratchpad(action="set", scratchpad=sp, key="n3", value="y"))
    assert str(out).startswith("Error:") and "full" in str(out)
    assert "n3" not in sp.list_all()


def test_g2_a_runtime_key_is_still_written_on_a_pad_full_of_notes(caplog):
    """World where it fails: the runtime's write is refused (the session loses its state note) or it evicts a
    note of the owner."""
    sp = Scratchpad(max_entries=5)
    for i in range(5):
        sp.set(f"note{i}", "v")
    sp.set("__current_project__", "abc", namespace=None)
    with caplog.at_level("WARNING", logger="GhostAgent"):
        sp.set("_state_of_work:s1", {"text": "t"}, namespace=None)
    assert sp.get("_state_of_work:s1") == {"text": "t"} and sp.get("__current_project__") == "abc"
    assert all(sp.get(f"note{i}") == "v" for i in range(5))
    # r2 (S2-m4): the runtime has RUNTIME_RESERVE places above the cap — this test pinned ONE runtime key at a
    # time ("s2" deleting "s1"); past the reserve the oldest runtime key makes room, never a note
    for i in range(2, RUNTIME_RESERVE + 1):         # the sentinel holds one of the places
        sp.set(f"_state_of_work:s{i}", {"text": "u"}, namespace=None)
    assert sp.get("_state_of_work:s1") is None and sp.get("__current_project__") == "abc"
    assert sp.get("_state_of_work:s2") == {"text": "u"} and sp.count() == 5 + RUNTIME_RESERVE
    assert all(sp.get(f"note{i}") == "v" for i in range(5))


def test_g2_an_expired_note_makes_room_before_anything_is_refused():
    """World where it fails: a pad of dead notes refuses every new one for a day."""
    sp = Scratchpad(max_entries=3, ttl=100)
    for i in range(3):
        sp.set(f"old{i}", "v")
    sp._timestamps["old0"] = time.time() - 500
    assert sp.set("new", "v").startswith("Stored:")
    assert sp.get("old0") is None and sp.get("old1") == "v" and sp.get("new") == "v"


def test_g2_loading_an_oversized_file_keeps_the_owner_notes(tmp_path):
    """World where it fails: the load trims oldest-first and the owner's oldest notes are not in memory."""
    db = tmp_path / "scratchpad.db"
    big = Scratchpad(max_entries=100, persist_path=db)
    for i in range(6):
        big.set(f"note{i}", "v")
    for i in range(20):
        big.set(f"_state_of_work:s{i}", "w", namespace=None)
    small = Scratchpad(max_entries=10, persist_path=db)
    # r2 (S2-m4): the load keeps what `set` keeps — the cap plus the runtime's reserve (it trimmed to the cap)
    assert all(small.get(f"note{i}") == "v" for i in range(6)) and small.count() == 10 + RUNTIME_RESERVE


def test_g2_a_note_in_an_oversized_file_can_still_be_changed(tmp_path):
    """World where it fails: the pad was loaded over capacity (more notes on disk than the cap); changing one of
    them counts as "no room" — the change is refused and the note itself dropped from memory."""
    db = tmp_path / "scratchpad.db"
    big = Scratchpad(max_entries=100, persist_path=db)
    for i in range(8):
        big.set(f"note{i}", "v")
    small = Scratchpad(max_entries=5, persist_path=db)
    assert small.count() == 8
    assert small.set("note2", "changed").startswith("Stored:") and small.get("note2") == "changed"
    assert small.set("note9", "new").startswith("Error:") and small.count() == 8
    assert Scratchpad(max_entries=5, persist_path=db).get("note2") == "changed"


def test_g7_the_listing_obeys_the_lifetime(tmp_path):
    """World where it fails: `list` shows a note that `get` then answers "not found" for (and deletes)."""
    db = tmp_path / "scratchpad.db"
    sp = Scratchpad(persist_path=db, ttl=100)
    sp.set("stale", "yesterday's note")
    sp.set("fresh", "today's note")
    sp._timestamps["stale"] = time.time() - 500
    listing = sp.list_all()
    assert "fresh" in listing and "stale" not in listing and "yesterday" not in listing
    assert sp.get("stale") is None
    with sqlite3.connect(db) as c:
        assert [r[0] for r in c.execute("select key from scratchpad")] == ["fresh"]
    c.close()
    only = Scratchpad(ttl=100)
    only.set("stale", "x")
    only._timestamps["stale"] = time.time() - 500
    assert only.list_all() == "Scratchpad is empty."


# ═════════════════════════════════════════════════════════════════════════════
# G3 — one family token set; a first name names the family member
# ═════════════════════════════════════════════════════════════════════════════
def test_g3_every_family_relation_word_makes_a_family_member(tmp_path):
    """World where it fails: the family list and the durable list are two lists — `relationships.sons =
    ["Kosmas"]` mirrors as `user HAS_SONS kosmas`, SONS is durable but not family, and "forget Kosmas" keeps his
    edges and episodes. Enumerates the set itself, so a word added to one use is in the other."""
    assert GraphMemory._FAMILY_TOKENS <= GraphMemory._DURABLE_TOKENS
    for plural in ("SONS", "DAUGHTERS", "PARENTS", "PETS", "KIDS", "BROTHERS", "SISTERS"):
        assert plural in GraphMemory._FAMILY_TOKENS, plural
    gm = GraphMemory(tmp_path)
    for i, tok in enumerate(sorted(GraphMemory._FAMILY_TOKENS)):
        name = f"person{i:02d}x"
        gm.add_triplets([{"subject": "user", "predicate": f"HAS_{tok}", "object": name}], raw=True)
        assert gm.is_owner_family(name), tok
        assert GraphMemory._is_owner_fact("user", f"HAS_{tok}", name), tok


def test_g3_forget_removes_a_son_stored_under_the_plural_key(tmp_path):
    """World where it fails: `user HAS_SONS kosmas` is "a fact about you" and is kept by forget."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_SONS", "object": "kosmas"}], raw=True)
    gm.add_triplets([{"subject": "kosmas", "predicate": "LIKES", "object": "lego"}])
    assert gm.preview_forget_entity("Kosmas")[1] == []
    deleted, kept = gm.forget_entity("Kosmas")
    assert deleted == 2 and kept == [] and _rows(gm) == []


# r2 (S2-M1): "papadopoulou" was in this list — a surname names the whole family, not her (see the r2 tests below)
@pytest.mark.parametrize("asked", ["elena", "Elena", "elena papadopoulou", "ELENA  Papadopoulou"])
def test_g3_a_first_name_names_the_family_member(tmp_path, asked):
    """World where it fails: family is decided by equality with the stored value, so the wife stored as "Elena
    Papadopoulou" is not family for "elena" and nothing of her is forgotten."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_WIFE", "object": "Elena Papadopoulou"}], raw=True)
    gm.add_triplets([{"subject": "elena papadopoulou", "predicate": "WORKS_AT", "object": "kedros"}])
    assert gm.is_owner_family(asked)
    deleted, kept = gm.forget_entity(asked)
    assert deleted == 2 and kept == [] and _rows(gm) == []


@pytest.mark.parametrize("asked", ["elen", "lena", "ele", "papa", "elenap", "ann"])
def test_g3_part_of_a_word_is_not_the_family_member(tmp_path, asked):
    """World where it fails: the whole-word rule is a substring rule and "forget Ann" takes Annabel."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_WIFE", "object": "Elena Papadopoulou"}], raw=True)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_DAUGHTER", "object": "Annabel"}], raw=True)
    assert not gm.is_owner_family(asked)
    assert gm.forget_entity(asked)[0] == 0 and len(_rows(gm)) == 2


def test_g3_a_friend_with_the_name_is_not_family(tmp_path):
    """World where it fails: any edge from the owner counts as family."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_COLLEAGUE", "object": "Markos Vlachos"}], raw=True)
    assert not gm.is_owner_family("markos")


# ═════════════════════════════════════════════════════════════════════════════
# G4 — fuzzy merge: two people are not proposed; a "yes" is asked once
# ═════════════════════════════════════════════════════════════════════════════
def _graph(tmp_path, names):
    gm = GraphMemory(tmp_path)
    for i, n in enumerate(names):
        gm.add_triplets([{"subject": n, "predicate": "KNOWS", "object": f"thing{i}"}])
    return gm


G4_NOT_PROPOSED = [("markos papadakis", "marios papadakis"), ("elena papadopoulou", "eleni papadopoulou"),
                   ("kostas vlachos", "kosmas vlachos"), ("maria georgiou", "marina georgiou"),
                   ("nikos_dimitriou", "nikol_dimitriou")]
G4_PROPOSED = [("kubernetes", "kubernete"), ("postgresql", "postgresq"), ("new york city", "new york citys"),
               ("docker compose file", "docker compose files"), ("raspberry pi", "raspberry pis")]


@pytest.mark.parametrize("a,b", G4_NOT_PROPOSED)
def test_g4_two_people_of_one_family_name_are_not_a_merge_candidate(tmp_path, a, b):
    """World where it fails: "markos papadakis" / "marios papadakis" (0.94 alike) goes to the worker, which sees
    two names and nothing else; a yes folds one person's edges into the other's."""
    gm = _graph(tmp_path, [a, b])
    assert gm.propose_merge_candidates() == []


@pytest.mark.parametrize("a,b", G4_PROPOSED)
def test_g4_spelling_variants_are_still_proposed(tmp_path, a, b):
    """World where it fails: the guard takes every fuzzy pair, and typos are never merged again."""
    gm = _graph(tmp_path, [a, b])
    got = gm.propose_merge_candidates()
    assert len(got) == 1 and got[0]["kind"] == "fuzzy" and {got[0]["old_node"], got[0]["new_node"]} == {a, b}


def _dream_ctx(gm, reply):
    ctx = MagicMock()
    ctx.graph_memory = gm
    ctx.llm_client.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": reply}}]})
    return ctx


def test_g4_a_confirmed_pair_is_asked_about_once(tmp_path):
    """World where it fails: only the "no" is recorded — when the old spelling is written again the same pair
    goes to the worker again, every cycle."""
    from ghost_agent.core.dream import Dreamer
    gm = _graph(tmp_path, ["kubernetes", "kubernete"])
    ctx = _dream_ctx(gm, '{"same_entity": [1]}')
    assert asyncio.run(Dreamer(ctx)._compress_graph_nodes("m")) >= 1
    assert "kubernete" not in gm.nx_graph.nodes
    assert ctx.llm_client.chat_completion.await_count == 1
    gm.add_triplets([{"subject": "kubernete", "predicate": "HAS", "object": "pods"}])     # the spelling comes back
    # r2 (S2-m2): this test pinned `propose_merge_candidates() == []` here — the confirmed pair sat in the
    # REJECTED list and the returned spelling stayed a second node for good. It is merged again, without asking.
    again = GraphMemory(tmp_path).propose_merge_candidates()                               # …after a restart too
    assert again == [{"old_node": "kubernete", "new_node": "kubernetes", "kind": "safe"}]
    assert gm.load_rejected_merge_pairs() == set()
    assert asyncio.run(Dreamer(ctx)._compress_graph_nodes("m")) >= 1
    assert ctx.llm_client.chat_completion.await_count == 1                                 # not asked again
    assert "kubernete" not in gm.nx_graph.nodes and "pods" in gm.nx_graph["kubernetes"]
    assert gm.propose_merge_candidates() == []


def test_g4_a_confirmed_pair_past_the_cap_is_not_recorded(tmp_path):
    """World where it fails: a yes whose merge did not run this cycle is recorded as decided and never merged."""
    from ghost_agent.core.dream import Dreamer
    gm = _graph(tmp_path, ["kubernetes", "kubernete", "postgresql", "postgresq"])
    ctx = _dream_ctx(gm, '{"same_entity": [1, 2]}')
    assert asyncio.run(Dreamer(ctx)._compress_graph_nodes("m", max_merges=1)) >= 1
    left = gm.propose_merge_candidates()
    assert len(left) == 1 and left[0]["kind"] == "fuzzy"


def test_g4_the_read_only_graph_does_not_write_the_list(tmp_path):
    """World where it fails: a self-play dream writes the decided-pairs file of the owner's graph."""
    from ghost_agent.memory.readonly import ReadOnlyGraphMemory
    gm = _graph(tmp_path, ["kubernetes", "kubernete"])
    ro = ReadOnlyGraphMemory(gm)
    ro.record_decided_merge_pairs([("kubernete", "kubernetes")])
    assert gm.load_rejected_merge_pairs() == set() and gm.load_confirmed_merge_pairs() == {}
    gm.record_decided_merge_pairs([("kubernete", "kubernetes")])        # the real graph does write it
    assert gm.load_confirmed_merge_pairs() == {("kubernete", "kubernetes"): ("kubernete", "kubernetes")}


# ═════════════════════════════════════════════════════════════════════════════
# G5 — a revived edge is true from its new statement
# ═════════════════════════════════════════════════════════════════════════════
def test_g5_a_revived_edge_is_not_replaced_by_an_older_statement(tmp_path):
    """World where it fails: the revived edge keeps the date of its first life (100), so a statement made at 250
    — before the revival at 300 — reads as newer and replaces the owner's current home."""
    gm = GraphMemory(tmp_path)
    home = lambda city, at: gm.add_triplets([{"subject": "user", "predicate": "LIVES_IN", "object": city}], as_of=at)
    home("athens", 100.0)
    home("patras", 200.0)
    home("athens", 300.0)                      # back to Athens: the expired edge is revived
    assert [(r[2], r[3]) for r in _rows(gm, "valid_until is null")] == [("athens", 300.0)]
    home("patras", 250.0)                      # an older item, re-queued
    assert [r[2] for r in _rows(gm, "valid_until is null")] == ["athens"]


def test_g5_restating_a_live_edge_keeps_its_date(tmp_path):
    """World where it fails: every restatement moves "true since" forward."""
    gm = GraphMemory(tmp_path)
    for at in (100.0, 500.0):
        gm.add_triplets([{"subject": "user", "predicate": "LIVES_IN", "object": "athens"}], as_of=at)
    assert [(r[2], r[3]) for r in _rows(gm)] == [("athens", 100.0)]


# ═════════════════════════════════════════════════════════════════════════════
# G6 — forget reaches superseded rows; a soft expiry says so
# ═════════════════════════════════════════════════════════════════════════════
def _with_superseded(tmp_path):
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "markos", "predicate": "WORKS_AT", "object": "kedros"}], as_of=100.0)
    gm.add_triplets([{"subject": "markos", "predicate": "WORKS_AT", "object": "orbit"}], as_of=200.0)
    gm.add_triplets([{"subject": "elena", "predicate": "MARRIED_TO", "object": "markos"}], as_of=100.0)
    gm.add_triplets([{"subject": "elena", "predicate": "MARRIED_TO", "object": "stavros"}], as_of=200.0)
    assert len(gm.get_expired_triplets()) == 2
    return gm


def test_g6_forget_entity_removes_the_superseded_rows_too(tmp_path):
    """World where it fails: forget reads current rows only — `markos WORKS_AT kedros` and `elena MARRIED_TO
    markos` (superseded) stay in the file after "forget Markos"."""
    gm = _with_superseded(tmp_path)
    deleted, _kept = gm.forget_entity("markos")
    assert deleted == 3
    assert [r[:3] for r in _rows(gm)] == [("elena", "MARRIED_TO", "stavros")]
    assert gm.get_expired_triplets() == []
    arch = (tmp_path / "graph_pruned_archive.jsonl").read_text()
    assert arch.count("forget_entity") == 3                      # archived first, as every graph delete


def test_g6_the_preview_lists_them_and_delete_edge_removes_them(tmp_path):
    """World where it fails: the tool's forget is preview → delete_edge per listed edge; the preview does not
    list a superseded row, or delete_edge (current rows only) answers "already gone" and leaves it."""
    gm = _with_superseded(tmp_path)
    doomed, kept = gm.preview_forget_entity("markos")
    assert sorted(doomed) == [("elena", "MARRIED_TO", "markos"), ("markos", "WORKS_AT", "kedros"),
                              ("markos", "WORKS_AT", "orbit")] and kept == []
    assert len(_rows(gm)) == 4                                   # a preview deletes nothing
    assert sum(gm.delete_edge(*e) for e in doomed) == 3
    assert [r[:3] for r in _rows(gm)] == [("elena", "MARRIED_TO", "stavros")]
    assert "markos" not in gm.nx_graph.nodes


def test_g6_a_superseded_owner_fact_goes_a_current_one_is_kept(tmp_path):
    """World where it fails: the owner's CURRENT fact that mentions the target is deleted with the old one (or
    the old one is kept as "a fact about you")."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "WORKS_AT", "object": "kedros"}], as_of=100.0)
    gm.add_triplets([{"subject": "user", "predicate": "WORKS_AT", "object": "orbit"}], as_of=200.0)
    assert gm.forget_entity("kedros") == (1, []) and gm.get_expired_triplets() == []
    deleted, kept = gm.forget_entity("orbit")
    assert deleted == 0 and kept == [("user", "WORKS_AT", "orbit")]


def test_g6_delete_by_target_says_when_it_only_hid_the_rows(tmp_path):
    """World where it fails: 50 or more matches are soft-expired (kept in the file) and the caller reports them
    as severed."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "chess", "predicate": "HAS_OPENING", "object": f"line {i}"} for i in range(60)])
    assert gm.delete_by_target("chess") == 60 and gm.last_soft_expired == 60
    assert len(_rows(gm)) == 60                                  # still on disk — which is what the caller says
    (tmp_path / "b").mkdir()
    small = GraphMemory(tmp_path / "b")
    small.add_triplets([{"subject": "shogi", "predicate": "HAS_OPENING", "object": "line 1"}])
    assert small.delete_by_target("shogi") == 1 and small.last_soft_expired == 0 and _rows(small) == []


def test_g6_the_forget_tool_reports_hidden_rows():
    """World where it fails: forget answers "Severed 60 edges" for rows that are still in the graph file."""
    from ghost_agent.tools import memory as M

    class _OldGraph:                      # a graph without forget_entity: the delete_by_target path
        last_soft_expired = 0

        def is_owner_family(self, n):
            return False

        def delete_by_target(self, t):
            self.last_soft_expired = 60
            return 60
    vm = MagicMock()
    vm.collection.query.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    vm.collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}
    vm.get_library.return_value = []
    out = asyncio.run(M.tool_unified_forget("chess openings", None, vm, None, _OldGraph()))
    assert "60 edges" in str(out) and "HIDDEN, not deleted" in str(out)


# ═════════════════════════════════════════════════════════════════════════════
# G10 — an old triplets table without the UNIQUE rule
# ═════════════════════════════════════════════════════════════════════════════
def _old_table(tmp_path, rows):
    with sqlite3.connect(tmp_path / "knowledge_graph.db") as c:
        c.execute("CREATE TABLE triplets (subject TEXT, predicate TEXT, object TEXT, "
                  "timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)")
        c.executemany("INSERT INTO triplets (subject, predicate, object) VALUES (?, ?, ?)", rows)
    c.close()


def test_g10_an_old_table_takes_writes_again(tmp_path, caplog):
    """World where it fails: the table predates UNIQUE(subject, predicate, object); every `add_triplets` raises
    inside (ON CONFLICT has no rule to use), is logged per edge and answers 0 — the graph never grows."""
    _old_table(tmp_path, [("user", "HAS_PET", "bruno")])
    with caplog.at_level("WARNING", logger="GhostAgent"):
        gm = GraphMemory(tmp_path)
    assert "UNIQUE" in caplog.text
    assert gm.add_triplets([{"subject": "user", "predicate": "HAS_PET", "object": "rex"}], raw=True) == 1
    assert gm.add_triplets([{"subject": "user", "predicate": "HAS_PET", "object": "bruno"}], raw=True) == 1
    assert sorted(r[2] for r in _rows(gm)) == ["bruno", "rex"]
    assert GraphMemory(tmp_path).count_edges() == 2              # a second boot changes nothing


def test_g10_duplicate_rows_are_folded_not_lost(tmp_path):
    """World where it fails: the rule cannot be added over duplicate rows (the migration raises and the table
    stays unwritable), or the duplicates' weight is dropped."""
    _old_table(tmp_path, [("user", "HAS_PET", "bruno")] * 3 + [("bruno", "IS", "dog")])
    gm = GraphMemory(tmp_path)
    with sqlite3.connect(gm.db_path) as c:
        got = sorted(c.execute("select subject, predicate, object, weight from triplets").fetchall())
    c.close()
    assert got == [("bruno", "IS", "dog", 1), ("user", "HAS_PET", "bruno", 3)]
    assert (tmp_path / "graph_pruned_archive.jsonl").read_text().count("duplicate edge folded") == 2
    assert gm.add_triplets([{"subject": "bruno", "predicate": "IS", "object": "dog"}]) == 1


def test_g10_a_current_table_is_left_alone(tmp_path, caplog):
    """World where it fails: every boot "migrates" a table that already has the rule."""
    GraphMemory(tmp_path).add_triplets([{"subject": "a", "predicate": "IS", "object": "b"}])
    with caplog.at_level("WARNING", logger="GhostAgent"):
        GraphMemory(tmp_path)
    assert "UNIQUE" not in caplog.text
    with sqlite3.connect(tmp_path / "knowledge_graph.db") as c:
        assert "idx_triplet_unique" not in [r[1] for r in c.execute("PRAGMA index_list(triplets)")]
    c.close()


# ═════════════════════════════════════════════════════════════════════════════
# G11 — connections are closed; times
# ═════════════════════════════════════════════════════════════════════════════
def _unclosed(fn) -> list:
    gc.collect()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fn()
        gc.collect()
    return [str(w.message) for w in seen if issubclass(w.category, ResourceWarning) and "sqlite3" in str(w.message)]


@pytest.mark.skipif(sys.version_info < (3, 13), reason="the interpreter reports an unclosed sqlite3 connection from 3.13")
def test_g11_the_graph_closes_every_connection(tmp_path):
    """World where it fails: `with sqlite3.connect()` commits and never closes — one open handle per call until
    the collector runs (a ResourceWarning each on Python 3.13). Calls every public reader and writer."""
    def _use():
        gm = GraphMemory(tmp_path)
        gm.add_triplets([{"subject": "user", "predicate": "HAS_WIFE", "object": "elena"}], raw=True)
        gm.add_triplets([{"subject": "markos", "predicate": "WORKS_AT", "object": "kedros"}], as_of=1.0)
        gm.add_triplets([{"subject": "markos", "predicate": "WORKS_AT", "object": "orbit"}], as_of=2.0)
        gm.is_owner_family("elena"), gm.edges_named("elena"), gm.owner_field_edges("wife"), gm.count_edges()
        gm.get_recent_triplets(), gm.get_expired_triplets(), gm.preview_forget_entity("markos")
        gm.get_neighborhood("markos") if hasattr(gm, "get_neighborhood") else None
        gm.propose_merge_candidates(), gm.record_rejected_merge_pairs([("markos", "elena")])
        gm.execute_graph_compression([{"old_node": "orbit", "new_node": "kedros"}])
        gm.delete_edge("user", "HAS_WIFE", "elena"), gm.forget_entity("markos"), gm.delete_by_target("kedros")
        gm.forget_project("0123456789ab", "Chess Trainer"), gm.prune_stale_edges(), gm.initialize_graph()
        gm.wipe_all() if hasattr(gm, "wipe_all") else None
    assert _unclosed(_use) == []


@pytest.mark.skipif(sys.version_info < (3, 13), reason="the interpreter reports an unclosed sqlite3 connection from 3.13")
def test_g11_the_experience_index_closes_every_connection(tmp_path):
    """World where it fails: the same, in the experience index (rebuilt at every maintenance)."""
    from ghost_agent.memory.experience import ExperienceMemory

    def _use():
        ex = ExperienceMemory(tmp_path)
        ex.count(), ex.similar("how do I restart the service"), ex.sync([], {})
    assert _unclosed(_use) == []


def test_g11_a_write_inside_the_block_is_still_committed(tmp_path):
    """World where it fails: the closing form drops the commit-on-exit and an edge written without an explicit
    commit is lost when the connection closes."""
    from ghost_agent.memory import graph as G
    with G._db(tmp_path / "x.db") as c:
        c.execute("create table t (a)")
        c.execute("insert into t values (1)")
    with pytest.raises(RuntimeError):
        with G._db(tmp_path / "x.db") as c:
            c.execute("insert into t values (2)")
            raise RuntimeError("boom")                            # rolled back, as `with connection` does
    with G._db(tmp_path / "x.db") as c:
        assert c.execute("select a from t").fetchall() == [(1,)]
    with pytest.raises(sqlite3.ProgrammingError):
        c.execute("select 1")                                    # closed


def test_g11_days_are_the_owners_and_now_keeps_its_shape(monkeypatch):
    """World where it fails: a turn at 01:00 local (UTC+2) is rendered as the previous day; or the replacement
    for the deprecated `utcnow()` writes "+00:00" where the stored rows have "Z"."""
    import re
    from ghost_agent.memory import experience as X
    if not hasattr(time, "tzset"):
        pytest.skip("no tzset on this platform")
    monkeypatch.setenv("TZ", "Europe/Athens")
    time.tzset()
    try:
        ts = 1798326000.0          # 2026-12-26 23:00:00 UTC = 2026-12-27 01:00 in Athens
        assert X._day(ts) == "2026-12-27"
        assert store_watch._day({"at": ts}) == "2026-12-27"
        assert X._day("junk") == "undated" and store_watch._day({}) == "an earlier run"
    finally:
        monkeypatch.undo()
        time.tzset()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", X._now())
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        X._now(), X._day(0)


# ═════════════════════════════════════════════════════════════════════════════
# G12 — the diary's rewrites; corrupt queue sidecars
# ═════════════════════════════════════════════════════════════════════════════
def _diary(tmp_path, rows):
    from ghost_agent.selfhood.autobiographical import AutobiographicalMemory
    from ghost_agent.selfhood.schema import Experience
    ab = AutobiographicalMemory(tmp_path)
    for r in rows:
        ab.append(Experience(**r))
    return ab


def test_g12_every_rewrite_reaches_the_disk_before_it_takes_the_name(tmp_path, monkeypatch):
    """World where it fails: the rewrite renames a temp file the system has not written out — after a power cut
    the diary is empty or short under its real name. Drives each rewriting call; the file that takes the diary's
    name (by inode) must have been fsynced first."""
    from ghost_agent.selfhood import autobiographical as A
    from ghost_agent.selfhood.schema import Experience
    ab = _diary(tmp_path, [dict(summary="I answered about the boat.", user_first_words="ask Elena about the boat",
                               trajectory_id="t1", outcome="unknown"),
                           dict(summary="I answered about lunch.", user_first_words="lunch plan",
                               trajectory_id="t2", outcome="unknown")])
    synced, renamed = set(), []
    real_fsync, real_replace, real_path_replace = os.fsync, os.replace, Path.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.add(os.fstat(fd).st_ino), real_fsync(fd))[1])

    def _rename(src, dst, _real):
        if Path(dst) == ab.path:
            renamed.append(os.stat(src).st_ino in synced)
        return _real(src, dst)
    monkeypatch.setattr(os, "replace", lambda a, b: _rename(a, b, real_replace))
    monkeypatch.setattr(Path, "replace", lambda self, t: _rename(self, t, lambda x, y: real_path_replace(x, y)))

    assert ab.update_outcome("t1", "passed") is True
    assert renamed == [True], "update_outcome"
    n, _replies, _words = ab.forget_rows(lambda e: "all" if "Elena" in e.user_first_words else "")
    assert n == 1 and renamed == [True, True], "forget_rows"
    assert "Elena" not in ab.path.read_text()
    monkeypatch.setattr(A, "_COMPACT_MAX_BYTES", 300)
    monkeypatch.setattr(A, "_COMPACT_KEEP_LINES", 2)
    for i in range(6):
        ab.append(Experience(summary=f"I answered question number {i} about the garden.", user_first_words=f"q{i}"))
    assert len(renamed) > 2 and all(renamed), "compaction"
    assert not list(tmp_path.glob("*.tmp"))


def test_g12_a_forget_takes_out_a_row_that_does_not_parse(tmp_path, caplog):
    """World where it fails: a torn row cannot be matched, so it is left as it is — the owner's words in it stay
    in the diary after the forget said it was done."""
    ab = _diary(tmp_path, [dict(summary="I answered about lunch.", user_first_words="lunch plan", trajectory_id="t2")])
    with open(ab.path, "a", encoding="utf-8") as fh:
        fh.write('{"summary": "I looked up Elena Papadopoulou\'s flight", "user_first_words": "when does Ele\n')
    assert "Elena" in ab.path.read_text()
    with caplog.at_level("WARNING", logger="GhostAgent"):
        n, replies, words = ab.forget_rows(lambda e: "")          # nothing readable matches
    assert (n, replies, words) == (0, 0, [])
    text = ab.path.read_text()
    assert "Elena" not in text and "lunch plan" in text
    assert "unreadable row" in caplog.text
    lines = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    assert len(lines) == 1


def test_g12_a_forget_with_nothing_to_do_does_not_rewrite(tmp_path):
    """World where it fails: every forget rewrites the whole diary."""
    ab = _diary(tmp_path, [dict(summary="I answered about lunch.", user_first_words="lunch plan", trajectory_id="t2")])
    before = ab.path.stat().st_mtime_ns, ab.path.stat().st_ino
    assert ab.forget_rows(lambda e: "") == (0, 0, [])
    assert (ab.path.stat().st_mtime_ns, ab.path.stat().st_ino) == before


def test_g12_old_corrupt_queue_sidecars_are_removed_young_ones_kept(tmp_path, caplog):
    """World where it fails: a `memory_journal.corrupt-<time>.json` sidecar (the raw bytes of a queue that did
    not parse, the owner's messages in it) is kept for ever — no forget and no boot removes one."""
    from ghost_agent.memory.journal import MemoryJournal
    now = time.time()
    old = tmp_path / f"memory_journal.corrupt-{int(now - 40 * 86400)}.json"
    old2 = tmp_path / f"memory_journal.overflow.corrupt-{int(now - 31 * 86400)}.json"
    young = tmp_path / f"memory_journal.corrupt-{int(now - 5 * 86400)}.json"
    other = tmp_path / f"frontier.corrupt-{int(now - 400 * 86400)}.json"
    for f in (old, old2, young, other):
        f.write_text('[{"user": "Elena said')
    with caplog.at_level("WARNING", logger="GhostAgent"):
        j = MemoryJournal(tmp_path)
    assert not old.exists() and not old2.exists() and young.exists() and other.exists()
    assert "corrupt queue sidecar" in caplog.text
    # …and a forget (its queue leg) does the same, in a process that has been up for weeks
    stale = tmp_path / f"memory_journal.inflight.corrupt-{int(now - 35 * 86400)}.json"
    stale.write_text("{")
    j.edit_pending(lambda it: (it, False))
    assert not stale.exists() and young.exists()


# ═════════════════════════════════════════════════════════════════════════════
# V4 — the watch sees "failed to open", "count raised" and a large drop
# ═════════════════════════════════════════════════════════════════════════════
def _raises():
    raise RuntimeError("database disk image is malformed")


def test_v4_a_store_that_cannot_be_opened_or_counted_alarms(tmp_path):
    """World where it fails: chroma failed to open (collection None) → the vector store is left out of the
    counts; a count that raises → None → skipped. A store that held 8421 rows says nothing."""
    store_watch.note(tmp_path, {"vector": 8421, "graph": 40, "episodes": 30, "fact ledger": 12})
    no_collection = SimpleNamespace(memory_system=SimpleNamespace(collection=None))
    assert store_watch.store_counts(no_collection) == {"vector": -1}
    broken = SimpleNamespace(
        memory_system=SimpleNamespace(collection=SimpleNamespace(count=_raises)),
        graph_memory=SimpleNamespace(count_edges=_raises), episodic_memory=SimpleNamespace(count=_raises),
        profile_memory=SimpleNamespace(_degraded=False, load=_raises, ledger=SimpleNamespace(count=_raises)))
    counts = store_watch.store_counts(broken)
    assert counts == {"profile": -1, "graph": -1, "episodes": -1, "vector": -1, "fact ledger": -1}
    lines = store_watch.note(tmp_path, counts)
    for name in ("vector", "graph", "episodes", "fact ledger"):
        assert any(f"the {name} store could not be OPENED" in ln for ln in lines), (name, lines)
    assert store_watch.known(tmp_path, "vector") == 8421          # the record is kept: the alarm repeats
    assert store_watch.note(tmp_path, {"vector": -1})


def test_v4_a_store_that_is_not_there_at_all_is_still_left_out():
    """World where it fails: a `--no-memory` boot (no stores) alarms on every store."""
    assert store_watch.store_counts(SimpleNamespace()) == {}
    assert store_watch.store_counts(SimpleNamespace(memory_system=None, graph_memory=None)) == {}


@pytest.mark.parametrize("was,now,alarms", [
    (8421, 3, True), (40, 19, True), (100, 49, True), (1000, 499, True),
    (40, 20, False),        # exactly half is kept
    (40, 21, False),        # more than half is kept
    (30, 14, False),        # under half, but fewer than 20 rows lost
    (25, 6, False),         # 19 lost
    (26, 6, True),          # 20 lost and under half
    (8421, 8000, False), (10, 9, False), (12, 20, False),
])
def test_v4_a_large_drop_alarms_once(tmp_path, was, now, alarms):
    """World where it fails: only a drop to zero is seen — 8421 rows → 3 raises nothing. (And the other side: an
    ordinary delete alarms, or the alarm repeats for ever after a document was removed on purpose.)"""
    assert store_watch.note(tmp_path, {"vector": was}) == []
    lines = store_watch.note(tmp_path, {"vector": now})
    assert bool(lines) is alarms, lines
    if alarms:
        assert f"holds {now} but held {was}" in lines[0]
        rec = json.loads((tmp_path / store_watch.FILE_NAME).read_text())["vector"]
        assert rec["count"] == now and rec["dropped_from"] == was
    assert store_watch.note(tmp_path, {"vector": now}) == []      # said once: the new size is the record


# ═════════════════════════════════════════════════════════════════════════════
# V3 — a snapshot of an emptied store is not a snapshot
# ═════════════════════════════════════════════════════════════════════════════
def _home(tmp_path, edges=8, episodes=6, vectors=0):
    home = tmp_path / "home"
    mem = home / "system" / "memory"
    mem.mkdir(parents=True)
    pm = ProfileMemory(mem)
    for k, v in (("name", "Elena"), ("location", "Kos"), ("company", "Kedros"), ("pet", "Bruno"), ("car", "Fiat")):
        pm.update("root", k, v)
    gm = GraphMemory(mem)
    gm.add_triplets([{"subject": "user", "predicate": "LIKES", "object": f"thing {i}"} for i in range(edges)], raw=True)
    em = EpisodicMemory(mem)
    for i in range(episodes):
        em.record_episode(f"question number {i}", outcome="ok", success=True)
    if vectors:
        with sqlite3.connect(mem / "chroma.sqlite3") as c:          # the one table the count reads
            c.execute("CREATE TABLE embeddings (id INTEGER PRIMARY KEY, embedding_id TEXT)")
            c.executemany("INSERT INTO embeddings (embedding_id) VALUES (?)", [(f"e{i}",) for i in range(vectors)])
        c.close()
    return home, mem


def _note(mem):
    from ghost_agent.memory.snapshot import store_counts_of
    counts = {k: v for k, v in store_counts_of(mem).items() if v is not None}
    return store_watch.note(mem, counts)


def test_v3_the_manifest_says_what_the_stores_held(tmp_path):
    """World where it fails: nothing records what a snapshot's stores held, so a later empty copy has nothing to
    be compared with."""
    from ghost_agent.memory.snapshot import take_snapshot, last_snapshot_counts
    home, mem = _home(tmp_path)
    res = take_snapshot(home, tmp_path / "snaps", "t")
    assert res["ok"], res
    man = json.loads((Path(res["path"]) / "MANIFEST.json").read_text())
    assert man["stores"]["graph"] == 8 and man["stores"]["episodes"] == 6 and man["stores"]["profile"] == 5
    assert man["stores"]["vector"] is None                                    # no chroma here
    got = last_snapshot_counts(tmp_path / "snaps")
    assert got["graph"][0] == 8 and "vector" not in got


@pytest.mark.parametrize("damage", ["zero_byte_graph", "missing_graph", "empty_graph", "missing_episodes",
                                    "empty_vector", "missing_vector", "missing_profile"])
def test_v3_an_emptied_store_is_not_published_and_the_good_snapshots_stay(tmp_path, damage, monkeypatch):
    """World where it fails: a 0-byte database passes integrity_check, a missing chroma is not looked at, an
    empty collection returns no problems — the copy is "verified", and seven of them (one a day) push the last
    good snapshot out. Here: KEEP=2, two good snapshots, then three attempts on the damaged store."""
    from ghost_agent.memory import snapshot as S
    # the stand-in chroma file holds the one table the count reads; chroma's own check of it is not under test
    monkeypatch.setattr(S, "_verify_chroma", lambda memory_copy: [])
    home, mem = _home(tmp_path, vectors=9)
    snaps = tmp_path / "snaps"
    assert _note(mem) == []
    good = [S.take_snapshot(home, snaps, "t", keep=2) for _ in range(2)]
    assert all(g["ok"] for g in good)
    name = {"zero_byte_graph": "graph", "missing_graph": "graph", "empty_graph": "graph",
            "missing_episodes": "episodes", "empty_vector": "vector", "missing_vector": "vector",
            "missing_profile": "profile"}[damage]
    if damage == "zero_byte_graph":
        open(mem / "knowledge_graph.db", "w").close()
    elif damage == "missing_graph":
        (mem / "knowledge_graph.db").unlink()
    elif damage == "empty_graph":
        with sqlite3.connect(mem / "knowledge_graph.db") as c:
            c.execute("DELETE FROM triplets")
        c.close()
    elif damage == "missing_episodes":
        (mem / "episodic_memory.db").unlink()
    elif damage == "empty_vector":
        with sqlite3.connect(mem / "chroma.sqlite3") as c:
            c.execute("DELETE FROM embeddings")
        c.close()
    elif damage == "missing_vector":
        (mem / "chroma.sqlite3").unlink()
    else:
        (mem / "user_profile.json").unlink()
    for _ in range(3):
        res = S.take_snapshot(home, snaps, "t", keep=2)
        assert res["ok"] is False and res["path"] is None, res
        assert any(f"the {name} store" in p and "held" in p for p in res["problems"]), res["problems"]
    left = sorted(p.name for p in snaps.iterdir())
    assert left == sorted(Path(g["path"]).name for g in good)                 # both good ones, no .partial


def test_v3_the_store_record_alone_is_a_baseline(tmp_path):
    """World where it fails: no snapshot was ever taken (or the backups are elsewhere) — the store-size record
    says the graph held 8 edges, it holds none, and the first snapshot publishes the empty store as verified."""
    from ghost_agent.memory import snapshot as S
    home, mem = _home(tmp_path)
    assert _note(mem) == []
    open(mem / "knowledge_graph.db", "w").close()
    res = S.take_snapshot(home, tmp_path / "snaps", "t")
    assert res["ok"] is False and res["path"] is None
    assert any("the graph store" in p and "held 8 (the store-size record)" in p for p in res["problems"]), res
    # r2 (S2-m1): refused before the copy — nothing is written, not even the folder
    assert not (tmp_path / "snaps").exists() or list((tmp_path / "snaps").iterdir()) == []


def test_v3_a_wiped_memory_folder_is_caught_by_the_last_snapshot(tmp_path):
    """World where it fails: the store-size record lives in the memory folder — when the folder is lost the
    record goes with it, the stores boot empty, and the empty copy is published as verified."""
    from ghost_agent.memory import snapshot as S
    import shutil
    home, mem = _home(tmp_path)
    snaps = tmp_path / "snaps"
    _note(mem)
    assert S.take_snapshot(home, snaps, "t")["ok"]
    shutil.rmtree(mem)
    mem.mkdir()
    ProfileMemory(mem)                                    # a boot: the default profile, empty stores
    GraphMemory(mem), EpisodicMemory(mem)
    store_watch.note(mem, {"graph": 0, "episodes": 0, "profile": 0})          # …and it notes the new sizes
    res = S.take_snapshot(home, snaps, "t")
    assert res["ok"] is False and any("the last snapshot" in p for p in res["problems"]), res
    assert len([p for p in snaps.iterdir()]) == 1


def test_v3_a_fresh_install_and_an_accepted_loss_are_snapshotted(tmp_path):
    """World where it fails: the guard refuses the empty stores of a new install, or keeps refusing after the
    operator accepted the loss (`--accept-empty`) — no snapshot is ever taken again."""
    from ghost_agent.memory import snapshot as S
    fresh = tmp_path / "fresh"
    (fresh / "system" / "memory").mkdir(parents=True)
    ProfileMemory(fresh / "system" / "memory"), GraphMemory(fresh / "system" / "memory")
    assert S.take_snapshot(fresh, tmp_path / "fsnaps", "t")["ok"]
    assert S.take_snapshot(fresh, tmp_path / "fsnaps", "t")["ok"]             # …with an empty one before it too

    home, mem = _home(tmp_path)
    snaps = home / "system" / "backups"
    _note(mem)
    assert S.take_snapshot(home, None, "t")["ok"]
    with sqlite3.connect(mem / "knowledge_graph.db") as c:
        c.execute("DELETE FROM triplets")
    c.close()
    assert S.take_snapshot(home, None, "t")["ok"] is False
    store_watch.note(mem, {"graph": 0})                                       # the watch alarms and keeps its record
    assert store_watch.forget_known(mem, "graph") is True                     # the operator accepts
    res = S.take_snapshot(home, None, "t")
    assert res["ok"], res
    assert json.loads((Path(res["path"]) / "MANIFEST.json").read_text())["stores"]["graph"] == 0
    assert len([p for p in snaps.iterdir() if p.is_dir()]) == 2


def test_v3_a_lost_folder_can_be_accepted_too(tmp_path):
    """World where it fails: with the record gone, `--accept-empty` answers "nothing to accept" and the refusal
    against the last snapshot can never be ended."""
    from ghost_agent.memory import snapshot as S
    import shutil
    home, mem = _home(tmp_path)
    _note(mem)
    assert S.take_snapshot(home, None, "t")["ok"]
    shutil.rmtree(mem)
    mem.mkdir()
    ProfileMemory(mem)
    assert S.take_snapshot(home, None, "t")["ok"] is False
    assert store_watch.forget_known(mem, "weather") is False                  # not a store that held anything
    for name in ("graph", "episodes", "profile"):
        assert store_watch.forget_known(mem, name) is True, name
    assert S.take_snapshot(home, None, "t")["ok"]


def test_v3_restore_refuses_a_snapshot_whose_stores_are_empty(tmp_path):
    """World where it fails: restore accepts a snapshot whose graph is a 0-byte file where its own manifest says
    it held 8 edges, and puts the empty store in the live folder's place."""
    from ghost_agent.memory import snapshot as S
    from ghost_agent.memory.store_lock import release_writer_lock
    home, mem = _home(tmp_path)
    snap = Path(S.take_snapshot(home, tmp_path / "snaps", "t")["path"])
    open(snap / "memory" / "knowledge_graph.db", "w").close()
    (snap / "memory" / "episodic_memory.db").unlink()
    try:
        res = S.restore_memory(home, snap)
    finally:
        release_writer_lock(mem)
    assert res["ok"] is False
    assert any("graph store is empty or missing" in p and "held 8" in p for p in res["problems"]), res
    assert any("episodes store" in p for p in res["problems"])
    assert GraphMemory(mem).count_edges() == 8 and not list((home / "system").glob("memory.broken-*"))
    assert not list((home / "system").glob("memory.restoring-*"))


# ═════════════════════════════════════════════════════════════════════════════
# V5 — the restored folder is locked by the process that restores it
# ═════════════════════════════════════════════════════════════════════════════
_TRY_LOCK = ("import sys; from ghost_agent.memory.store_lock import acquire_writer_lock, StoreLockedError\n"
             "try:\n    acquire_writer_lock(sys.argv[1], 'second'); print('ACQUIRED')\n"
             "except StoreLockedError: print('REFUSED')\n")


def _second_process(mem) -> str:
    env = dict(os.environ, PYTHONPATH=SRC, GHOST_HOME=tempfile.mkdtemp())
    return subprocess.run([sys.executable, "-c", _TRY_LOCK, str(mem)], env=env, capture_output=True, text=True,
                          timeout=60).stdout.strip()


def test_v5_a_second_process_cannot_take_the_restored_folder(tmp_path, monkeypatch):
    """World where it fails: the lock file is inside the folder that is moved aside, so the restored folder
    stands unlocked — a second process (the agent, started early) takes it while the copy runs and after."""
    from ghost_agent.memory import snapshot as S
    from ghost_agent.memory.store_lock import release_writer_lock
    import shutil
    home, mem = _home(tmp_path)
    snap = Path(S.take_snapshot(home, tmp_path / "snaps", "t")["path"])
    during = []
    real_copytree = shutil.copytree

    def _copy(src, dst, *a, **kw):
        out = real_copytree(src, dst, *a, **kw)
        during.append(_second_process(mem))               # the live folder, while the restore is under way
        return out
    monkeypatch.setattr(S.shutil, "copytree", _copy)
    try:
        res = S.restore_memory(home, snap)
        assert res["ok"], res
        assert during == ["REFUSED"]
        assert _second_process(mem) == "REFUSED"          # …and after the copy, until this process exits
        assert (mem / "store.writer.lock").read_text().startswith(f"pid {os.getpid()}")
        assert GraphMemory(mem).count_edges() == 8
    finally:
        release_writer_lock(mem)
    assert _second_process(mem) == "ACQUIRED"             # control: the probe can acquire a free folder


def test_v5_a_failed_copy_leaves_the_live_folder_where_it_is(tmp_path, monkeypatch):
    """World where it fails: the copy fails half-way and the live folder is gone (or a staging folder is left)."""
    from ghost_agent.memory import snapshot as S
    from ghost_agent.memory.store_lock import release_writer_lock
    home, mem = _home(tmp_path)
    snap = Path(S.take_snapshot(home, tmp_path / "snaps", "t")["path"])

    def _boom(src, dst, *a, **kw):
        Path(dst).mkdir()
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(S.shutil, "copytree", _boom)
    try:
        res = S.restore_memory(home, snap)
    finally:
        release_writer_lock(mem)
    assert res["ok"] is False and "live folder is unchanged" in res["problems"][0]
    assert GraphMemory(mem).count_edges() == 8
    assert sorted(p.name for p in (home / "system").iterdir()) == ["memory"]


# ═════════════════════════════════════════════════════════════════════════════
# V6 — correct_fragment
# ═════════════════════════════════════════════════════════════════════════════
def test_v6_a_correction_does_not_write_over_a_row_of_another_type():
    """World where it fails: the corrected text is already an `identity` row; the upsert merges the old auto
    row's metadata onto it — the identity row becomes type=auto (prunable) and superseded."""
    vm = _vm()
    vm.add("User location is Kos island", {"type": "identity", "timestamp": "2026-12-01T10:00:00Z"})
    vm.add("The user lives in Athens these days", {"type": "auto", "timestamp": "2026-11-01T10:00:00Z",
                                                    "superseded": "2026-12-01T10:00:00Z"})
    ok, detail = vm.correct_fragment("The user lives in Athens these days", "User location is Kos island")
    assert ok is False and "type 'identity'" in str(detail) and "nothing was changed" in str(detail)
    rows = vm.collection.get(include=["documents", "metadatas"])
    by_doc = dict(zip(rows["documents"], rows["metadatas"]))
    assert by_doc["User location is Kos island"]["type"] == "identity"
    assert not by_doc["User location is Kos island"].get("superseded")
    assert "The user lives in Athens these days" in by_doc                    # the old row was not deleted


def test_v6_a_corrected_superseded_note_is_current():
    """World where it fails: the old row's `superseded` mark is carried onto the corrected text, so the
    correction is hidden like the note it replaced."""
    vm = _vm()
    vm.add("The chess app is a single-file program", {"type": "auto", "timestamp": "2026-11-01T10:00:00Z",
                                                      "superseded": "2026-12-01T10:00:00Z", "source": "dream"})
    ok, detail = vm.correct_fragment("single-file program", "The chess app is a three-file program")
    assert ok, detail
    rows = vm.collection.get(include=["documents", "metadatas"])
    assert rows["documents"] == ["The chess app is a three-file program"]
    meta = rows["metadatas"][0]
    assert meta["type"] == "auto" and meta["source"] == "dream" and not meta.get("superseded")


def test_v6_a_correction_onto_a_superseded_row_of_the_same_type_clears_the_mark():
    """World where it fails: chroma MERGES metadata on upsert, so leaving the key out keeps the target row's own
    `superseded` mark and the correction stays hidden."""
    vm = _vm()
    vm.add("The boat is moored in Kos harbour", {"type": "auto", "timestamp": "2026-10-01T10:00:00Z",
                                                 "superseded": "2026-11-01T10:00:00Z"})
    vm.add("The boat is moored in Patras harbour", {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})
    ok, detail = vm.correct_fragment("The boat is moored in Patras harbour", "The boat is moored in Kos harbour")
    assert ok, detail
    rows = vm.collection.get(include=["documents", "metadatas"])
    assert rows["documents"] == ["The boat is moored in Kos harbour"] and not rows["metadatas"][0].get("superseded")


def test_v6_a_failed_write_does_not_lose_the_old_fragment(monkeypatch):
    """World where it fails: the old row is deleted first and the upsert then fails — the fragment is gone."""
    vm = _vm()
    vm.add("The chess app is a single-file program", {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})
    monkeypatch.setattr(vm.collection, "upsert", MagicMock(side_effect=RuntimeError("disk full")))
    ok, _detail = vm.correct_fragment("single-file program", "The chess app is a three-file program")
    assert ok is False
    assert vm.collection.get(include=["documents"])["documents"] == ["The chess app is a single-file program"]


# ═════════════════════════════════════════════════════════════════════════════
# V7 — a failed mirror sync and a failed refresh are failures
# ═════════════════════════════════════════════════════════════════════════════
def test_v7_sync_owner_field_raises_when_the_rows_cannot_be_read(monkeypatch):
    """World where it fails: the identity read fails and the sync answers (0, 0) — "nothing to do"."""
    from ghost_agent.memory.vector import MemoryWriteRefused
    vm = _vm()
    monkeypatch.setattr(vm.collection, "get", MagicMock(side_effect=RuntimeError("chroma is down")))
    with pytest.raises(MemoryWriteRefused, match="could not be read"):
        vm.sync_owner_field("location", "Kos")


def test_v7_the_profile_tool_names_the_lagging_mirror(tmp_path, monkeypatch):
    """World where it fails: `update_profile` reports the write as mirrored while the vector row was never
    written (the caller counts a mirror as lagging only when the sync raises)."""
    from ghost_agent.tools import memory as M
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    pm.update("root", "location", "Kos")
    real_get = vm.collection.get
    monkeypatch.setattr(vm.collection, "get", lambda *a, **kw: _raises()
                        if (kw.get("where") or {}).get("type") == "identity" else real_get(*a, **kw))
    lag = asyncio.run(M.sync_owner_mirrors("root", "location", pm, gm, vm))
    assert lag == ["vector"]
    monkeypatch.undo()
    assert asyncio.run(M.sync_owner_mirrors("root", "location", pm, gm, vm)) == []          # control


def test_v7_a_failed_refresh_is_not_reported_as_refreshed(monkeypatch, caplog):
    """World where it fails: the owner restates a superseded fact, the metadata update raises, `add` answers
    "refreshed" at DEBUG — the fact stays hidden and every caller reports it stored."""
    vm = _vm()
    text = "The user keeps the boat in Kos harbour"
    assert vm.add(text, {"type": "manual", "timestamp": "2026-10-01T10:00:00Z",
                         "superseded": "2026-11-01T10:00:00Z"}) == vm.ADD_STORED
    monkeypatch.setattr(vm.collection, "update", MagicMock(side_effect=RuntimeError("locked")))
    with caplog.at_level("WARNING", logger="GhostAgent"):
        res = vm.add(text, {"type": "manual", "timestamp": "2026-12-01T10:00:00Z"})
    assert res == vm.ADD_REFRESH_FAILED and res in vm.ADD_REFUSALS and res not in vm.ADD_LANDED
    assert res.startswith("refused") and "refresh FAILED" in caplog.text
    monkeypatch.undo()
    assert vm.add(text, {"type": "manual", "timestamp": "2026-12-01T10:00:00Z"}) == vm.ADD_REFRESHED


def test_v7_the_bus_reports_the_failed_refresh(monkeypatch):
    """World where it fails: a fact published through the bus answers vector "ok" for a refresh that failed."""
    from ghost_agent.core.bus import MemoryBus
    vm = _vm()
    text = "The user keeps the boat in Kos harbour"
    vm.add(text, {"type": "manual", "timestamp": "2026-10-01T10:00:00Z"})
    monkeypatch.setattr(vm.collection, "update", MagicMock(side_effect=RuntimeError("locked")))
    bus = MemoryBus(vector_memory=vm)
    out = asyncio.run(bus.publish_fact("manual", {"text": text, "metadata": {"type": "manual",
                                                                           "timestamp": "2026-12-01T10:00:00Z"}}))
    assert out.get("vector") == vm.ADD_REFRESH_FAILED and out.get("vector") != "ok"


# ═════════════════════════════════════════════════════════════════════════════
# V8 — a partial outline is not an outline
# ═════════════════════════════════════════════════════════════════════════════
def _doc_store(n=6):
    vm = _vm()
    chunks = [f"[manual.pdf] Part {1 + i // 2} \u203a Chapter {i + 1}\nbody text number {i} of the manual" for i in range(n)]
    ok, msg = vm.ingest_document("manual.pdf", chunks, _batch=True)
    assert ok, msg
    return vm


def test_v8_a_failed_page_raises_and_nothing_is_cached(monkeypatch, caplog):
    """World where it fails: the third page fails, the read stops at DEBUG, and the outline of the first two
    pages is returned as the document's — and cached for good by the tool."""
    from ghost_agent.memory.vector import OutlineReadError
    from ghost_agent.tools import memory as M
    vm = _doc_store()
    whole = vm.derive_document_outline("manual.pdf", page=2)
    assert whole["chunks"] == 6 and len([e for e in whole["entries"] if e[0] == 2]) == 6
    real_get = vm.collection.get
    monkeypatch.setattr(vm.collection, "get", lambda *a, **kw: _raises() if kw.get("offset") == 4 else real_get(*a, **kw))
    with caplog.at_level("WARNING", logger="GhostAgent"):
        with pytest.raises(OutlineReadError, match="past chunk 4"):
            vm.derive_document_outline("manual.pdf", page=2)
    assert "no outline was built" in caplog.text
    real_derive = vm.derive_document_outline
    vm.derive_document_outline = lambda fn: real_derive(fn, page=2)          # the tool reads in pages of 400
    out = asyncio.run(M.tool_document_outline(filename="manual.pdf", memory_system=vm))
    assert str(out).startswith("Error: could not read the outline of 'manual.pdf'")
    assert not vm.get_document_outline("manual.pdf")              # nothing cached
    monkeypatch.undo()
    out = asyncio.run(M.tool_document_outline(filename="manual.pdf", memory_system=vm))
    assert "Chapter 6" in str(out) and vm.get_document_outline("manual.pdf")["chunks"] == 6


def test_v8_the_read_holds_the_lock_across_its_pages(monkeypatch):
    """World where it fails: the lock is taken per page, so an ingest or delete of the same document runs between
    two pages and moves the offsets under the reader."""
    vm = _doc_store()
    real_get = vm.collection.get
    got_in = []

    def _writer():
        with vm._get_lock():
            got_in.append(time.time())

    def _slow_get(*a, **kw):
        if kw.get("offset") == 0:
            t = threading.Thread(target=_writer)
            t.start()
            _slow_get.thread = t
            time.sleep(0.15)
            _slow_get.after_first_page = time.time()
        if kw.get("offset") == 4:
            _slow_get.last_page = time.time()
        return real_get(*a, **kw)
    monkeypatch.setattr(vm.collection, "get", _slow_get)
    vm.derive_document_outline("manual.pdf", page=2)
    _slow_get.thread.join(5)
    assert got_in and got_in[0] >= _slow_get.last_page            # the writer got the lock only after the last page


# ═════════════════════════════════════════════════════════════════════════════
# V10 — the ingest dedup holds under the lock; dead code is gone
# ═════════════════════════════════════════════════════════════════════════════
def test_v10_two_ingests_of_one_file_write_it_once(monkeypatch):
    """World where it fails: the "authoritative dedup under the lock" lets go of the lock before the write takes
    it again — two ingests of the same file that both passed it both write their chunks. Here both threads are
    held between the dedup and the write until each has passed the dedup."""
    from ghost_agent.memory import vector as V
    vm = _vm()
    real_ts = V.get_utc_timestamp
    passed, seen, results = threading.Barrier(2, timeout=20), set(), {}

    def _ts():
        me = threading.current_thread().name
        if me in ("first", "second") and me not in seen:        # each ingest's own first call: after its dedup
            seen.add(me)
            passed.wait()
        return real_ts()
    monkeypatch.setattr(V, "get_utc_timestamp", _ts)

    def _ingest(name, text):
        results[name] = vm.ingest_document("notes.txt", [text])
    threads = [threading.Thread(target=_ingest, args=("first", "the first copy of the notes file"), name="first"),
               threading.Thread(target=_ingest, args=("second", "a second, different copy of the notes"), name="second")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert seen == {"first", "second"}                             # both were past the first dedup
    said = sorted(r[1] for r in results.values())
    assert all(r[0] is True for r in results.values())
    assert said[0] == "Skipped: 'notes.txt' is already ingested." and said[1].startswith("Successfully ingested")
    assert len(vm.collection.get(where={"source": "notes.txt"}, include=["documents"])["documents"]) == 1


def test_v10_a_streamed_ingest_still_appends_its_batches():
    """World where it fails: the check inside the lock refuses the second batch of a streaming ingest."""
    vm = _vm()
    assert vm.ingest_document("big.pdf", ["[big.pdf] A\nfirst batch of the big file"], _batch=True)[0]
    ok, msg = vm.ingest_document("big.pdf", ["[big.pdf] B\nsecond batch of the big file"], _batch=True)
    assert ok and "Successfully" in msg
    assert len(vm.collection.get(where={"source": "big.pdf"})["ids"]) == 2


def test_v10_the_semantic_delete_is_gone():
    """World where it fails: `delete_by_query` (a semantic top-1 delete over every non-document row, identity
    and episode rows included) is still callable on the store."""
    vm = _vm()
    vm.add("User location is Kos island", {"type": "identity", "timestamp": "2026-12-01T10:00:00Z"})
    for name in ("delete_by_query", "bump_helpful"):
        assert not callable(getattr(vm, name, None)), name
    assert vm.collection.count() == 1


# ═════════════════════════════════════════════════════════════════════════════
# ROUND 2 — defects inside the round-1 fixes (S2-M1, S2-m1 … S2-m8)
# ═════════════════════════════════════════════════════════════════════════════
def _forget_tool(tmp_path, target, gm, ep):
    """The model-facing forget, whole: its `_family_person` decision drives the graph AND the episode leg."""
    from ghost_agent.tools import memory as M
    from tests.test_memory_producers_rereview import _Vec
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Stavros")
    return str(asyncio.run(M.tool_unified_forget(target, tmp_path / "nosb", _Vec(), pm, gm, episodic_memory=ep)))


# (the word asked for, the family-word field that merely CONTAINS it: predicate, value)
S2M1_NOT_FAMILY = [
    ("kos", "HAS_KIDS_SCHOOL", "montessori kos"),                 # the five of the finding
    ("black", "HAS_PET", "a black cat named pixel"),
    ("acme", "HAS_WORK_PARTNER", "acme ltd"),
    ("markos", "HAS_FAMILY_DOCTOR", "dr markos"),
    ("papadopoulou", "HAS_SISTER", "elena papadopoulou"),         # a surname names the family, not her
    ("blue", "HAS_PARTNER_COMPANIES", "kos ferries, blue star"),
    ("kos", "HAS_PARTNER_COMPANIES", "kos ferries, blue star"),   # first word, but a list and not a relation field
    ("montessori", "HAS_KIDS_SCHOOL", "montessori kos"),          # first word, but the field is the school
    ("cat", "HAS_PET", "a black cat named pixel"),
    ("black", "HAS_PET", "black cat"),                            # a pet's field holds a description
    ("maria", "HAS_DAUGHTER", "anna maria"),                      # not the first word
    ("athens", "HAS_MOTHER", "athens general hospital ward"),     # four words: not a name
    ("kos", "HAS_FATHER_ADDRESS", "kos town"),
    ("kedros", "HAS_WIFE", "kedros, the publisher"),              # a comma: not a name
    ("elena", "HAS_YOUNGER_SISTER", "elena papadopoulou"),        # the price: a qualified relation needs the whole value
    ("ferry", "HAS_FAMILY", "ferry people"),
]
S2M1_FAMILY = [
    ("elena", "HAS_WIFE", "elena papadopoulou"), ("elena", "MARRIED_TO", "elena papadopoulou"),
    ("Elena", "HAS_WIFE_NAME", "Elena Papadopoulou"), ("kosmas", "HAS_SONS", "kosmas vlachos"),
    ("anna", "HAS_DAUGHTER", "anna maria"), ("markos", "HAS_BROTHER", "markos"),
    ("elena papadopoulou", "HAS_SISTER", "elena papadopoulou"), ("ελενα", "HAS_WIFE", "Έλενα Παπαδοπούλου"),
    ("pixel", "HAS_PET", "pixel"), ("bruno the dog", "HAS_PETS", "bruno the dog"),
    ("montessori kos", "HAS_KIDS_SCHOOL", "montessori kos"),      # the whole value, as before round 1
    ("elena", "HAS_YOUNGER_SISTER", "elena"), ("stella", "HAS_PARTNER", "stella"),
]


@pytest.mark.parametrize("asked,pred,value", S2M1_NOT_FAMILY)
def test_s2m1_a_word_inside_a_family_field_is_not_a_family_member(tmp_path, asked, pred, value):
    """World where it fails: any whole word of any value under a predicate with a family word in it is "family":
    `HAS_KIDS_SCHOOL "montessori kos"` + forget "kos" removes `user LIVES_IN kos` and every episode naming Kos."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": pred, "object": value},
                     {"subject": "user", "predicate": "LIVES_IN", "object": asked},
                     {"subject": value, "predicate": "KNOWN_FOR", "object": "something"}], raw=True)
    em = EpisodicMemory(tmp_path)
    em.record_episode(f"we talked about {asked} on the phone", outcome="ok", success=True)
    assert gm.owner_family_nodes(asked) == set() and not gm.is_owner_family(asked)
    doomed, kept = gm.preview_forget_entity(asked)
    assert doomed == [] and kept == [("user", "LIVES_IN", asked)]
    before = sorted(r[:3] for r in _rows(gm))
    out = _forget_tool(tmp_path, asked, gm, em)                    # the tool's own family decision
    assert sorted(r[:3] for r in _rows(gm)) == before, out
    assert em.count() == 1 and "kept" in out and "Forgot" not in out


@pytest.mark.parametrize("asked,pred,value", S2M1_FAMILY)
def test_s2m1_the_family_member_is_still_family(tmp_path, asked, pred, value):
    """World where it fails: the narrowing drops the first name (or the whole value) of a person the owner is
    related to, and "forget Elena" keeps her edges and episodes."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": pred, "object": value}], raw=True)
    gm.add_triplets([{"subject": value, "predicate": "WORKS_AT", "object": "kedros"}])
    em = EpisodicMemory(tmp_path)
    em.record_episode(f"what did {asked} say about the trip", outcome="ok", success=True)
    em.record_episode("the weather in the harbour", outcome="ok", success=True)
    assert len(gm.owner_family_nodes(asked)) == 1
    doomed, kept = gm.preview_forget_entity(asked)
    assert len(doomed) == 2 and kept == []
    out = _forget_tool(tmp_path, asked, gm, em)
    assert _rows(gm) == [] and em.count() == 1 and "Forgot 1 episode" in out


def test_s2m1_the_relation_may_point_at_the_owner(tmp_path):
    """World where it fails: only `user HAS_x name` is read, and `markos vlachos FATHER_OF user` is nobody."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "markos vlachos", "predicate": "FATHER_OF", "object": "user"},
                     {"subject": "acme ltd", "predicate": "WORK_PARTNER_OF", "object": "user"}], raw=True)
    assert gm.owner_family_nodes("markos") == {"markos vlachos"} and gm.owner_family_nodes("acme") == set()


@pytest.mark.parametrize("pred,is_name", [
    ("HAS_WIFE", True), ("WIFE", True), ("IS_WIFE", True), ("MARRIED_TO", True), ("IS_MARRIED_TO", True),
    ("HAS_WIFE_NAME", True), ("HAS_SONS", True), ("MOTHER_OF", True), ("HAS_PARTNERS", True), ("HAS_SIBLINGS", True),
    ("HAS_CHILDREN", True),
    ("HAS_KIDS_SCHOOL", False), ("HAS_FAMILY_DOCTOR", False), ("HAS_WORK_PARTNER", False),
    ("HAS_PARTNER_COMPANIES", False), ("HAS_WIFE_BIRTHDAY", False), ("HAS_PET", False), ("HAS_PETS", False),
    ("HAS_FAMILY", False), ("HAS_FRIEND", False), ("LIVES_IN", False), ("HAS_SON_NAME_DAY", False), ("", False),
    ("HAS_EX_WIFE", False), ("NAME", False), ("HAS_NAME", False),
])
def test_s2m1_which_fields_hold_a_persons_name(pred, is_name):
    """World where it fails: a field that only has a relation word somewhere in its key is read as "her name"."""
    assert GraphMemory._is_person_name_field(pred, "elena papadopoulou") is is_name


@pytest.mark.parametrize("value,is_name", [
    ("elena", True), ("Elena Papadopoulou", True), ("anna maria vlachou", True), ("Έλενα  Παπαδοπούλου", True),
    ("anna maria eleni vlachou", False), ("elena, kosmas", False), ("elena; kosmas", False), ("orbit 7 crew", False),
    ("elena 2", False), ("", False), ("   ", False), ("a black cat named pixel", False),
])
def test_s2m1_which_values_are_a_short_name(value, is_name):
    """World where it fails: a list, a description or a value with a number in it is read as one person's name."""
    assert GraphMemory._is_person_name_field("HAS_WIFE", value) is is_name


def test_s2m8_every_plural_relation_word_is_family(tmp_path):
    """World where it fails: PARTNERS (or another plural) is missing from the family words — the round-1 test
    enumerated the set itself, so a word removed from it was not missed. `relationships.partners = ["Stella"]`
    mirrors as `user HAS_PARTNERS stella`."""
    gm = GraphMemory(tmp_path)
    for i, tok in enumerate(["PARTNERS", "SIBLINGS", "CHILDREN", "KIDS", "SONS", "DAUGHTERS", "PARENTS", "BROTHERS",
                             "SISTERS", "PETS", "PARTNER", "SPOUSE", "WIFE", "HUSBAND", "MOTHER", "FATHER", "PET"]):
        gm.add_triplets([{"subject": "user", "predicate": f"HAS_{tok}", "object": f"person{i:02d}x"}], raw=True)
        assert gm.is_owner_family(f"person{i:02d}x"), tok


# ── S2-m1 — the owner's own reset / forget does not stop the snapshots ───────
def _recorded(mem, name):
    return json.loads((Path(mem) / store_watch.FILE_NAME).read_text()).get(name, {}).get("count")


def _live_counts(mem):
    from ghost_agent.memory.snapshot import store_counts_of
    return {k: v for k, v in store_counts_of(mem).items() if v is not None}


def test_s2m1_reset_all_does_not_stop_the_snapshots(tmp_path):
    """World where it fails: the owner's `reset_all` empties the vector store, the graph and the episodes; the
    store-size record still says they held rows, so every later snapshot is refused ("the graph store is EMPTY
    but held 8") and the watch alarms at each idle pass — until an operator runs --accept-empty for each."""
    from ghost_agent.memory import snapshot as S
    from ghost_agent.memory.store_lock import release_writer_lock
    from ghost_agent.tools import memory as M
    from ghost_agent.utils.logging import request_id_context
    home, mem = _home(tmp_path)
    vm = VectorMemory(mem, "http://mock-url")
    try:
        vm.ingest_document("kos.txt", [f"[kos.txt] part {i}\nElena went to Kos, day {i}" for i in range(7)])
        gm, em = GraphMemory(mem), EpisodicMemory(mem)
        assert store_watch.note(mem, _live_counts(mem)) == []
        assert store_watch.known(mem, "vector") == 7 and store_watch.known(mem, "graph") == 8
        assert S.take_snapshot(home, tmp_path / "snaps", "t")["ok"]
        tok = request_id_context.set("req-reset")
        try:
            out = asyncio.run(M.tool_knowledge_base(action="reset_all", memory_system=vm, graph_memory=gm,
                                                    episodic_memory=em))
        finally:
            request_id_context.reset(tok)
        assert "Wiped" in str(out), out
        assert gm.count_edges() == 0 and em.count() == 0 and vm.collection.count() == 0
        res = S.take_snapshot(home, tmp_path / "snaps", "t")              # no idle pass ran in between
        assert res["ok"], res
        assert store_watch.note(mem, _live_counts(mem)) == []             # …and the watch does not alarm
        assert S.take_snapshot(home, tmp_path / "snaps", "t")["ok"]
    finally:
        release_writer_lock(mem)


def test_s2m1_forgetting_the_last_rows_does_not_stop_the_snapshots(tmp_path):
    """World where it fails: the owner forgets the one person all six episodes and all eight edges name; the
    stores are empty on purpose and the next snapshot is refused."""
    from ghost_agent.memory import snapshot as S
    home = tmp_path / "home"
    mem = home / "system" / "memory"
    mem.mkdir(parents=True)
    pm = ProfileMemory(mem)
    for k, v in (("name", "Stavros"), ("location", "Kos"), ("company", "Kedros"), ("car", "Fiat"), ("boat", "Meltemi")):
        pm.update("root", k, v)
    gm, em = GraphMemory(mem), EpisodicMemory(mem)
    gm.add_triplets([{"subject": "markos", "predicate": "LIKES", "object": f"thing {i}"} for i in range(8)], raw=True)
    for i in range(6):
        em.record_episode(f"what Markos said, part {i}", outcome="ok", success=True)
    assert store_watch.note(mem, _live_counts(mem)) == []
    assert S.take_snapshot(home, tmp_path / "snaps", "t")["ok"]
    assert gm.forget_entity("markos")[0] == 8 and em.forget_mentions("markos") == 6
    res = S.take_snapshot(home, tmp_path / "snaps", "t")
    assert res["ok"], res
    assert store_watch.note(mem, _live_counts(mem)) == []


@pytest.mark.parametrize("how", ["delete_edge", "delete_by_target", "forget_project", "wipe_all", "delete_episodes",
                                 "episodes_wipe", "delete_document", "delete_document_alone", "delete_fragment"])
def test_s2m1_every_owner_delete_tells_the_watch_once_the_store_is_empty(tmp_path, how):
    """World where it fails: one of the stores' own delete paths empties its store without a word to the watch
    — the record still holds the old size, and the snapshot is refused. Enumerates the delete paths."""
    name = {"delete_edge": "graph", "delete_by_target": "graph", "forget_project": "graph", "wipe_all": "graph",
            "delete_episodes": "episodes",
            "episodes_wipe": "episodes", "delete_document": "vector", "delete_document_alone": "vector",
            "delete_fragment": "vector"}[how]
    from ghost_agent.memory.store_lock import release_writer_lock
    try:
        if name == "graph":
            gm = GraphMemory(tmp_path)
            who = "project abc123def456" if how == "forget_project" else "markos"
            gm.add_triplets([{"subject": who, "predicate": "LIKES", "object": f"thing {i}"} for i in range(6)], raw=True)
            store_watch.note(tmp_path, {"graph": 6})
            if how == "delete_edge":
                for i in range(5):
                    gm.delete_edge("markos", "LIKES", f"thing {i}")
                assert _recorded(tmp_path, "graph") < store_watch.ALARM_FROM                 # r3: the record follows the deletes
                gm.delete_edge("markos", "LIKES", "thing 5")
            elif how == "delete_by_target":
                gm.delete_by_target("markos")
            elif how == "forget_project":
                assert gm.forget_project("abc123def456") == 6
            else:
                gm.wipe_all()
        elif name == "episodes":
            em = EpisodicMemory(tmp_path)
            for i in range(6):
                em.record_episode(f"question {i}", outcome="ok", success=True)
            store_watch.note(tmp_path, {"episodes": 6})
            ids = [r["id"] for r in em.get_recent(10)] if hasattr(em, "get_recent") else list(range(1, 7))
            if how == "delete_episodes":
                em.delete_episodes(ids[:5])
                assert _recorded(tmp_path, "episodes") < store_watch.ALARM_FROM
                em.delete_episodes(ids[5:])
            else:
                em.wipe_all()
        else:
            vm = VectorMemory(tmp_path, "http://mock-url")
            if how == "delete_document_alone":
                vm.ingest_document("kos.txt", [f"[kos.txt] part {i}\nElena went to Kos, day {i}" for i in range(6)])
                store_watch.note(tmp_path, {"vector": 6})
                vm.delete_document_by_name("kos.txt")
            elif how == "delete_document":
                vm.ingest_document("kos.txt", [f"[kos.txt] part {i}\nElena went to Kos, day {i}" for i in range(6)])
                vm.add("The boat is moored in Kos harbour", {"type": "manual", "timestamp": "2026-12-01T10:00:00Z"})
                store_watch.note(tmp_path, {"vector": 7})
                vm.delete_document_by_name("kos.txt")
                assert _recorded(tmp_path, "vector") == 1                # a note remains
                vm.delete_fragment("The boat is moored in Kos harbour")
            else:
                # r3 (T3-B1): six real rows. The round-2 test recorded 6 over a store that held ONE row and
                # expected the one delete to be accepted — the defect itself (a store that lost five rows)
                for i in range(6):
                    vm.add(f"The boat number {i} is moored in Kos harbour",
                           {"type": "manual", "timestamp": "2026-12-01T10:00:00Z"})
                store_watch.note(tmp_path, {"vector": 6})
                for i in range(6):
                    assert vm.delete_fragment(f"The boat number {i} is moored in Kos harbour")[0]
        assert store_watch.known(tmp_path, name) == 0
        # r3: emptied in ONE step from the alarm floor or above, the time is stamped; emptied row by row the
        # record simply reached the floor on the way down (no snapshot here that would need the stamp)
        if how not in ("delete_edge", "delete_episodes", "delete_document", "delete_fragment"):
            assert store_watch.accepted_at(tmp_path, name) > 0
        assert store_watch.note(tmp_path, {name: 0}) == []
    finally:
        release_writer_lock(tmp_path)


def test_s2m1_a_wipe_is_accepted_against_the_last_snapshot_too(tmp_path):
    """World where it fails: the store-size record is gone (or never held this store) and only the last
    snapshot's own counts know the graph held 8 edges — the owner's wipe is refused against those."""
    from ghost_agent.memory import snapshot as S
    home, mem = _home(tmp_path)
    assert S.take_snapshot(home)["ok"]                               # system/backups, the default place
    assert not (mem / store_watch.FILE_NAME).exists()
    GraphMemory(mem).wipe_all()
    assert store_watch.accepted_at(mem, "graph") > 0
    stamp = (mem / store_watch.FILE_NAME).read_text()
    GraphMemory(mem).wipe_all()                                      # already accepted: not stamped again
    assert (mem / store_watch.FILE_NAME).read_text() == stamp
    res = S.take_snapshot(home)
    assert res["ok"], res


def test_s2m1_a_store_that_lost_its_rows_some_other_way_still_alarms(tmp_path):
    """World where it fails: the acceptance is given to any empty store — a file that was truncated (no delete
    of the owner's ran) stops alarming and its empty snapshot is published."""
    from ghost_agent.memory import snapshot as S
    home, mem = _home(tmp_path)
    assert _note(mem) == []
    open(mem / "knowledge_graph.db", "w").close()
    assert any("graph store" in ln for ln in store_watch.note(mem, {"graph": 0}))
    assert S.take_snapshot(home, tmp_path / "snaps", "t")["ok"] is False
    assert store_watch.removed_on_purpose(mem, "_accepted", 9, 0) is False


def test_s2m1_an_emptied_store_with_nothing_on_record_writes_nothing(tmp_path):
    """World where it fails: every forget on a small or new store writes an acceptance stamp — a file appears in
    a memory folder that had none, and a stamp newer than any snapshot hides a later real loss."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "markos", "predicate": "LIKES", "object": "chess"}], raw=True)
    gm.wipe_all()
    assert not (tmp_path / store_watch.FILE_NAME).exists()
    assert store_watch.removed_on_purpose(tmp_path, "graph", 1, 0) is False


def test_s2m1_an_empty_store_can_be_accepted_without_waiting_for_the_watch(tmp_path):
    """World where it fails: `--accept-empty` needs the alarm mark that only the watch's next pass sets — and
    never sets for a store the running agent no longer counts (here: the fact ledger). The snapshot counts the
    files and refuses; the acceptance is refused too: a dead end."""
    from ghost_agent.memory import snapshot as S
    home, mem = _home(tmp_path)
    store_watch.note(mem, dict(_live_counts(mem), **{"fact ledger": 12}))
    res = S.take_snapshot(home, tmp_path / "snaps", "t")
    assert res["ok"] is False and any("fact ledger" in p for p in res["problems"])
    assert store_watch.forget_known(mem, "graph") is False                # holds its rows: not accepted
    assert store_watch.forget_known(mem, "fact ledger") is True
    assert S.take_snapshot(home, tmp_path / "snaps", "t")["ok"]


def test_s2m1_a_refused_snapshot_copies_nothing(tmp_path, monkeypatch):
    """World where it fails: the emptiness check runs on the finished copy — a refused snapshot copies and
    verifies the whole tree first, at every attempt."""
    from ghost_agent.memory import snapshot as S
    home, mem = _home(tmp_path)
    assert _note(mem) == []
    copies = []
    real = S._copy_tree
    monkeypatch.setattr(S, "_copy_tree", lambda *a, **k: (copies.append(1), real(*a, **k))[1])
    assert S.take_snapshot(home, tmp_path / "snaps", "t")["ok"] and copies == [1]
    open(mem / "knowledge_graph.db", "w").close()
    res = S.take_snapshot(home, tmp_path / "snaps", "t")
    assert res["ok"] is False and "in the live folder" in res["problems"][0] and copies == [1]
    assert S.refusal_before_copy(home, tmp_path / "snaps") == res["problems"]
    assert [p.name for p in (tmp_path / "snaps").iterdir() if p.name.endswith(".partial")] == []


def test_s2m1_the_idle_pass_says_a_refusal_once_and_starts_no_copy(tmp_path, monkeypatch):
    """World where it fails: every idle pass starts the child process (a full copy, the vector writers paused)
    and logs the same ERROR — for as long as the store stays empty."""
    from ghost_agent.core import dream as D
    from ghost_agent.memory import snapshot as S
    home, mem = _home(tmp_path)
    assert _note(mem) == []
    started, said = [], []
    monkeypatch.setattr(S, "take_snapshot_isolated",
                        lambda *a, **k: (started.append(1), S.take_snapshot(a[0], a[1], a[2]))[1])
    monkeypatch.setattr(D, "pretty_log", lambda title, text="", **k: said.append((title, text, k.get("level"))))
    monkeypatch.setattr(D, "_SNAPSHOT_REFUSAL", {})
    monkeypatch.delenv("GHOST_SNAPSHOTS", raising=False)
    ctx = MagicMock()
    ctx.memory_dir = mem
    assert asyncio.run(D.Dreamer(ctx)._maybe_snapshot()).startswith("snapshot ") and started == [1]
    for p in (home / "system" / "backups").iterdir():                    # the snapshot is a day old
        os.utime(p, (time.time() - 90000, time.time() - 90000))
    open(mem / "knowledge_graph.db", "w").close()
    said.clear()
    for _ in range(3):
        assert asyncio.run(D.Dreamer(ctx)._maybe_snapshot()) == "store snapshot FAILED"
    assert started == [1]
    refusals = [s for s in said if s[0] == "Store Snapshot" and "NOT taken" in s[1]]
    assert len(refusals) == 1 and refusals[0][2] == "ERROR" and "graph store" in refusals[0][1]
    D._SNAPSHOT_REFUSAL["at"] = time.time() - D.Dreamer.SNAPSHOT_EVERY_S - 1      # a day later it is said again
    asyncio.run(D.Dreamer(ctx)._maybe_snapshot())
    assert len([s for s in said if "NOT taken" in s[1]]) == 2


def test_s2_what_a_restore_set_aside_is_not_copied_into_later_snapshots(tmp_path):
    """World where it fails: `memory.broken-<time>` (the whole old store, left beside the live one by a restore)
    is copied into every later snapshot — each snapshot doubles."""
    from ghost_agent.memory import snapshot as S
    from ghost_agent.memory.store_lock import release_writer_lock
    home, mem = _home(tmp_path)
    snap = Path(S.take_snapshot(home, tmp_path / "snaps", "t")["path"])
    try:
        res = S.restore_memory(home, snap)
        assert res["ok"] and Path(res["set_aside"]).is_dir()
        (home / "system" / "memory.restoring-20261201T000000Z-1").mkdir()
        (home / "system" / "memory.restoring-20261201T000000Z-1" / "user_profile.json").write_text("{}")
        later = Path(S.take_snapshot(home, tmp_path / "snaps", "t")["path"])
    finally:
        release_writer_lock(mem)
    assert sorted(p.name for p in later.iterdir() if p.is_dir()) == ["memory"]
    assert (later / "memory" / "knowledge_graph.db").exists()


# ── S2-m2 — a confirmed merge pair has its own list ─────────────────────────
def test_s2m2_a_confirmed_pair_is_merged_again_in_the_decided_direction(tmp_path):
    """World where it fails: the "yes" pair is written into the REJECTED list — the returning spelling is never
    proposed again and stays a second node; or it is proposed the other way round once the returning spelling
    has more edges."""
    gm = _graph(tmp_path, ["kubernetes", "kubernete"])
    assert gm.record_decided_merge_pairs([("kubernete", "kubernetes")]) == 1
    assert gm.load_rejected_merge_pairs() == set()
    assert json.loads((tmp_path / "graph_merge_confirmed.json").read_text()) == [["kubernete", "kubernetes"]]
    for i in range(4):                                             # the misspelling now has MORE edges
        gm.add_triplets([{"subject": "kubernete", "predicate": "RUNS", "object": f"pod {i}"}])
    assert gm.propose_merge_candidates() == [{"old_node": "kubernete", "new_node": "kubernetes", "kind": "safe"}]
    assert gm.record_decided_merge_pairs([("kubernete", "kubernetes")]) == 0       # known: not written twice
    # (old, new) as decided, not in alphabetical order
    (tmp_path / "b").mkdir()
    g2 = _graph(tmp_path / "b", ["postgresql", "postgresqll"])
    g2.record_decided_merge_pairs([("postgresqll", "postgresql")])
    for i in range(4):
        g2.add_triplets([{"subject": "postgresqll", "predicate": "RUNS", "object": f"db {i}"}])
    assert g2.propose_merge_candidates() == [{"old_node": "postgresqll", "new_node": "postgresql", "kind": "safe"}]


def test_s2m2_a_rejected_pair_is_still_not_proposed(tmp_path):
    """World where it fails: the two lists are mixed up and a "no" comes back as a merge."""
    gm = _graph(tmp_path, ["kubernetes", "kubernete"])
    assert gm.record_rejected_merge_pairs([("kubernete", "kubernetes")]) == 1
    assert gm.propose_merge_candidates() == [] and gm.load_confirmed_merge_pairs() == {}


@pytest.mark.parametrize("how", ["forget", "wipe"])
def test_s2m2_forget_takes_the_name_out_of_the_confirmed_list_too(tmp_path, how):
    """World where it fails: a forgotten name stays in a file beside the graph (the confirmed list is not
    cleaned by forget / reset)."""
    gm = _graph(tmp_path, ["markos vlachos", "markos vlachoss", "kubernetes", "kubernete"])
    gm.record_decided_merge_pairs([("markos vlachoss", "markos vlachos"), ("kubernete", "kubernetes")])
    if how == "forget":
        gm.forget_entity("markos vlachos")
        assert list(gm.load_confirmed_merge_pairs()) == [("kubernete", "kubernetes")]
    else:
        gm.wipe_all()
        assert not (tmp_path / "graph_merge_confirmed.json").exists()
    assert "markos" not in ((tmp_path / "graph_merge_confirmed.json").read_text()
                            if (tmp_path / "graph_merge_confirmed.json").exists() else "")


# ── S2-m3 — three shapes of a mention the narrowing lost ────────────────────
S2M3_MUST = [
    ("elena", "Elenas Geburtstag ist morgen"), ("kosmas", "open the file kosmas2.txt"), ("kosmas", "Kosmas2 is ready"),
    ("elena papadopoulou", "Η Έλενα Papadopoulou ήρθε"), ("Έλενα Papadopoulou", "Elena Papadopoulou called"),
    ("markos", "Markos's and MARKOS2"), ("rene", "Renés Auto"), ("elena papadopoulou", "της Έλενας Papadopoulou"),
    ("kosmas vlachos", "Kosmas  Vlachos called"), ("elena", "ELENAS list"),
]
S2M3_MUST_NOT = [
    ("elena", "the elenas of this world"), ("rose", "the roses need water"), ("mark", "the marks were good"),
    ("kosmas", "kosmas2x"), ("kosmas", "kosmashop has a sale"), ("tony", "see you tonight at eight"),
    ("elena papadopoulou", "Elena met Markos Papadopoulou"), ("elena papadopoulou", "Έλενα, Papadopoulou"),
    ("elena papadopoulou", "Papadopoulou Elena"), ("elena papadopoulou", "Eleni Papadopoulou called"),
    ("anna", "Annas2"), ("elena vlachou", "Η Έλενα Papadopoulou ήρθε"), ("chris", "the crisis meeting ran long"),
]


@pytest.mark.parametrize("target,stored", S2M3_MUST)
def test_s2m3_three_shapes_of_a_mention_are_found_again(tmp_path, target, stored):
    """World where it fails: a Latin name matches a Latin word only whole, so "Elenas Geburtstag", "kosmas2.txt"
    and the two-script "Η Έλενα Papadopoulou" survive "forget Elena / Kosmas / Elena Papadopoulou"."""
    em = EpisodicMemory(tmp_path)
    em.record_episode(stored, outcome="ok", success=True)
    assert em.count_mentions(target) == 1


@pytest.mark.parametrize("target,stored", S2M3_MUST_NOT)
def test_s2m3_and_nothing_wider(tmp_path, target, stored):
    """World where it fails: the three shapes are a general "s or digits or any order" allowance, and "forget
    Rose" deletes the episode about the roses."""
    em = EpisodicMemory(tmp_path)
    em.record_episode(stored, outcome="ok", success=True)
    assert em.count_mentions(target) == 0


# ── S2-m4 / S2-m5 — scratchpad ──────────────────────────────────────────────
def test_s2m4_runtime_keys_do_not_take_turns_on_a_pad_full_of_notes(tmp_path):
    """World where it fails: with the pad full of the owner's notes there is room for ONE runtime key — a second
    session's state note deletes the first session's, a turn checkpoint deletes both."""
    db = tmp_path / "scratchpad.db"
    sp = Scratchpad(max_entries=5, persist_path=db)
    for i in range(5):
        sp.set(f"note{i}", "v")
    sp.set("_state_of_work:sessA", {"text": "did X"}, namespace=None)
    sp.set("_checkpoint_t15", "c", namespace="req:abc")
    sp.set("_state_of_work:sessB", {"text": "did Y"}, namespace=None)
    sp.set("job-output", "result", namespace="bg")
    assert sp.get("_state_of_work:sessA") == {"text": "did X"} and sp.get("_state_of_work:sessB") == {"text": "did Y"}
    assert sp.get("_checkpoint_t15") == "c" and sp.get("job-output") == "result"
    # …the reserve is the runtime's: a sixth note of the owner is still refused, and the pad is bounded
    assert sp.set("note5", "v").startswith("Error:") and sp.get("_state_of_work:sessA") == {"text": "did X"}
    for i in range(40):
        sp.set(f"_state_of_work:s{i}", "w", namespace=None)
    assert sp.count() == 5 + RUNTIME_RESERVE and all(sp.get(f"note{i}") == "v" for i in range(5))
    assert sp.get("_state_of_work:s39") == "w" and sp.get("_state_of_work:s0") is None
    again = Scratchpad(max_entries=5, persist_path=db)             # …on disk too
    assert all(again.get(f"note{i}") == "v" for i in range(5)) and again.get("note5") is None


def test_s2m4_a_note_is_stored_while_the_notes_are_under_the_cap(tmp_path):
    """World where it fails: the pad's whole size decides — two notes and a pad of runtime keys refuse the
    owner's third note (or a runtime key is counted as a note)."""
    sp = Scratchpad(max_entries=5)
    sp.set("note0", "v")
    sp.set("note1", "v")
    for i in range(5 + RUNTIME_RESERVE):
        sp.set(f"_state_of_work:s{i}", "w", namespace=None)
    assert sp.count() == 5 + RUNTIME_RESERVE
    assert sp.set("note2", "v").startswith("Stored:") and sp.count() == 5 + RUNTIME_RESERVE
    assert sp.get("_state_of_work:s2") is None and sp.get("_state_of_work:s3") == "w"   # the oldest runtime key went
    assert all(sp.get(f"note{i}") == "v" for i in range(3))


def test_s2m8_an_evicted_runtime_key_is_gone_from_the_file_too(tmp_path):
    """World where it fails: the evicted runtime key is dropped from memory only — it stays in the file, and the
    file grows by one row per session for ever."""
    db = tmp_path / "scratchpad.db"
    sp = Scratchpad(max_entries=3, persist_path=db)
    for i in range(3 + RUNTIME_RESERVE + 4):
        sp.set(f"_state_of_work:s{i}", "w", namespace=None)
    with sqlite3.connect(db) as c:
        on_disk = sorted(r[0] for r in c.execute("select key from scratchpad"))
    c.close()
    assert on_disk == sorted(sp.keys()) and len(on_disk) == 3 + RUNTIME_RESERVE
    assert "_state_of_work:s0" not in on_disk


def test_s2m5_a_restore_counts_what_was_stored(tmp_path):
    """World where it fails: `restore_state` answers the number of keys it was GIVEN — a note refused by a full
    pad is reported as restored."""
    sp = Scratchpad(max_entries=3)
    for i in range(3):
        sp.set(f"note{i}", "v")
    n = sp.restore_state({"a": {"value": 1, "namespace": None}, "note1": {"value": "changed", "namespace": None},
                          "b": 2, "_state_of_work:s": {"value": "w", "namespace": None}})
    assert n == 2 and sp.get("note1") == "changed" and sp.get("a") is None and sp.get("b") is None
    assert Scratchpad(max_entries=3).restore_state({"a": 1, "b": {"value": 2, "namespace": "p"}}) == 2


async def test_s2m5_a_workspace_load_says_when_notes_did_not_come_back(tmp_path):
    """World where it fails: a saved workspace holds more notes than the pad keeps; the load answers "success"
    for notes that were refused."""
    from tests import test_data_routes_workspace as W
    box = tmp_path / "sandbox"
    box.mkdir()
    notes = {f"note{i}": f"value {i}" for i in range(5)}
    archive = W._zip([("session.json", json.dumps({"chat_history": [], "scratchpad": notes}))])
    sp = Scratchpad(max_entries=3)
    got, body = await W._load(box, archive, agent=W._agent(box, sp))
    assert got == 200 and body["status"] == "partial", body
    assert [u["path"] for u in body["unrestored"]] == ["session.json"]
    assert "2 of 5 scratchpad note(s) were not restored" in body["unrestored"][0]["reason"]
    assert sp.count() == 3
    fits = Scratchpad(max_entries=10)
    got, body = await W._load(box, archive, agent=W._agent(box, fits))
    assert body["status"] == "success" and body["unrestored"] == [] and fits.count() == 5


def test_s2m5_a_project_switch_says_which_notes_did_not_come_back(tmp_path, caplog):
    """World where it fails: hydrating a project's notes into a full pad drops them without a word."""
    from ghost_agent.tools import projects as P
    sp = Scratchpad(max_entries=2)
    sp.set("note0", "v", namespace=None)
    sp.set("note1", "v", namespace=None)
    store = SimpleNamespace(list_events=lambda pid, limit=1, event_type=None: [
        {"payload": {"keys": {"plan": "step 2", "todo": "call Elena"}}}])
    ctx = SimpleNamespace(scratchpad=sp, project_store=store)
    monkey = pytest.MonkeyPatch()
    monkey.setattr(P, "_resolve_store", lambda c: store)
    monkey.setattr(P, "_background_job_keys", lambda c, s: set())
    monkey.setattr(P, "_clear_other_project_scopes", lambda c, s, p, **k: None)
    try:
        with caplog.at_level("WARNING", logger="GhostAgent"):
            P._hydrate_scratchpad(ctx, "proj-1")
    finally:
        monkey.undo()
    assert sp.get("plan") is None and "2 of 2 scratchpad note(s) were NOT restored" in caplog.text
    assert "plan" in caplog.text


# ── S2-m6 — a large drop is not "Memory Store Empty" ────────────────────────
def test_s2m6_a_large_drop_has_its_own_title_and_level(tmp_path, monkeypatch):
    """World where it fails: "the vector store holds 3 but held 8421 (said once)" is logged under the title
    "Memory Store Empty" at ERROR, like a store that holds nothing."""
    from ghost_agent.utils import logging as L
    said = []
    monkeypatch.setattr(L, "pretty_log", lambda title, text="", **k: said.append((title, k.get("level"), text)))
    store_watch.note(tmp_path, {"vector": 8421, "graph": 40})
    lines = store_watch.note(tmp_path, {"vector": 3, "graph": 0})
    assert sorted(getattr(ln, "kind", None) for ln in lines) == ["drop", "empty"]
    store_watch.report(lines)
    assert sorted(said) == sorted([("Memory Store Empty", "ERROR", next(l for l in lines if "graph" in l)),
                                   ("Memory Store Shrank", "WARNING", next(l for l in lines if "vector" in l))])
    could_not_open = store_watch.note(tmp_path, {"graph": -1})
    assert [ln.kind for ln in could_not_open] == ["empty"]


def test_s2m6_the_idle_pass_logs_a_drop_as_a_drop(tmp_path, monkeypatch):
    """World where it fails: the idle pass logs every line of the watch itself, as "Memory Store Empty" / ERROR."""
    from ghost_agent.core import dream as D
    from ghost_agent.utils import logging as L
    said = []
    monkeypatch.setattr(L, "pretty_log", lambda title, text="", **k: said.append((title, k.get("level"))))
    store_watch.note(tmp_path, {"graph": 8421})
    ctx = SimpleNamespace(memory_dir=str(tmp_path), graph_memory=SimpleNamespace(count_edges=lambda: 3),
                          memory_system=None)
    d = D.Dreamer(ctx)
    monkeypatch.setattr(d, "_compress_graph_nodes", MagicMock(return_value=0))

    async def _rec():
        return ""
    monkeypatch.setattr(d, "_reconcile_memory_stores", _rec)
    asyncio.run(d._store_maintenance("m"))
    assert ("Memory Store Shrank", "WARNING") in said and not [x for x in said if x[0] == "Memory Store Empty"]


# ── S2-m7 — the preview says which rows are no longer current ───────────────
def test_s2m7_the_preview_labels_the_superseded_rows(tmp_path):
    """World where it fails: "elena MARRIED_TO markos" (superseded: she is married to Stavros now) is listed
    beside the current facts with nothing to tell them apart."""
    from ghost_agent.tools import memory as M
    gm = _with_superseded(tmp_path)
    doomed, _kept = gm.preview_forget_entity("markos")
    assert {tuple(e): e.superseded for e in doomed} == {
        ("elena", "MARRIED_TO", "markos"): True, ("markos", "WORKS_AT", "kedros"): True,
        ("markos", "WORKS_AT", "orbit"): False}
    labels = []
    pg = M._PlanGraph.__new__(M._PlanGraph)
    pg._real, pg._plan = gm, SimpleNamespace(add=lambda kind, ref, label, **k: labels.append(label))
    pg.forget_entity("markos")
    assert sorted(labels) == ["graph elena MARRIED_TO markos (an earlier value, no longer current)",
                              "graph markos WORKS_AT kedros (an earlier value, no longer current)",
                              "graph markos WORKS_AT orbit"]


# ── S2-m8 — the mutants that survived round 1 ───────────────────────────────
def test_s2m8_the_unique_migration_keeps_the_live_duplicate(tmp_path):
    """World where it fails: of two rows that are the same edge, the migration keeps the EXPIRED one (it is the
    newer row) and deletes the live one — the owner's current fact is gone from every read."""
    with sqlite3.connect(tmp_path / "knowledge_graph.db") as c:
        c.execute("CREATE TABLE triplets (subject TEXT, predicate TEXT, object TEXT, "
                  "timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, weight INTEGER DEFAULT 1, "
                  "valid_from REAL, valid_until REAL)")
        c.execute("INSERT INTO triplets (subject, predicate, object, weight, valid_from, valid_until) "
                  "VALUES ('user', 'LIVES_IN', 'kos', 2, 100.0, NULL)")
        c.execute("INSERT INTO triplets (subject, predicate, object, weight, valid_from, valid_until) "
                  "VALUES ('user', 'LIVES_IN', 'kos', 1, 50.0, 90.0)")             # expired, and the NEWER row
    c.close()
    gm = GraphMemory(tmp_path)
    rows = _rows(gm)
    assert [(r[0], r[1], r[2], r[4]) for r in rows] == [("user", "LIVES_IN", "kos", None)]
    assert gm.count_edges() == 1 and ("user", "kos") in gm.nx_graph.edges()


def test_s2m8_hiding_rows_does_not_move_an_older_end_date(tmp_path):
    """World where it fails: a forget that only hides (50 or more rows) writes today over the date a row had
    already ended on — its history says it was true until today."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "chess", "predicate": "HAS_OPENING", "object": f"line {i}"} for i in range(60)])
    with sqlite3.connect(gm.db_path) as c:
        c.execute("UPDATE triplets SET valid_until = 123.0 WHERE object = 'line 7'")
    c.close()
    assert gm.delete_by_target("chess") == 60 and gm.last_soft_expired == 60
    ends = {r[2]: r[4] for r in _rows(gm)}
    assert ends["line 7"] == 123.0 and all(v and v > 1e9 for k, v in ends.items() if k != "line 7")


def test_s2m8_a_superseded_row_leaves_no_removed_line_in_the_ledger(tmp_path):
    """World where it fails: deleting a row that was already superseded writes "removed" into the edge ledger
    (and takes the CURRENT edge of the same two nodes out of the in-memory graph)."""
    gm = _with_superseded(tmp_path)
    said = []
    gm._ledger_record = lambda event, s, p, o, **k: said.append((event, s, p, o))
    assert gm.delete_edge("markos", "WORKS_AT", "kedros") == 1            # superseded
    assert said == [] and gm.nx_graph.has_edge("markos", "orbit")
    assert gm.delete_edge("markos", "WORKS_AT", "orbit") == 1             # current
    assert said == [("removed", "markos", "WORKS_AT", "orbit")]
    said.clear()
    gm.add_triplets([{"subject": "markos", "predicate": "WORKS_AT", "object": "orbit"}], as_of=300.0)
    said.clear()
    assert gm.forget_entity("markos")[0] == 2                             # one superseded, one current
    assert [x for x in said if x[0] == "removed"] == [("removed", "markos", "WORKS_AT", "orbit")]


def test_s2m8_a_failed_set_aside_leaves_no_staging_folder(tmp_path, monkeypatch):
    """World where it fails: the live folder cannot be moved aside and the staging copy (a whole store) is left
    beside it."""
    from ghost_agent.memory import snapshot as S
    from ghost_agent.memory.store_lock import release_writer_lock
    home, mem = _home(tmp_path)
    snap = Path(S.take_snapshot(home, tmp_path / "snaps", "t")["path"])
    real = os.replace

    def _replace(a, b):
        if Path(a) == mem:
            raise OSError(13, "Permission denied")
        return real(a, b)
    monkeypatch.setattr(S.os, "replace", _replace)
    try:
        res = S.restore_memory(home, snap)
    finally:
        monkeypatch.setattr(S.os, "replace", real)
        release_writer_lock(mem)
    assert res["ok"] is False and "could not be set aside" in res["problems"][0]
    assert sorted(p.name for p in (home / "system").iterdir()) == ["memory"]
    assert GraphMemory(mem).count_edges() == 8


def test_s2m8_a_failed_final_rename_puts_the_live_folder_back(tmp_path, monkeypatch):
    """World where it fails: the restored copy cannot take the live name and the live folder stays moved aside —
    the agent boots with no memory folder at all."""
    from ghost_agent.memory import snapshot as S
    from ghost_agent.memory.store_lock import release_writer_lock
    home, mem = _home(tmp_path)
    snap = Path(S.take_snapshot(home, tmp_path / "snaps", "t")["path"])
    real = os.replace

    def _replace(a, b):
        if ".restoring-" in Path(a).name:
            raise OSError(28, "No space left on device")
        return real(a, b)
    monkeypatch.setattr(S.os, "replace", _replace)
    try:
        res = S.restore_memory(home, snap)
    finally:
        monkeypatch.setattr(S.os, "replace", real)
        release_writer_lock(mem)
    assert res["ok"] is False and "the live folder is unchanged" in res["problems"][0]
    assert sorted(p.name for p in (home / "system").iterdir()) == ["memory"]
    assert GraphMemory(mem).count_edges() == 8


def test_s2m8_adopting_a_lock_closes_the_one_held_before(tmp_path):
    """World where it fails: the descriptor of the lock on the folder that was moved aside stays open (and
    locked) for the life of the process — one leaked descriptor per restore."""
    from ghost_agent.memory import store_lock as SL
    live, staging = tmp_path / "memory", tmp_path / "memory.staging"
    live.mkdir()
    staging.mkdir()
    SL.acquire_writer_lock(live, "test")
    old = SL._HELD[str(live.resolve())]
    fd = SL.lock_folder(staging, "restore")
    try:
        SL.adopt_writer_lock(live, fd)
        with pytest.raises(OSError):
            os.fstat(old)
        os.fstat(fd)                                                      # the adopted one is open
    finally:
        SL.release_writer_lock(live)


def test_s2m8_the_accepted_stamps_are_not_a_store(tmp_path):
    """World where it fails: `--accept-empty _accepted` "accepts" the key that holds the acceptance times and
    deletes them all — every accepted loss is refused again."""
    from ghost_agent.memory import snapshot as S
    home, mem = _home(tmp_path)
    assert _note(mem) == []
    open(mem / "knowledge_graph.db", "w").close()
    assert store_watch.forget_known(mem, "graph") is True
    at = store_watch.accepted_at(mem, "graph")
    assert at > 0
    assert store_watch.forget_known(mem, "_accepted") is False
    assert store_watch.accepted_at(mem, "graph") == at
    del S
    # …whatever the stamps are called (a store named "alarm" or "count" would make the key look like a record)
    (mem / store_watch.FILE_NAME).write_text(json.dumps({"_accepted": {"alarm": 5.0, "count": 9, "graph": 3.0}}))
    assert store_watch.forget_known(mem, "_accepted") is False
    assert store_watch.removed_on_purpose(mem, "_accepted", 9, 0) is False
    assert store_watch.accepted_at(mem, "graph") == 3.0
