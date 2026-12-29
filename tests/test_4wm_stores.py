"""§4WM — the memory stores keep what the owner told them (store review 2026-12-06).

Found by running the stores, not by reading them: a truncated profile file was
moved aside and the NEXT read took the missing file for a fresh install, so a
write saved "name: User" plus one field with a SUCCESS; two fields whose
mirrors share a name deleted each other's graph edge and vector row on every
sync; the idle prune deleted the mirror edges of fields named after skills,
projects and files every 45 days; a field removed by a path that did not sync
left its edge and row served as a current fact for four weeks; a changed
number became a second current value; `smart_update` deleted unrelated facts;
a zero-length database booted as an empty store without a word; a second
process could write the profile and the graph beside the running agent; and a
forget left the name in the fact history and in documents without saying so.

Each test names the world where it fails. All owner data here is fictional.
"""
import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.memory import store_watch
from ghost_agent.memory.fact_ledger import FactLedger
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.profile import ProfileMemory, _number_revision
from ghost_agent.memory.store_lock import other_writer
from ghost_agent.memory.vector import VectorMemory
from ghost_agent.tools import memory as M
from ghost_agent.utils.logging import request_id_context

REFUSED = "Error: the profile store could not be read"


def _vm():
    return VectorMemory(Path(tempfile.mkdtemp()), "http://mock-url")


def _edges(gm):
    with sqlite3.connect(gm.db_path) as c:
        return set(c.execute("select subject, predicate, object from triplets where valid_until is null"))


def _identity(vm):
    return sorted(vm.collection.get(where={"type": "identity"}, include=["documents"])["documents"])


def _update(pm, gm, vm, cat, key, value, rid="req-1"):
    t = request_id_context.set(rid)
    try:
        return asyncio.run(M.tool_update_profile(cat, key, value, profile_memory=pm, graph_memory=gm, memory_system=vm))
    finally:
        request_id_context.reset(t)


def _backdate(gm, days):
    with sqlite3.connect(gm.db_path) as c:
        c.execute(f"update triplets set timestamp = datetime('now', '-{int(days)} days')")
        c.commit()


# ── a damaged or missing profile file ────────────────────────────────────────
def test_a_truncated_profile_is_write_protected_and_left_in_place(tmp_path):
    """Fails where the torn file was moved aside, the next load saw no file, and
    `update` saved the default identity plus one field with a success."""
    pm = ProfileMemory(tmp_path)
    for k, v in (("name", "Elena"), ("location", "Athens"), ("company", "Kedros")):
        pm.update("root", k, v)
    whole = pm.file_path.read_text()
    torn = whole[: len(whole) // 2]
    pm.file_path.write_text(torn)
    fresh = ProfileMemory(tmp_path)
    assert fresh.load()["root"]["name"] == "User"
    assert fresh.update("root", "hobby", "chess").startswith(REFUSED)
    assert fresh.delete("root", "location").startswith(REFUSED)
    assert fresh.file_path.read_text() == torn
    assert len(list(tmp_path.glob("user_profile.corrupt-*.json"))) == 1
    assert asyncio.run(M.resync_all_owner_mirrors(fresh, GraphMemory(tmp_path), None)) == (0, 0)
    fresh.file_path.write_text(whole)                       # the operator restores it
    assert fresh.load()["root"]["name"] == "Elena"
    assert not fresh.update("root", "hobby", "chess").startswith("Error")
    assert fresh.load()["root"]["hobby"] == "chess"


def test_a_profile_that_is_a_list_is_write_protected(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.file_path.write_text('["not", "an", "object"]')
    assert pm.update("root", "hobby", "chess").startswith(REFUSED)
    assert pm.file_path.read_text() == '["not", "an", "object"]'


def test_a_missing_profile_on_a_fresh_directory_still_starts_empty(tmp_path):
    """The other direction: a first run has no file and must be writable."""
    pm = ProfileMemory(tmp_path)
    assert pm.file_path.exists()
    assert not pm.update("root", "name", "Elena").startswith("Error")


def test_a_profile_that_vanished_after_holding_fields_is_not_replaced_by_a_skeleton(tmp_path):
    """Fails where a missing file read as a fresh install: default identity, not
    degraded, and the next write saved `name: User` over the owner's profile."""
    pm = ProfileMemory(tmp_path)
    for k, v in (("name", "Elena"), ("location", "Athens"), ("company", "Kedros"), ("role", "editor"),
                 ("hobby", "sailing"), ("pet", "Bruno")):
        pm.update("root", k, v)
    assert store_watch.note(tmp_path, store_watch.store_counts(SimpleNamespace(profile_memory=pm))) == []
    assert store_watch.known(tmp_path, "profile") == 6
    os.remove(pm.file_path)
    assert pm.update("root", "hobby", "chess").startswith(REFUSED)       # the running process
    assert not pm.file_path.exists()
    again = ProfileMemory(tmp_path)                                       # …and the next boot
    assert not again.file_path.exists(), "a skeleton was written over a lost profile"
    assert again.update("root", "hobby", "chess").startswith(REFUSED)
    again.file_path.write_text("{}")                                      # the operator starts over
    assert not again.update("root", "hobby", "chess").startswith("Error")


def test_accepting_the_loss_unlocks_the_running_process(tmp_path):
    """Review r1: after `forget_known` the same process still refused every write."""
    pm = ProfileMemory(tmp_path)
    for i in range(6):
        pm.update("root", f"k{i}", f"value {i}")
    store_watch.note(tmp_path, store_watch.store_counts(SimpleNamespace(profile_memory=pm)))
    os.remove(pm.file_path)
    assert pm.update("root", "hobby", "chess").startswith(REFUSED)
    assert store_watch.forget_known(tmp_path, "profile")
    assert not pm.update("root", "hobby", "chess").startswith("Error")
    assert pm.load()["root"]["hobby"] == "chess"


def test_a_small_profile_emptied_by_hand_raises_no_alarm_and_locks_nobody_out(tmp_path):
    """Review r1: two fields, one deleted — "the profile store is EMPTY" at
    ERROR on every boot, and a later fresh start in that directory was refused."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "location", "Athens")
    ctx = SimpleNamespace(profile_memory=pm)
    assert store_watch.note(tmp_path, store_watch.store_counts(ctx)) == []
    pm.delete("root", "location")
    assert store_watch.note(tmp_path, store_watch.store_counts(ctx)) == []
    os.remove(pm.file_path)
    assert not ProfileMemory(tmp_path).update("root", "name", "Markos").startswith("Error")


def test_the_copy_of_a_damaged_profile_is_kept_once_per_content(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.file_path.write_text('{"root": {"name": "El')
    for _ in range(3):
        ProfileMemory(tmp_path).load()
    assert len(list(tmp_path.glob("user_profile.corrupt-*.json"))) == 1


# ── a store that went empty ──────────────────────────────────────────────────
def test_a_store_that_held_rows_and_is_empty_now_is_named_until_it_is_back(tmp_path):
    """Fails where a zero-length knowledge_graph.db booted as an empty graph and
    nothing anywhere said the store had ever held anything."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": f"HAS_PET_{i}", "object": "bruno"} for i in range(6)], raw=True)
    ctx = SimpleNamespace(graph_memory=gm)
    assert store_watch.note(tmp_path, store_watch.store_counts(ctx)) == []
    open(gm.db_path, "w").close()
    empty = SimpleNamespace(graph_memory=GraphMemory(tmp_path))
    first = store_watch.note(tmp_path, store_watch.store_counts(empty))
    assert len(first) == 1 and "graph store is EMPTY but held 6" in first[0]
    assert store_watch.note(tmp_path, store_watch.store_counts(empty)) == first, "the alarm was spent by one read"
    assert store_watch.forget_known(tmp_path, "graph") is True
    assert store_watch.note(tmp_path, store_watch.store_counts(empty)) == []


def test_accepting_an_empty_store_is_refused_for_a_healthy_one(tmp_path):
    """Review r2: `--accept-empty graph` cleared the record of a healthy graph,
    so a later loss would have raised no alarm."""
    # §5AS r2 (S2-m1): a healthy graph HAS its rows in the file — a store that is empty on disk can be accepted
    # without waiting for the watch's next pass, so "healthy" is no longer a record with no file behind it
    from ghost_agent.memory.graph import GraphMemory
    GraphMemory(tmp_path).add_triplets([{"subject": f"n{i}", "predicate": "KNOWS", "object": f"m{i}"} for i in range(40)])
    assert store_watch.note(tmp_path, {"graph": 40}) == []
    assert store_watch.forget_known(tmp_path, "graph") is False
    assert store_watch.known(tmp_path, "graph") == 40
    pm = ProfileMemory(tmp_path)
    for i in range(6):
        pm.update("root", f"k{i}", f"value {i}")
    store_watch.note(tmp_path, store_watch.store_counts(SimpleNamespace(profile_memory=pm)))
    assert store_watch.forget_known(tmp_path, "profile") is False        # the profile reads


def test_the_vector_store_is_watched(tmp_path):
    col = SimpleNamespace(count=lambda: 12)
    assert store_watch.store_counts(SimpleNamespace(memory_system=SimpleNamespace(collection=col)))["vector"] == 12
    store_watch.note(tmp_path, {"vector": 12})
    out = store_watch.note(tmp_path, {"vector": -1})
    assert len(out) == 1 and "vector store could not be OPENED but held 12" in out[0]


def test_a_store_that_was_always_empty_or_grew_raises_nothing(tmp_path):
    assert store_watch.note(tmp_path, {"graph": 0, "episodes": 0}) == []
    assert store_watch.note(tmp_path, {"graph": 3, "episodes": 0}) == []
    assert store_watch.note(tmp_path, {"graph": 2, "episodes": None}) == []
    assert store_watch.known(tmp_path, "graph") == 0            # under the alarm size
    assert store_watch.note(tmp_path, {"graph": 0}) == []
    assert store_watch.note(tmp_path, {"graph": 40}) == []
    assert "could not be OPENED but held 40" in store_watch.note(tmp_path, {"graph": -1})[0]


def test_garbage_in_the_size_file_never_raises(tmp_path):
    for junk in ('{"graph": {"count": 5, "at": "yesterday"}}', '{"graph": {"count": 1e400}}', '[1, 2]', '{"graph": 7}', "{"):
        (tmp_path / store_watch.FILE_NAME).write_text(junk)
        assert isinstance(store_watch.note(tmp_path, {"graph": 0, "episodes": 3}), list)
        assert store_watch.known(tmp_path, "episodes") == 0


def test_the_seeded_profile_skeleton_does_not_count_as_a_stored_profile(tmp_path):
    pm = ProfileMemory(tmp_path)
    assert store_watch.store_counts(SimpleNamespace(profile_memory=pm))["profile"] == 0


# ── two fields, one mirror name ──────────────────────────────────────────────
def test_two_fields_with_one_mirror_name_are_both_mirrored_at_once(tmp_path):
    """Fails where `pet.name` and `root.pet_name` each deleted the other's
    `User pet_name is …` row and `HAS_PET_NAME` edge on every sync — and where
    (my first cut, review r1) the write was redirected and the sync then
    emptied BOTH. Read straight after the tool call, no maintenance in between."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    _update(pm, gm, vm, "pet", "name", "Bruno")
    out = _update(pm, gm, vm, "root", "pet_name", "Rex", "req-2")
    data = pm.load()
    assert data["pet"]["name"] == "Bruno" and data["root"]["pet_name"] == "Rex", out
    assert {e[2] for e in _edges(gm) if e[1] == "HAS_PET_NAME"} == {"bruno", "rex"}
    assert {"User pet_name is Bruno", "User pet_name is Rex"} <= set(_identity(vm))
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))                 # …and maintenance keeps both
    assert {e[2] for e in _edges(gm) if e[1] == "HAS_PET_NAME"} == {"bruno", "rex"}
    assert not pm.delete("root", "pet_name").startswith("Error")
    asyncio.run(M.sync_owner_mirrors("root", "pet_name", pm, gm, vm))
    assert {e[2] for e in _edges(gm) if e[1] == "HAS_PET_NAME"} == {"bruno"}
    assert "User pet_name is Bruno" in _identity(vm) and "User pet_name is Rex" not in _identity(vm)


def test_a_spaced_and_an_underscored_key_share_one_graph_edge_name(tmp_path):
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    pm.update("work", "current project", "Atlas")
    pm.update("work", "current_project", "Lighthouse audit")
    asyncio.run(M.sync_owner_mirrors("work", "current_project", pm, gm, vm))
    assert {e[2] for e in _edges(gm) if e[1] == "HAS_WORK_CURRENT_PROJECT"} == {"atlas", "lighthouse audit"}
    asyncio.run(M.sync_owner_mirrors("work", "current project", pm, gm, vm))
    assert {e[2] for e in _edges(gm) if e[1] == "HAS_WORK_CURRENT_PROJECT"} == {"atlas", "lighthouse audit"}


def test_a_hidden_field_never_lends_its_value_to_a_visible_namesake(tmp_path):
    """The union reads each field under its own hidden status."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    pm.update("root", "home_address", "Kaledonias 83, Kalopetres 10101")
    pm.update("home", "address", "Kaledonias 83, Kalopetres 10101")
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert not any("kaledonias" in str(e).lower() for e in _edges(gm))
    assert not any("Kaledonias" in d for d in _identity(vm))


def test_a_hidden_description_never_lends_its_value_to_a_visible_namesake(tmp_path):
    """Review r2: the test above passes on the address shape alone; a hidden
    DESCRIPTION has no shape — only the key check keeps it out."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    pm.update("root", "markos_description", "tall, grey beard, green eyes")
    _update(pm, gm, vm, "markos", "description", "likes sailing")
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert not any("beard" in str(e).lower() for e in _edges(gm))
    assert not any("beard" in d for d in _identity(vm))
    assert any("likes sailing" in d for d in _identity(vm))


def test_the_vector_union_keeps_a_namesakes_row_when_one_field_goes(tmp_path):
    """Review r2: no test held the vector half of the union. `pet.name` and
    `root.pet_name` share the row "User pet_name is …"; deleting one field
    (the store alone, no sync) must leave the other's row after the sweep."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    _update(pm, gm, vm, "root", "pet_name", "Bruno")
    _update(pm, gm, vm, "pet", "name", "Rex", "req-2")
    assert {"User pet_name is Bruno", "User pet_name is Rex"} <= set(_identity(vm))
    assert not pm.delete("pet", "name").startswith("Error")
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    ids = _identity(vm)
    assert "User pet_name is Bruno" in ids and "User pet_name is Rex" not in ids
    assert ("user", "HAS_PET_NAME", "bruno") in _edges(gm)


# ── the idle prune and the mirror edges ──────────────────────────────────────
def test_the_prune_keeps_the_mirror_edges_of_fields_the_profile_holds(tmp_path):
    """Fails where `user HAS_SKILLS sailing` (a noise token in the predicate) was
    deleted 45 days after the owner said it, rewritten by the resync, deleted again."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    _update(pm, gm, vm, "root", "skills", "sailing")
    _update(pm, gm, vm, "preferences", "file_format", "markdown", "req-2")
    gm.add_triplets([{"subject": "user", "predicate": "HAS_TEST_COLOUR", "object": "teal"}], raw=True)
    _backdate(gm, 46)
    keep = M.owner_mirror_predicates(pm)
    assert {"HAS_SKILLS", "HAS_PREFERENCES_FILE_FORMAT"} <= keep
    assert gm.prune_stale_edges(keep_predicates=keep) == 1
    left = {e[1] for e in _edges(gm)}
    assert {"HAS_SKILLS", "HAS_PREFERENCES_FILE_FORMAT"} <= left and "HAS_TEST_COLOUR" not in left


def test_without_the_profile_the_prune_falls_back_to_its_own_rules(tmp_path):
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_SKILLS", "object": "sailing"}], raw=True)
    _backdate(gm, 46)
    assert M.owner_mirror_predicates(None) == set()
    assert gm.prune_stale_edges() == 1


# ── a removed field's mirrors ────────────────────────────────────────────────
def test_a_field_deleted_without_a_sync_loses_its_mirrors_at_the_next_maintenance(tmp_path):
    """Fails where a preference deleted on one day was still served from its
    graph edge and vector row four weeks later."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    _update(pm, gm, vm, "preferences", "report_format", "three short parts")
    _update(pm, gm, vm, "root", "location", "Athens", "req-2")
    assert "User preferences_report_format is three short parts" in _identity(vm)
    assert not pm.delete("preferences", "report_format").startswith("Error")       # the store alone: no sync
    assert "User preferences_report_format is three short parts" in _identity(vm)
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert _identity(vm) == ["User location is Athens"]
    preds = {e[1] for e in _edges(gm) if e[0] == "user"}
    assert "HAS_LOCATION" in preds and "HAS_PREFERENCES_REPORT_FORMAT" not in preds


def test_the_sweep_reads_each_removal_once_and_spares_a_field_that_came_back(tmp_path):
    """Review r1: swept every cycle for the archive's 30 days, the removal of
    `work.current project` kept deleting the edge of the `work.current_project`
    written after it, and a removed `root.hobby` kept deleting a graph-only
    `user HAS_HOBBY …` stated later."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    pm.update("work", "current project", "Atlas")
    pm.update("root", "hobby", "chess")
    pm.delete("work", "current project")
    pm.delete("root", "hobby")
    _update(pm, gm, vm, "work", "current_project", "Lighthouse audit")
    for _ in range(2):
        asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert ("user", "HAS_WORK_CURRENT_PROJECT", "lighthouse audit") in _edges(gm)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_HOBBY", "object": "sailing"}], raw=True)   # graph-only, later
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert ("user", "HAS_HOBBY", "sailing") in _edges(gm)
    assert [r for r in M._removed_profile_fields(pm) if r[0]] == []


def test_a_removed_field_whose_name_a_present_field_carries_is_left_alone(tmp_path):
    """The other direction: emptying the removed field's mirror would empty the
    present field's."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    _update(pm, gm, vm, "root", "pet_name", "Bruno")
    (tmp_path / "profile_removed.jsonl").write_text(
        json.dumps({"removed_at": time.time(), "category": "pet", "key": "name", "value": "Rex", "how": "delete"}) + "\n")
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert "User pet_name is Bruno" in _identity(vm)
    assert ("user", "HAS_PET_NAME", "bruno") in _edges(gm)


def test_a_removal_written_during_the_sweep_is_swept_next_time(tmp_path, monkeypatch):
    """Review r2: the marker re-read the file after the sweep, so a row
    appended while it ran was marked done without being swept — its edge
    stayed for good."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    _update(pm, gm, vm, "interests", "hobby", "chess")
    _update(pm, gm, vm, "root", "colour", "teal", "req-2")
    pm.delete("root", "colour")
    real = M.sync_owner_mirrors

    async def _sync_and_delete(cat, k, *a, **kw):
        if (cat, k) == ("root", "colour"):
            pm.delete("interests", "hobby")                 # appended while the sweep runs
        return await real(cat, k, *a, **kw)
    monkeypatch.setattr(M, "sync_owner_mirrors", _sync_and_delete)
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    monkeypatch.setattr(M, "sync_owner_mirrors", real)
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert not any(e[1] == "HAS_INTERESTS_HOBBY" for e in _edges(gm))


def test_a_removal_stamped_before_the_last_sweep_is_still_swept(tmp_path):
    """Review r2: with the clock set back, a removal stamped before the time
    marker was skipped for ever."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    _update(pm, gm, vm, "interests", "b", "chess")
    pm.update("root", "x", "1"); pm.delete("root", "x")
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    pm.delete("interests", "b")
    arch = tmp_path / "profile_removed.jsonl"
    rows = [json.loads(ln) for ln in arch.read_text().splitlines()]
    rows[-1]["removed_at"] = rows[0]["removed_at"] - 3600
    arch.write_text("".join(json.dumps(r) + "\n" for r in rows))
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert not any(e[1] == "HAS_INTERESTS_B" for e in _edges(gm))


def test_an_unreadable_sweep_marker_sweeps_nothing_and_says_so(tmp_path):
    """Review r2: a corrupt marker re-swept 30 days and deleted a graph-only
    fact stated after a removal."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    pm.update("root", "hobby", "chess"); pm.delete("root", "hobby")
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    gm.add_triplets([{"subject": "user", "predicate": "HAS_HOBBY", "object": "sailing"}], raw=True)
    (tmp_path / M._MIRROR_SWEEP_FILE).write_text("{not json")
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert ("user", "HAS_HOBBY", "sailing") in _edges(gm)
    assert json.loads((tmp_path / M._MIRROR_SWEEP_FILE).read_text())["swept"]


# ── a changed number ─────────────────────────────────────────────────────────
def test_the_same_sentence_with_a_new_number_replaces_the_old_one(tmp_path):
    """Fails where "90% world fund" then "80% world fund" were both current."""
    pm = ProfileMemory(tmp_path)
    pm.update("investments", "core_fund", "90% world fund")
    pm.update("investments", "core_fund", "80% world fund")
    assert pm.load()["investments"]["core_fund"] == "80% world fund"
    out = pm.update("investments", "monthly", "invests 200 euros per month")
    out = pm.update("investments", "monthly", "invests 250 euros per month")
    assert pm.load()["investments"]["monthly"] == "invests 250 euros per month"
    assert "(was: 'invests 200 euros per month')" in out, "the replaced amount is not named"


def test_two_amounts_in_a_list_are_two_items(tmp_path):
    """Review r2: in a list, "paid 40 euros for the plumber" replaced "paid 60
    euros for the plumber", and a list holding 90% and 80% became two 80%."""
    pm = ProfileMemory(tmp_path)
    raw = pm.load_raw()
    raw["investments"] = {"core_fund": ["90% world fund", "80% world fund"]}
    pm.save(raw)
    out = pm.update("investments", "core_fund", "80% world fund")
    assert pm.load()["investments"]["core_fund"] == ["90% world fund", "80% world fund"]
    assert "(was:" not in out
    raw = pm.load_raw()
    raw.setdefault("assets", {})["payments"] = ["paid 60 euros for the plumber visit", "bought a lamp"]
    pm.save(raw)
    pm.update("assets", "payments", "paid 40 euros for the plumber visit")
    assert len(pm.load()["assets"]["payments"]) == 3


def test_a_revised_amount_is_recorded_as_replaced_with_what_it_replaced(tmp_path):
    """Review r1: the old value went with no `previous`, no archive row and a
    ledger event that said "restated"."""
    pm = ProfileMemory(tmp_path)
    pm.ledger = FactLedger(tmp_path)
    pm.update("investments", "core_fund", "90% world fund")
    pm.update("investments", "core_fund", "80% world fund")
    rows = pm.ledger.history(category="investments", key="core_fund")
    assert any(r["event"] == "replaced" and r["prev_value"] == "90% world fund" and r["value"] == "80% world fund"
               for r in rows), rows


def test_two_different_things_that_differ_by_a_number_stay_two():
    assert _number_revision("90% world fund", "80% world fund")
    assert not _number_revision("BMW 320", "BMW 520")                 # one word beside the number: two cars
    assert not _number_revision("world fund", "world fund")           # no number at all
    assert not _number_revision("90% world fund", "90% bond fund")
    assert not _number_revision("python", "rust")


def test_numbers_that_name_a_thing_are_not_revisions_of_each_other(tmp_path):
    """Review of my own first two cuts: "stray fact number 7" replaced "…number
    6"; then (r1) a phone number, a room, a bus line and a year replaced the
    one before. Only an AMOUNT — a percentage or a sum of money — is revised."""
    for a, b in (("stray fact number 6", "stray fact number 7"), ("Toyota Yaris 2015", "Toyota Yaris 2019"),
                 ("mobile 6975550101 work", "mobile 6975550102 work"),
                 ("visited Rome in 2019 with Markos", "visited Rome in 2022 with Markos"),
                 ("ran 10 km race in Athens", "ran 21 km race in Athens"),
                 ("room 12 at the school", "room 14 at the school"), ("bus 608 to the office", "bus 622 to the office"),
                 ("Kaledonias 83 Athens", "Kaledonias 85 Athens"), ("iPhone 14 pro max", "iPhone 15 pro max"),
                 ("has 2 grey cats", "has 3 grey cats")):
        assert not _number_revision(a, b), (a, b)
    for a, b in (("invests 200 euros per month", "invests 250 euros per month"), ("90% world fund", "80% world fund"),
                 ("€50 opportunity cash", "€75 opportunity cash"), ("saves $1,500 each quarter", "saves $2,000 each quarter")):
        assert _number_revision(a, b), (a, b)
    pm = ProfileMemory(tmp_path)
    pm.update("assets", "boats", "Bavaria Cruiser 2015")
    pm.update("assets", "boats", "Bavaria Cruiser 2019")
    assert pm.load()["assets"]["boats"] == ["Bavaria Cruiser 2015", "Bavaria Cruiser 2019"]


def test_a_second_interest_is_still_added_beside_the_first(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.update("interests", "languages", "python")
    pm.update("interests", "languages", "rust")
    assert pm.load()["interests"]["languages"] == ["python", "rust"]


# ── smart_update ─────────────────────────────────────────────────────────────
# §4WN (A4): the three `smart_update` tests went with the method — it had no
# production caller and replaced owner text by embedding distance.


# ── what the owner asked to remember outlives the cap ────────────────────────
def test_the_cap_evicts_the_agents_own_notes_before_what_the_owner_asked_to_remember():
    vm = _vm()
    vm.MAX_PRUNABLE_MEMORIES = 3
    for i in range(3):
        vm.add(f"Elena asked to remember item number {i} of the list", {"type": "manual", "timestamp": "2026-01-01T00:00:00Z"})
    for i in range(3):
        vm.add(f"The agent noted by itself observation number {i}", {"type": "auto", "timestamp": "2026-06-01T00:00:00Z",
                                                                      "retrieval_count": 9})
    with vm._get_lock():
        assert vm._prune_if_needed() == 3
    kinds = [m["type"] for m in vm.collection.get(include=["metadatas"])["metadatas"]]
    assert kinds.count("manual") == 3 and kinds.count("auto") == 0


# ── a second writer process ──────────────────────────────────────────────────
_HOLD = textwrap.dedent("""
    import sys, time
    from ghost_agent.memory.store_lock import acquire_writer_lock
    acquire_writer_lock(sys.argv[1], "test holder")
    print("held", flush=True)
    time.sleep(60)
""")


def test_profile_and_graph_writes_are_refused_while_another_process_holds_the_stores(tmp_path):
    """Fails where the lock covered the vector store only: a second process's
    profile and graph writes all went through beside the running agent."""
    pm, gm = ProfileMemory(tmp_path), GraphMemory(tmp_path)
    assert other_writer(tmp_path) is None
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    proc = subprocess.Popen([sys.executable, "-c", _HOLD, str(tmp_path)], stdout=subprocess.PIPE, env=env, text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        assert "test holder" in (other_writer(tmp_path) or "")
        assert pm.update("root", "name", "Elena").startswith(REFUSED)
        assert pm.load()["root"]["name"] == "User"
        assert gm.add_triplets([{"subject": "user", "predicate": "HAS_PET", "object": "bruno"}], raw=True) == 0
        assert _edges(gm) == set()
    finally:
        proc.kill()
        proc.wait()
    assert other_writer(tmp_path) is None                    # the lock died with its process
    assert not pm.update("root", "name", "Elena").startswith("Error")
    assert gm.add_triplets([{"subject": "user", "predicate": "HAS_PET", "object": "bruno"}], raw=True) == 1


# ── forget: the fact history and what stays on disk ──────────────────────────
def _ledger(tmp_path):
    led = FactLedger(tmp_path)
    led.record(store="profile", category="relationships", key="brother", value="Markos", event="stated",
               source={"said": "my brother is Markos and he works at the port"})
    led.record(store="profile", category="relationships", key="brother", value="Markos", event="removed", how="delete")
    led.record(store="profile", category="root", key="location", value="Athens", event="stated")
    led.record(store="profile", category="assets", key="car", value="Fiat Panda", event="stated",
               source={"said": "my brother Markos told me to buy the Fiat Panda"})
    return led


def _said(led):
    with sqlite3.connect(led.path) as c:
        return {(r[0], r[1]): r[2] for r in c.execute("select key, event, said from ledger")}


def test_the_fact_history_forgets_the_rows_that_name_the_person(tmp_path):
    led = _ledger(tmp_path)

    def mentions(text):
        return "markos" in text.lower()
    assert led.forget_mentions(mentions, dry=True) == 2 and led.count() == 4
    assert led.forget_mentions(mentions) == 2 and led.count() == 2
    assert led.lines_for_question("who is my brother?") == []
    # the car's row keeps its fact and loses only the quote that named him
    assert _said(led)[("car", "stated")] == ""


def test_the_history_of_a_field_the_forget_kept_is_kept(tmp_path):
    """Review r1: "forget Athens" removed one trip field and deleted the history
    of `root.location = Athens`, which the same reply listed as kept."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "location", "Athens")
    pm.ledger = FactLedger(tmp_path)
    pm.ledger.record(store="profile", category="root", key="location", value="Athens", event="stated",
                     source={"said": "I live in Athens"})
    pm.ledger.record(store="profile", category="travel", key="last_trip", value="Athens to Patras", event="removed")
    out = "\n".join(asyncio.run(M._forget_traces(["✅ Removed travel.last_trip"], "Athens", None, pm)))
    assert "removed 1 row(s)" in out
    assert _said(pm.ledger) == {("location", "stated"): "I live in Athens"}


def test_an_unreadable_profile_stops_the_history_sweep(tmp_path):
    """Review r1: with the profile unreadable the owner's own name read as "User" and her rows went."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.ledger = FactLedger(tmp_path)
    pm.ledger.record(store="profile", category="root", key="name", value="Elena", event="stated")
    pm.file_path.write_text("{")
    pm.load()
    assert asyncio.run(M._forget_traces(["✅ Removed something"], "Elena", None, pm)) == []
    assert pm.ledger.count() == 1


def test_a_forget_reports_the_history_rows_the_document_passages_and_the_backups(tmp_path):
    """Fails where "forget Markos" answered done while a document passage, the
    fact history and the backups still held the name, none of them mentioned."""
    pm, vm = ProfileMemory(tmp_path), _vm()
    pm.ledger = FactLedger(tmp_path)
    pm.ledger.record(store="profile", category="relationships", key="brother", value="Markos", event="stated",
                     source={"said": "my brother is Markos"})
    vm.add("Markos has a boat called Thalassa and keeps it at the marina.",
           {"type": "document", "source": "family_notes.txt", "timestamp": "2026-01-01T00:00:00Z"})
    vm.add("The ferry timetable changes on the first of June every year.",
           {"type": "document", "source": "ferries.txt", "timestamp": "2026-01-01T00:00:00Z"})
    out = asyncio.run(M._forget_traces(["✅ Removed relationships.brother"], "Markos", vm, pm))
    text = "\n".join(out)
    assert "Fact history: removed 1 row(s) naming 'markos'" in text and pm.ledger.count() == 0
    assert "1 passage(s) mention 'markos'" in text and "family_notes.txt (1)" in text and "ferries.txt" not in text
    assert "Backups:" in text


def test_a_forget_that_removed_nothing_keeps_the_history(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.ledger = FactLedger(tmp_path)
    pm.ledger.record(store="profile", category="relationships", key="brother", value="Markos", event="stated")
    out = "\n".join(asyncio.run(M._forget_traces(["ℹ️ nothing matched"], "Markos", None, pm)))
    assert pm.ledger.count() == 1 and "kept" in out and "Backups:" not in out


def test_the_owners_own_name_is_never_swept_from_the_history(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.ledger = FactLedger(tmp_path)
    pm.ledger.record(store="profile", category="root", key="name", value="Elena", event="stated")
    assert asyncio.run(M._forget_traces(["✅ Removed something"], "Elena", None, pm)) == []
    assert pm.ledger.count() == 1


# ── restore ──────────────────────────────────────────────────────────────────
def _home_with_profile(tmp_path, name):
    home = tmp_path / "home"
    mem = home / "system" / "memory"
    mem.mkdir(parents=True)
    ProfileMemory(mem).update("root", "name", name)
    GraphMemory(mem).add_triplets([{"subject": "user", "predicate": "HAS_PET", "object": "bruno"}], raw=True)
    return home, mem


def test_restore_moves_the_live_folder_aside_and_puts_the_snapshot_in_its_place(tmp_path):
    """Fails where restore was only a paragraph of instructions."""
    from ghost_agent.memory.snapshot import restore_memory, take_snapshot
    home, mem = _home_with_profile(tmp_path, "Elena")
    snap = take_snapshot(home, tmp_path / "snaps", "test")
    assert snap.get("ok"), snap
    (mem / "user_profile.json").write_text('{"root": {"name"')              # the store breaks
    open(mem / "knowledge_graph.db", "w").close()
    res = restore_memory(home, Path(snap["path"]))
    assert res["ok"], res
    assert ProfileMemory(mem).load()["root"]["name"] == "Elena"
    assert GraphMemory(mem).count_edges() == 1
    aside = Path(res["set_aside"])
    assert aside.is_dir() and (aside / "user_profile.json").read_text() == '{"root": {"name"'


def test_restore_refuses_beside_a_running_holder_and_changes_nothing(tmp_path):
    from ghost_agent.memory.snapshot import restore_memory, take_snapshot
    home, mem = _home_with_profile(tmp_path, "Elena")
    snap = take_snapshot(home, tmp_path / "snaps", "test")
    ProfileMemory(mem).update("root", "name", "Markos")
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    proc = subprocess.Popen([sys.executable, "-c", _HOLD, str(mem)], stdout=subprocess.PIPE, env=env, text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        res = restore_memory(home, Path(snap["path"]))
    finally:
        proc.kill()
        proc.wait()
    assert not res["ok"] and "another process" in res["problems"][0]
    assert ProfileMemory(mem).load()["root"]["name"] == "Markos"
    assert not list((home / "system").glob("memory.broken-*"))


def test_restore_refuses_a_snapshot_without_the_folder(tmp_path):
    from ghost_agent.memory.snapshot import restore_memory
    home, mem = _home_with_profile(tmp_path, "Elena")
    res = restore_memory(home, tmp_path / "nothing-here")
    assert not res["ok"] and ProfileMemory(mem).load()["root"]["name"] == "Elena"


def test_restore_refuses_a_snapshot_that_holds_no_profile_and_a_wrong_home(tmp_path):
    """Review r1: an empty `memory/` folder, a torn profile and a wrong GHOST_HOME all restored with ok."""
    from ghost_agent.memory.snapshot import restore_memory
    home, mem = _home_with_profile(tmp_path, "Elena")
    empty = tmp_path / "snap-empty"
    (empty / "memory").mkdir(parents=True)
    torn = tmp_path / "snap-torn"
    (torn / "memory").mkdir(parents=True)
    (torn / "memory" / "user_profile.json").write_text('{"root": {"na')
    for snap in (empty, torn):
        res = restore_memory(home, snap)
        assert not res["ok"] and "user_profile.json does not read" in res["problems"][0]
    good = tmp_path / "snap-good"
    (good / "memory").mkdir(parents=True)
    (good / "memory" / "user_profile.json").write_text('{"root": {"name": "Markos"}}')
    res = restore_memory(tmp_path / "no-such-home", good)
    assert not res["ok"] and "GHOST_HOME" in res["problems"][0] and not (tmp_path / "no-such-home").exists()
    assert ProfileMemory(mem).load()["root"]["name"] == "Elena"
    assert not list((home / "system").glob("memory.broken-*"))


# ── the investments drawer and the portfolio tool ────────────────────────────
def test_the_investments_block_says_the_portfolio_tool_holds_the_live_plan(tmp_path):
    """Review D7: a plan stated weeks earlier was served as current beside the
    portfolio tool's newer plan; the profile block now says which one wins."""
    pm = ProfileMemory(tmp_path)
    pm.update("investments", "portfolio_allocation", "60% world fund, 30% bonds, 10% cash")
    text = pm.get_context_string()
    assert "## Investments:" in text and "use the `portfolio` tool" in text
    assert text.index("use the `portfolio` tool") < text.index("60% world fund")
    (tmp_path / "other").mkdir()
    pm2 = ProfileMemory(tmp_path / "other")
    pm2.update("root", "location", "Athens")
    assert "portfolio" not in pm2.get_context_string()


# ── the live repair script ───────────────────────────────────────────────────
def _repair():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "repair_4wm_live", Path(__file__).resolve().parents[1] / "scripts" / "repair_4wm_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_repair_folds_invented_categories_the_way_the_extractor_now_files_them(tmp_path):
    R = _repair()
    pm = ProfileMemory(tmp_path)
    pm.update("root", "location", "Athens, Greece")
    pm.update("root", "address", "Kaledonias 83, Kalopetres 10101")
    raw = pm.load_raw()
    raw["location"] = {"city": "Athens", "home_address": "Kaledonias 83, Kalopetres 10101"}
    raw["address"] = {"home_address": "Kaledonias 83 / Kalopetres 10101"}
    raw["investment strategy"] = {"portfolio_allocation": "60% world fund, 30% bonds"}
    pm.save(raw)
    plan = R.plan_folds(pm)
    assert sorted(plan) == sorted([
        ("investment strategy", "portfolio_allocation", "investments", "portfolio_allocation", "move"),
        ("location", "city", "root", "location", "drop_poorer"),
        ("location", "home_address", "root", "address", "drop_same"),
        ("address", "home_address", "root", "address", "drop_same")])
    R.apply_folds(pm, plan)
    data = pm.load()
    assert set(data) >= {"root", "investments"} and not {"location", "address", "investment strategy"} & set(data)
    assert data["root"]["location"] == "Athens, Greece"
    assert data["root"]["address"] == "Kaledonias 83, Kalopetres 10101"
    assert data["investments"]["portfolio_allocation"] == "60% world fund, 30% bonds"


def test_the_repair_never_replaces_a_stored_value(tmp_path):
    """Review r2: a richer value replaced the stored one (and the poorer one
    was kept nowhere); a different value was moved beside it under a made-up
    key. Now both are left where they are."""
    R = _repair()
    pm = ProfileMemory(tmp_path)
    pm.update("root", "location", "Athens")
    raw = pm.load_raw()
    raw["location"] = {"city": "Athens, Greece"}
    raw["residence"] = {"city": "Patras"}
    pm.save(raw)
    plan = R.plan_folds(pm)
    assert ("location", "city", "root", "location", "leave") in plan
    R.apply_folds(pm, plan)
    data = pm.load_raw()
    from ghost_agent.memory.profile import unwrap
    assert unwrap(data["root"]["location"]) == "Athens"
    assert unwrap(data["location"]["city"]) == "Athens, Greece" and unwrap(data["residence"]["city"]) == "Patras"


def test_the_repair_never_files_another_persons_field_as_the_owners(tmp_path):
    """Review r2: --apply made the wife's birthday root.birthday, the doctor's
    phone root.phone, the landlord's age root.age, a son's town root.location."""
    R = _repair()
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    raw = pm.load_raw()
    raw.update({"wife": {"name": "Danae", "birthday": "1990-04-02", "employer": "Kedros"},
                "doctor": {"name": "Dr Petrou", "phone": "+30 210 555 0101", "address": "Kaledonias 12"},
                "landlord": {"email": "landlord@example.com", "age": "67"},
                "kosmas": {"age": "9", "location": "Kifisia"},
                "contact": {"doctor_phone": "+30 210 555 0102", "work_email": "elena@example.com"},
                "residence": {"type": "rented flat", "since": "2019"}})
    pm.save(raw)
    before = json.dumps(pm.load_raw(), sort_keys=True)
    plan = R.plan_folds(pm)
    assert all(a == "leave" and tc is None for _c, _k, tc, _tk, a in plan), plan
    R.apply_folds(pm, plan)
    data = pm.load_raw()
    assert set(data["root"]) == {"name"}
    assert json.dumps(data, sort_keys=True) == before


def test_each_fold_is_decided_on_the_profile_as_it_is_then(tmp_path):
    """Review r2: a plan made once moved one address into root.address and
    the next pushed it into `previous`. And a move kept its date and its
    `previous` (it came with today's date and lost its earlier value)."""
    R = _repair()
    pm = ProfileMemory(tmp_path)
    raw = pm.load_raw()
    raw["location"] = {"home_address": {"v": "Kaledonias 83, Kalopetres 10101", "as_of": "2026-10-01T09:00:00Z",
                                        "previous": {"v": "Korinthou 12, Patras", "as_of": "2026-01-05T09:00:00Z"}}}
    raw["address"] = {"home_address": "Agiou 4, Athens"}
    src = raw["location"]["home_address"]
    pm.save(raw)
    plan = R.plan_folds(pm)
    assert {a for *_x, a in plan} == {"move"}             # both see an empty root.address when planned
    R.apply_folds(pm, plan)
    data = pm.load_raw()
    from ghost_agent.memory.profile import unwrap
    assert data["root"]["address"] == src                 # the item whole: date and `previous`
    assert unwrap(data["address"]["home_address"]) == "Agiou 4, Athens"   # left: root.address was filled by then


def test_forgetting_the_owners_own_name_removes_no_vector_fact(tmp_path):
    """Review r2: with the profile unreadable (and readable too) the vector leg
    deleted "User name is Elena" and "Elena prefers the morning ferry", while
    the graph and episode legs held back."""
    pm, vm = ProfileMemory(tmp_path), _vm()
    pm.update("root", "name", "Elena")
    vm.collection.add(ids=["n1"], documents=["Elena prefers the morning ferry"], metadatas=[{"type": "auto"}])
    out = asyncio.run(M.tool_unified_forget("Elena", sandbox_dir=tmp_path, memory_system=vm, profile_memory=pm))
    assert vm.collection.get(ids=["n1"])["ids"] == ["n1"], out
    pm.file_path.write_text('{"root": {"na')
    torn = ProfileMemory(tmp_path)
    torn.load()
    out = asyncio.run(M.tool_unified_forget("Elena", sandbox_dir=tmp_path, memory_system=vm, profile_memory=torn))
    assert vm.collection.get(ids=["n1"])["ids"] == ["n1"], out
    assert "not searched" in out


# ── review r3 ────────────────────────────────────────────────────────────────
def test_a_lagging_store_does_not_resweep_the_store_that_synced(tmp_path, monkeypatch):
    """Review r3: while the vector mirror lagged, the removal row was swept
    again every cycle and a graph-only fact stated since was deleted."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    _update(pm, gm, vm, "root", "hobby", "pottery")
    assert not pm.delete("root", "hobby").startswith("Error")
    real = vm.collection.delete

    def _down(*a, **k):
        raise RuntimeError("vector store busy")
    monkeypatch.setattr(vm.collection, "delete", _down)
    assert asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))[1] >= 1
    monkeypatch.setattr(vm.collection, "delete", real)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_HOBBY", "object": "chess"}], raw=True)
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert ("user", "HAS_HOBBY", "chess") in _edges(gm)
    assert not any("pottery" in d for d in _identity(vm)), "the lagging store was never swept"
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert [r for r in M._removed_profile_fields(pm) if r[0]] == []


def test_a_marker_with_a_malformed_swept_list_counts_as_unreadable(tmp_path):
    """Review r3: `{"swept": "<text>"}` read as a set of characters, so every
    row was swept again."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    pm.update("root", "hobby", "chess"); pm.delete("root", "hobby")
    (tmp_path / M._MIRROR_SWEEP_FILE).write_text(json.dumps({"swept": "abcdef0123456789"}))
    gm.add_triplets([{"subject": "user", "predicate": "HAS_HOBBY", "object": "sailing"}], raw=True)
    asyncio.run(M.resync_all_owner_mirrors(pm, gm, vm))
    assert ("user", "HAS_HOBBY", "sailing") in _edges(gm)
    assert isinstance(json.loads((tmp_path / M._MIRROR_SWEEP_FILE).read_text())["swept"], list)


def test_the_repair_folds_only_into_its_fixed_root_fields(tmp_path):
    """Review r3: no test failed with the word list, the target list or the
    other-person check removed. Every root fold lands in one of the five
    fields; another person's investment key and a capitalised or list field
    are left as they are."""
    R = _repair()
    pm = ProfileMemory(tmp_path)
    raw = pm.load_raw()
    raw.update({"contact": {"name": "Elena K", "home": "Kalopetres", "mail": "elena@example.com",
                            "birthday": "1985-02-01", "number": "+30 210 555 0199", "full": "x"},
                "personal": {"age": "41", "employer": "Kedros", "city": "Athens"},
                "investment strategy": {"wife_pension": "bonds", "monthly": "200 euros"},
                "Contact": {"Phone": "+30 210 555 0100"},
                "addresses": {"home": ["Kaledonias 83, Kalopetres 10101", "Ermou 12, Patras"]}})
    pm.save(raw)
    plan = R.plan_folds(pm)
    for cat, k, tc, tk, a in plan:
        if tc == "root":
            assert tk in R.ROOT_TARGETS, (cat, k, tk)
    by = {(c, k): (tc, a) for c, k, tc, _tk, a in plan}
    assert by[("investment strategy", "wife_pension")] == (None, "leave")
    assert by[("investment strategy", "monthly")][0] == "investments"
    for key in (("contact", "name"), ("contact", "birthday"), ("personal", "age"), ("personal", "employer"),
                ("Contact", "Phone"), ("addresses", "home")):
        assert by[key] == (None, "leave"), key
    R.apply_folds(pm, plan)
    root = pm.load_raw()["root"]
    assert not {"name", "birthday", "age", "employer"} & (set(root) - {"name"}) and root.get("name") == "User"
    assert "address" not in root


def test_the_repair_removes_only_notes_that_copy_the_street_address(tmp_path):
    """Review r3: rows were selected by the street name alone or two words of
    a description ("the Kaledonias bakery sells the best koulouri")."""
    R = _repair()
    pm, vm = ProfileMemory(tmp_path), _vm()
    pm.update("root", "address", "Kaledonias 83, Kalopetres 10101")
    pm.update("relationships", "kosmas_description", "brown curly hair, green eyes")
    docs = {"a": "The user lives at Kaledonias 83 in Kalopetres", "b": "Elena's home: 83 Kaledonias, Kalopetres",
            "c": "The Kaledonias bakery sells the best koulouri", "d": "Elena dyed her hair brown; curly styles suit her",
            "e": "Kaledonias metro has a café, table 83 is by the window"}
    vm.collection.add(ids=list(docs), documents=list(docs.values()), metadatas=[{"type": "auto"}] * len(docs))
    assert sorted(i for i, _d in R.address_auto_rows(pm, vm)) == ["a", "b"]


# ── §4WM battery (scripts/mutate_4wm.py): guards no earlier test reached ─────
def test_the_copy_of_a_damaged_profile_is_kept_once_across_runs_in_different_seconds(tmp_path, monkeypatch):
    """Battery S5: one copy per CONTENT — three boots seconds apart named three
    sidecars when the content check was skipped (same-second runs share a name)."""
    import time as _t
    clock = iter(range(1_000_000, 1_000_100, 7))
    monkeypatch.setattr(_t, "time", lambda: float(next(clock)))
    pm = ProfileMemory(tmp_path)
    pm.file_path.write_text('{"root": {"name": "El')
    for _ in range(3):
        ProfileMemory(tmp_path).load()
    assert len(list(tmp_path.glob("user_profile.corrupt-*.json"))) == 1


def test_a_sentence_without_a_number_is_never_a_revision():
    """Battery N1: two spellings of one sentence with no number in them."""
    assert not _number_revision("Likes green Tea", "likes green tea")
    assert not _number_revision("sails on weekends", "sails on  weekends")


def test_one_word_beside_an_amount_is_not_one_fact_revised():
    """Battery N3: the rule needs TWO words (3+ letters) around the amount."""
    assert not _number_revision("90% stocks", "80% stocks")
    assert _number_revision("200 euros monthly rent", "250 euros monthly rent")


def test_a_list_item_restated_in_another_case_is_not_a_second_item(tmp_path):
    """Battery N7: the exact (case-blind) restatement of a list item renews it in place."""
    pm = ProfileMemory(tmp_path)
    raw = pm.load_raw()
    raw["interests"] = {"hobbies": ["Sailing", "chess"]}
    pm.save(raw)
    pm.update("interests", "hobbies", "sailing")
    assert pm.load()["interests"]["hobbies"] == ["sailing", "chess"]


def test_the_vector_mirror_sync_only_adds_when_additive(tmp_path):
    """Battery AD2 (§4WM r4): the extractor's sync never deletes an identity row."""
    vm = _vm()
    vm.sync_owner_field("hobby", ["chess"])
    vm.sync_owner_field("hobby", ["piano"], additive=True)
    assert _identity(vm) == ["User hobby is chess", "User hobby is piano"]
    vm.sync_owner_field("hobby", ["piano"])                     # the owner's own sync still replaces
    assert _identity(vm) == ["User hobby is piano"]


class _OldStore:
    """A mirror store from before the additive switch."""
    def __init__(self):
        self.calls = []

    def sync_owner_field(self, key, values, category="root", retire_legacy=False, legacy_values=()):
        self.calls.append((key, list(values), category, retire_legacy))
        return 0, 0


class _NewStore(_OldStore):
    def sync_owner_field(self, key, values, category="root", retire_legacy=False, legacy_values=(),
                         as_of_by_value=None, additive=False):
        self.calls.append((key, list(values), category, retire_legacy, additive))
        return 0, 0


def test_an_additive_sync_skips_a_store_without_the_switch(tmp_path):
    """Battery AD4 (§4WM r4): a store that cannot be told "add only" is not synced by the extractor."""
    pm = ProfileMemory(tmp_path)
    pm.update("interests", "hobbies", "chess")
    old = _OldStore()
    assert asyncio.run(M.sync_owner_mirrors("interests", "hobbies", pm, old, None, additive=True)) == []
    assert old.calls == []
    assert asyncio.run(M.sync_owner_mirrors("interests", "hobbies", pm, old, None)) == []
    assert len(old.calls) == 1


def test_an_additive_sync_never_retires_legacy_rows(tmp_path):
    """Battery AD6 (§4WM r4): retiring the pre-fix unqualified mirror deletes — not on the additive path."""
    pm = ProfileMemory(tmp_path)
    pm.update("interests", "hobbies", "chess")
    new = _NewStore()
    asyncio.run(M.sync_owner_mirrors("interests", "hobbies", pm, new, None, additive=True))
    asyncio.run(M.sync_owner_mirrors("interests", "hobbies", pm, new, None))
    (_k, _v, _c, retire_add, add_flag), (_k2, _v2, _c2, retire_owner, owner_flag) = new.calls
    assert (retire_add, add_flag) == (False, True)
    assert (retire_owner, owner_flag) == (True, False)


def test_one_add_only_call_never_writes_a_value_and_its_revision(tmp_path):
    """Battery A6: on an empty plural field, a later item that REVISES an earlier one of the same call is refused."""
    pm = ProfileMemory(tmp_path)
    r = pm.add_only("investments", "core_funds", ["90% world fund", "80% world fund"])
    assert r.written == ["90% world fund"]
    assert [why for _n, why in r.refused] == ["repeats another value of this update"]


def _held_list(pm, cat, key, items):
    raw = pm.load_raw()
    raw.setdefault(cat, {})[key] = list(items)
    pm.save(raw)


def test_an_item_that_revises_one_appended_in_the_same_call_is_refused(tmp_path):
    """Battery A14: judged against the stored items AND the ones this call already appended."""
    pm = ProfileMemory(tmp_path)
    _held_list(pm, "interests", "hobbies", ["chess"])
    r = pm.add_only("interests", "hobbies", ["piano lessons weekly", "piano lessons daily"])
    assert r.written == ["piano lessons weekly"]
    assert pm.load()["interests"]["hobbies"] == ["chess", "piano lessons weekly"]


def test_a_list_one_short_of_its_cap_takes_one_item_and_evicts_nothing(tmp_path):
    """Battery A16: the count grows with each append, so the cap is met inside one call."""
    pm = ProfileMemory(tmp_path)
    held = ["chess", "sailing", "tennis", "rowing", "pottery", "baking", "cycling"]
    _held_list(pm, "interests", "hobbies", held)
    r = pm.add_only("interests", "hobbies", ["juggling", "origami"])
    assert r.written == ["juggling"]
    assert any("the list holds 8 values" in why for _n, why in r.refused)
    assert pm.load()["interests"]["hobbies"] == held + ["juggling"]


def test_the_same_leading_word_revises_a_list_item_but_a_short_article_does_not(tmp_path):
    """Battery A17/A18: "sailing yachts" revises "sailing dinghies"; "a blue car" is not "a red bike"."""
    pm = ProfileMemory(tmp_path)
    _held_list(pm, "interests", "hobbies", ["sailing dinghies"])
    r = pm.add_only("interests", "hobbies", "sailing yachts")
    assert not r.written and r.refused[0][1] == "it revises a stored item"
    _held_list(pm, "assets", "vehicles", ["a red bike"])
    assert pm.add_only("assets", "vehicles", "a blue car").written == ["a blue car"]


def test_a_richer_spelling_of_a_list_item_is_a_revision(tmp_path):
    """Battery A20: "an oak tree house" says more than the stored "an oak tree" — not a second item."""
    pm = ProfileMemory(tmp_path)
    _held_list(pm, "assets", "trees", ["an oak tree"])
    r = pm.add_only("assets", "trees", "an oak tree house")
    assert not r.written and r.refused[0][1] == "it revises a stored item"


def test_a_value_the_stored_value_already_says_with_more_is_unchanged(tmp_path):
    """Battery A19: "Patras" against the stored "Patras, Greece" is a no-op, not a refusal."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "location", "Patras, Greece")
    r = pm.add_only("root", "location", "Patras")
    assert str(r) == "unchanged" and not r.refused and not r.written
    assert pm.load()["root"]["location"] == "Patras, Greece"


def test_the_refusal_log_line_never_prints_the_stored_birth_date(tmp_path, monkeypatch):
    """Battery A23: the store's CONFLICT text quotes the birth date; the one log line names the reason only."""
    import ghost_agent.memory.profile as _P
    lines = []
    monkeypatch.setattr(_P, "pretty_log", lambda title, text="", *a, **k: lines.append(f"{title}: {text}"))
    pm = ProfileMemory(tmp_path)
    pm.update("root", "birthdate", "1985-06-14")
    r = pm.add_only("root", "age", "12")
    assert not r.written and r.refused
    skip = [ln for ln in lines if ln.startswith("Profile Skip")]
    assert len(skip) == 1 and "disagrees with the stored birth date" in skip[0]
    assert "1985" not in skip[0]


def test_five_rows_is_enough_to_alarm_and_four_is_not(tmp_path):
    """Battery W2: the alarm threshold is 5 rows (`ALARM_FROM`)."""
    for n, alarms in ((5, True), (4, False)):
        d = tmp_path / f"s{n}"
        d.mkdir()
        assert store_watch.note(d, {"graph": n}) == []
        assert bool(store_watch.note(d, {"graph": 0})) is alarms, n


def test_the_writer_lock_this_process_holds_is_not_another_writer(tmp_path):
    """Battery L1: the running agent holds the lock itself — its own writes go through."""
    from ghost_agent.memory.store_lock import acquire_writer_lock, release_writer_lock
    acquire_writer_lock(tmp_path, "the agent")
    try:
        assert other_writer(tmp_path) is None
        pm, gm = ProfileMemory(tmp_path), GraphMemory(tmp_path)
        assert pm.update("root", "hobby", "sailing").startswith("Synchronized")
        assert gm.add_triplets([{"subject": "user", "predicate": "HAS_PET", "object": "bruno"}], raw=True) == 1
    finally:
        release_writer_lock(tmp_path)


def test_the_prune_keeps_a_kept_predicate_only_on_the_owners_edges(tmp_path):
    """Battery G4: `markos HAS_HOBBY golf` is no mirror of the owner's field — it ages out."""
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "user", "predicate": "HAS_HOBBY", "object": "sailing"},
                     {"subject": "markos", "predicate": "HAS_HOBBY", "object": "golf"}], raw=True)
    _backdate(gm, 46)
    assert gm.prune_stale_edges(keep_predicates={"HAS_HOBBY"}) == 1
    assert _edges(gm) == {("user", "HAS_HOBBY", "sailing")}


def test_the_fact_history_forgets_a_row_whose_previous_value_names_the_person(tmp_path):
    """Battery F5: a "replaced" row repeats the old value in `prev_value`."""
    led = FactLedger(tmp_path)
    led.record(store="profile", category="relationships", key="partner", value="Stavros", event="replaced",
               prev_value="Markos")
    led.record(store="profile", category="root", key="hobby", value="sailing", event="stated")
    assert led.forget_mentions(lambda t: "markos" in t.lower()) == 1
    assert led.count() == 1


def test_restore_refuses_a_profile_that_is_not_an_object_and_a_snapshot_that_does_not_verify(tmp_path):
    """Battery R2/R4: a list in user_profile.json, or a broken database in the snapshot, restores nothing."""
    from ghost_agent.memory.snapshot import restore_memory
    home, mem = _home_with_profile(tmp_path, "Elena")
    listed = tmp_path / "snap-list"
    (listed / "memory").mkdir(parents=True)
    (listed / "memory" / "user_profile.json").write_text('["Markos"]')
    res = restore_memory(home, listed)
    assert not res["ok"] and "user_profile.json does not read" in res["problems"][0]
    broken = tmp_path / "snap-broken-db"
    (broken / "memory").mkdir(parents=True)
    (broken / "memory" / "user_profile.json").write_text('{"root": {"name": "Markos"}}')
    (broken / "memory" / "knowledge_graph.db").write_bytes(b"this is not a database at all" * 50)
    res = restore_memory(home, broken)
    assert not res["ok"] and res["problems"][0].startswith("the snapshot does not verify")
    assert ProfileMemory(mem).load()["root"]["name"] == "Elena"
    assert not list((home / "system").glob("memory.broken-*"))


def test_a_degraded_profile_names_no_mirror_predicates(tmp_path):
    """Battery M1: the default identity served by an unreadable profile is not the owner's fields."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "hobby", "sailing")
    pm.file_path.write_text('{"root": {"hob')
    pm.load()
    assert M.owner_mirror_predicates(pm) == set()


def test_a_value_hidden_by_its_shape_is_kept_out_of_a_visible_namesakes_mirror(tmp_path):
    """Battery M4: `root.pet_name` holds a street (hidden by value, not by key);
    syncing the visible `pet.name` must not mirror it."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    raw = pm.load_raw()
    raw["root"]["pet_name"] = "Kaledonias 83, Kalopetres 10101"
    raw["pet"] = {"name": "Bruno"}
    pm.save(raw)
    asyncio.run(M.sync_owner_mirrors("pet", "name", pm, gm, vm))
    assert {e[2] for e in _edges(gm) if e[1] == "HAS_PET_NAME"} == {"bruno"}
    assert not any("Kaledonias" in d for d in _identity(vm))


def test_a_spaced_namesake_shares_the_graph_edge_but_not_the_vector_row(tmp_path):
    """Battery M5: the vector row is named with the space kept, so only an EXACT namesake joins it."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    pm.update("work", "current project", "Atlas")
    pm.update("work", "current_project", "Lighthouse audit")
    asyncio.run(M.sync_owner_mirrors("work", "current_project", pm, gm, vm))
    rows = [d for d in _identity(vm) if "Lighthouse" in d or "Atlas" in d]
    assert rows == ["User work_current_project is Lighthouse audit"], rows


def test_the_store_maintenance_keeps_the_mirror_edges_of_held_fields(tmp_path):
    """Battery D1: the idle maintenance passes the held fields' predicates to the prune."""
    from ghost_agent.core.dream import Dreamer
    pm, gm = ProfileMemory(tmp_path), GraphMemory(tmp_path)
    pm.update("root", "skills", "sailing")
    asyncio.run(M.sync_owner_mirrors("root", "skills", pm, gm, None))
    gm.add_triplets([{"subject": "user", "predicate": "HAS_TEST_COLOUR", "object": "teal"}], raw=True)
    _backdate(gm, 46)
    ctx = SimpleNamespace(profile_memory=pm, graph_memory=gm, memory_system=None, memory_dir=None,
                          project_store=None, trajectory_collector=None)
    asyncio.run(Dreamer(ctx)._store_maintenance("m"))
    left = {e[1] for e in _edges(gm)}
    assert "HAS_SKILLS" in left and "HAS_TEST_COLOUR" not in left


@pytest.mark.parametrize("rid, gone", [("req-1", True), ("probe-1", False)])
def test_deleting_a_field_takes_or_marks_its_own_auto_rows(tmp_path, rid, gone):
    """Battery M26: a removed value supersedes the `auto` rows written with that field. §5BI: in the owner's own request
    they are removed: a marked one came back as "a past value"."""
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    pm.update("root", "location", "Athens")
    vm.collection.add(ids=["a1", "a2"], documents=["The user lives in Athens near the port.",
                                                   "The user likes the ferry to Patras."],
                      metadatas=[{"type": "auto", "field": "root.location"}, {"type": "auto"}])
    out = _update(pm, gm, vm, "root", "location", "", rid=rid)
    assert "location" not in pm.load()["root"], out
    metas = dict(zip(*(lambda g: (g["ids"], g["metadatas"]))(vm.collection.get(ids=["a1", "a2"], include=["metadatas"]))))
    assert ("a1" not in metas) if gone else metas["a1"].get("superseded")
    assert not metas["a2"].get("superseded")


def test_a_replacement_through_the_memory_bus_marks_the_fields_auto_rows(tmp_path):
    """Battery M27: the bus path marks the replaced field's `auto` rows, as the direct path does."""
    from ghost_agent.core.bus import MemoryBus
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), _vm()
    pm.update("root", "location", "Athens")
    vm.collection.add(ids=["a1", "a2"], documents=["The user lives in Athens near the port.",
                                                   "The user likes the ferry to Patras."],
                      metadatas=[{"type": "auto", "field": "root.location"}, {"type": "auto"}])
    bus = MemoryBus(vector_memory=vm, graph_memory=gm, profile_memory=pm)
    t = request_id_context.set("req-bus")
    try:
        out = asyncio.run(M.tool_update_profile("root", "location", "Patras", memory_bus=bus))
    finally:
        request_id_context.reset(t)
    assert pm.load()["root"]["location"] == "Patras", out
    got = vm.collection.get(ids=["a1", "a2"], include=["metadatas"])
    metas = dict(zip(got["ids"], got["metadatas"]))
    assert metas["a1"].get("superseded") and not metas["a2"].get("superseded")


def test_the_repair_folds_a_contact_phone_and_leaves_a_key_with_a_foreign_word(tmp_path):
    """Battery P5/P7/P8: `contact` is an owner category and `phone` a root target;
    `lives_in` resolves to root.location but "in" is not a home/contact word — left as is."""
    R = _repair()
    pm = ProfileMemory(tmp_path)
    raw = pm.load_raw()
    raw.update({"contact": {"phone": "+30 210 555 0123", "email": "elena@example.com"},
                "residence": {"lives_in": "Patras"}})
    raw["root"]["email"] = ""                       # an EMPTY target is filled (battery P9)
    pm.save(raw)
    plan = R.plan_folds(pm)
    assert ("contact", "email", "root", "email", "move") in plan
    assert ("contact", "phone", "root", "phone", "move") in plan
    assert ("residence", "lives_in", None, None, "leave") in plan


def test_the_repair_drops_a_list_only_when_the_target_holds_every_item(tmp_path):
    """Battery P10: a folded list with an item the target lacks is left as is."""
    R = _repair()
    pm = ProfileMemory(tmp_path)
    raw = pm.load_raw()
    raw["investments"] = {"funds": ["VUAA", "EMIM"], "bonds": ["AGGH"]}
    raw["investment strategy"] = {"funds": ["VUAA"], "bonds": ["AGGH", "IBGS"]}
    pm.save(raw)
    plan = R.plan_folds(pm)
    assert ("investment strategy", "funds", "investments", "funds", "drop_same") in plan
    assert ("investment strategy", "bonds", "investments", "bonds", "leave") in plan
