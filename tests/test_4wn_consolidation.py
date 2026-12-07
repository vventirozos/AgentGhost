"""§4WN (A1, A3–A9) — consolidation review fixes: superseded rows, generic
graph merges, the dead `smart_update`, the graph-archive purge lock, extractor
retries, the frozen eviction tier, shared episode twins and repeated merge
candidates. Real stores; only model calls are replaced. All owner data here is
fictional (Elena, Athens/Patras)."""
import asyncio
import datetime
import json
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from ghost_agent.memory.episodes import EpisodicMemory
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.vector import VectorMemory


def _vm(tmp_path):
    return VectorMemory(Path(tempfile.mkdtemp(dir=tmp_path)), "http://mock-url")


def _meta(vm, text):
    import hashlib
    got = vm.collection.get(ids=[hashlib.md5(text.encode()).hexdigest()], include=["metadatas"])
    return (got.get("metadatas") or [{}])[0]


# ── A1: restating a superseded fact makes it current again ──────────────────
FACT = "The user lives in Athens."


def _superseded_row(tmp_path):
    from ghost_agent.core.agent import _mark_auto_rows_superseded
    vm = _vm(tmp_path)
    vm.add(FACT, {"timestamp": "2026-11-01T10:00:00.000000Z", "type": "auto", "field": "root.location"})
    assert _mark_auto_rows_superseded(vm, "root.location", when="2026-11-02T10:00:00.000000Z") == 1
    assert _meta(vm, FACT).get("superseded")
    return vm


def test_a1_restating_a_superseded_fact_clears_the_mark(tmp_path):
    """A → B → A: the add after the replacement only MERGED metadata, so the
    `superseded` stamp stayed and recall kept hiding the owner's current fact."""
    from ghost_agent.tools.memory import _meta_flag
    vm = _superseded_row(tmp_path)
    assert vm.add(FACT, {"timestamp": "2026-11-03T10:00:00.000000Z", "type": "auto",
                         "field": "root.location"}) == VectorMemory.ADD_REFRESHED
    assert not _meta_flag(_meta(vm, FACT).get("superseded"))


def test_a1_an_older_replayed_statement_does_not_clear_the_mark(tmp_path):
    """A journal item stated BEFORE the replacement (a retry, a recovered
    in-flight item) is not a new statement: the mark stays."""
    vm = _superseded_row(tmp_path)
    vm.add(FACT, {"timestamp": "2026-11-01T12:00:00.000000Z", "type": "auto"})
    assert _meta(vm, FACT).get("superseded") == "2026-11-02T10:00:00.000000Z"


def test_a1_a_cleared_row_can_be_marked_again(tmp_path):
    """A → B → A → B: the "" left by a clear is read as not superseded."""
    from ghost_agent.core.agent import _mark_auto_rows_superseded
    vm = _superseded_row(tmp_path)
    vm.add(FACT, {"timestamp": "2026-11-03T10:00:00.000000Z", "type": "auto", "field": "root.location"})
    assert _mark_auto_rows_superseded(vm, "root.location", when="2026-11-04T10:00:00.000000Z") == 1
    assert _meta(vm, FACT).get("superseded") == "2026-11-04T10:00:00.000000Z"


# ── A6: the refresh never moves `timestamp` backwards ───────────────────────
def test_a6_an_older_restatement_keeps_the_newer_timestamp(tmp_path):
    vm = _vm(tmp_path)
    vm.add(FACT, {"timestamp": "2026-11-05T10:00:00.000000Z", "type": "auto"})
    vm.add(FACT, {"timestamp": "2026-11-01T10:00:00.000000Z", "type": "auto"})
    assert _meta(vm, FACT)["timestamp"] == "2026-11-05T10:00:00.000000Z"
    vm.add(FACT, {"timestamp": "2026-11-06T10:00:00.000000Z", "type": "auto"})
    assert _meta(vm, FACT)["timestamp"] == "2026-11-06T10:00:00.000000Z"


# ── A6: a re-queued extraction does not write the graph twice ───────────────
def _extract_agent(tmp_path, monkeypatch):
    from ghost_agent.core.agent import GhostAgent, GhostContext
    from ghost_agent.memory.journal import MemoryJournal
    from ghost_agent.memory.profile import ProfileMemory
    monkeypatch.setenv("GHOST_GRAPH_FREEFORM", "1")
    ctx = MagicMock(spec=GhostContext)
    ctx.args = MagicMock()
    ctx.args.smart_memory = 0.9
    ctx.llm_client = MagicMock()
    ctx.llm_client.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": json.dumps(
        {"score": 1.0, "fact": "The user likes chess.", "profile_update": None,
         "graph_triplets": [{"subject": "User", "predicate": "LIKES", "object": "chess"}]})}}]})
    ctx.memory_system = MagicMock()
    # the first drain fails AFTER the graph write (a gate bug → re-queued once)
    ctx.memory_system.add.side_effect = [RuntimeError("gate bug"), "stored"]
    ctx.graph_memory = GraphMemory(tmp_path)
    ctx.profile_memory = ProfileMemory(tmp_path)
    ctx.profile_memory.update("root", "name", "Elena")
    ctx.adaptive_threshold = None
    ctx.project_store = None
    ctx.current_project_id = None
    ctx.journal = MemoryJournal(tmp_path)
    ctx.last_activity_time = datetime.datetime.now() - datetime.timedelta(hours=1)
    a = GhostAgent(ctx)
    ctx.journal.append("smart_memory", {"text": "USER: I like chess.\nAI: nice", "model": "m",
                                        "user": "I like chess."})
    return a


def _weight(gm, s, p, o):
    with sqlite3.connect(gm.db_path) as c:
        row = c.execute("SELECT weight FROM triplets WHERE subject=? AND predicate=? AND object=?",
                        (s, p, o)).fetchone()
    return row[0] if row else None


def test_a6_a_requeued_item_does_not_reapply_its_graph_write(tmp_path, monkeypatch):
    """Each retry added +1 weight, and weight > 1 reads as "reinforced" to
    `prune_stale_edges` — one statement plus one retry never decayed."""
    a = _extract_agent(tmp_path, monkeypatch)
    asyncio.run(a.process_journal_queue(respect_idle=False))
    assert _weight(a.context.graph_memory, "user", "LIKES", "chess") == 1
    assert a.context.journal.pending_count() == 1          # re-queued
    asyncio.run(a.process_journal_queue(respect_idle=False))
    assert a.context.memory_system.add.call_count == 2      # the fact landed on the retry
    assert a.context.journal.pending_count() == 0
    assert _weight(a.context.graph_memory, "user", "LIKES", "chess") == 1


def test_a6_the_committed_mark_does_not_split_the_items_identity():
    """The journal's dedup/ack key ignores bookkeeping; `committed` is bookkeeping."""
    from ghost_agent.memory.journal import MemoryJournal
    item = {"type": "smart_memory", "data": {"text": "USER: hi"}, "ts": 1.0}
    assert MemoryJournal._dedup_key(item) == MemoryJournal._dedup_key(dict(item, committed={"graph": True}))


# ── A3: generic subjects are never merged or reconciled ─────────────────────
def _status_graph(tmp_path):
    gm = GraphMemory(tmp_path)
    gm.add_triplets([{"subject": "project", "predicate": "HAS_STATUS", "object": "active"}])
    gm.add_triplets([{"subject": "project", "predicate": "HAS_STATUS", "object": "done"}])
    gm.add_triplets([{"subject": "projects", "predicate": "HAS_STATUS", "object": "needs_user"}])
    return gm


def _live(gm, s, p):
    with sqlite3.connect(gm.db_path) as c:
        return {r[0] for r in c.execute("SELECT object FROM triplets WHERE subject=? AND predicate=? "
                                        "AND valid_until IS NULL", (s, p))}


def test_a3_a_merge_into_a_generic_subject_is_refused(tmp_path):
    """`projects` → `project` (fuzzy 0.933) expired every other project's status."""
    gm = _status_graph(tmp_path)
    assert _live(gm, "project", "HAS_STATUS") == {"active", "done"}
    assert gm.execute_graph_compression([{"old_node": "projects", "new_node": "project"}]) == 0
    assert _live(gm, "project", "HAS_STATUS") == {"active", "done"}
    assert _live(gm, "projects", "HAS_STATUS") == {"needs_user"}


def test_a3_reconcile_leaves_a_generic_subject_alone(tmp_path):
    gm = _status_graph(tmp_path)
    with sqlite3.connect(gm.db_path) as c:
        assert gm._reconcile_functional_conflicts(c.cursor(), "project") == 0
        c.commit()
    assert _live(gm, "project", "HAS_STATUS") == {"active", "done"}


def test_a3_a_generic_pair_is_not_proposed(tmp_path):
    gm = _status_graph(tmp_path)
    pairs = {tuple(sorted((c["old_node"], c["new_node"]))) for c in gm.propose_merge_candidates()}
    assert ("project", "projects") not in pairs


# ── A4: `smart_update` is gone ──────────────────────────────────────────────
def test_a4_smart_update_is_removed():
    """No production caller; it deleted the old row BEFORE adding the new one,
    with errors swallowed."""
    assert not hasattr(VectorMemory, "smart_update")


# ── A5: the archive purge holds the graph's lock ────────────────────────────
def test_a5_the_graph_archive_purge_waits_for_the_graph_lock(tmp_path):
    """A row archived between the purge's read and its replace was lost — the
    deleted edge's only copy."""
    from ghost_agent.core.dream import Dreamer
    gm = GraphMemory(tmp_path)
    ga = tmp_path / gm._ARCHIVE_FILENAME
    old = time.time() - 90 * 86400
    ga.write_text(json.dumps({"archived_at": old, "reason": "x", "subject": "a",
                              "predicate": "P", "object": "b"}) + "\n", encoding="utf-8")
    ctx = MagicMock()
    ctx.memory_dir = tmp_path
    ctx.graph_memory = gm
    ctx.episodic_memory = None
    d = Dreamer(ctx)
    out = {}
    with gm._lock:
        t = threading.Thread(target=lambda: out.update(d._purge_forget_archives()))
        t.start()
        t.join(0.5)
        assert t.is_alive(), "the purge ran without the graph's lock"
        assert gm._archive_rows("delete_edge", [("user", "LIKES", "chess", 1)])
    t.join(5)
    rows = [json.loads(r) for r in ga.read_text(encoding="utf-8").splitlines()]
    assert [r["subject"] for r in rows] == ["user"] and out.get("graph") == 1


# ── A7: eviction orders by value alone ──────────────────────────────────────
def test_a7_a_legacy_consolidated_row_is_not_evicted_before_a_less_valuable_one(tmp_path):
    """Tier 1 was `lesson='' AND consolidated=1`; nothing sets the flag since
    §4NM, so a proven legacy row went before a never-used new one."""
    em = EpisodicMemory(tmp_path)
    em.MAX_EPISODES = 2
    proven = em.record_episode(trigger="how to restart the nova llama server", outcome="ok")
    unused = em.record_episode(trigger="weather in Patras tomorrow", outcome="ok")
    with sqlite3.connect(em.db_path) as c:
        c.execute("UPDATE episodes SET consolidated = 1, access_count = 9, last_accessed = ? WHERE id = ?",
                  (time.time(), proven))
        c.execute("UPDATE episodes SET access_count = 0 WHERE id = ?", (unused,))
    em.record_episode(trigger="convert 3 miles to km", outcome="ok")
    with sqlite3.connect(em.db_path) as c:
        ids = {r[0] for r in c.execute("SELECT id FROM episodes")}
    assert proven in ids and unused not in ids


def test_a7_the_frozen_flag_helpers_are_gone():
    assert not hasattr(EpisodicMemory, "mark_consolidated")
    assert not hasattr(EpisodicMemory, "get_unconsolidated")


# ── A8: a shared twin is handed to a live duplicate ─────────────────────────
TRIG = "what is the weather in Athens today"


def _twins(vm):
    got = vm.collection.get(where={"type": "episode"}, include=["metadatas", "documents"])
    return [(d, m["episode_id"]) for d, m in zip(got["documents"], got["metadatas"])]


def test_a8_evicting_the_twins_owner_repoints_it_to_a_live_duplicate(tmp_path):
    em = EpisodicMemory(tmp_path)
    vm = _vm(tmp_path)
    em.MAX_EPISODES = 2
    first = em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    second = em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    assert _twins(vm) == [(TRIG, second)]           # the shared twin names the newest
    with sqlite3.connect(em.db_path) as c:           # the newest is the least valuable
        c.execute("UPDATE episodes SET access_count = 9, last_accessed = ? WHERE id = ?", (time.time(), first))
    em.record_episode(trigger="convert 3 miles to km", outcome="ok", vector_memory=vm)
    with sqlite3.connect(em.db_path) as c:
        assert second not in {r[0] for r in c.execute("SELECT id FROM episodes")}
    assert (TRIG, first) in _twins(vm)


def test_a8_forgetting_one_duplicate_keeps_the_others_twin(tmp_path):
    em = EpisodicMemory(tmp_path)
    vm = _vm(tmp_path)
    first = em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    second = em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    assert em.delete_episodes([second], vm, reason="test") == 1
    assert _twins(vm) == [(TRIG, first)]
    # the last copy forgotten: the twin goes
    assert em.delete_episodes([first], vm, reason="test") == 1
    assert _twins(vm) == []


def test_a8_a_lone_episode_still_loses_its_twin(tmp_path):
    em = EpisodicMemory(tmp_path)
    vm = _vm(tmp_path)
    em.MAX_EPISODES = 1
    em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    em.record_episode(trigger="convert 3 miles to km", outcome="ok", vector_memory=vm)
    assert [d for d, _ in _twins(vm)] == ["convert 3 miles to km"]


# ── A9: rejected fuzzy pairs are remembered; bad items are skipped ──────────
def _fuzzy_graph(tmp_path):
    gm = GraphMemory(tmp_path)
    for s, p, o in [("kubernetes", "RUNS_ON", "nova"), ("kubernete", "HAS", "pods"),
                    ("postgresql", "RUNS_ON", "eva"), ("postgresq", "HAS", "tables")]:
        gm.add_triplets([{"subject": s, "predicate": p, "object": o}])
    return gm


def _ctx(gm, reply):
    ctx = MagicMock()
    ctx.graph_memory = gm
    ctx.llm_client.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": reply}}]})
    return ctx


def test_a9_a_rejected_pair_is_not_asked_again(tmp_path):
    from ghost_agent.core.dream import Dreamer
    gm = _fuzzy_graph(tmp_path)
    ctx = _ctx(gm, '{"same_entity": []}')
    assert asyncio.run(Dreamer(ctx)._compress_graph_nodes("m")) == 0
    assert gm.propose_merge_candidates() == []
    # …and survives a restart (kept next to the db)
    assert GraphMemory(tmp_path).propose_merge_candidates() == []


def test_a9_one_bad_item_does_not_drop_the_rest(tmp_path):
    from ghost_agent.core.dream import Dreamer
    gm = _fuzzy_graph(tmp_path)
    n = len([c for c in gm.propose_merge_candidates() if c["kind"] == "fuzzy"])
    assert n == 2
    ctx = _ctx(gm, '{"same_entity": ["x", null, 1, 2]}')
    assert asyncio.run(Dreamer(ctx)._compress_graph_nodes("m")) == 2
    assert "kubernete" not in gm.nx_graph.nodes and "postgresq" not in gm.nx_graph.nodes


def test_a9_an_unreadable_answer_records_no_rejection(tmp_path):
    from ghost_agent.core.dream import Dreamer
    gm = _fuzzy_graph(tmp_path)
    asyncio.run(Dreamer(_ctx(gm, "not json at all"))._compress_graph_nodes("m"))
    assert len(gm.propose_merge_candidates()) == 2


def test_a9_the_rejected_list_is_bounded(tmp_path):
    gm = GraphMemory(tmp_path)
    gm._MERGE_REJECTED_MAX = 5
    for i in range(8):                       # r7: only live nodes are recorded
        gm.add_triplets([{"subject": f"node{i}a", "predicate": "LIKES", "object": f"node{i}b"}], raw=True)
    gm.record_rejected_merge_pairs([(f"node{i}a", f"node{i}b") for i in range(8)])
    kept = gm.load_rejected_merge_pairs()
    assert len(kept) == 5 and ("node7a", "node7b") in kept and ("node0a", "node0b") not in kept


# ── r2 regression tests ─────────────────────────────────────────────────────
def test_a6_r2_a_refused_graph_write_is_not_marked_committed(tmp_path, monkeypatch):
    """r2 A6: `add_triplets` returns 0 when another process holds the memory
    directory, but the item was still marked graph-committed — the re-queued
    retry then skipped the edge for good (it was never written)."""
    import sys
    from ghost_agent.memory import store_lock
    calls = {"graph": 0}

    def fake_other_writer(memory_dir):
        if sys._getframe(1).f_code.co_filename.endswith("graph.py"):
            calls["graph"] += 1
            if calls["graph"] == 1:
                return "pid 4242 (another Ghost process)"
        return None
    monkeypatch.setattr(store_lock, "other_writer", fake_other_writer)
    a = _extract_agent(tmp_path, monkeypatch)
    asyncio.run(a.process_journal_queue(respect_idle=False))
    assert calls["graph"] == 1
    assert _weight(a.context.graph_memory, "user", "LIKES", "chess") is None   # refused
    assert a.context.journal.pending_count() == 1                               # re-queued by the gate failure
    asyncio.run(a.process_journal_queue(respect_idle=False))
    assert a.context.journal.pending_count() == 0
    assert _weight(a.context.graph_memory, "user", "LIKES", "chess") == 1


def test_a1_r2_a_refresh_without_a_timestamp_clears_the_mark(tmp_path):
    """r2 A1: a restatement whose metadata carries NO timestamp cannot be an
    older replay, so it is a new statement — the `superseded` mark must clear
    (the rule: no new timestamp, or one later than the mark)."""
    from ghost_agent.tools.memory import _meta_flag
    vm = _superseded_row(tmp_path)
    assert vm.add(FACT, {"type": "auto", "field": "root.location"}) == VectorMemory.ADD_REFRESHED
    assert not _meta_flag(_meta(vm, FACT).get("superseded"))


def test_a7_r2_the_episode_being_written_is_not_its_own_victim(tmp_path):
    """r2 A7: at the cap the new row has no credit yet and sorted first by
    value — the episode just recorded was evicted instead of an older one."""
    em = EpisodicMemory(tmp_path)
    em.MAX_EPISODES = 1
    old = em.record_episode(trigger="how Markos restarts the Patras router", outcome="ok")
    with sqlite3.connect(em.db_path) as c:
        c.execute("UPDATE episodes SET access_count = 9, last_accessed = ? WHERE id = ?", (time.time(), old))
    new = em.record_episode(trigger="Kosmas asked for the Athens bus times", outcome="ok")
    with sqlite3.connect(em.db_path) as c:
        ids = {r[0] for r in c.execute("SELECT id FROM episodes")}
    assert ids == {new}


def _set_ep_time(em, ep_id, iso):
    ts = datetime.datetime.fromisoformat(iso).replace(tzinfo=datetime.timezone.utc).timestamp()
    with sqlite3.connect(em.db_path) as c:
        c.execute("UPDATE episodes SET timestamp = ? WHERE id = ?", (ts, ep_id))


def _twin_meta(vm):
    got = vm.collection.get(where={"type": "episode"}, include=["metadatas", "documents"])
    return {d: m for d, m in zip(got["documents"], got["metadatas"])}


def test_a8_r2_a_forget_repoints_the_twin_with_the_heirs_time(tmp_path):
    """r2 A8: the repointed twin kept the forgotten (newer) duplicate's
    timestamp, so recall dated the surviving older episode too late."""
    em = EpisodicMemory(tmp_path)
    vm = _vm(tmp_path)
    first = em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    _set_ep_time(em, first, "2026-11-01T09:00:00")
    second = em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    assert not str(_twin_meta(vm)[TRIG].get("timestamp", "")).startswith("2026-11-01")
    assert em.delete_episodes([second], vm, reason="test") == 1
    meta = _twin_meta(vm)[TRIG]
    assert meta["episode_id"] == first
    assert str(meta["timestamp"]).startswith("2026-11-01T09:00:00")


def test_a8_r2_an_evicted_duplicate_hands_over_the_heirs_time(tmp_path):
    """r2 A8 (eviction path): same failure — the twin moved to the older
    duplicate but still carried the evicted one's time."""
    em = EpisodicMemory(tmp_path)
    vm = _vm(tmp_path)
    em.MAX_EPISODES = 2
    first = em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    _set_ep_time(em, first, "2026-11-01T09:00:00")
    second = em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    with sqlite3.connect(em.db_path) as c:
        c.execute("UPDATE episodes SET access_count = 9, last_accessed = ? WHERE id = ?", (time.time(), first))
    em.record_episode(trigger="convert 3 miles to km", outcome="ok", vector_memory=vm)
    with sqlite3.connect(em.db_path) as c:
        assert second not in {r[0] for r in c.execute("SELECT id FROM episodes")}
    meta = _twin_meta(vm)[TRIG]
    assert meta["episode_id"] == first
    assert str(meta["timestamp"]).startswith("2026-11-01T09:00:00")


def test_a8_r2_same_trigger_other_topic_is_not_an_heir(tmp_path):
    """r2 A8: a duplicate with the same trigger but its own topic has its own
    twin text; treating it as the heir kept the forgotten episode's twin alive
    (repointed) instead of deleting it."""
    em = EpisodicMemory(tmp_path)
    vm = _vm(tmp_path)
    first = em.record_episode(trigger=TRIG, outcome="ok", topic="Elena birthday party plan",
                              vector_memory=vm)
    second = em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    assert em.delete_episodes([second], vm, reason="test") == 1
    assert _twins(vm) == [(f"Elena birthday party plan — {TRIG}", first)]


def test_a8_r2_same_trigger_other_lesson_is_not_an_heir(tmp_path):
    """r2 A8: as above with a lesson — the duplicate's twin is
    "<trigger> :: <lesson>", not the forgotten one's text."""
    em = EpisodicMemory(tmp_path)
    vm = _vm(tmp_path)
    first = em.record_episode(trigger=TRIG, outcome="ok", lesson="check the Patras station first",
                              vector_memory=vm)
    second = em.record_episode(trigger=TRIG, outcome="ok", vector_memory=vm)
    assert em.delete_episodes([second], vm, reason="test") == 1
    assert [eid for _d, eid in _twins(vm)] == [first]
    assert all(d != TRIG for d, _ in _twins(vm))
