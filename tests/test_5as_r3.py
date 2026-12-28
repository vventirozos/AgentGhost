"""§5AS round 3 — the findings of the third read of the stores/forget slices (T3-B1, T3-M2, T3-m3, T3-m4, T3-m5).

Every test names the world in which it fails. All names, places and files are invented.
"""
import asyncio
import json
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.core import erase_all as EA
from ghost_agent.memory import snapshot as S
from ghost_agent.memory import store_watch
from ghost_agent.memory import temp_documents as TD
from ghost_agent.memory.episodes import EpisodicMemory
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.projects import ProjectStore
from ghost_agent.memory.scratchpad import Scratchpad
from ghost_agent.memory.store_lock import release_writer_lock
from ghost_agent.memory.vector import VectorMemory
from ghost_agent.tools import memory as M
from ghost_agent.tools import projects as P
from ghost_agent.utils.logging import request_id_context


# ── T3-B1: a delete accounts for the rows it removed, and for nothing else ─────────────────────────────────

class World:
    """A data folder with all four stores, built from the real classes: 36 vector rows (a 30-part document and
    a 6-part temporary one), 12 edges, 8 episodes, 5 profile fields."""

    def __init__(self, tmp_path):
        self.home = tmp_path / "home"
        self.mem = self.home / "system" / "memory"
        self.snaps = tmp_path / "snaps"
        self.mem.mkdir(parents=True)
        self.pm = ProfileMemory(self.mem)
        for k, v in (("name", "Elena"), ("location", "Kos"), ("company", "Kedros"), ("car", "Fiat"),
                     ("boat", "Meltemi")):
            self.pm.update("root", k, v)
        self.vm = VectorMemory(self.mem, "http://mock-url")
        self.gm, self.em = GraphMemory(self.mem), EpisodicMemory(self.mem)
        self.vm.ingest_document("kos.txt", [f"[kos.txt] part {i}\nElena went to Kos, day {i}" for i in range(30)])
        self.vm.ingest_document("talk-video", [f"[talk-video] {i}\nMarkos talks about ferries {i}" for i in range(6)])
        TD.mark(self.vm, "talk-video", "youtube", days=1)
        self.gm.add_triplets([{"subject": "markos", "predicate": "LIKES", "object": f"thing {i}"}
                              for i in range(12)], raw=True)
        for i in range(8):
            self.em.record_episode(f"what Kosmas asked, part {i}", outcome="ok", success=True)

    def counts(self):
        ctx = SimpleNamespace(memory_system=self.vm, graph_memory=self.gm, episodic_memory=self.em,
                              profile_memory=self.pm)
        return store_watch.store_counts(ctx)

    def watch(self):
        """The idle pass: the sentences of the watch, as text."""
        return [str(x) for x in store_watch.note(self.mem, self.counts())]

    def snapshot(self):
        return S.take_snapshot(self.home, self.snaps, "t")

    def healthy(self):
        """No alarm and a snapshot that is taken — the two things a normal day must never lose."""
        lines = [x for x in store_watch.note(self.mem, self.counts()) if getattr(x, "kind", "empty") == "empty"]
        res = self.snapshot()
        assert lines == [] and res["ok"], (lines, res.get("problems"))

    def refused(self, name):
        """Store ``name`` alarms and the snapshot is refused for it — before and after the idle pass."""
        res = self.snapshot()
        assert res["ok"] is False and any(f"the {name} store" in p for p in res["problems"]), res
        assert any(f"the {name} store" in ln and "EMPTY" in ln for ln in self.watch())
        res = self.snapshot()
        assert res["ok"] is False and any(f"the {name} store" in p for p in res["problems"]), res

    def recorded(self, name):
        return json.loads((self.mem / store_watch.FILE_NAME).read_text()).get(name, {}).get("count")

    # a store LOSES its rows: nothing of the agent's deleted them (the reader truncated the file; here the rows
    # are taken out behind the store's back, which is the same to the watch: the count is 0 and nobody said why)
    def lose_vector(self):
        real = self.vm.collection._real
        real.delete(ids=real.get()["ids"])
        assert self.vm.collection.count() == 0

    def lose_graph(self):
        with sqlite3.connect(self.gm.db_path) as c:
            c.execute("DELETE FROM triplets")
        c.close()
        assert self.gm.count_edges() == 0

    def lose_episodes(self):
        with sqlite3.connect(self.em.db_path) as c:
            c.execute("DELETE FROM episodes")
        c.close()
        assert self.em.count() == 0

    def tool(self, **kw):
        tok = request_id_context.set("req-r3")
        try:
            return str(asyncio.run(M.tool_knowledge_base(
                sandbox_dir=self.home / "box", memory_system=self.vm, profile_memory=self.pm,
                graph_memory=self.gm, episodic_memory=self.em, self_model=None, journal=None, session_store=None,
                scratchpad=None, **kw)))
        finally:
            request_id_context.reset(tok)


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    try:
        yield w
    finally:
        release_writer_lock(w.mem)


def _a_rollback(w):
    (w.mem / VectorMemory.INGEST_MARKER).write_text(json.dumps({"half.pdf": 99999}))
    assert w.vm._rollback_interrupted_ingests() == ["half.pdf"]


def _b_expiry(w):
    TD.sweep(w.vm, time.time() + 5 * 86400)


def _c_one_episode(w):
    assert w.em.forget_mentions("part 3", w.vm) == 1


def _d_probe_row(w):
    w.vm.add("probe row: a test fact of Elena", {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})
    assert w.vm.delete_fragment("probe row: a test fact of Elena")[0]


def _e_reset_all(w):
    assert "Wiped" in w.tool(action="reset_all")


def _f_tool_site(w):
    # the shape of the forget tool's own deletes: `memory_system.collection.delete(ids=[…])`
    w.vm.add("Markos keeps bees", {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})
    w.vm.add("Markos sails on Sundays", {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})
    w.vm.collection.delete(ids=w.vm.collection.get()["ids"])


def _g_document(w):
    w.vm.ingest_document("new.txt", [f"[new.txt] {i}\nnew text {i}" for i in range(3)])
    w.vm.delete_document_by_name("new.txt")


LATER_DELETES = [_a_rollback, _b_expiry, _c_one_episode, _d_probe_row, _e_reset_all, _f_tool_site, _g_document]


@pytest.mark.parametrize("seen_by_the_watch", [False, True])
@pytest.mark.parametrize("later", LATER_DELETES, ids=lambda f: f.__name__)
def test_b1_a_lost_vector_store_is_not_blessed_by_a_later_delete(world, later, seen_by_the_watch):
    """World where it fails: the vector store LOST its 36 rows; the next unrelated delete (a dead ingest rolled
    back at start, an expired temporary document, one forgotten episode's twin, a row added and removed, the
    owner's reset) finds it empty and tells the watch "emptied on purpose" — the alarm stops, the empty store
    is snapshotted and the good copies rotate out."""
    w = world
    w.healthy()
    w.lose_vector()
    if seen_by_the_watch:
        assert any("vector" in ln for ln in w.watch())          # the idle pass saw it first: the alarm mark is set
    later(w)
    assert w.vm.collection.count() == 0
    w.refused("vector")
    assert w.recorded("vector") == 36                           # what was lost, still on record
    assert store_watch.accepted_at(w.mem, "vector") == 0.0


def test_b1_only_the_lost_store_alarms(world):
    """World where it fails: the delete of one episode (the reader's path c) is accounted to the wrong store, or
    the episode store's own honest delete is refused with the lost vector store."""
    w = world
    w.healthy()
    w.lose_vector()
    _c_one_episode(w)
    lines = w.watch()
    assert any("vector" in ln for ln in lines) and not any("episodes" in ln or "graph" in ln for ln in lines)
    assert w.recorded("episodes") == 7


def test_b1_a_normal_day_never_alarms_and_never_blocks_a_snapshot(world):
    """World where it fails: the accounting is too strict (or one delete path does not report) — rows added, a
    person forgotten, a document removed, a temporary document expiring, the last rows forgotten one by one:
    somewhere the record stays above what the deletes left, and the owner's own day ends in "the vector store is
    EMPTY but held 36" with every snapshot refused."""
    w = world
    w.healthy()
    w.vm.ingest_document("new.txt", [f"[new.txt] {i}\nnew text {i}" for i in range(4)])
    for i in range(7):
        w.vm.add(f"Kosmas likes thing number {i}", {"type": "auto", "timestamp": "2026-11-02T10:00:00Z"})
    w.gm.add_triplets([{"subject": "elena", "predicate": "LIKES", "object": "ferries"}], raw=True)
    w.em.record_episode("another question about Kos", outcome="ok", success=True)
    assert w.snapshot()["ok"]                                   # a snapshot between two idle passes
    assert w.gm.forget_entity("markos")[0] == 12
    assert w.em.forget_mentions("kosmas", w.vm) == 8
    assert w.snapshot()["ok"]
    w.vm.delete_document_by_name("kos.txt")
    assert w.snapshot()["ok"]
    assert TD.sweep(w.vm, time.time() + 5 * 86400)["removed"] == ["talk-video"]
    w.healthy()
    w.vm.delete_document_by_name("new.txt")
    assert w.snapshot()["ok"]
    out = w.tool(action="forget", target="Kosmas")              # T3-m5: the forget tool's own deletes
    assert "Error" not in out[:20], out
    for row in w.vm.collection.get()["ids"]:                    # whatever is left, one by one
        w.vm.collection.delete(ids=[row])
        assert w.snapshot()["ok"]
    assert w.vm.collection.count() == 0
    w.healthy()
    w.gm.delete_edge("elena", "LIKES", "ferries")
    assert w.em.forget_mentions("another question", w.vm) == 1
    assert w.gm.count_edges() == 0 and w.em.count() == 0
    w.healthy()
    w.healthy()


def test_b1_m5_the_last_facts_forgotten_one_by_one(tmp_path):
    """World where it fails (T3-m5, the reader's `lastfacts.py`): seven facts, all forgotten by the forget tool,
    whose own `collection.delete(ids=…)` says nothing to the watch — the record stays 7, the store is empty, and
    the snapshot is refused until an operator accepts a loss that never happened."""
    home = tmp_path / "home"
    mem = home / "system" / "memory"
    mem.mkdir(parents=True)
    vm = VectorMemory(mem, "http://mock-url")
    try:
        for i in range(7):
            vm.add(f"Kosmas likes thing number {i}", {"type": "auto", "timestamp": "2026-11-02T10:00:00Z"})
        live = lambda: {k: v for k, v in S.store_counts_of(mem).items() if v is not None}
        assert store_watch.note(mem, live()) == [] and S.take_snapshot(home, tmp_path / "snaps", "t")["ok"]
        for n, row in enumerate(vm.collection.get()["ids"]):
            vm.collection.delete(ids=[row])
            assert json.loads((mem / store_watch.FILE_NAME).read_text()).get("vector", {}).get("count", 0) <= 6 - n
        res = S.take_snapshot(home, tmp_path / "snaps", "t")
        assert res["ok"], res
        assert store_watch.note(mem, live()) == []
    finally:
        release_writer_lock(mem)


def test_b1_reset_all_on_a_healthy_store(world):
    """World where it fails: the owner's `reset_all` does not report what it removed — every later snapshot is
    refused for three stores at once."""
    w = world
    w.healthy()
    _e_reset_all(w)
    assert w.vm.collection.count() == 0 and w.gm.count_edges() == 0 and w.em.count() == 0
    w.healthy()
    assert store_watch.accepted_at(w.mem, "vector") > 0


def _graph_edge_added_and_removed(w):
    w.gm.add_triplets([{"subject": "user", "predicate": "HAS_BOAT", "object": "meltemi"}], raw=True)
    assert w.gm.delete_edge("user", "HAS_BOAT", "meltemi") == 1


def _graph_mirror_sync(w):
    w.gm.sync_owner_field("boat", ["meltemi"])
    w.gm.sync_owner_field("boat", [])                           # the profile mirror's own `delete_edge`


def _graph_forget(w):
    w.gm.add_triplets([{"subject": "stavros", "predicate": "LIKES", "object": "chess"}], raw=True)
    assert w.gm.forget_entity("stavros")[0] == 1
    w.gm.delete_by_target("nobody of that name")
    w.gm.forget_project("abc123def456")


def _graph_wipe(w):
    w.gm.wipe_all()


@pytest.mark.parametrize("seen_by_the_watch", [False, True])
@pytest.mark.parametrize("later", [_graph_edge_added_and_removed, _graph_mirror_sync, _graph_forget, _graph_wipe],
                         ids=lambda f: f.__name__)
def test_b1_a_lost_graph_is_not_blessed_by_a_later_delete(world, later, seen_by_the_watch):
    """World where it fails: the graph lost its 12 edges; a later delete of the graph's own (an edge added and
    removed, the profile mirror, a forget, the reset) calls it emptied on purpose."""
    w = world
    w.healthy()
    w.lose_graph()
    if seen_by_the_watch:
        assert any("graph" in ln for ln in w.watch())
    later(w)
    assert w.gm.count_edges() == 0
    w.refused("graph")
    assert w.recorded("graph") == 12 and store_watch.accepted_at(w.mem, "graph") == 0.0


def test_b1_a_normal_day_of_the_graph(world):
    """World where it fails: one of the graph's delete paths does not report, or reports too little — edges
    added, a mirror field changed and removed, a project forgotten, a person forgotten, the last edges removed
    one by one, and the snapshot of the empty graph is refused."""
    w = world
    w.healthy()
    w.gm.add_triplets([{"subject": "project abc123def456", "predicate": "USES", "object": f"tool {i}"}
                       for i in range(6)], raw=True)
    w.gm.sync_owner_field("boat", ["meltemi"])
    w.gm.sync_owner_field("boat", ["argo"])
    assert w.snapshot()["ok"]
    assert w.gm.forget_project("abc123def456") == 6
    w.gm.sync_owner_field("boat", [])
    assert w.snapshot()["ok"]
    for i in range(11):
        assert w.gm.delete_edge("markos", "LIKES", f"thing {i}") == 1
        assert w.snapshot()["ok"]
    assert w.gm.delete_by_target("markos") == 1
    assert w.gm.count_edges() == 0
    w.healthy()
    w.healthy()


def _episodes_added_and_removed(w):
    w.em.record_episode("a probe question of Stavros", outcome="ok", success=True)
    assert w.em.forget_mentions("stavros", w.vm) == 1


def _episodes_project(w):
    w.em.forget_project("abc123def456", vector_memory=w.vm)
    w.em.delete_episodes([1, 2, 3], w.vm)


def _episodes_wipe(w):
    w.em.wipe_all()


@pytest.mark.parametrize("seen_by_the_watch", [False, True])
@pytest.mark.parametrize("later", [_episodes_added_and_removed, _episodes_project, _episodes_wipe],
                         ids=lambda f: f.__name__)
def test_b1_lost_episodes_are_not_blessed_by_a_later_delete(world, later, seen_by_the_watch):
    """World where it fails: the episode store lost its 8 rows; a later delete of its own (an episode recorded
    and forgotten, a project's episodes, the reset) calls it emptied on purpose."""
    w = world
    w.healthy()
    w.lose_episodes()
    if seen_by_the_watch:
        assert any("episodes" in ln for ln in w.watch())
    later(w)
    assert w.em.count() == 0
    w.refused("episodes")
    assert w.recorded("episodes") == 8 and store_watch.accepted_at(w.mem, "episodes") == 0.0


def test_b1_a_normal_day_of_the_episodes(world):
    """World where it fails: the episode deletes do not report what they removed — episodes recorded, some
    forgotten, the rest forgotten one by one, and the snapshot of the empty store is refused."""
    w = world
    w.healthy()
    for i in range(3):
        w.em.record_episode(f"Stavros asked about the ferry, {i}", outcome="ok", success=True)
    assert w.snapshot()["ok"]
    assert w.em.forget_mentions("stavros", w.vm) == 3
    assert w.snapshot()["ok"]
    with sqlite3.connect(w.em.db_path) as c:
        ids = [r[0] for r in c.execute("SELECT id FROM episodes")]
    c.close()
    for i in ids:
        assert w.em.delete_episodes([i], w.vm) == 1
        assert w.snapshot()["ok"]
    assert w.em.count() == 0
    w.healthy()
    w.healthy()


def _record(mem, **rows):
    (mem / store_watch.FILE_NAME).write_text(json.dumps(rows))


@pytest.fixture
def mem(tmp_path):
    m = tmp_path / "home" / "system" / "memory"
    m.mkdir(parents=True)
    return m


@pytest.mark.parametrize("was,before,left,now", [
    (36, 36, 35, 35),        # one row forgotten
    (36, 36, 6, 6),          # a document removed
    (36, 40, 39, 39),        # rows were added since the note: the count taken by the delete is the truth
    (7, 7, 6, 6), (6, 6, 5, 5), (5, 5, 4, 4),
    (36, 1, 0, 36),          # LOST: 36 on record, one row (added since) removed — the record stays
    (36, 0, 0, 36),          # nothing removed
    (36, 20, 0, 36),         # 16 rows went missing that no delete reported, then the rest was deleted
    (36, 35, 34, 36),        # one row missing before the delete
    (36, 36, 36, 36), (36, 36, 37, 36),
    (36, None, 0, 36), (36, 36, None, 36),      # a count that could not be read reports nothing
    (36, 36, -1, 36),
])
def test_b1_the_record_follows_only_an_accounted_delete(mem, was, before, left, now):
    """World where it fails: the record is lowered (or dropped) by a delete that does not account for the rows
    that are gone — the next emptiness is then under the alarm floor and is never said."""
    _record(mem, vector={"count": was, "at": 5.0})
    store_watch.removed_on_purpose(mem, "vector", before, left)
    assert json.loads((mem / store_watch.FILE_NAME).read_text())["vector"]["count"] == now
    assert store_watch.accepted_at(mem, "vector") == 0.0


def test_b1_emptied_by_its_own_deletes_is_accepted(mem):
    """World where it fails: a store emptied by deletes that account for every row still alarms, and its snapshot
    is refused (round 2's S2-m1)."""
    _record(mem, vector={"count": 36, "at": 5.0}, graph={"count": 12, "at": 5.0})
    assert store_watch.removed_on_purpose(mem, "vector", 36, 0) is True
    assert store_watch.known(mem, "vector") == 0 and store_watch.accepted_at(mem, "vector") > 0
    assert store_watch.note(mem, {"vector": 0, "graph": 12}) == []
    assert store_watch.known(mem, "graph") == 12


def test_b1_an_alarming_record_is_never_changed_by_a_delete(mem):
    """World where it fails: the watch saw the store empty and marked the alarm; a later delete that removes as
    many rows as the record holds (rows added after the loss) clears the alarm the operator never accepted."""
    _record(mem, vector={"count": 36, "at": 5.0})
    assert store_watch.note(mem, {"vector": 0})
    before = (mem / store_watch.FILE_NAME).read_text()
    assert "alarm" in before
    for b, left in ((36, 0), (40, 0), (36, 35), (1, 0)):
        assert store_watch.removed_on_purpose(mem, "vector", b, left) is False
    assert (mem / store_watch.FILE_NAME).read_text() == before
    assert store_watch.forget_known(mem, "vector") is True              # the operator's --accept-empty ends it


def _graph_home(root, record):
    home = root / "home"
    mem = home / "system" / "memory"
    mem.mkdir(parents=True)
    gm = GraphMemory(mem)
    gm.add_triplets([{"subject": "markos", "predicate": "LIKES", "object": f"thing {i}"} for i in range(8)], raw=True)
    assert S.take_snapshot(home)["ok"]                                   # system/backups: 8 edges
    if record is not None:
        _record(mem, graph={"count": record, "at": 5.0})                 # written before the edges came
    else:
        assert not (mem / store_watch.FILE_NAME).exists()
    return home, mem, gm


@pytest.mark.parametrize("record", [None, 3])
def test_b1_the_last_snapshot_is_a_witness_too(tmp_path, record):
    """World where it fails: the record is small or gone (it was written before the rows came, or lost with the
    folder) and only the last snapshot knows the graph held 8 edges; the graph loses them, one edge is added and
    removed, and that delete "accounts" for a record of 0 or 3 — the emptiness is accepted against the snapshot
    and the empty graph is snapshotted."""
    home, mem, gm = _graph_home(tmp_path, record)
    with sqlite3.connect(gm.db_path) as c:
        c.execute("DELETE FROM triplets")
    c.close()
    gm.add_triplets([{"subject": "user", "predicate": "HAS_BOAT", "object": "meltemi"}], raw=True)
    assert gm.delete_edge("user", "HAS_BOAT", "meltemi") == 1 and gm.count_edges() == 0
    gm.wipe_all()
    assert store_watch.accepted_at(mem, "graph") == 0.0
    res = S.take_snapshot(home)
    assert res["ok"] is False and any("graph" in p for p in res["problems"])


@pytest.mark.parametrize("record", [None, 3])
def test_b1_the_same_world_without_a_loss_is_never_refused(tmp_path, record):
    """World where it fails: the snapshot is taken as a witness against the owner's own deletes — the record says
    3 (or nothing), the snapshot 8, and the edges forgotten one by one end in a refused snapshot."""
    home, mem, gm = _graph_home(tmp_path, record)
    for i in range(8):
        assert gm.delete_edge("markos", "LIKES", f"thing {i}") == 1
    assert gm.count_edges() == 0 and store_watch.accepted_at(mem, "graph") > 0
    res = S.take_snapshot(home)
    assert res["ok"], res
    assert store_watch.note(mem, {"graph": 0}) == []


def test_b1_a_small_store_writes_nothing(mem):
    """World where it fails: every forget on a small or new store writes a record or an acceptance stamp — a
    stamp newer than any snapshot would hide a later real loss."""
    assert store_watch.removed_on_purpose(mem, "graph", 3, 2) is False
    assert store_watch.removed_on_purpose(mem, "graph", 1, 0) is False
    assert not (mem / store_watch.FILE_NAME).exists()
    assert store_watch.removed_on_purpose(mem / "absent", "graph", 9, 0) is False
    assert store_watch.removed_on_purpose(mem, store_watch.ACCEPTED_KEY, 9, 0) is False


def test_b1_every_way_to_delete_vector_rows_reports(world):
    """World where it fails: a new delete site reaches the chroma collection without the count (the class of
    T3-m5: the forget tool's own `collection.delete`). The collection the store hands out IS the counting one,
    so a site cannot go around it: after each kind of delete the record equals the rows that are left."""
    w = world
    w.healthy()
    col = w.vm.collection
    ids = col.get()["ids"]
    col.delete(ids=ids[:2])
    assert w.recorded("vector") == col.count() == 34
    col.delete(where={"source": "talk-video"})
    assert w.recorded("vector") == col.count() == 28
    w.vm.delete_document_by_name("kos.txt")
    assert col.count() == 0 and store_watch.accepted_at(w.mem, "vector") > 0
    w.healthy()


# ── T3-M2: a refused hydrate never shrinks the project's snapshot ──────────────────────────────────────────

class _Ledger:
    def __init__(self):
        self.said = []

    def record(self, phase, text, **kw):
        self.said.append((phase, text, kw))
        return True


def _pad_world(tmp_path):
    store = ProjectStore(tmp_path / "mem")
    pid = store.create_project("Thesis of Elena")
    sp = Scratchpad(persist_path=tmp_path / "mem" / "scratchpad.db")
    ctx = SimpleNamespace(scratchpad=sp, project_store=store, activity_log=_Ledger())
    return store, pid, sp, ctx


def _notes(sp, ns):
    return sorted(k for k in sp._data if sp._scopes.get(k) == ns and not k.startswith("__"))


def _stored(store, pid):
    ev = store.list_events(pid, limit=1, event_type="scratchpad_snapshot")
    return sorted((ev[0].get("payload") or {}).get("keys") or {})


def test_m2_a_full_pad_does_not_cost_the_project_its_notes(tmp_path):
    """World where it fails (the reader's `pad.py`): five notes in a project; the owner leaves it and fills the
    scratchpad in free chat; back in the project three of the five cannot be loaded (only logged); leaving
    again snapshots the partial pad — when the owner has made room, the project has two notes for good."""
    store, pid, sp, ctx = _pad_world(tmp_path)
    P._hydrate_scratchpad(ctx, pid)
    five = [f"chapter_{i}" for i in range(5)]
    for k in five:
        sp.set(k, f"outline of {k}")
    assert P._snapshot_scratchpad(ctx, pid)
    P._hydrate_scratchpad(ctx, None)
    for i in range(48):
        sp.set(f"note_{i}", f"shopping list {i}")
    P._hydrate_scratchpad(ctx, pid)
    loaded = _notes(sp, pid)
    assert 0 < len(loaded) < 5                                   # the pad is full: some did not fit
    missing = sorted(set(five) - set(loaded))
    said = [t for ph, t, kw in ctx.activity_log.said if ph == "scratchpad"]
    assert len(said) == 1 and all(k in said[0] for k in missing) and "full" in said[0]
    assert not any(k in said[0] for k in loaded)
    sp.set(loaded[0], "outline, rewritten today")                # work goes on in the project
    assert P._snapshot_scratchpad(ctx, pid)
    assert _stored(store, pid) == five                           # the snapshot did not shrink
    P._hydrate_scratchpad(ctx, None)
    P._hydrate_scratchpad(ctx, pid)                              # still full: refused again, said ONCE
    assert P._snapshot_scratchpad(ctx, pid) and _stored(store, pid) == five
    assert len([1 for ph, _t, _kw in ctx.activity_log.said if ph == "scratchpad"]) == 1
    P._hydrate_scratchpad(ctx, None)
    for i in range(20):
        sp.delete(f"note_{i}")
    P._hydrate_scratchpad(ctx, pid)
    assert _notes(sp, pid) == five
    assert sp.get(loaded[0]) == "outline, rewritten today" and sp.get(missing[0]) == f"outline of {missing[0]}"
    # all loaded: a note the owner deletes now is gone from the next snapshot (nothing is "kept" any more)
    sp.delete(missing[0])
    assert P._snapshot_scratchpad(ctx, pid)
    assert _stored(store, pid) == sorted(set(five) - {missing[0]})


def test_m2_an_emptied_project_with_unloaded_notes_keeps_them(tmp_path):
    """World where it fails: NONE of a project's notes could be loaded; the pad holds no key of the project, the
    snapshot takes the "emptied project" branch and records `{}` over the five notes."""
    store, pid, sp, ctx = _pad_world(tmp_path)
    P._hydrate_scratchpad(ctx, pid)
    for i in range(3):
        sp.set(f"chapter_{i}", f"outline {i}")
    assert P._snapshot_scratchpad(ctx, pid)
    P._hydrate_scratchpad(ctx, None)
    for i in range(60):
        sp.set(f"note_{i}", "x")
    P._hydrate_scratchpad(ctx, pid)
    assert _notes(sp, pid) == []
    assert P._snapshot_scratchpad(ctx, pid)
    assert _stored(store, pid) == ["chapter_0", "chapter_1", "chapter_2"]


def test_m2_a_project_whose_notes_all_load_can_still_be_emptied(tmp_path):
    """World where it fails: the "kept" notes outlive the hydrate that loaded them — a note the owner deletes
    comes back with the next snapshot."""
    store, pid, sp, ctx = _pad_world(tmp_path)
    P._hydrate_scratchpad(ctx, pid)
    sp.set("chapter_0", "outline")
    assert P._snapshot_scratchpad(ctx, pid)
    P._hydrate_scratchpad(ctx, None)
    P._hydrate_scratchpad(ctx, pid)
    sp.delete("chapter_0")
    assert P._snapshot_scratchpad(ctx, pid)
    assert _stored(store, pid) == []
    assert ctx.activity_log.said == []


# ── T3-m3: the profile mirror's predicate is a name field too ──────────────────────────────────────────────

@pytest.mark.parametrize("pred", [
    "HAS_RELATIONSHIPS_WIFE", "HAS_RELATIONSHIPS_HUSBAND", "HAS_RELATIONSHIPS_SON", "HAS_RELATIONSHIPS_SONS",
    "HAS_RELATIONSHIPS_DAUGHTER", "HAS_RELATIONSHIPS_PARTNER", "HAS_RELATIONSHIPS_MOTHER", "HAS_FAMILY_SON_NAME",
    "HAS_FAMILY_WIFE", "HAS_FAMILY_BROTHER", "HAS_ROOT_MOTHER", "HAS_PERSONAL_WIFE", "HAS_IDENTITY_SPOUSE",
    "HAS_RELATIONSHIPS_WIFE_NAME", "HAS_WIFE", "HAS_WIFE_NAME", "MARRIED_TO", "MOTHER_OF",
])
def test_m3_the_mirror_predicate_of_a_relation_field_holds_a_name(pred):
    """World where it fails: `relationships.wife = "Danae Papadopoulou"` is mirrored as `user
    HAS_RELATIONSHIPS_WIFE danae papadopoulou` — two tokens, so not "a name field"; "forget Danae" does not see
    her as family and keeps every episode that names her."""
    assert GraphMemory._is_person_name_field(pred, "danae papadopoulou") is True


@pytest.mark.parametrize("pred", [
    "HAS_KIDS_SCHOOL", "HAS_WORK_PARTNER", "HAS_FAMILY_DOCTOR", "HAS_PET", "HAS_PETS", "HAS_FAMILY",
    "HAS_PARTNER_COMPANIES", "HAS_WIFE_BIRTHDAY", "HAS_RELATIONSHIPS_WIFE_BIRTHDAY", "HAS_RELATIONSHIPS_PET",
    "HAS_RELATIONSHIPS_FRIEND", "HAS_RELATIONSHIPS_FAMILY", "HAS_FAMILY_NAME", "HAS_FAMILY_FAMILY",
    "HAS_BUSINESS_PARTNER", "HAS_ASSETS_PARTNER", "HAS_INTERESTS_SON", "HAS_HEALTH_MOTHER", "HAS_WORK_FAMILY_WIFE",
    "HAS_RELATIONSHIPS_FAMILY_WIFE", "HAS_RELATIONSHIPS", "RELATIONSHIPS", "HAS_RELATIONSHIPS_NAME",
    "HAS_PERSONAL_NAME", "HAS_EX_WIFE", "HAS_SON_NAME_DAY", "HAS_RELATIONSHIPS_KIDS_SCHOOL",
])
def test_m3_no_other_category_and_no_second_word_makes_a_name_field(pred):
    """World where it fails: "one leading token" is any token — `HAS_WORK_PARTNER "acme ltd"` (the category
    `work`) makes Acme family, and "forget Acme" removes the owner's facts and every episode that names it."""
    assert GraphMemory._is_person_name_field(pred, "danae papadopoulou") is False


def test_m3_the_categories_are_the_mirrors_own(tmp_path):
    """World where it fails: the category list drifts from how the mirror builds its predicate — what
    `sync_owner_field` writes for `relationships.wife` is not what the rule reads."""
    gm = GraphMemory(tmp_path)
    gm.sync_owner_field("wife", ["Danae Papadopoulou"], category="relationships")
    gm.sync_owner_field("partner", ["Acme Ltd"], category="work")
    gm.sync_owner_field("school", ["Montessori Kos"], category="kids")
    gm.sync_owner_field("mother", ["Stella Vlachou"])                    # a root field: no category token
    with sqlite3.connect(gm.db_path) as c:
        preds = {r[0] for r in c.execute("SELECT predicate FROM triplets")}
    c.close()
    assert {"HAS_RELATIONSHIPS_WIFE", "HAS_WORK_PARTNER", "HAS_KIDS_SCHOOL", "HAS_MOTHER"} <= preds
    assert gm.owner_family_nodes("danae") == {"danae papadopoulou"}
    assert gm.owner_family_nodes("stella") == {"stella vlachou"}
    assert gm.owner_family_nodes("acme") == set() and gm.owner_family_nodes("montessori") == set()
    assert gm.owner_family_nodes("papadopoulou") == set() and gm.owner_family_nodes("kos") == set()
    from ghost_agent.memory.profile import _OWNER_CATEGORIES
    assert GraphMemory._person_field_categories() == {"RELATIONSHIPS", "FAMILY"} | {c.upper() for c in _OWNER_CATEGORIES}


def test_m3_forget_takes_the_episodes_of_the_mirrored_wife(tmp_path):
    """World where it fails: the same, end to end — the owner's forget of "Danae" leaves the episodes that name
    her, because the mirror edge did not make her family."""
    mem = tmp_path / "home" / "system" / "memory"
    mem.mkdir(parents=True)
    gm, em = GraphMemory(mem), EpisodicMemory(mem)
    gm.sync_owner_field("wife", ["Danae Papadopoulou"], category="relationships")
    em.record_episode("Danae asked about the ferry to Kos", outcome="ok", success=True)
    em.record_episode("the weather on Sunday", outcome="ok", success=True)
    assert gm.is_owner_family("Danae") is True
    assert em.forget_mentions("danae") == 1 and em.count() == 1


# ── T3-m4: what a later start leaves is said as it is ──────────────────────────────────────────────────────

def _erase_home(tmp_path):
    home = tmp_path / "home"
    (home / "system" / "memory").mkdir(parents=True)
    (home / "sandbox").mkdir()
    return home


def _retry(home, names, starts=1):
    (home / "system" / EA.REQUEST_NAME).write_text(json.dumps(
        {"home": str(home.resolve()), "include_files": True, "retry": list(names), "starts": starts,
         "tried_at": time.time()}))


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
def test_m4_an_unreadable_folder_is_said_and_is_for_the_owner_to_remove(tmp_path, monkeypatch):
    """World where it fails: a folder the agent may not open still holds old data after a later start; the
    summary calls it "a folder that is not empty: what it holds was not on the list of the erase and stays" and
    ends "I stop here." — nothing says its content was never read, nor that it has to be removed by hand."""
    home = _erase_home(tmp_path)
    blk = home / "sandbox" / "blk"
    blk.mkdir()
    (blk / "in.txt").write_text("old notes of Elena")
    monkeypatch.setattr(EA, "_discard_container", lambda _box: None)
    os.chmod(blk, 0o000)
    try:
        _retry(home, ["sandbox/blk"])
        rep = EA.run_if_requested(home)
    finally:
        os.chmod(blk, 0o700)
    assert rep["failed"] == ["sandbox/blk" + EA._UNREAD_NOTE] and rep["final"] is True
    text = EA.summary(rep)
    assert "could not be read" in text and "by hand" in text and "not on the list" not in text
    assert (blk / "in.txt").exists()


def test_m4_a_folder_with_new_work_is_still_not_for_removal(tmp_path, monkeypatch):
    """World where it fails: the new wording is given to every folder that is not empty — the owner is told to
    remove by hand a folder that holds what they made since the erase."""
    home = _erase_home(tmp_path)
    p = home / "sandbox" / "projects"
    p.mkdir()
    (p / "thesis.md").write_text("Markos's thesis, written after the erase")
    monkeypatch.setattr(EA, "_discard_container", lambda _box: None)
    _retry(home, ["sandbox/projects"])
    rep = EA.run_if_requested(home)
    assert rep["failed"] == ["sandbox/projects" + EA._NOT_EMPTY_NOTE]
    assert "by hand" not in EA.summary(rep)


def test_m4_a_protected_change_log_left_after_the_last_start(tmp_path):
    """World where it fails: the change log of a released project could not be removed at any start; the last
    summary names it without saying that it is still there to be removed by hand."""
    rep = {"ok": True, "gone": 14, "failed": ["sandbox/projects/p1/PROJECT_CHANGES.md"], "files": False,
           "starts": EA.MAX_STARTS, "final": True}
    text = EA.summary(rep)
    assert "NOT removed (1): sandbox/projects/p1/PROJECT_CHANGES.md" in text
    assert "could not be read or removed" in text and "by hand with the agent stopped" in text
    assert "next start" not in text


def test_b1_the_automatic_graph_deletes_account_too(world):
    """World where it fails: the dream's own deletes (stale edges pruned, two nodes merged into one) lower the
    graph behind the watch's back — the record stays above what the store holds, and when the owner then forgets
    the rest, the deletes "do not account" for the difference: a false alarm and a refused snapshot."""
    w = world
    w.gm.add_triplets([{"subject": "new-york", "predicate": "HAS_PORT", "object": "red hook"},
                       {"subject": "new york", "predicate": "HAS_PORT", "object": "red hook"}], raw=True)
    w.healthy()
    assert w.recorded("graph") == 14
    assert w.gm.execute_graph_compression([{"old_node": "new-york", "new_node": "new york"}]) == 1
    assert w.recorded("graph") == w.gm.count_edges() == 13
    with sqlite3.connect(w.gm.db_path) as c:
        c.execute("UPDATE triplets SET timestamp = datetime('now', '-46 days') WHERE object IN ('thing 0', 'thing 1')")
    c.close()
    assert w.gm.prune_stale_edges() == 2
    assert w.recorded("graph") == w.gm.count_edges() == 11
    assert w.gm.forget_entity("markos")[0] == 10 and w.gm.delete_by_target("new york") == 1
    assert w.gm.count_edges() == 0
    w.healthy()
