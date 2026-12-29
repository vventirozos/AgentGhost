"""§5AS, slice "forget": what a forget, a correction, a reset and an erase must reach, and what their replies may say.

Every name, place and address here is invented."""
import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ghost_agent.api import callers
from ghost_agent.api import routes as R
from ghost_agent.core import erase_all as EA
from ghost_agent.memory import matters as MT
from ghost_agent.memory.experience import DERIVED_VERSION, ExperienceMemory
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.journal import MemoryJournal
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.scratchpad import Scratchpad
from ghost_agent.memory.vector import VectorMemory
from ghost_agent.selfhood.model import SelfModel
from ghost_agent.tools import memory as M
from ghost_agent.tools.introspect import tool_introspect
from ghost_agent.utils.logging import request_id_context


@pytest.fixture
def w(tmp_path):
    """The owner's stores, empty."""
    return SimpleNamespace(sm=SelfModel(root=tmp_path / "selfhood"), vm=VectorMemory(tmp_path / "v", "http://x"),
                           pm=ProfileMemory(tmp_path), gm=GraphMemory(tmp_path), journal=MemoryJournal(tmp_path),
                           root=tmp_path, box=tmp_path / "box", xp=None)


def _as(rid, coro_fn):
    token = request_id_context.set(rid)
    try:
        return asyncio.run(coro_fn())
    finally:
        request_id_context.reset(token)


def _forget(w, target, rid="req-1", **kw):
    w.box.mkdir(exist_ok=True)

    async def go():
        return await M.tool_knowledge_base(
            action="forget", target=target, sandbox_dir=w.box, memory_system=w.vm, profile_memory=w.pm,
            graph_memory=w.gm, self_model=w.sm, journal=w.journal, session_store=None, scratchpad=None,
            experience_memory=w.xp, **kw)
    return str(_as(rid, go))


def _rows(vm) -> dict:
    got = vm.collection.get(include=["documents", "metadatas"])
    return {d: m for d, m in zip(got["documents"], got["metadatas"])}


# ── V1 / F1: every row that names it ─────────────────────────────────────

def test_every_fact_that_names_it_goes_and_the_reply_counts_them(w, monkeypatch):
    """World where it fails: the sweep tests the 20 nearest rows for the name (or the first page of the store),
    so 50 of 70 facts stay and recall shows them after a reply that said "done"."""
    monkeypatch.setattr(M, "_FORGET_SCAN_PAGE", 16)                    # the store is read through, page after page
    named = [f"Kosmas {verb} the {thing} number {n}" for n, (verb, thing) in enumerate(
        [(v, t) for v in ("painted", "sold", "found", "lost", "fixed", "borrowed", "washed")
         for t in ("boat", "ladder", "kettle", "radio", "tent", "bicycle", "lamp", "chair", "drum", "kite")])]
    other = [f"The {thing} in the shed is {colour}" for thing in ("boat", "ladder", "kettle", "radio", "tent")
             for colour in ("red", "green", "blue", "grey", "white", "black")]
    for t in named + other:
        w.vm.add(t, {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})
    assert len(named) == 70
    out = _forget(w, "Kosmas")
    left = set(_rows(w.vm))
    assert not [t for t in left if "Kosmas" in t]
    assert left == set(other)
    assert out.count("✅ Forgot fact") == 70 and "forget 'Kosmas' — done" in out


@pytest.mark.parametrize("target,goes,stays", [
    ("ann", ["Ann keeps bees", "The cake is for Ann.", "ANN called on Monday", "Ann's boat is green"],
     ["The annual report is due", "Planning the trip to Volos", "Hannah called on Monday", "Joann has a bike",
      "The cannery closed", "He bought a scanner", "Annual leave starts soon", "The banner is torn"]),
    ("kos", ["We sail to Kos in June", "Kos has a harbour"],
     ["Kosmas keeps bees", "The kiosk is closed", "Markos has a bike", "A kosher kitchen", "Cosmos is a flower"]),
])
def test_a_name_inside_another_word_takes_nothing_with_it(w, target, goes, stays):
    """World where it fails: the full scan matches by part of a word, so "ann" removes the annual report."""
    filler = [f"The shed holds item {n} on shelf {n % 7}" for n in range(40)]       # the named rows are not the nearest 20
    for t in goes + stays + filler:
        w.vm.add(t, {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})
    _forget(w, target)
    left = set(_rows(w.vm))
    assert left == set(stays) | set(filler)


def test_a_kind_of_fact_is_still_a_choice_not_a_sweep(w):
    """World where it fails: the full scan also runs for "address" or "user", and one call removes every fact
    with that word."""
    facts = [f"The address of the {place} is {n} Harbour Road" for n, place in enumerate(
        "bakery school clinic garage library museum pharmacy bank station market".split(), 1)] * 1
    facts += [f"The user likes {x}" for x in ("tea", "rain", "maps")]
    for t in facts:
        w.vm.add(t, {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})
    facts += [f"The user saw bird number {n} from the pier" for n in range(60)]
    for t in facts:
        w.vm.add(t, {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})
    for target in ("address", "user"):
        out = _forget(w, target)
        assert set(_rows(w.vm)) == set(facts), target
        # …and it is a choice between the nearest ones, not a list of every row with the word
        assert len([ln for ln in out.splitlines() if ln.split(". ", 1)[0].isdigit()]) <= 20, target


def test_a_store_that_cannot_be_read_through_is_said(w, monkeypatch):
    """World where it fails: the scan raises, the sweep falls back to the nearest rows in silence and the reply
    reads as if everything was checked."""
    w.vm.add("Kosmas keeps bees", {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})

    def torn(*a, **k):
        raise RuntimeError("page not read")
    monkeypatch.setattr(M, "_scan_rows", torn)
    out = _forget(w, "Kosmas")
    assert "NOT every stored fact could be checked for 'kosmas'" in out


# ── V2: the conversation summaries the pruner archives ───────────────────

OLD_ARCHIVE = "EPISODIC ARCHIVE (Past Conversation Summary):\nThe user talked about Elena's operation in Volos."


def test_what_a_conversation_archive_is():
    ok = M.is_conversation_archive
    text, meta = M.conversation_archive_row("Elena called.", False, "2026-12-01T10:00:00Z")
    assert text == "EPISODIC ARCHIVE (Past Conversation Summary):\nElena called." and meta["type"] == "episode"
    assert M.conversation_archive_row("x", True, "t")[1]["type"] == "episode_outside"
    assert ok(text, meta) and ok("reworded later", meta)                    # the mark, whatever the text
    assert ok(OLD_ARCHIVE, {"type": "episode"}) and ok(OLD_ARCHIVE, {"type": "episode_outside"})
    assert not ok(OLD_ARCHIVE, {"type": "episode", "episode_id": 7})        # the twin of a stored episode
    assert not ok(OLD_ARCHIVE, {"type": "auto"}) and not ok("Elena called.", {"type": "episode"})
    assert not ok(None, None)


@pytest.mark.parametrize("meta", [{"type": "episode"}, {"type": "episode_outside"},
                                  {"type": "episode", "archive": "conversation"}])
def test_a_forget_reaches_the_archived_summary_and_says_so(w, meta):
    """World where it fails: the summary is typed `episode`, the sweep skips that type, and it has no row in the
    episode store: "forget Elena" leaves her operation in a row recall shows."""
    other = "EPISODIC ARCHIVE (Past Conversation Summary):\nThe user asked about ferry times."
    twin = "Episode: the user asked how Elena was doing"
    w.vm.collection.add(ids=["a1", "a2", "t1"], documents=[OLD_ARCHIVE, other, twin],
                        metadatas=[dict(meta, timestamp="2026-11-01T10:00:00Z"),
                                   {"type": "episode", "timestamp": "2026-11-01T10:00:00Z"},
                                   {"type": "episode", "episode_id": 5, "timestamp": "2026-11-01T10:00:00Z"}])
    for n in range(30):
        w.vm.add(f"The shed holds item {n} on shelf {n % 7}", {"type": "auto", "timestamp": "2026-11-01T10:00:00Z"})
    w.gm.add_triplets([{"subject": "user", "predicate": "HAS_SISTER", "object": "elena"}], raw=True)   # §5AS r2
    assert w.gm.is_owner_family("elena")
    out = _forget(w, "Elena")
    left = _rows(w.vm)
    assert OLD_ARCHIVE not in left and other in left
    assert twin in left                                                     # the episode store's own row: its leg decides
    assert "✅ Forgot conversation summary" in out and "operation in Volos" in out


# ── V9: remember and a row no reader is served ───────────────────────────

def _remember(w, text, rid="req-1"):
    return str(_as(rid, lambda: M.tool_remember(text, memory_system=w.vm)))


FACT = "Elena moved to Volos"


@pytest.mark.parametrize("row_type", ["auto", "manual"])
def test_a_restated_fact_comes_back_to_life(w, row_type):
    """World where it fails: the row is marked superseded (A, then B, now A again), "remember" finds its id and
    answers "already stored" — recall keeps hiding it."""
    w.vm.add(FACT, {"type": row_type, "timestamp": "2026-10-01T10:00:00Z"})
    mid = hashlib.md5(FACT.encode()).hexdigest()
    w.vm.collection.update(ids=[mid], metadatas=[{"superseded": "2026-10-05T10:00:00Z"}])
    out = _remember(w, FACT)
    meta = w.vm.collection.get(ids=[mid], include=["metadatas"])["metadatas"][0]
    assert not meta.get("superseded") and meta["type"] == row_type
    assert "already stored" not in out and out.startswith("Memory stored")


def test_a_live_row_is_still_not_written_twice(w):
    w.vm.add(FACT, {"type": "auto", "timestamp": "2026-10-01T10:00:00Z"})
    assert _remember(w, FACT).startswith("NOOP") and len(_rows(w.vm)) == 1


def test_a_retired_row_is_not_called_stored(w):
    """World where it fails: the text is held by a row of a removed subsystem, which no search returns, and the
    owner is told it is already stored."""
    w.vm.collection.add(ids=[hashlib.md5(FACT.encode()).hexdigest()], documents=[FACT],
                        metadatas=[{"type": "skill", "timestamp": "2026-10-01T10:00:00Z"}])
    out = _remember(w, FACT)
    assert "already stored" not in out and "nothing was stored" in out


def test_the_stored_check_does_not_run_on_the_event_loop():
    """World where it fails: `collection.get` is called inline in the coroutine, and every other request waits for
    the store's lock."""
    seen = []

    class Coll:
        def get(self, ids=None, include=None):
            seen.append(threading.current_thread() is threading.main_thread())
            return {"ids": [], "metadatas": []}
    store = SimpleNamespace(collection=Coll(), add=lambda text, meta: "stored")
    assert str(_as("req-1", lambda: M.tool_remember(FACT, memory_system=store))).startswith("Memory stored")
    assert seen == [False]


# ── G8: the graded past turns ────────────────────────────────────────────

def _xp(tmp_path, rows) -> ExperienceMemory:
    store = ExperienceMemory(tmp_path / "xp", embed_fn=lambda texts: [[1.0, 0.0] for _ in texts])
    with sqlite3.connect(store.path) as c:
        for tid, request, answer, reason in rows:
            c.execute("INSERT INTO experience(tid, ts, request, request_norm, grade, label_source, reason, answer, "
                      "vec, derived_v) VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (tid, time.time(), request, request.lower(), "RIGHT", "gold", reason, answer, b"", DERIVED_VERSION))
    return store


def test_a_forget_reaches_the_experience_index_and_the_row_stays_out(w, tmp_path):
    """World where it fails: forget has no leg for experience.db, which keeps 500 characters of the request and
    220 of the answer and puts them in the prompt of a similar request."""
    w.xp = _xp(tmp_path, [("t1", "when does Kosmas start school", "In September.", ""),
                          ("t2", "who starts school this year", "Kosmas does, in September.", ""),
                          ("t3", "how tall is the lighthouse", "26 metres.", "it named kosmas for no reason"),
                          ("t4", "how deep is the harbour", "Nine metres.", ""),
                          ("t5", "what is a kosmasaurus", "No such animal.", "")])
    out = _forget(w, "Kosmas")
    assert {r["tid"] for r in w.xp._rows()} == {"t4", "t5"}
    assert set(w.xp.excluded()) == {"t1", "t2", "t3"}                      # a rebuild from the turn records skips them
    assert "✅ Graded past turns: removed 3 that named it from the experience index." in out


# ── G9: a probe's read changes nothing ───────────────────────────────────

def _accessed(pad, key):
    with sqlite3.connect(pad.persist_path) as c:
        return c.execute("SELECT accessed_at FROM scratchpad WHERE key = ?", (key,)).fetchone()


def _scratch(pad, rid, **kw):
    return str(_as(rid, lambda: M.tool_scratchpad(scratchpad=pad, **kw)))


def test_a_probe_reads_a_note_without_renewing_it(tmp_path):
    """World where it fails: the probe's `get` goes through the renewing read, so test traffic writes `accessed_at`
    and keeps a note of the owner's alive past its lifetime."""
    pad = Scratchpad(persist_path=tmp_path / "pad.db")
    pad.set("todo", "call the harbour office")
    pad.set("later", "x")
    pad._timestamps["todo"] -= 1000
    stamp, disk, order = pad._timestamps["todo"], _accessed(pad, "todo"), list(pad._data)
    assert _scratch(pad, "probe-1", action="get", key="todo") == "todo = call the harbour office"
    assert (pad._timestamps["todo"], _accessed(pad, "todo"), list(pad._data)) == (stamp, disk, order)
    assert _scratch(pad, "req-1", action="get", key="todo") == "todo = call the harbour office"
    assert pad._timestamps["todo"] > stamp and _accessed(pad, "todo") != disk      # the owner's read renews, as before


def test_a_probe_neither_shows_nor_deletes_an_expired_note(tmp_path):
    pad = Scratchpad(persist_path=tmp_path / "pad.db", ttl=60)
    pad.set("todo", "call the harbour office")
    pad._timestamps["todo"] -= 120
    assert _scratch(pad, "probe-1", action="get", key="todo") == "Error: 'todo' not found."
    assert "todo" in pad._data and _accessed(pad, "todo") is not None


# ── K5: reset_all and what one document leaves ───────────────────────────

def _store_with_a_document(root) -> VectorMemory:
    from ghost_agent.memory import temp_documents as TD
    vm = VectorMemory(root, "http://x")
    vm.ingest_document("talk.mp3", ["the first window of the talk", "the second window of the talk"])
    vm.set_document_outline("talk.mp3", {"sections": [{"title": "window 1"}]})
    vm.set_document_text("talk.mp3", {"passages": [[0, 30, "the first window"], [30, 60, "the second window"]]})
    TD.mark(vm, "talk.mp3", reason="summary")
    return vm


def _records(root) -> dict:
    """Every file the store keeps beside the vector index, with what it holds."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        rel = p.relative_to(root).as_posix()
        if (p.is_file() and p.suffix in (".json", ".jsonl", ".txt") and not rel.startswith("vector_reset_")
                and rel != "embedder.json"):                          # the store's own setting, written when it opens
            out[rel] = p.read_text()
    return out


def test_reset_all_leaves_what_deleting_the_document_leaves(tmp_path):
    """World where it fails: `delete_document_by_name` drops a per-document record that `reset_all` does not (the
    whole transcript in document_text/ stayed after "Wiped clean")."""
    one, every = _store_with_a_document(tmp_path / "one"), _store_with_a_document(tmp_path / "every")
    assert any(k.startswith("document_text/") for k in _records(tmp_path / "every"))
    assert set(_records(tmp_path / "one")) == set(_records(tmp_path / "every"))
    one.delete_document_by_name("talk.mp3")
    out = _as("req-1", lambda: M.tool_knowledge_base(action="reset_all", memory_system=every))
    assert str(out).startswith("Success: Wiped clean")
    by_name, by_reset = _records(tmp_path / "one"), _records(tmp_path / "every")

    def holds(recs):                                # a file that is empty of documents holds nothing
        return {k: v for k, v in recs.items() if json.loads(v or "null") not in ([], {}, None)}
    assert holds(by_reset) == holds(by_name) == {}
    assert not any(k.startswith("document_text/") for k in by_reset)
    assert every.collection.count() == 0


def test_a_sidecar_that_cannot_be_removed_is_named(tmp_path, monkeypatch):
    every = _store_with_a_document(tmp_path / "every")
    real = Path.unlink

    def stuck(self, *a, **k):
        if self.parent.name == "document_text":
            raise PermissionError("busy")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", stuck)
    out = _as("req-1", lambda: M.tool_knowledge_base(action="reset_all", memory_system=every))
    assert "NOT removed, still on disk: document_text/" in str(out) and not str(out).startswith("Success")
    assert out.reason_code == "wipe_partial"


# ── K7 / K4: one spelling of a document name ─────────────────────────────

SAME = [("notes.txt", "Notes.txt"), ("notes.txt", "./notes.txt"), ("notes.txt", "/notes.txt"),
        ("notes.txt", "sandbox/notes.txt"), ("notes.txt", "sub/../notes.txt"), ("notes.txt", "notes.txt/"),
        ("a/notes.txt", "./a/notes.txt"), ("a/notes.txt", "sandbox/a/notes.txt"), ("a/notes.txt", "A/NOTES.TXT"),
        ("https://example.org/guide/", "https://example.org/guide"),
        ("https://example.org/guide/", "HTTPS://Example.org/guide//"), ("a/b.md", "a//b.md")]
DIFFERENT = [("notes.txt", ".notes.txt"), ("notes.txt", "..notes.txt"), ("notes.txt", "a/notes.txt"),
             ("notes.txt", "notes.md"), ("notes.txt", "notes"), ("a/notes.txt", "b/notes.txt"),
             ("notes.txt", "my notes.txt"), ("https://example.org/guide", "https://example.org/guide/2"),
             ("https://example.org/guide", "http://example.org/guide"), ("sandbox.txt", "txt"),
             ("notes.txt", "../notes.txt"), ("sandboxes/notes.txt", "notes.txt")]


def test_the_one_spelling_rule_for_a_document_name():
    assert len(SAME) >= 10 and len(DIFFERENT) >= 10
    for a, b in SAME:
        assert M._forget_doc_key(a) == M._forget_doc_key(b), (a, b)
    for a, b in DIFFERENT:
        assert M._forget_doc_key(a) != M._forget_doc_key(b), (a, b)
    assert M._forget_doc_key("") == M._forget_doc_key("/") == M._forget_doc_key(None) == ""


def _library(w, *names):
    for n in names:
        w.vm.ingest_document(n, [f"the text of {n} is about the harbour"])


@pytest.mark.parametrize("target", ["https://example.org/guide/", "https://example.org/guide"])
def test_a_page_stored_with_a_trailing_slash_is_forgotten_by_its_name(w, target):
    """World where it fails: the target loses its trailing slash and the stored name is compared as written."""
    _library(w, "https://example.org/guide/", "https://example.org/guide/2")
    _forget(w, target)
    assert w.vm.get_library() == ["https://example.org/guide/2"]


def test_two_spellings_of_one_file_go_together_with_the_file(w):
    """World where it fails: `notes.txt` and `sandbox/notes.txt` count as two documents in two folders: the file on
    disk is deleted, both documents stay, and the reply says to forget "notes.txt" by its exact name."""
    w.box.mkdir()
    (w.box / "notes.txt").write_text("x")
    _library(w, "notes.txt", "sandbox/notes.txt", "other.txt")
    out = _forget(w, "notes.txt")
    assert w.vm.get_library() == ["other.txt"] and not (w.box / "notes.txt").exists()
    assert "Re-issue" not in out


def test_the_name_the_reply_gives_removes_the_document_it_names(w):
    """World where it fails: with `notes.md` in two folders the reply lists `notes.md` as a name to re-issue, and
    re-issued it is ambiguous again."""
    _library(w, "notes.md", "projects/a/notes.md")
    out = _forget(w, "notes.md")
    assert sorted(w.vm.get_library()) == ["notes.md", "projects/a/notes.md"]           # nothing guessed
    assert "'./notes.md'" in out and "'projects/a/notes.md'" in out
    _forget(w, "./notes.md")
    assert w.vm.get_library() == ["projects/a/notes.md"]
    _forget(w, "projects/a/notes.md")
    assert w.vm.get_library() == []


# ── F3 / F4: the HTTP correct and delete ─────────────────────────────────

OWNER, PROBE = {"x-ghost-key": "k"}, {"x-ghost-key": "k", "x-ghost-origin": "probe"}


def _call(route, w, body, headers=OWNER):
    agent = SimpleNamespace(context=SimpleNamespace(memory_system=w.vm, profile_memory=w.pm))
    req = MagicMock()
    req.headers = dict(headers)
    req.body = AsyncMock(return_value=json.dumps(body).encode())
    req.json = AsyncMock(return_value=body)
    req.app.state.agent = agent

    async def go():
        with patch.object(R, "get_agent", return_value=agent):
            return await route(req)
    out = asyncio.run(go())
    return (out.status_code, json.loads(out.body)) if hasattr(out, "status_code") else (200, out)


@pytest.mark.parametrize("match", ["Elena moved to Volos", "moved to volos", "Elena", "e"])
def test_a_probe_cannot_delete_a_row_of_the_owners(w, match):
    """World where it fails: any keyed request marked as a probe deletes one row of the owner's by a part of its
    text."""
    w.vm.add(FACT, {"type": "auto", "timestamp": "2026-10-01T10:00:00Z"})
    status, body = _call(R.memory_delete, w, {"match": match}, PROBE)
    assert status == 403 and body["ok"] is False and FACT in _rows(w.vm)


def test_a_probe_deletes_the_suites_own_row_and_the_owner_any_row(w):
    mine = f"{callers.PROBE_ROW_MARK}row_17__ the suite wrote this"
    w.vm.add(FACT, {"type": "auto", "timestamp": "2026-10-01T10:00:00Z"})
    w.vm.add(mine, {"type": "auto", "timestamp": "2026-10-01T10:00:00Z"})
    assert _call(R.memory_delete, w, {"match": f"{callers.PROBE_ROW_MARK}absent_1__"}, PROBE)[0] == 409
    assert _call(R.memory_delete, w, {"match": f"{callers.PROBE_ROW_MARK}row_17__"}, PROBE)[0] == 200
    assert set(_rows(w.vm)) == {FACT}
    assert _call(R.memory_delete, w, {"match": "moved to volos"})[0] == 200 and not _rows(w.vm)


def _owner_field(w):
    w.pm.update("root", "city", "Volos")
    w.vm.add("User city is Volos", {"type": "identity", "timestamp": "2026-10-01T10:00:00Z"})
    w.vm.add("User keeps a boat in Volos", {"type": "identity", "timestamp": "2026-10-01T10:00:00Z"})


@pytest.mark.parametrize("route,body", [(R.memory_delete, {"match": "User city is Volos"}),
                                        (R.memory_delete, {"match": "city is volos"}),
                                        (R.memory_correct, {"match": "User city is Volos",
                                                            "replacement": "User city is Larissa"})])
def test_the_copy_of_a_profile_field_is_refused_and_the_field_is_named(w, route, body):
    """World where it fails: the call changes the vector copy only, answers ok, and the profile, the graph and the
    next sync of the field keep or restore the old statement."""
    _owner_field(w)
    status, out = _call(route, w, body)
    assert status == 409 and "root.city" in out["error"] and "nothing was changed" in out["error"]
    assert "User city is Volos" in _rows(w.vm)


def test_a_row_that_copies_no_field_is_changed_as_before(w):
    _owner_field(w)
    assert _call(R.memory_correct, w, {"match": "keeps a boat", "replacement": "User keeps a kayak in Volos"})[0] == 200
    assert _call(R.memory_delete, w, {"match": "keeps a kayak"})[0] == 200
    assert set(_rows(w.vm)) == {"User city is Volos"}


def test_a_corrected_first_note_keeps_its_matter_shown(w):
    """World where it fails: the corrected row keeps the old matter id while its new text makes another: no note
    is the first one any more and the matter is no longer shown."""
    first, later, now = "Elena is in the clinic in Volos", "Elena is home again", time.time()
    mid = MT.matter_id(first)
    for text, at in ((first, now - 3600), (later, now - 60)):
        w.vm.add(text, {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "matter": mid, "matter_at": at,
                        "matter_stored": at})
    assert [m["id"] for m in MT.open_matters(w.vm, now)] == [mid]
    fixed = "Elena is in the clinic in Larissa"
    status, out = _call(R.memory_correct, w, {"match": "clinic in Volos", "replacement": fixed})
    assert status == 200 and out["matter_rows"] == 2
    shown = MT.open_matters(w.vm, now)
    assert [m["id"] for m in shown] == [MT.matter_id(fixed)]
    assert [t for _at, t in shown[0]["notes"]] == [fixed, later]
    assert "Larissa" in MT.render(w.vm, now) and "home again" in MT.render(w.vm, now)


def test_a_corrected_later_note_leaves_the_matter_alone(w):
    first, later, now = "Elena is in the clinic in Volos", "Elena is home again", time.time()
    mid = MT.matter_id(first)
    for text, at in ((first, now - 3600), (later, now - 60)):
        w.vm.add(text, {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "matter": mid, "matter_at": at,
                        "matter_stored": at})
    status, out = _call(R.memory_correct, w, {"match": "home again", "replacement": "Elena is home since Monday"})
    assert status == 200 and "matter_rows" not in out
    assert [t for _at, t in MT.open_matters(w.vm, now)[0]["notes"]] == [first, "Elena is home since Monday"]


# ── F5: KEPT is what is live after the removals ──────────────────────────

def test_every_kind_a_forget_can_remove_is_read_back(w, tmp_path):
    """World where it fails: a kind of item `_execute_item` removes has no reader in `_still_live`, so the reply
    lists it as kept after it went (or a new kind is added to the one and not to the other)."""
    from ghost_agent.memory.episodes import EpisodicMemory
    (tmp_path / "ep").mkdir()
    em = EpisodicMemory(tmp_path / "ep")
    w.box.mkdir()
    (w.box / "a.txt").write_text("x")
    w.vm.ingest_document("guide.md", ["the guide to the harbour"])
    w.vm.add("Kosmas keeps bees", {"type": "auto", "timestamp": "2026-10-01T10:00:00Z"})
    w.vm.add("Kosmas sails on Sundays", {"type": "auto", "timestamp": "2026-10-01T10:00:00Z"})
    w.pm.update("root", "city", "Volos")
    w.pm.update("interests", "sports", "sailing")
    w.pm.update("interests", "sports", "chess")
    assert w.pm.load()["interests"]["sports"] == ["sailing", "chess"]
    w.pm.update("root", "employer", "Harbour Works")
    w.pm.update("root", "employer", "Ferry Lines")
    w.gm.add_triplets([{"subject": "kosmas", "predicate": "KEEPS", "object": "bees"}], raw=True)
    eid = em.record_episode("how is Kosmas doing at school", context="a question about Kosmas")
    items = [
        {"kind": "file", "ref": {"path": str(w.box / "a.txt"), "root": str(w.box)}, "label": "file a.txt"},
        {"kind": "document", "ref": {"name": "guide.md"}, "label": "document 'guide.md'"},
        {"kind": "fact", "ref": {"id": hashlib.md5(b"Kosmas keeps bees").hexdigest()}, "label": "fact 'bees'"},
        {"kind": "fragment", "ref": {"text": "Kosmas sails on Sundays"}, "label": "fact 'sails'"},
        {"kind": "profile_field", "ref": {"category": "root", "key": "city"}, "label": "profile root.city"},
        {"kind": "profile_item", "ref": {"category": "interests", "key": "sports", "item": "chess"},
         "label": "profile interests.sports item 'chess'"},
        {"kind": "profile_previous", "ref": {"category": "root", "key": "employer"},
         "label": "profile root.employer previous value"},
        {"kind": "graph_edge", "ref": {"s": "kosmas", "p": "KEEPS", "o": "bees"}, "label": "graph kosmas KEEPS bees"},
    ]
    assert isinstance(eid, int) and eid > 0
    items.append({"kind": "episode", "ref": {"id": eid}, "label": f"episode #{eid}"})
    stores = (w.vm, w.pm, w.gm, em)
    for it in items:
        assert M._still_live(it, *stores), it["kind"]
        line = M._execute_item(it, w.vm, w.pm, w.gm, None, em)
        assert line.startswith("✅"), (it["kind"], line)
        assert not M._still_live(it, *stores), it["kind"]
    assert M._execute_item({"kind": "no such kind", "ref": {}, "label": "x"}, *stores[:3], None, em).startswith("⚠️")


def test_the_kept_list_does_not_offer_what_the_forget_removed(w):
    """World where it fails: the list is the plan's, made before anything went: the graph copy of the profile
    field that was just removed is said to be KEPT, with a call that would remove nothing."""
    w.pm.update("interests", "favourite_band", "Bruno")
    asyncio.run(M.sync_owner_mirrors("interests", "favourite_band", w.pm, w.gm, w.vm))
    w.gm.add_triplets([{"subject": "user", "predicate": "WALKS_WITH", "object": "bruno"}], raw=True)
    edges = {tuple(e) for e in w.gm.owner_edges()}
    mirror = next(e for e in edges if e[1] != "WALKS_WITH")
    out = _forget(w, "Bruno")
    live = {tuple(e) for e in w.gm.owner_edges()}
    assert mirror not in live, out                                   # the field went and its graph copy with it
    assert " ".join(mirror) not in out                               # neither in the KEPT list nor in the notes
    assert "were kept" not in out and "KEPT" not in out              # nothing of the graph is left to keep


def test_what_is_still_there_is_still_said_to_be_kept(w):
    """World where it fails: the fix drops the kept lines whole, and a fact about the owner that the forget did
    keep is no longer named."""
    w.pm.update("interests", "favourite_band", "Bruno")
    asyncio.run(M.sync_owner_mirrors("interests", "favourite_band", w.pm, w.gm, w.vm))
    w.gm.add_triplets([{"subject": "user", "predicate": "WALKS_WITH", "object": "bruno"},
                       {"subject": "user", "predicate": "FEEDS", "object": "bruno"}], raw=True)
    out = _forget(w, "Bruno", items="1")
    live = {" ".join(e) for e in w.gm.owner_edges()}
    note = next(ln for ln in out.splitlines() if "were kept: " in ln)
    assert live and set(note.rstrip(".").split("were kept: ", 1)[1].split("; ")) == live


# ── F6: the old diary ────────────────────────────────────────────────────

def test_a_forget_reaches_the_old_diary_and_says_so(w):
    """World where it fails: forget has no leg for narrative.md and its history; `introspect` goes on showing
    the last entry."""
    n = w.sm.narrative
    for text in ("I helped with ferry times today. It went well.",
                 "I heard that Kosmas starts school in September. I should ask how it goes.",
                 "Lately, I looked at the harbour plans. Kosmas was mentioned again, and his new school."):
        assert n._persist(text, used_llm=True, source_count=3)
    n._remember_input_key("abc")
    out = _forget(w, "Kosmas")
    assert not n.path.exists() and n.latest() == "" and not n._key_path().exists()
    history = [json.loads(ln)["text"] for ln in n.history_path.read_text().splitlines()]
    assert history == ["I helped with ferry times today. It went well."]
    assert "✅ Old diary entries: removed its last entry and 1 earlier entry that named it" in out
    shown = asyncio.run(tool_introspect(self_model=w.sm, context=SimpleNamespace(
        memory_dir=None, args=None, activity_log=None, profile_memory=w.pm, self_model=w.sm), action="narrative"))
    assert "Kosmas" not in shown


def test_an_entry_that_does_not_name_it_stays(w):
    n = w.sm.narrative
    n._persist("I helped with ferry times today. The kiosk at Kos harbour was closed.", used_llm=True, source_count=1)
    out = _forget(w, "Kosmas")
    assert n.latest().startswith("I helped with ferry times") and "Old diary" not in out
    assert len(n.history_path.read_text().splitlines()) == 1


def test_a_diary_that_cannot_be_rewritten_is_said(w, monkeypatch):
    n = w.sm.narrative
    n._persist("Kosmas starts school in September.", used_llm=True, source_count=1)

    def torn(says):
        raise OSError("read-only disk")
    monkeypatch.setattr(n, "forget", torn)
    out = _forget(w, "Kosmas")
    assert "⚠️ Old diary entries: could not be cleaned" in out


# ── F7: an erase that failed in part ─────────────────────────────────────

def _home(tmp_path) -> Path:
    home = tmp_path / "home"
    for rel in ("system/sessions/s1.json", "system/eval/ladder.jsonl", "system/trajectories/t1.jsonl",
                "system/memory/user_profile.json", "system/verdicts/v.json", "sandbox/report.pdf"):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text("the owner's words")
    return home


def _stick(monkeypatch, names):
    real = Path.unlink

    def stuck(self, *a, **k):
        if self.name in names:
            raise PermissionError("busy")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", stuck)
    real_os = os.unlink

    def stuck_os(path, *a, **k):                 # §5AS r2: a later start removes through the open parent folder
        if os.path.basename(str(path)) in names:
            raise PermissionError("busy")
        return real_os(path, *a, **k)
    monkeypatch.setattr(os, "unlink", stuck_os)
    return real


def test_what_failed_is_tried_again_at_the_next_start_and_only_that(tmp_path, monkeypatch):
    """World where it fails: the request is taken off whatever failed (the stuck file stays for good), or the next
    start erases everything again (and with it what the owner did since)."""
    home = _home(tmp_path)
    real = _stick(monkeypatch, {"ladder.jsonl"})
    EA.request(home, False, for_good=True)
    rep = EA.run_if_requested(home)
    assert rep["failed"] == ["system/eval/ladder.jsonl"] and rep["final"] is False
    assert not (home / "system/sessions").exists()
    asked = json.loads((home / "system" / EA.REQUEST_NAME).read_text())
    assert asked["retry"] == ["system/eval/ladder.jsonl"] and asked["starts"] == 1
    assert "I try these again at my next start" in EA.summary(rep)
    (home / "system/sessions").mkdir()
    (home / "system/sessions/new.json").write_text("said after the erase")
    monkeypatch.undo()
    rep = EA.run_if_requested(home)
    assert rep["failed"] == [] and rep["final"] is True and rep["gone"] == 5
    assert not (home / "system/eval/ladder.jsonl").exists()
    assert (home / "system/sessions/new.json").read_text() == "said after the erase"
    assert EA.run_if_requested(home) is None
    assert "NOT removed" not in EA.summary(rep)


def test_the_starts_are_bounded_and_the_owner_is_told_every_path(tmp_path, monkeypatch):
    """World where it fails: the erase is tried at every start for ever, or the message names four of the seven
    paths that are still there."""
    home = _home(tmp_path)
    names = [f"stuck{n}.json" for n in range(7)]
    for n in names:
        (home / "system/sessions" / n).write_text("x")
    _stick(monkeypatch, set(names))
    EA.request(home, False, for_good=True)
    reps = []
    while True:
        rep = EA.run_if_requested(home)
        if rep is None:
            break
        reps.append(rep)
        assert len(reps) <= EA.MAX_STARTS
    assert len(reps) == EA.MAX_STARTS and [r["final"] for r in reps] == [False] * (EA.MAX_STARTS - 1) + [True]
    text = EA.summary(reps[-1])
    assert all(f"system/sessions/{n}" in text for n in names) and "NOT removed (7)" in text
    assert "I stop here" in text and "next start" not in text


def test_a_retry_list_cannot_point_outside_the_data_folder(tmp_path):
    home, outside = _home(tmp_path), tmp_path / "outside.txt"
    outside.write_text("mine")
    (home / "system" / EA.REQUEST_NAME).parent.mkdir(parents=True, exist_ok=True)
    (home / "system" / EA.REQUEST_NAME).write_text(json.dumps(
        {"home": str(home.resolve()), "include_files": False, "retry": ["../outside.txt", str(outside)], "starts": 1}))
    rep = EA.run_if_requested(home)
    assert outside.read_text() == "mine" and set(rep["failed"]) == {"../outside.txt", str(outside)}
    assert (home / "system/sessions/s1.json").exists()                # a retry is no second erase


class _Ledger:
    def __init__(self, refuse_from=None):
        self.said, self.refuse_from = [], refuse_from

    def record(self, phase, summary, severity="info", **meta):
        if self.refuse_from is not None and len(self.said) >= self.refuse_from:
            return False
        self.said.append(" ".join(str(summary).split())[:600])       # the ledger's own cut
        return True


def test_the_report_stays_until_all_of_it_was_told(tmp_path):
    """World where it fails: the ledger cuts a record at 600 characters and the report is deleted after the first
    one: the owner never hears of most of what is still on disk."""
    home = _home(tmp_path)
    failed = [f"system/recordings/2026-12-{d:02d}/conversation-{d}.jsonl" for d in range(1, 29)]
    path = home / "system" / EA.REPORT_NAME
    path.write_text(json.dumps({"ok": True, "gone": 40, "failed": failed, "files": False, "starts": 3, "final": True}))
    ctx = SimpleNamespace(memory_dir=home / "system/memory", activity_log=_Ledger(refuse_from=1))
    EA.tell_owner(ctx)
    assert len(ctx.activity_log.said) == 1 and json.loads(path.read_text())["told"] == 1
    ctx.activity_log.refuse_from = None
    EA.tell_owner(ctx)                                               # goes on, repeats nothing
    said = ctx.activity_log.said
    assert not path.exists() and len(said) > 2 and len(set(said)) == len(said)
    assert all(any(f in s for s in said) for f in failed)
    EA.tell_owner(ctx)
    assert len(ctx.activity_log.said) == len(said)


def test_clearing_the_hold_out_list_does_not_bring_a_forgotten_turn_back(tmp_path):
    """World where it fails: the operator's sync script clears the whole hold-out list (or an experiment
    puts the turn on it again under its own note and clears that), and the next rebuild from the turn
    records indexes the forgotten request again."""
    from ghost_agent.memory.experience import ExperienceMemory, FORGOTTEN_NOTE
    from ghost_agent.tools.forget_said import EXPERIENCE_FORGOTTEN_NOTE
    assert EXPERIENCE_FORGOTTEN_NOTE == FORGOTTEN_NOTE
    store = ExperienceMemory(tmp_path / "experience.db")
    store.set_excluded(["t-forgotten"], note=FORGOTTEN_NOTE)
    store.set_excluded(["t-heldout", "t-forgotten"], note="experiment")
    assert store.clear_excluded() == 1
    assert store.excluded() == ["t-forgotten"]


# ══ ROUND 2 ══════════════════════════════════════════════════════════════
# ── F2-M1 / F2-M2: a later start of an erase and what the owner did since ─

def _no_docker(monkeypatch, state):
    def discard(_box):
        if not state["docker"]:
            raise OSError("no Docker: DockerException")
    monkeypatch.setattr(EA, "_discard_container", discard)


def _tree(root) -> list:
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*"))


def _retry_request(home, names, **more):
    (home / "system").mkdir(parents=True, exist_ok=True)
    (home / "system" / EA.REQUEST_NAME).write_text(json.dumps(dict(
        {"home": str(home.resolve()), "include_files": True, "retry": list(names), "starts": 1,
         "tried_at": time.time()}, **more)))


def test_a_later_start_takes_nothing_the_owner_made_since(tmp_path, monkeypatch):
    """World where it fails (the reviewer's reproduction): the first start cannot remove a released project and
    lists it with its parents; the next start removes each listed folder WITH ALL IT HOLDS, and the project the
    owner made in between is gone with it."""
    home = _home(tmp_path)
    box, state = home / "sandbox", {"docker": False}
    p1 = box / "projects/p1"
    p1.mkdir(parents=True)
    (p1 / "released.txt").write_text("old work of Elena")
    os.chmod(p1, 0o500)                                  # a released project: write-protected
    _no_docker(monkeypatch, state)
    EA.request(home, True, for_good=True)
    try:
        rep = EA.run_if_requested(home)
        assert {"sandbox/projects/p1/released.txt", "sandbox/projects/p1", "sandbox/projects"} <= set(rep["failed"])
        (box / "projects/p2").mkdir()
        (box / "projects/p2/thesis.md").write_text("Markos's thesis, written after the erase")
        (box / "newfile.txt").write_text("new")
        state["docker"] = True
        rep = EA.run_if_requested(home)
    finally:
        if p1.exists():
            os.chmod(p1, 0o700)
    assert _tree(box) == ["newfile.txt", "projects", "projects/p2", "projects/p2/thesis.md"]
    assert (box / "projects/p2/thesis.md").read_text().startswith("Markos's thesis")
    assert rep["final"] is True and rep["failed"] == ["sandbox/projects" + EA._NOT_EMPTY_NOTE]
    text = EA.summary(rep)
    assert "by hand" not in text and "I stop here" in text           # the folder holds new work: not "remove it"
    assert EA.run_if_requested(home) is None


def test_a_later_start_does_not_walk_through_a_folder_that_became_a_link(tmp_path, monkeypatch):
    """World where it fails (the reviewer's reproduction): a program in the container swaps a listed project
    folder for a link to the host; the next start joins the stored path to the data folder and deletes the
    owner's files OUTSIDE the workspace."""
    import shutil
    home = _home(tmp_path)
    box, state = home / "sandbox", {"docker": False}
    sub = box / "projects/p1/sub"
    sub.mkdir(parents=True)
    (sub / "f.txt").write_text("x")
    os.chmod(sub, 0o500)
    _no_docker(monkeypatch, state)
    EA.request(home, True, for_good=True)
    EA.run_if_requested(home)
    asked = json.loads((home / "system" / EA.REQUEST_NAME).read_text())
    assert "sandbox/projects/p1/sub/f.txt" in asked["retry"]
    outside = tmp_path / "host_documents"
    (outside / "sub/deep").mkdir(parents=True)
    (outside / "sub/f.txt").write_text("the owner's own file outside the workspace")
    (outside / "sub/deep/g.txt").write_text("another")
    os.chmod(sub, 0o700)
    shutil.rmtree(box / "projects/p1")
    os.symlink(outside, box / "projects/p1")
    before = _tree(outside)
    rep = EA.run_if_requested(home)
    assert _tree(outside) == before and (outside / "sub/f.txt").read_text().startswith("the owner's own file")
    assert "sandbox/projects/p1/sub/f.txt" + EA._MOVED_NOTE in rep["failed"]
    # …and that is the end of it for these paths: only the container is tried again
    assert json.loads((home / "system" / EA.REQUEST_NAME).read_text())["retry"] == ["the sandbox container"]
    assert "sandbox/projects/p1/sub" + EA._MOVED_NOTE in rep["failed"]
    assert os.path.islink(box / "projects/p1")                       # made since the first start: left, and said
    assert "sandbox/projects/p1" + EA._CHANGED_NOTE in rep["failed"]


def test_a_link_swapped_in_after_the_look_is_not_followed_either(tmp_path, monkeypatch):
    """World where it fails: the path is checked with realpath and then removed by its name: a program in the
    container swaps the folder for a link between the two, and the host file goes."""
    home, outside = _home(tmp_path), tmp_path / "host"
    (home / "sandbox/a").mkdir()
    (home / "sandbox/a/f.txt").write_text("old")
    outside.mkdir()
    (outside / "f.txt").write_text("the owner's")
    _retry_request(home, ["sandbox/a/f.txt"])
    time.sleep(0.02)
    real = os.path.realpath

    def swap_after(p, *a, **k):
        out = real(p, *a, **k)
        if str(p).endswith(os.path.join("sandbox", "a")) and not os.path.islink(home / "sandbox/a"):
            os.rename(home / "sandbox/a", home / "sandbox/a.moved")
            os.symlink(outside, home / "sandbox/a")
        return out
    monkeypatch.setattr(EA.os.path, "realpath", swap_after)
    rep = EA.run_if_requested(home)
    monkeypatch.undo()
    assert (outside / "f.txt").read_text() == "the owner's" and os.path.islink(home / "sandbox/a")
    assert rep["failed"] == ["sandbox/a/f.txt"] and rep["gone"] == 0


def test_a_listed_file_that_changed_since_stays_and_is_said(tmp_path, monkeypatch):
    """World where it fails: the profile could not be removed at the first start; the agent ran, the owner told
    it new things, and the next start deletes the file with all of that."""
    home = _home(tmp_path)
    _stick(monkeypatch, {"user_profile.json", "v.json"})
    EA.request(home, False, for_good=True)
    rep = EA.run_if_requested(home)
    assert set(rep["failed"]) == {"system/memory/user_profile.json", "system/verdicts/v.json"}
    monkeypatch.undo()
    time.sleep(0.02)
    (home / "system/memory/user_profile.json").write_text("what Elena said after the erase")
    rep = EA.run_if_requested(home)
    assert (home / "system/memory/user_profile.json").read_text() == "what Elena said after the erase"
    assert not (home / "system/verdicts/v.json").exists()           # unchanged since: removed
    assert rep["failed"] == ["system/memory/user_profile.json" + EA._CHANGED_NOTE] and rep["final"] is True
    assert "by hand" not in EA.summary(rep) and EA.run_if_requested(home) is None


def test_a_listed_folder_goes_only_when_it_is_empty_and_never_with_what_is_in_it(tmp_path):
    """World where it fails: a listed folder is removed with everything below it (the store the agent filled
    again since the first start)."""
    home = _home(tmp_path)
    (home / "system/empty").mkdir()
    time.sleep(0.02)
    _retry_request(home, ["system/sessions", "system/empty", "system/trajectories/t1.jsonl", "system/trajectories"])
    rep = EA.run_if_requested(home)
    assert (home / "system/sessions/s1.json").read_text() == "the owner's words"      # not on the list
    assert not (home / "system/empty").exists() and not (home / "system/trajectories").exists()
    assert rep["failed"] == ["system/sessions" + EA._NOT_EMPTY_NOTE] and rep["gone"] == 1


def test_a_folder_whose_listed_file_is_still_stuck_is_tried_again(tmp_path, monkeypatch):
    """World where it fails: the folder gets the "holds something newer" note and leaves the list while the
    listed file in it is still to be removed: once the file goes the empty folder stays for good."""
    home = _home(tmp_path)
    time.sleep(0.02)
    _retry_request(home, ["system/trajectories", "system/trajectories/t1.jsonl"])
    _stick(monkeypatch, {"t1.jsonl"})
    rep = EA.run_if_requested(home)
    assert rep["failed"] == ["system/trajectories/t1.jsonl", "system/trajectories"] and rep["final"] is False
    monkeypatch.undo()
    rep = EA.run_if_requested(home)
    assert rep["failed"] == [] and not (home / "system/trajectories").exists()


def test_a_retry_list_without_the_time_of_the_first_start_removes_no_file(tmp_path):
    """World where it fails: with no time to compare with, every listed file counts as unchanged."""
    home = _home(tmp_path)
    (home / "system" / EA.REQUEST_NAME).write_text(json.dumps(
        {"home": str(home.resolve()), "include_files": True, "retry": ["system/sessions/s1.json"], "starts": 1}))
    rep = EA.run_if_requested(home)
    assert (home / "system/sessions/s1.json").exists()
    assert rep["failed"] == ["system/sessions/s1.json" + EA._CHANGED_NOTE]


def test_the_time_of_the_first_start_is_kept_for_every_later_one(tmp_path, monkeypatch):
    """World where it fails: each start writes its own time, and the third start takes a file the owner wrote
    between the first and the second."""
    home = _home(tmp_path)
    _stick(monkeypatch, {"ladder.jsonl", "v.json"})
    EA.request(home, False, for_good=True)
    EA.run_if_requested(home)
    first = json.loads((home / "system" / EA.REQUEST_NAME).read_text())["tried_at"]
    monkeypatch.undo()
    time.sleep(0.02)
    _stick(monkeypatch, {"ladder.jsonl"})
    EA.run_if_requested(home)
    assert json.loads((home / "system" / EA.REQUEST_NAME).read_text())["tried_at"] == first
    assert first <= time.time()


@pytest.mark.parametrize("name", ["system", "system/memory", "sandbox", f"system/{EA.LOG_NAME}", EA.CHANGE_LOGS_STEP])
def test_a_step_over_whatever_is_there_now_is_never_run_a_second_time(tmp_path, name):
    """World where it fails: the retry list names a whole folder (its listing failed) or the live log, and the
    next start sweeps it: everything the owner did since the first start is erased."""
    from ghost_agent.memory.projects import CHANGES_FILE_HEADER
    home = _home(tmp_path)
    (home / "system" / EA.LOG_NAME).write_text("what happened since")
    (home / "sandbox/projects/p9").mkdir(parents=True)
    (home / "sandbox/projects/p9/PROJECT_CHANGES.md").write_text(CHANGES_FILE_HEADER + "asked since")
    before = _tree(home)
    _retry_request(home, [name], tried_at=time.time() + 60)          # even if every file counted as unchanged
    rep = EA.run_if_requested(home)
    assert rep["failed"] == [name + EA._NEWER_NOTE] and rep["final"] is True and rep["gone"] == 0
    assert [p for p in before if p not in _tree(home)] == []
    assert (home / "system" / EA.LOG_NAME).read_text() == "what happened since"
    assert name in EA.summary(rep) and EA.run_if_requested(home) is None


@pytest.mark.parametrize("name", ["system/memory", "sandbox", f"system/{EA.LOG_NAME}"])
def test_such_a_step_that_fails_ends_the_erase_at_the_first_start(tmp_path, monkeypatch, name):
    """World where it fails: it is put on the list for the next start, which either runs it on newer data or
    only repeats that it will not."""
    home, real = _home(tmp_path), Path.iterdir

    def refused(self):
        if self == home / name:
            raise PermissionError("no")
        return real(self)

    def readonly(p, n):
        raise PermissionError("no")
    monkeypatch.setattr(Path, "iterdir", refused)
    monkeypatch.setattr(EA.os, "truncate", readonly)
    (home / "system" / EA.LOG_NAME).write_text("x")
    EA.request(home, True, for_good=name.endswith(".log"))       # §5BA: with a copy the log is moved, not emptied
    rep = EA.run_if_requested(home)
    assert name in rep["failed"] and rep["final"] is True
    assert not (home / "system" / EA.REQUEST_NAME).exists()
    assert "by hand" in EA.summary(rep)


def _project_db(path, t0):
    with sqlite3.connect(path) as c:
        c.executescript("""
            CREATE TABLE project_events (id INTEGER PRIMARY KEY, type TEXT, payload TEXT, ts REAL);
            CREATE TABLE project_changes (id INTEGER PRIMARY KEY, ask TEXT, summary TEXT, ts REAL);
            CREATE TABLE conversation_focus (conversation TEXT, bound_at REAL, last_used_at REAL);
            CREATE TABLE workspace_paths (path TEXT, ts REAL);
            CREATE TABLE deleted_projects (id TEXT, created_at REAL, deleted_at REAL);""")
        for when, tag in ((t0 - 100, "old"), (t0 + 100, "new")):
            c.execute("INSERT INTO project_events(type, payload, ts) VALUES ('user_asked', ?, ?)", (tag, when))
            c.execute("INSERT INTO project_events(type, payload, ts) VALUES ('project_created', ?, ?)", (tag, when))
            c.execute("INSERT INTO project_changes(ask, summary, ts) VALUES (?, ?, ?)", (tag, tag, when))
            c.execute("INSERT INTO conversation_focus VALUES (?, ?, ?)", (tag, t0 - 500, when))
            c.execute("INSERT INTO workspace_paths VALUES (?, ?)", (tag, when))
            c.execute("INSERT INTO deleted_projects VALUES (?, ?, ?)", (tag, t0 - 500, when))


def _project_rows(path) -> dict:
    with sqlite3.connect(path) as c:
        return {"events": sorted(c.execute("SELECT type, payload FROM project_events").fetchall()),
                "asks": sorted(c.execute("SELECT ask, summary FROM project_changes").fetchall()),
                "focus": [r[0] for r in c.execute("SELECT conversation FROM conversation_focus")],
                "paths": [r[0] for r in c.execute("SELECT path FROM workspace_paths")],
                "deleted": [r[0] for r in c.execute("SELECT id FROM deleted_projects")]}


def test_the_project_requests_are_tried_again_only_up_to_the_first_start(tmp_path):
    """World where it fails: the step runs again as it is, and what the owner asked for in their projects AFTER
    the erase (events, the change log's request and summary, the open conversation's project) is erased too."""
    home, t0 = _home(tmp_path), time.time()
    db = home / "system/memory/projects.db"
    _project_db(db, t0)
    _retry_request(home, ["the requests noted in system/memory/projects.db"], include_files=False, tried_at=t0)
    rep = EA.run_if_requested(home)
    assert rep["failed"] == [] and rep["final"] is True
    assert _project_rows(db) == {
        "events": [("project_created", "new"), ("project_created", "old"), ("user_asked", "new")],
        "asks": [("", ""), ("new", "new")], "focus": ["new"], "paths": ["new"], "deleted": ["new"]}


def test_the_first_start_still_takes_every_project_request(tmp_path):
    home, t0 = _home(tmp_path), time.time()
    db = home / "system/memory/projects.db"
    _project_db(db, t0)
    EA.request(home, False)
    assert EA.run_if_requested(home)["failed"] == []
    assert _project_rows(db) == {"events": [("project_created", "new"), ("project_created", "old")],
                                 "asks": [("", ""), ("", "")], "focus": [], "paths": [], "deleted": []}


def test_the_reading_positions_are_set_again_at_a_later_start(tmp_path):
    """They hold no words of the owner: set to 0 again, nothing else touched."""
    home = _home(tmp_path)
    (home / "system/activity_digest.json").write_text(json.dumps({"reader": 41}))
    before = _tree(home)
    _retry_request(home, ["the reading positions"])
    rep = EA.run_if_requested(home)
    assert rep["failed"] == [] and json.loads((home / "system/activity_digest.json").read_text()) == {"reader": 0}
    assert [p for p in before if p not in _tree(home)] == []


def test_a_later_start_discards_the_container_and_unlocks_only_what_is_listed(tmp_path, monkeypatch):
    """World where it fails: the retry of the container step lifts the write protection of the WHOLE workspace
    again: a project the owner released since the first start is no longer protected."""
    home, calls = _home(tmp_path), []
    monkeypatch.setattr(EA, "_discard_container", lambda box: calls.append(box))
    monkeypatch.setattr(EA, "_unlock", lambda box: calls.append("unlock"))
    old, new = home / "sandbox/projects/p1", home / "sandbox/projects/p2"
    for p in (old, new):
        p.mkdir(parents=True)
        (p / "a.txt").write_text("x")
    (old / "b.txt").write_text("not on the list")
    time.sleep(0.02)
    _retry_request(home, ["sandbox/projects/p1/a.txt", "the write protection in the workspace",
                          "the sandbox container"])
    os.chmod(old, 0o500)
    os.chmod(new, 0o500)
    try:
        rep = EA.run_if_requested(home)
        assert calls == [home / "sandbox"]                           # once for both names, and no whole-box unlock
        assert rep["failed"] == [] and not (old / "a.txt").exists() and (old / "b.txt").exists()
        # the protection is lifted for the one removal and put back on what stays
        assert (os.stat(old).st_mode & 0o777, os.stat(new).st_mode & 0o777) == (0o500, 0o500)
    finally:
        os.chmod(old, 0o700)
        os.chmod(new, 0o700)


@pytest.mark.skipif(not hasattr(os, "lchflags"), reason="no file flags on this system")
@pytest.mark.parametrize("docker", [True, False])
def test_a_flag_in_the_workspace_is_lifted_only_once_the_container_is_gone(tmp_path, monkeypatch, docker):
    """World where it fails: the immutable flag of a listed file is lifted by its path while a program in the
    container can still swap a folder on that path (or: it is never lifted, and a released project stays)."""
    import stat as st
    home, state = _home(tmp_path), {"docker": docker}
    f = home / "sandbox/projects/p1/released.txt"
    f.parent.mkdir(parents=True)
    f.write_text("old work")
    os.chflags(f, st.UF_IMMUTABLE)
    time.sleep(0.02)
    _retry_request(home, ["sandbox/projects/p1/released.txt", "the sandbox container"])   # the container first anyway
    _no_docker(monkeypatch, state)
    try:
        rep = EA.run_if_requested(home)
        assert f.exists() is (not docker)
        if not docker:
            assert os.lstat(f).st_flags & st.UF_IMMUTABLE
            assert rep["failed"] == ["the sandbox container", "sandbox/projects/p1/released.txt"]
    finally:
        if f.exists():
            os.chflags(f, 0)


def test_the_workspace_on_another_disk_is_reached_at_a_later_start(tmp_path, monkeypatch):
    """World where it fails: a sandbox path is resolved against the data folder, whose `sandbox` is a link to
    another disk: every listed path reads as "a folder on its way is a link" and nothing is ever removed."""
    home, disk = _home(tmp_path), tmp_path / "disk"
    (home / "sandbox/report.pdf").unlink()
    (home / "sandbox").rmdir()
    (disk / "work").mkdir(parents=True)
    (disk / "work/report.pdf").write_text("x")
    (home / "sandbox").symlink_to(disk)
    monkeypatch.setattr(EA, "_discard_container", lambda box: None)
    time.sleep(0.02)
    _retry_request(home, ["sandbox/work/report.pdf", "sandbox/work"])
    rep = EA.run_if_requested(home)
    assert rep["failed"] == [] and rep["gone"] == 1 and list(disk.iterdir()) == []


def test_a_link_that_was_removed_is_not_on_the_list_for_the_next_start(tmp_path, monkeypatch):
    """World where it fails: "x (a link: what it points to was left)" is tried again as if it were a path."""
    home, disk = _home(tmp_path), tmp_path / "disk"
    disk.mkdir()
    (disk / "a.jsonl").write_text("kept on the other disk")
    (home / "system/linked_store").symlink_to(disk)
    _stick(monkeypatch, {"ladder.jsonl"})
    EA.request(home, False, for_good=True)
    rep = EA.run_if_requested(home)
    assert "system/linked_store" + EA._LINK_NOTE in rep["failed"]
    assert json.loads((home / "system" / EA.REQUEST_NAME).read_text())["retry"] == ["system/eval/ladder.jsonl"]


def test_a_listed_link_is_removed_and_never_followed(tmp_path):
    home, disk = _home(tmp_path), tmp_path / "disk"
    disk.mkdir()
    (disk / "a.jsonl").write_text("kept on the other disk")
    (home / "system/linked_store").symlink_to(disk)
    time.sleep(0.02)
    _retry_request(home, ["system/linked_store"])
    rep = EA.run_if_requested(home)
    assert not os.path.lexists(home / "system/linked_store") and (disk / "a.jsonl").exists()
    assert rep["failed"] == ["system/linked_store" + EA._LINK_NOTE] and rep["final"] is True


def test_what_is_always_kept_is_not_removed_by_a_list_that_names_it(tmp_path):
    home = _home(tmp_path)
    (home / "system/model_profiles").mkdir()
    (home / "system/memory/store.writer.lock").write_text("")
    time.sleep(0.02)
    _retry_request(home, ["system/model_profiles", "system/memory/store.writer.lock"])
    rep = EA.run_if_requested(home)
    assert (home / "system/model_profiles").is_dir() and (home / "system/memory/store.writer.lock").exists()
    assert rep["failed"] == [] and rep["gone"] == 0


def test_a_change_log_is_tried_again_by_its_own_path_and_only_if_unchanged(tmp_path, monkeypatch):
    """World where it fails: the step is listed by its name and the next start goes through EVERY project again:
    the change log of what the owner asked for since the first start is deleted."""
    from ghost_agent.memory.projects import CHANGES_FILE_HEADER, ProjectStore
    name = ProjectStore.CHANGELOG_NAME
    home = _home(tmp_path)
    for p, text in (("p1", CHANGES_FILE_HEADER + "old asks"), ("p2", CHANGES_FILE_HEADER + "old asks"),
                    ("p3", "the owner's own notes under that name")):
        (home / "sandbox/projects" / p).mkdir(parents=True)
        (home / "sandbox/projects" / p / name).write_text(text)
    _stick(monkeypatch, {name})
    EA.request(home, False)
    rep = EA.run_if_requested(home)
    assert rep["failed"] == [f"sandbox/projects/p1/{name}", f"sandbox/projects/p2/{name}"]     # not p3: the owner's
    monkeypatch.undo()
    time.sleep(0.02)
    (home / "sandbox/projects/p2" / name).write_text(CHANGES_FILE_HEADER + "asked after the erase")
    (home / "sandbox/projects/p4").mkdir()
    (home / "sandbox/projects/p4" / name).write_text(CHANGES_FILE_HEADER + "a project made after the erase")
    rep = EA.run_if_requested(home)
    assert not (home / "sandbox/projects/p1" / name).exists()
    assert (home / "sandbox/projects/p2" / name).read_text().endswith("asked after the erase")
    assert (home / "sandbox/projects/p4" / name).exists() and (home / "sandbox/projects/p3" / name).exists()
    assert rep["failed"] == [f"sandbox/projects/p2/{name}" + EA._CHANGED_NOTE] and rep["final"] is True
    assert (home / "sandbox/report.pdf").exists()                    # the files were to stay


def test_a_change_log_that_cannot_be_read_is_reported_under_the_step(tmp_path, monkeypatch):
    """World where it fails: a file that could not be READ is listed by its path, and a later start removes it
    without knowing whether it is the agent's file or the owner's."""
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.utils import host_paths
    home = _home(tmp_path)
    (home / "sandbox/projects/p1").mkdir(parents=True)
    (home / "sandbox/projects/p1" / ProjectStore.CHANGELOG_NAME).write_text("unknown")

    def torn(*a, **k):
        raise OSError("not readable")
    monkeypatch.setattr(host_paths, "read_capped", torn)
    EA.request(home, False)
    rep = EA.run_if_requested(home)
    assert rep["failed"] == [EA.CHANGE_LOGS_STEP] and rep["final"] is True


def test_a_request_for_the_next_start_that_cannot_be_written_takes_the_old_one_off(tmp_path, monkeypatch):
    """World where it fails: the first request (which asks for EVERYTHING) stays on disk, and every start erases
    all the owner did since the last one."""
    from ghost_agent.utils import json_store
    home, real = _home(tmp_path), json_store.write_json_atomic

    def full_disk(path, data, *a, **k):
        if Path(path).name == EA.REQUEST_NAME and "retry" in data:
            raise OSError("no space left on device")
        return real(path, data, *a, **k)
    _stick(monkeypatch, {"ladder.jsonl"})
    EA.request(home, False, for_good=True)
    monkeypatch.setattr(json_store, "write_json_atomic", full_disk)
    rep = EA.run_if_requested(home)
    assert rep["failed"] == ["system/eval/ladder.jsonl"]
    assert not (home / "system" / EA.REQUEST_NAME).exists()
    assert json.loads((home / "system" / EA.REPORT_NAME).read_text())["failed"] == ["system/eval/ladder.jsonl"]
    (home / "system/sessions").mkdir()
    (home / "system/sessions/new.json").write_text("said after the erase")
    assert EA.run_if_requested(home) is None and (home / "system/sessions/new.json").exists()


# ── F2-M3: a conversation summary is a record of a whole conversation ────

STAMP = {"timestamp": "2026-11-01T10:00:00Z"}
TRIP = M.ARCHIVE_PREFIX + "\nThe user planned Elena's birthday in Volos; they will take the ferry on Friday."


def _summaries(w, *texts, kind="episode"):
    w.vm.collection.add(ids=[f"s{n}" for n in range(len(texts))], documents=list(texts),
                        metadatas=[dict(STAMP, type=kind, archive="conversation") for _ in texts])


@pytest.mark.parametrize("kind", M.ARCHIVE_ROW_TYPES)
def test_a_word_in_a_summary_does_not_remove_the_summary(w, kind):
    """World where it fails: "forget ferry" deletes the summary of a whole conversation that mentions the ferry
    in passing (and so does a forget of any thing or place): the episode rule was not applied to these rows."""
    import re
    _summaries(w, TRIP, M.ARCHIVE_PREFIX + "\nThe user asked about the tide tables.", kind=kind)
    w.vm.add("The ferry to Skiathos leaves at nine", dict(STAMP, type="auto"))
    out = _forget(w, "ferry")
    left = _rows(w.vm)
    assert TRIP in left and "The ferry to Skiathos leaves at nine" not in left
    assert "1 conversation summary mentions 'ferry' — kept" in out
    kept = out.split("Also found and KEPT", 1)[1]
    assert "1. conversation summary" in kept and "Elena's birthday" in kept and "tide tables" not in kept
    # …and the owner can still have it removed, by its number
    token = re.search(r"confirm='([^']+)'", kept).group(1)
    done = _forget(w, "ferry", confirm=token, items="1")
    assert TRIP not in _rows(w.vm) and "Forgot conversation summary" in done
    assert len(_rows(w.vm)) == 1


def test_a_summary_far_from_the_word_is_kept_by_the_same_rule(w):
    """World where it fails: a summary of an outside conversation is no protected type; beyond the nearest 20 rows
    the full scan takes it for a fact that names the word and deletes it."""
    _summaries(w, TRIP, kind="episode_outside")
    for n in range(30):
        w.vm.add(f"Ferry {n}", dict(STAMP, type="auto"))
    assert TRIP not in w.vm.collection.query(query_texts=["ferry"], n_results=20)["documents"][0]
    out = _forget(w, "ferry")
    assert set(_rows(w.vm)) == {TRIP} and "1 conversation summary mentions 'ferry' — kept" in out


def test_a_person_who_is_not_family_keeps_the_summaries_too(w):
    _summaries(w, TRIP)
    w.gm.add_triplets([{"subject": "user", "predicate": "WORKS_WITH", "object": "elena"}], raw=True)
    out = _forget(w, "Elena")
    assert TRIP in _rows(w.vm) and "conversation summary mentions 'elena' — kept" in out


def test_a_family_member_asked_about_by_one_attribute_keeps_the_summaries(w):
    """The episode leg's condition, whole: family AND no attribute ("forget Elena's birthday" is one fact)."""
    _summaries(w, TRIP)
    w.gm.add_triplets([{"subject": "user", "predicate": "HAS_SISTER", "object": "elena"}], raw=True)
    _forget(w, "Elena's birthday")
    assert TRIP in _rows(w.vm)


def test_every_fact_that_names_a_common_word_still_goes_and_each_is_listed(w):
    """The coordinator's decision for F2-M3 (2): the full scan stays without a threshold: every fact that names
    the entity is removed, and the reply names each one. World where it fails: a "too many" bar is added and the
    facts beyond it stay after a reply that reads as done (finding V1 again)."""
    facts = [f"Python note {n}: the {thing} script uses python" for n, thing in enumerate(
        "backup report invoice parser crawler mailer resize rename upload export import merge".split() * 4)]
    for t in facts:
        w.vm.add(t, dict(STAMP, type="auto"))
    out = _forget(w, "python")
    assert len(facts) == 48 and not _rows(w.vm)
    assert out.count("✅ Forgot fact") == 48


# ── F2-m7: the sweep over an ALIAS of the target ─────────────────────────

def _alias(w):
    w.gm.add_triplets([{"subject": "mortimer", "predicate": "ALSO_KNOWN_AS", "object": "the colonel"}], raw=True)
    assert w.gm.get_connected_entities("mortimer") == ["the colonel"]


def test_the_alias_sweep_reads_the_whole_store_too(w, monkeypatch):
    """World where it fails: the sweep for another name of the target tests the nearest 20 rows only."""
    monkeypatch.setattr(M, "_FORGET_SCAN_PAGE", 16)
    _alias(w)
    named = [f"The colonel {verb} the {thing}" for verb in ("painted", "sold", "found", "lost", "fixed")
             for thing in ("boat", "ladder", "kettle", "radio", "tent", "bicycle", "lamp", "chair")]
    other = [f"The {thing} in the shed is {colour}" for thing in ("boat", "ladder", "kettle")
             for colour in ("red", "green", "blue", "grey")]
    for t in named + other:
        w.vm.add(t, dict(STAMP, type="auto"))
    _forget(w, "Mortimer")
    assert len(named) == 40 and set(_rows(w.vm)) == set(other)


@pytest.mark.parametrize("kind", M.ARCHIVE_ROW_TYPES)
def test_the_alias_sweep_takes_no_summary_and_no_copy_of_a_profile_field(w, kind):
    """World where it fails: on a name the owner did NOT say, the sweep deletes the summary of a whole
    conversation, or the search copy of a profile field (the field stays, and its next sync writes it back)."""
    _alias(w)
    talk = M.ARCHIVE_PREFIX + "\nThe user told a story about the colonel and the harbour."
    _summaries(w, talk, kind=kind)                                   # `episode_outside` is no protected type
    w.pm.update("interests", "favourite_film", "A film about the colonel and his dog")
    mirror = next(t for t in M.profile_mirror_fields(w.pm) if "favourite" in t.lower())
    w.vm.add(mirror, dict(STAMP, type="identity"))
    w.vm.add("The colonel keeps bees", dict(STAMP, type="auto"))
    _forget(w, "Mortimer")
    left = _rows(w.vm)
    assert talk in left and "The colonel keeps bees" not in left
    assert (w.pm.load().get("interests") or {}).get("favourite_film")     # it only mentions the alias: kept
    assert mirror in left


def test_the_full_scan_leaves_the_copy_of_a_profile_field_to_the_field(w):
    """World where it fails: beyond the nearest 20 rows the scan lists the search copy of a profile field as a
    fact of its own: it is deleted while the field stays, and the next sync of the field writes it back."""
    w.pm.update("interests", "reading_list", "A history of Volos and its harbour")
    mirror = next(t for t in M.profile_mirror_fields(w.pm) if "reading" in t.lower())
    for n in range(30):                                              # nearer to the bare word than the copy is
        w.vm.add(f"Volos {n}", dict(STAMP, type="auto"))
    w.vm.add(mirror, dict(STAMP, type="identity"))
    near = w.vm.collection.query(query_texts=["volos"], n_results=20)["documents"][0]
    assert mirror not in near
    out = _forget(w, "Volos")
    assert mirror in _rows(w.vm), out
    assert (w.pm.load().get("interests") or {}).get("reading_list")   # the field only mentions it: kept, and listed
    assert len(_rows(w.vm)) == 1


# ── F2-m4: "too many" is counted per store ───────────────────────────────

def _graded(tmp_path, n, word="python"):
    return _xp(tmp_path, [(f"t{k}", f"write a {word} script for task {k}", "Done.", "") for k in range(n)]
               + [("other", "how deep is the harbour", "Nine metres.", "")])


def test_many_graded_turns_on_a_word_are_shown_and_kept(w, tmp_path):
    """World where it fails: the diary holds no message with the word, so nothing asks, and "forget python" takes
    40 of 41 graded turns out of the experience index for good."""
    w.xp = _graded(tmp_path, 40)
    out = _forget(w, "python")
    assert len(w.xp._rows()) == 41 and w.xp.excluded() == []
    line = next(ln for ln in out.splitlines() if ln.startswith("ℹ️ Graded past turns"))
    assert "40 name 'python' — kept: more than 5 name it." in line and "items='said'" in line
    out = _forget(w, "python", items="said")                         # the owner did mean what was said
    assert [r["tid"] for r in w.xp._rows()] == ["other"] and len(w.xp.excluded()) == 40
    assert "✅ Graded past turns: removed 40" in out


def test_five_graded_turns_go_at_once(w, tmp_path):
    w.xp = _graded(tmp_path, 5)
    out = _forget(w, "python")
    assert [r["tid"] for r in w.xp._rows()] == ["other"] and "ℹ️ Graded past turns" not in out


def _old_diary(w, n, word="python"):
    for k in range(n):
        assert w.sm.narrative._persist(f"Entry {k}. I helped with a {word} script today.", used_llm=True, source_count=1)


def test_many_old_diary_entries_on_a_word_are_shown_and_kept(w):
    """World where it fails: the old diary has no count of its own, and one common word removes every entry."""
    _old_diary(w, 8)
    n = w.sm.narrative
    out = _forget(w, "python")
    assert n.count(lambda t: "python" in t) == 8 and "python" in n.latest()
    line = next(ln for ln in out.splitlines() if ln.startswith("ℹ️ Old diary entries"))
    assert "8 name 'python' — kept: more than 5 name it." in line and "items='said'" in line
    out = _forget(w, "python", items="said")
    assert n.count(lambda t: "python" in t) == 0 and "✅ Old diary entries: removed" in out


def test_one_store_over_the_bar_does_not_hold_back_another(w, tmp_path):
    """Per store: forty graded turns do not keep the two old diary entries, and the other way round."""
    w.xp = _graded(tmp_path, 40)
    _old_diary(w, 2)
    out = _forget(w, "python")
    assert w.sm.narrative.count(lambda t: "python" in t) == 0 and len(w.xp._rows()) == 41
    assert "✅ Old diary entries: removed" in out and "ℹ️ Graded past turns: 40" in out


def test_a_diary_over_the_bar_keeps_the_other_stores_and_each_says_so(w, tmp_path):
    """World where it fails: the diary asks first, the graded turns and the old diary are kept with it, and
    their own "kept" lines are missing: the owner is told of the diary only."""
    from ghost_agent.tools import forget_said as FS
    w.xp = _graded(tmp_path, 2)
    _old_diary(w, 1)
    out = asyncio.run(FS.forget_said(_Asks(), "python", self_model=SimpleNamespace(narrative=w.sm.narrative),
                                     experience_memory=w.xp))
    assert len(w.xp._rows()) == 3 and w.sm.narrative.count(lambda t: "python" in t) == 1
    assert any(ln.startswith("ℹ️ Graded past turns: 2 name 'python' — kept: the owner named a kind") for ln in out)
    assert any(ln.startswith("ℹ️ Old diary entries: 1 name 'python' — kept: the owner named a kind") for ln in out)


class _Asks:
    """A matcher whose own rule already asks (as for a target that is a kind of thing)."""
    why_ask, words, name, facts, times = "the owner named a kind", ["python"], "python", [], []
    unsearched = False              # §5BH

    def __bool__(self):
        return True

    def names_as_written(self, text):          # §5BH: two stores ask this one
        return self.names(text)

    def names(self, text):
        return "python" in str(text or "").lower()

    def retells(self, text, about=""):         # §5BI: with the question a reply answers
        return False

    def says(self, text):
        return self.names(text)

    def same_turn(self, stamp):
        return False

    def partly(self, text):
        return False


# ── F2-m5 / F2-m7: the HTTP routes ───────────────────────────────────────

@pytest.mark.parametrize("route,body", [(R.memory_delete, {"match": "moved to volos"}),
                                        (R.memory_correct, {"match": "moved to volos", "replacement": "x y z"})])
def test_a_store_error_while_looking_the_row_up_is_answered_not_raised(w, route, body, monkeypatch):
    """World where it fails: the route looks the row up itself now, and what the store raises there leaves the
    route as an unhandled error (a 500 with no text) where the call used to answer 409 with the reason."""
    w.vm.add(FACT, {"type": "auto", "timestamp": "2026-10-01T10:00:00Z"})

    def torn(*a, **k):
        raise RuntimeError("index not readable")
    monkeypatch.setattr(w.vm.collection, "get", torn)
    status, out = _call(route, w, body)
    assert status == 409 and out["ok"] is False
    assert "store error" in out["error"] and "index not readable" in out["error"] and "nothing was changed" in out["error"]


@pytest.mark.parametrize("route,body", [(R.memory_delete, {"match": "User city is Volos"}),
                                        (R.memory_correct, {"match": "User city is Volos",
                                                            "replacement": "User city is Larissa"})])
def test_a_profile_that_cannot_be_read_refuses_a_change_to_an_identity_row(w, route, body):
    """World where it fails: with the profile unreadable no field is known, the row counts as no field's copy and
    is changed: the profile comes back and writes the old statement over it."""
    _owner_field(w)
    w.pm._degraded = True
    try:
        status, out = _call(route, w, body)
    finally:
        w.pm._degraded = False
    assert status == 409 and "the profile cannot be read" in out["error"]
    assert "User city is Volos" in _rows(w.vm)


# ── F2-m7: reset_all and a link among the per-document records ───────────

def test_reset_all_removes_a_link_among_the_document_records(tmp_path):
    """World where it fails: only regular files are removed, and a record that is a link (to a transcript kept
    elsewhere, or a dangling one) stays after "Wiped clean"."""
    every = _store_with_a_document(tmp_path / "every")
    folder = next(p for p in (tmp_path / "every").rglob("document_text") if p.is_dir())
    kept_elsewhere = tmp_path / "transcript.json"
    kept_elsewhere.write_text("{}")
    (folder / "linked.json").symlink_to(kept_elsewhere)
    (folder / "dangling.json").symlink_to(tmp_path / "nowhere.json")
    out = _as("req-1", lambda: M.tool_knowledge_base(action="reset_all", memory_system=every))
    assert str(out).startswith("Success: Wiped clean")
    assert [p.name for p in folder.iterdir()] == [] and kept_elsewhere.exists()
