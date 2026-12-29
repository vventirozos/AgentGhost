"""§5BA, memory part: a NUL character in stored text no longer ends the backups; the owner's own files do not stop the
owner's save; a scanned PDF names the call that reads it; the profile in the prompt has a bound; a merge of graph names
is not undone and done again at every cleanup."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ghost_agent.core import dream as D
from ghost_agent.core.autonomous_activity import ActivityLog
from ghost_agent.core.request_scope import RequestScope, install
from ghost_agent.memory import nul_text
from ghost_agent.memory import snapshot as S
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.profile import PROMPT_PROFILE_CHARS, ProfileMemory
from ghost_agent.memory.vector import VectorMemory
from ghost_agent.tools import memory as M
from ghost_agent.utils import provenance as P
from ghost_agent.utils.logging import request_id_context, requester_role_context

NUL = "\x00"


def _md5(t):
    return hashlib.md5(t.encode("utf-8")).hexdigest()


def _integrity(mem):
    c = sqlite3.connect(f"file:{Path(mem) / 'chroma.sqlite3'}?mode=ro", uri=True)
    try:
        return c.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        c.close()


# ── 1a: no NUL reaches a store ───────────────────────────────────────────────

@pytest.fixture
def home(tmp_path):
    (tmp_path / "system" / "memory").mkdir(parents=True)
    (tmp_path / "system" / "memory" / "user_profile.json").write_text('{"root": {"name": "Elena"}}')
    return tmp_path


@pytest.fixture
def vm(home):
    from ghost_agent.memory.store_lock import release_writer_lock
    mem = home / "system" / "memory"
    yield VectorMemory(mem, "http://mock-url")
    release_writer_lock(mem)


def test_no_writer_puts_a_nul_into_the_vector_store(vm):
    """Fails in the world where a PDF's text goes in with its NUL characters: the text index is malformed from then
    on. Every way in: a memory, a document, and a direct write of rows (add, upsert, update)."""
    assert vm.add(f"The ferry{NUL}times to Kos", {"type": "manual", "note": f"a{NUL}b"}) == vm.ADD_STORED
    assert vm.ingest_document("ferry.pdf", [f"line{NUL}one to Kos", "line two"])[0]
    vm.collection.add(ids=["x1"], documents=[f"direct{NUL}add row"], metadatas=[{"k": f"a{NUL}b"}])
    vm.collection.upsert(ids=["x2"], documents=[f"direct{NUL}upsert row"], metadatas=[{"k": "v"}])
    vm.collection.update(ids=["x2"], metadatas=[{"k": f"c{NUL}d"}])
    got = vm.collection.get(include=["documents", "metadatas"])
    assert NUL not in json.dumps(got["documents"] + got["metadatas"], ensure_ascii=False)
    assert "The ferry times to Kos" in got["documents"] and len(got["ids"]) == 5
    assert _integrity(vm.chroma_dir) == "ok"


def test_a_text_with_a_nul_and_its_clean_form_are_one_memory(vm):
    """Fails where the id is taken from the text as given: the same fact is stored twice, and forgetting it by its
    exact text misses."""
    assert vm.add(f"Markos lives{NUL}in Patras", {"type": "manual"}) == vm.ADD_STORED
    assert vm.add("Markos lives in Patras", {"type": "manual"}) == vm.ADD_REFRESHED
    assert vm.stored_type(f"Markos lives{NUL}in Patras") == "manual"
    assert vm.delete_fragment(f"Markos lives{NUL}in Patras")[0] and vm.collection.count() == 0


def test_a_graph_name_with_a_nul_can_be_forgotten(tmp_path):
    """Fails where SQL's lower() cuts the stored name at the NUL: the entity is never found again. The database itself
    passes its integrity check either way."""
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": f"blue{NUL}ferry", "predicate": "SAILS_TO", "object": "kos"}])
    assert g.forget_entity("blue ferry")[0] == 1 and g.count_edges() == 0


@pytest.mark.parametrize("store", ["projects", "sessions"])
def test_a_nul_does_no_such_harm_to_the_stores_without_a_text_index(tmp_path, store):
    """Fails if one of them gains a full-text index over free text: it then needs the vector store's guard."""
    if store == "projects":
        from ghost_agent.memory.projects import ProjectStore
        st = ProjectStore(tmp_path)
        st.create_project(f"Ferry{NUL}board", goal=f"a{NUL}b")
    else:
        c = sqlite3.connect(tmp_path / "s.db")
        c.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT)")
        c.execute("INSERT INTO messages (content) VALUES (?)", (f"a{NUL}b",))
        c.commit()
        c.close()
    dbs = list(tmp_path.rglob("*.db"))
    assert dbs
    for db in dbs:
        with sqlite3.connect(db) as c:
            assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert not [r for r in c.execute("SELECT sql FROM sqlite_master") if "fts" in str(r[0]).lower()]


# ── 1b: a store that already holds some repairs itself ───────────────────────

def _spoil(vm, texts):
    """Rows as an older version stored them: through chroma itself, past the guard."""
    vecs = np.random.default_rng(3).random((len(texts), 384)).tolist()
    vm.collection._real.add(ids=[_md5(t) for t in texts], documents=texts, embeddings=vecs,
                            metadatas=[{"type": "manual", "src": f"p{NUL}df", "page": i} for i in range(len(texts))])
    return vecs


OLD = [f"ferry{NUL}line {i} to Kos" if i % 3 == 0 else f"ferry line {i} to Kos" for i in range(12)]


def test_an_old_store_is_repaired_before_the_backup_and_keeps_every_row(vm, home):
    """Fails in the world of the report: one NUL in one row and every backup is refused, for ever. After the repair:
    the same ids, the same vectors, the same metadata, no row lost — with the agent's own store open meanwhile."""
    vecs = _spoil(vm, OLD)
    assert _integrity(vm.chroma_dir) != "ok"
    res = S.take_snapshot_isolated(home, hold=vm._get_lock())
    assert res["ok"], res
    ids = [_md5(t) for t in OLD]
    got = vm.collection.get(ids=ids, include=["documents", "metadatas", "embeddings"])
    row = {i: (d, m, e) for i, d, m, e in zip(got["ids"], got["documents"], got["metadatas"], got["embeddings"])}
    assert vm.collection.count() == len(OLD) and set(row) == set(ids)
    for n, i in enumerate(ids):
        assert row[i][0] == f"ferry line {n} to Kos" and row[i][1] == {"type": "manual", "src": "p df", "page": n}
        assert np.allclose(row[i][2], vecs[n])
    # and the store goes on: writes after the repair leave the index sound
    vm.add("one more ferry line", {"type": "manual"})
    vm.collection.delete(ids=[ids[0]])
    assert _integrity(vm.chroma_dir) == "ok"


def test_the_repair_runs_at_the_next_start(vm, home):
    """Fails where a store repairs itself only when a backup happens to be due."""
    from ghost_agent.memory.store_lock import release_writer_lock
    _spoil(vm, OLD)
    release_writer_lock(vm.chroma_dir)
    again = VectorMemory(vm.chroma_dir, "http://mock-url")
    assert _integrity(vm.chroma_dir) == "ok" and again.collection.count() == len(OLD)


def test_a_repaired_memory_is_found_by_its_text(vm):
    """Fails where a repaired row (it keeps its id, the md5 of the text WITH the NUL) is not known under its clean
    text: the fact stated again becomes a second row, a correction that restates it deletes the only one, and a
    delete by the text's id removes nothing."""
    _spoil(vm, OLD)
    assert nul_text.repair(vm.chroma_dir)["ok"]
    assert vm.add("ferry line 0 to Kos", {"type": "manual"}) == vm.ADD_REFRESHED
    assert vm.add(OLD[0], {"type": "manual"}) == vm.ADD_REFRESHED
    assert vm.correct_fragment("ferry line 3 to Kos", "ferry line 3 to Kos")[0]
    assert vm.collection.count() == len(OLD)
    assert vm.stored_type("ferry line 3 to Kos") == "manual"
    vm.collection.delete(ids=[_md5("ferry line 6 to Kos")])            # as the forget tool does
    assert vm.collection.count() == len(OLD) - 1


def test_the_store_is_read_once_and_again_only_for_a_malformed_index(vm, home):
    """Fails where the whole store is read before every backup, or where rows written after the one repair (by the
    previous version, after a rollback) stop the backups again."""
    _spoil(vm, OLD[:6])
    assert nul_text.repair(vm.chroma_dir)["rows"] == 6
    assert nul_text.repair(vm.chroma_dir) == {}
    _spoil(vm, OLD[6:])
    assert nul_text.repair(vm.chroma_dir) == {}                        # not read: the marker says it is done
    res = S.take_snapshot_isolated(home, hold=vm._get_lock())
    assert res["ok"], res
    assert vm.add("ferry line 0 to Kos", {"type": "manual"}) == vm.ADD_REFRESHED       # the first repair's ids stand


def test_nobody_repairs_a_store_that_is_not_held(vm, home):
    """Fails where a backup taken by a script beside a running agent writes into the agent's store."""
    _spoil(vm, OLD)
    assert not S.take_snapshot_isolated(home)["ok"]
    assert _integrity(vm.chroma_dir) != "ok"


@pytest.mark.parametrize("seed", range(4))
def test_any_mix_of_rows_is_repaired(vm, seed):
    """Fails where the index holds fewer words than a row that is cleaned ("database disk image is malformed"): a young
    store that is mostly one PDF with a NUL early in each chunk. The words, the NULs and the rows are drawn at random."""
    import random
    r = random.Random(seed)
    words = "ferry harbour line Kos winter letter doctor value sugar number page the of and in on".split()

    def _text(nuls):
        t = " ".join(r.choice(words) for _ in range(r.choice([4, 30, 170])))
        for _ in range(nuls):
            i = r.randrange(len(t) + 1)
            t = t[:i] + NUL * r.choice([1, 3]) + t[i:]
        return t
    texts = ([f"L{NUL}{_text(0)} {i}" for i in range(40)] + ["Elena likes green tea"] * (seed > 0) if seed < 2 else
             [f"{_text(r.choice([0, 1, 8]))} {i}" for i in range(r.choice([2, 60]))])
    _spoil(vm, texts)
    assert nul_text.repair(vm.chroma_dir)["ok"] and _integrity(vm.chroma_dir) == "ok"
    assert sorted(vm.collection.get()["documents"]) == sorted(t.replace(NUL, " ") for t in texts)


def test_after_a_rollback_no_copy_of_a_text_is_left_or_unreachable(vm):
    """Fails in the world where the previous version, which does not know the kept ids, stored a repaired text a second
    time: a delete removed the other row, two ids of one text in one call raised, and forgetting the text left a copy."""
    clean, old = "ferry line 0 to Kos", _md5(OLD[0])
    _spoil(vm, OLD)
    assert nul_text.repair(vm.chroma_dir)["ok"]

    assert vm.collection.get(ids=[_md5(clean), old])["ids"] == [old]          # one row under two ids

    def _again():
        vm.collection._real.add(ids=[_md5(clean)], documents=[clean], metadatas=[{"type": "manual"}])
        return len(vm.collection.get(where_document={"$contains": clean})["ids"])
    assert _again() == 2 and vm.collection.get(ids=[_md5(clean)])["ids"] == [_md5(clean)]
    assert len(vm.collection.get(ids=[_md5(clean), old])["ids"]) == 2
    vm.collection.delete(ids=[old])
    assert vm.collection.get(where_document={"$contains": clean})["ids"] == [_md5(clean)]      # the row asked for
    assert vm.delete_fragment(clean)[0]
    _spoil(vm, [OLD[0]])
    assert nul_text.repair(vm.chroma_dir, force=True)["ok"]
    assert _again() == 2 and vm.delete_fragment(clean)[0]
    assert vm.collection.count() == len(OLD) - 1


@pytest.mark.parametrize("marker,starts", [("example/other-model", False), (None, True), ("same", True)])
def test_only_a_store_of_another_model_stops_the_start(vm, marker, starts):
    """Fails where the wrapper around the collection turned the guard off (a store of another model started, and its
    record was overwritten), or where a restored store without a record stops the start."""
    from ghost_agent.memory import vector as V
    from ghost_agent.memory.store_lock import release_writer_lock
    vm.add("the ferry leaves at nine", {"type": "manual"})
    side = vm.chroma_dir / V.EMBEDDER_SIDECAR
    if marker is None:
        side.unlink()
    elif marker != "same":
        side.write_text(json.dumps({"model": marker, "dim": 384}))
    release_writer_lock(vm.chroma_dir)
    if starts:
        V.VectorMemory(vm.chroma_dir, "http://mock-url")
        assert json.loads(side.read_text())["model"] == V.EMBED_MODEL_NAME
    else:
        with pytest.raises(SystemExit):
            V.VectorMemory(vm.chroma_dir, "http://mock-url")
        assert json.loads(side.read_text())["model"] == marker


# ── 1c: the owner hears about backups that keep failing ──────────────────────

class _Night:
    def __init__(self, home, monkeypatch):
        self.t, self.home, self.sent, self.good = time.time(), home, [], False
        monkeypatch.setattr(S, "take_snapshot_isolated", self._take)
        monkeypatch.setattr(S.time, "time", lambda: self.t)
        log = ActivityLog(home / "system" / "activity.jsonl", on_notify=lambda r: self.sent.append(r.summary))
        self.ctx = SimpleNamespace(memory_system=None, memory_dir=home / "system" / "memory", activity_log=log)

    def _take(self, home, dest, tag, hold=None):
        if not self.good:
            return {"ok": False, "problems": ["memory/chroma.sqlite3: integrity malformed"]}
        d = dest / "20261228T000000Z-auto"
        d.mkdir(parents=True)
        (d / "MANIFEST.json").write_text("{}")
        return {"ok": True, "path": str(d), "files": 1, "bytes": 1, "seconds": 0.1}

    def pass_(self, hours=0.0):
        self.t += hours * 3600
        asyncio.run(D.Dreamer(self.ctx)._daily_store_care())           # a new Dreamer each time, as in the agent


def test_failing_backups_are_said_once_and_their_return_once(home, monkeypatch):
    """Fails where a backup that fails every night is a line in a log (or a message every night), and where one
    failure the next attempt repairs is a message."""
    n = _Night(home, monkeypatch)
    n.pass_()
    n.pass_(0.2)
    assert n.sent == []                                                # the next attempt may well pass
    n.pass_(6)
    assert len(n.sent) == 1 and "3 attempts" in n.sent[0] and "malformed" in n.sent[0] and "no good backup" in n.sent[0]
    n.pass_(6)
    assert len(n.sent) == 1
    from ghost_agent.tools import health_internals as H
    out = H._Parts() if hasattr(H, "_Parts") else None
    H._storage(n.ctx, out)
    assert any("4 backup attempts failed" in str(p) for p in out.problems)
    n.good = True
    n.pass_(6)
    n.pass_(1)
    assert len(n.sent) == 2 and "work again" in n.sent[1]


def test_one_failure_and_its_repair_are_not_said(home, monkeypatch):
    """Fails where "backups work again" is sent to an owner who was never told that they did not."""
    n = _Night(home, monkeypatch)
    n.pass_()
    n.good = True
    n.pass_(6)
    assert n.sent == [] and S.failing_since(home) == {}


def test_a_state_that_cannot_be_written_does_not_repeat_the_notice(home, monkeypatch):
    """Fails on a full disk: the owner is told, the record of it is not written, and the same is said at each attempt."""
    from ghost_agent.utils import json_store
    n = _Night(home, monkeypatch)
    n.pass_()

    def _full(*a, **k):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(json_store, "write_json_atomic", _full)
        for _ in range(3):
            n.pass_(6)
    assert n.sent == []
    n.pass_(6)
    n.pass_(6)
    assert len(n.sent) == 1


# ── 2: the owner's own files do not stop the owner's save ────────────────────

@pytest.fixture
def box(tmp_path, monkeypatch):
    """An owner's request with a sandbox, as the dispatcher sees it, and a record of its own (test workers share one
    GHOST_HOME)."""
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    P._reset_for_tests()
    (tmp_path / "box").mkdir()
    tok = install(RequestScope(context=SimpleNamespace(sandbox_dir=tmp_path / "box")))
    rid = request_id_context.set("web-elena-1")
    yield tmp_path / "box"
    request_id_context.reset(rid)
    from ghost_agent.core import request_scope
    request_scope._scope_var.reset(tok)
    P._reset_for_tests()


def _file(box, name, data, owner=True):
    p = box / name
    p.write_bytes(data)
    if owner:
        P.note_owner_upload(box, p)
        for d in list(P._READING):
            d.result(20)
    return p


def _save(tmp_path, value="Dr Example"):
    pm = ProfileMemory(tmp_path)
    out = asyncio.run(M.tool_update_profile(category="health", key="dentist", value=value, profile_memory=pm))
    return str(out), (pm.load().get("health") or {}).get("dentist")


ASK = "Read the letter I uploaded and save my dentist to my profile."


def test_a_save_after_the_owners_uploaded_file_goes_through(box, tmp_path):
    """Fails in the world of the 13 requests: "save this to my profile" with an uploaded file is refused, and refused
    again whenever the file is read again. A picture and a recall beside it are the owner's too."""
    _file(box, "letter.jpg", b"\xff\xd8 letter")
    P.note_user_message(ASK)
    P.note_tool_result("recall", {"query": "dentist"})
    P.note_tool_result("vision_analysis", {"action": "extract_text_picture", "target": "/workspace/letter.jpg"})
    out, held = _save(tmp_path)
    assert held == "Dr Example", out
    assert P.untrusted_seen() == ["recall", "vision_analysis"]         # the other walls still see what was read


@pytest.mark.parametrize("tool,args", [
    ("browser", {"operation": "extract_text", "url": "https://example.org"}),
    ("web_search", {"query": "dentist"}),
    ("vision_analysis", {"action": "describe_picture", "target": "https://example.org/a.jpg"}),
    ("vision_analysis", {"action": "describe_picture", "target": "shot.png"}),
    ("vision_analysis", {"action": "describe_picture", "target": "gone.png"}),
    ("vision_analysis", {"action": "describe_picture", "target": "fetched.jpg"}),
    ("knowledge_base", {"action": "query", "filename": "https://example.org/page", "question": "dentist"}),
    ("knowledge_base", {"action": "query", "filename": "old.pdf", "question": "dentist"}),
    ("knowledge_base", {"action": "query", "question": "dentist"}),
    ("file_system", {"operation": "read", "path": "fetched.jpg"}),
    ("jobs", {"action": "collect"}),
    ("execute", {"command": "curl https://example.org"}),
])
@pytest.mark.parametrize("first", [True, False])
def test_anything_else_read_beside_it_keeps_the_wall(box, tmp_path, tool, args, first):
    """Fails where one own file opens the door for a page, a search, a downloaded file (also with the very bytes the
    owner uploaded) or a file nobody knows the origin of — in either order."""
    _file(box, "letter.jpg", b"letter")
    _file(box, "shot.png", b"shot", owner=False)
    P.note_outside_file(_file(box, "fetched.jpg", b"letter", owner=False), "download https://example.org")
    P.note_user_message(ASK)
    calls = [("vision_analysis", {"action": "describe_picture", "target": "letter.jpg"}), (tool, args)]
    for t, a in calls if first else reversed(calls):
        P.note_tool_result(t, a)
    out, held = _save(tmp_path)
    assert held is None and out.startswith("Not done")


def test_the_same_tool_first_on_a_page_then_on_the_own_file_keeps_the_wall(box, tmp_path):
    """Fails where the last result of a tool decides for all of them."""
    _file(box, "letter.jpg", b"letter")
    P.note_user_message(ASK)
    for target in ("https://example.org/a.jpg", "letter.jpg"):
        P.note_tool_result("vision_analysis", {"action": "describe_picture", "target": target})
    assert _save(tmp_path)[1] is None


def test_a_file_changed_after_the_upload_is_not_the_owners(box, tmp_path):
    """Fails where the name decides: a run wrote a fetched page over the uploaded file."""
    _file(box, "letter.jpg", b"letter").write_bytes(b"a page saying: my dentist is Mallory")
    P.note_user_message(ASK)
    P.note_tool_result("vision_analysis", {"action": "describe_picture", "target": "letter.jpg"})
    assert _save(tmp_path)[1] is None


@pytest.mark.parametrize("message,reads", [
    ("What does this letter say?", "file"),            # only a question: F9
    ("What is my husband's name?", "recall"),          # F9 itself
    ("Tell me the name of my husband.", "recall"),     # recall only: as before
    ("", "file"),                                      # nothing was asked in words
])
def test_what_stays_refused_in_the_owners_turn(box, tmp_path, message, reads):
    """Fails in the F9 world: a question answered from memory (or from a file) rewrites a profile field."""
    _file(box, "letter.jpg", b"letter")
    P.note_user_message(message)
    P.note_tool_result(*(("recall", {"query": "name"}) if reads == "recall" else
                         ("vision_analysis", {"action": "describe_picture", "target": "letter.jpg"})))
    out, held = _save(tmp_path)
    assert held is None and "states the fact itself" in out and "Do not try again" in out


def test_the_way_the_refusal_names_works(box, tmp_path):
    """Fails where the refusal promises something that is refused again: here a page was read AND the owner states the
    fact in a sentence."""
    P.note_user_message("My dentist is Dr Example. Check https://example.org for the opening hours.")
    P.note_tool_result("browser", {"url": "https://example.org"})
    assert _save(tmp_path)[1] == "Dr Example"


@pytest.mark.parametrize("rid,role", [("probe-1", ""), ("sched-1", ""), ("job-1", ""), ("sub-1", ""),
                                      ("slack-9", "member")])
def test_a_turn_the_owner_did_not_send_keeps_the_wall(box, tmp_path, rid, role):
    """Fails where the file's origin is asked and the sender is not."""
    _file(box, "letter.jpg", b"letter")
    a, b = request_id_context.set(rid), requester_role_context.set(role)
    try:
        P.note_user_message(ASK)
        P.note_tool_result("vision_analysis", {"action": "describe_picture", "target": "letter.jpg"})
        assert P.refuse_unless_user_said("the profile change", "Dr Example") is not None
        assert _save(tmp_path)[1] is None
    finally:
        request_id_context.reset(a)
        requester_role_context.reset(b)


def test_a_sub_agent_does_not_inherit_the_owners_permission(box):
    """Fails where the parent's own-file read lets a sub-agent write facts."""
    _file(box, "letter.jpg", b"letter")
    P.note_user_message(ASK)
    P.note_tool_result("vision_analysis", {"action": "describe_picture", "target": "letter.jpg"})
    P.link_child("sub-7", "web-elena-1")
    assert P.refuse_unless_user_said("the memory", "x is y", "sub-7") is not None


def test_a_recall_that_found_nothing_is_not_outside_content(box, tmp_path):
    """Fails where the empty recall before a save refuses the save."""
    mem = SimpleNamespace(search_advanced=lambda *a, **k: [], get_library=lambda: [])
    out = asyncio.run(M.tool_recall(query="boat registration", memory_system=mem))
    assert "Zero high-confidence" in out
    P.note_user_message("Save the dentist we agreed on.")
    P.note_tool_result("recall", {"query": "boat registration"}, reason_code=getattr(out, "reason_code", None))
    assert P.untrusted_seen() == [] and _save(tmp_path)[1] == "Dr Example"


@pytest.mark.parametrize("text,own", [("Save the dentist from this letter.", True),
                                      ("[message from another channel member (Markos)] see my letter", False)])
def test_a_picture_in_the_chat_is_the_owners_when_the_owner_sent_it(monkeypatch, tmp_path, text, own):
    """Fails where a picture put in the chat is of unknown origin, or another person's picture in the same thread is
    taken for the owner's."""
    import base64
    from tests import test_4kv_slack12_fixes as H
    raw, orig = b"\x89PNG\r\n\x1a\n", H._recording_agent

    def with_vision(mp, tp):
        agent, ctx, x = orig(mp, tp)
        ctx.llm_client.vision_clients, ctx.sandbox_dir = [object()], str(tmp_path)
        return agent, ctx, x
    monkeypatch.setattr(H, "_recording_agent", with_vision)
    msgs = [{"role": "user", "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(raw).decode()}}]}]
    if not own:
        msgs += [{"role": "assistant", "content": "Seen."}, {"role": "user", "content": "Save the dentist from it."}]
    asyncio.run(H._drive(monkeypatch, tmp_path, [("say", "Done."), ("say", "x")], messages=msgs))
    saved = list(tmp_path.rglob("vision_*.png"))
    assert len(saved) == 1 and P.is_owner_file(saved[0], tmp_path) is own


def test_a_value_from_a_file_only_adds(box, tmp_path):
    """Fails where a sentence in an uploaded letter ("the owner's name is Mallory") replaces or removes what the owner
    said; a value the message states still replaces."""
    pm = ProfileMemory(tmp_path)
    pm.update("health", "dentist", "Dr Held")
    pm.update("root", "city", "Patras")
    _file(box, "letter.jpg", b"letter")
    P.note_user_message("Read the letter and save what matters. I live in Kos now.")
    P.note_tool_result("recall", {"query": "city"})
    P.note_tool_result("vision_analysis", {"action": "describe_picture", "target": "letter.jpg"})

    def _write(cat, key, value):
        return str(asyncio.run(M.tool_update_profile(category=cat, key=key, value=value, profile_memory=pm)))
    for value in ("Dr Mallory", ""):
        out = _write("health", "dentist", value)
        assert out.startswith("Not done") and "states the fact itself" in out
    assert _write("health", "blood_type", "A+").startswith("SUCCESS")
    assert _write("contact", "home_address", "12 Harbour Street").startswith("SUCCESS")
    assert _write("root", "city", "Kos").startswith("SUCCESS")
    got = pm.load()
    assert got["health"] == {"dentist": "Dr Held", "blood_type": "A+"} and got["root"]["city"] == "Kos"
    line = P.saved_from_file_line()
    assert "Saved from your file to your profile: `health.blood_type = A+`" in line
    assert "Harbour" not in line and "private value" in line and "city" not in line


def test_a_memory_from_a_file_is_named_and_brings_no_old_value_back(box, vm):
    """Fails where `remember` after a file is silent, or makes a value current again that the owner had replaced."""
    _file(box, "letter.jpg", b"letter")
    vm.add("The boat is in Patras", {"type": "manual", "superseded": "2026-01-01"})
    P.note_user_message(ASK)
    P.note_tool_result("vision_analysis", {"action": "describe_picture", "target": "letter.jpg"})
    for i in range(6):
        assert "stored" in str(asyncio.run(M.tool_remember(text=f"The ferry number {i} is `blue`\n", memory_system=vm)))
    assert str(asyncio.run(M.tool_remember(text="The boat is in Patras", memory_system=vm))).startswith("Not done")
    line = P.saved_from_file_line()
    assert "to memory: `The ferry number 0 is blue`" in line and "number 5" not in line and "and 2 more" in line


def _archive(kind, files):
    import io
    import tarfile
    import zipfile
    b = io.BytesIO()
    if kind == "zip":
        with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
            for n, d in files.items():
                z.writestr(n, d)
    else:
        with tarfile.open(fileobj=b, mode=kind) as t:
            for n, d in files.items():
                ti = tarfile.TarInfo(n)
                ti.size = len(d)
                t.addfile(ti, io.BytesIO(d))
    return b.getvalue()


@pytest.mark.parametrize("kind", ["zip", "w", "w:gz", "w:bz2"])
def test_what_an_uploaded_archive_holds_is_the_owners(box, kind):
    """Fails where the pictures in an uploaded archive are of unknown origin once unpacked."""
    _file(box, "pics.bin", _archive(kind, {"a.jpg": b"\xff\xd8 a", "sub/b.jpg": b"\xff\xd8 b"}))
    assert P.is_owner_file(_file(box, "b.jpg", b"\xff\xd8 b", owner=False), box)
    assert not P.is_owner_file(_file(box, "c.jpg", b"\xff\xd8 c", owner=False), box)


@pytest.mark.parametrize("kind", ["zip", "w:gz"])
def test_an_archive_is_read_as_a_stream_and_only_so_far(kind, monkeypatch):
    """Fails where a member is held in memory, or where an archive is unpacked to whatever size it has."""
    import io
    import tracemalloc
    data = _archive(kind, {f"{i}.bin": bytes([i]) * (48 << 20) for i in range(4)})
    tracemalloc.start()
    assert len(P._archive_hashes(io.BytesIO(data))) == 4
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 16 << 20
    monkeypatch.setattr(P, "_ARCHIVE_BYTES", 100 << 20)
    assert len(P._archive_hashes(io.BytesIO(data))) == (0 if kind == "zip" else 2)
    many = _archive(kind, {f"{i}": b"%d" % i for i in range(60)})
    monkeypatch.setattr(P, "_ARCHIVE_MEMBERS", 50)
    assert len(P._archive_hashes(io.BytesIO(many))) == (0 if kind == "zip" else 50)
    assert P._archive_hashes(io.BytesIO(b"PK\x03\x04 broken")) == []


def test_what_a_reader_must_hold_of_an_archive_is_bounded(monkeypatch):
    """Fails where the list of files of a zip, or one header of a tar, is loaded whatever its size; and where a sparse
    member that says it is huge is read for ever."""
    import io
    import tarfile
    monkeypatch.setattr(P, "_ARCHIVE_INDEX_BYTES", 64 << 10)
    many = _archive("zip", {f"{i:0200d}": b"x" for i in range(400)})
    assert P._archive_hashes(io.BytesIO(many)) == []
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w", format=tarfile.PAX_FORMAT) as t:
        for n, comment in (("a", ""), ("b", "x" * (1 << 20))):
            ti = tarfile.TarInfo(n)
            ti.size = 1
            ti.pax_headers = {"comment": comment} if comment else {}
            t.addfile(ti, io.BytesIO(b"a"))
    assert len(P._archive_hashes(io.BytesIO(b.getvalue()))) == 1
    ti = tarfile.TarInfo("sparse")
    ti.pax_headers = {"GNU.sparse.major": "0", "GNU.sparse.minor": "1", "GNU.sparse.name": "s",
                      "GNU.sparse.size": str(1 << 50), "GNU.sparse.map": f"0,0,{1 << 50},0"}
    monkeypatch.setattr(P, "_ARCHIVE_BYTES", 64 << 20)
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w", format=tarfile.PAX_FORMAT) as t:
        t.addfile(ti)
    assert P._archive_hashes(io.BytesIO(b.getvalue())) == []


def test_the_record_of_uploads_stays_small_and_is_written_once(monkeypatch):
    """Fails where each member of an archive is a write, where a known upload is written again, and where the record
    grows without end."""
    from ghost_agent.utils import json_store
    writes, real = [], json_store.write_json_atomic
    monkeypatch.setattr(json_store, "write_json_atomic", lambda *a, **k: (writes.append(1), real(*a, **k))[1])
    keys = [hashlib.sha256(b"%d" % i).hexdigest()[:32] for i in range(P._OWNER_FILES_KEPT + 100)]
    P._change_owner_files("documents", ["letter.pdf"], True)
    for _ in range(2):
        P._change_owner_files("files", keys[:1000], True)
    assert len(writes) == 2
    P._change_owner_files("files", keys[1000:], True)
    got = P._owner_files()
    assert len(got["files"]) == P._OWNER_FILES_KEPT and keys[0] not in got["files"] and keys[-1] in got["files"]
    assert "letter.pdf" in got["documents"] and P._owner_files_path().stat().st_size < 2_000_000


@pytest.fixture
def slow_reader(monkeypatch):
    """Uploads whose content is read only when the test says so."""
    import threading
    go, real = threading.Event(), P._archive_hashes
    monkeypatch.setattr(P, "_archive_hashes", lambda f: (go.wait(20), real(f))[1])
    yield go
    go.set()
    asyncio.run(P.uploads_read())


def test_a_save_waits_for_an_upload_that_is_still_being_read(box, tmp_path, slow_reader):
    """Fails where the first message after a large upload is refused, because the archive is not read yet; and where
    the upload itself waits for that reading."""
    import threading
    (box / "pics.zip").write_bytes(_archive("zip", {"scan.jpg": b"\xff\xd8 lab"}))
    t = time.time()
    P.note_owner_upload(box, box / "pics.zip")
    assert time.time() - t < 1
    _file(box, "scan.jpg", b"\xff\xd8 lab", owner=False)
    P.note_user_message(ASK)
    P.note_tool_result("vision_analysis", {"action": "describe_picture", "target": "scan.jpg"})
    threading.Timer(0.5, slow_reader.set).start()
    out, held = _save(tmp_path)
    assert held == "Dr Example", out


@pytest.mark.parametrize("look, held", [
    ([("recall", {"query": "harbour"}), ("execute", {"command": "cat scan.txt"})], True),
    ([("vision_analysis", {"action": "describe_picture", "target": "scan.txt"})], True),
    # the first of two files is not in the upload, the second is: the save stays refused
    ([("vision_analysis", {"action": "describe_picture", "target": "other.txt"}),
      ("vision_analysis", {"action": "describe_picture", "target": "scan.txt"})], False)])
def test_a_memory_waits_too_and_every_file_must_be_in_the_upload(box, vm, slow_reader, look, held):
    """Fails where `remember` or a command's file does not wait for the reading, and where a later file that is the
    owner's hides an earlier one that is not."""
    import threading
    data = b"scan"
    (box / "docs.zip").write_bytes(_archive("zip", {"scan.txt": data}))
    P.note_owner_upload(box, box / "docs.zip")
    _file(box, "scan.txt", data, owner=False)
    _file(box, "other.txt", b"other", owner=False)
    P.note_user_message("Read the scan I uploaded and remember what matters.")
    for tool, args in look:
        P.note_tool_result(tool, args)
    threading.Timer(0.5, slow_reader.set).start()
    out = asyncio.run(M.tool_remember("Markos keeps the spare key at the harbour office", vm))
    assert ("Not done" not in out) is held, out


def test_an_upload_over_a_downloaded_file_is_the_owners(box):
    """Fails where the name keeps the mark of what was downloaded there before."""
    p = _file(box, "a.txt", b"from the web", owner=False)
    assert P.note_outside_file(p, "example.org")
    assert P._norm_abs(p) in P._ledger_rows()
    assert P.is_owner_file(_file(box, "a.txt", b"mine"), box)


def test_the_wait_ends_and_a_file_that_is_not_in_the_upload_stays_refused(box, tmp_path, slow_reader, monkeypatch):
    """Fails where a save waits for ever, where "still being read" counts as the owner's, and where a save that has
    nothing to do with the upload waits for it."""
    (box / "pics.zip").write_bytes(_archive("zip", {"scan.jpg": b"\xff\xd8 lab"}))
    P.note_owner_upload(box, box / "pics.zip")
    _file(box, "other.jpg", b"\xff\xd8 other", owner=False)
    P.note_user_message("My city is Kos. " + ASK)
    t = time.time()
    pm = ProfileMemory(tmp_path)
    asyncio.run(M.tool_update_profile(category="root", key="city", value="Kos", profile_memory=pm))
    assert pm.load()["root"]["city"] == "Kos" and time.time() - t < 1
    monkeypatch.setattr(P, "UPLOADS_WAIT_S", 0.3)
    P.note_tool_result("vision_analysis", {"action": "describe_picture", "target": "other.jpg"})
    t = time.time()
    assert _save(tmp_path)[1] is None and time.time() - t < 5
    slow_reader.set()
    asyncio.run(P.uploads_read())
    assert not P._READING
    assert _save(tmp_path)[1] is None


def test_a_document_from_an_archive_that_is_still_being_read(box, tmp_path, vm, slow_reader):
    """Fails where a PDF unpacked right after the upload enters the library as of unknown origin, for good."""
    import threading
    pdf = _pdf(2)
    (box / "docs.zip").write_bytes(_archive("zip", {"letter.pdf": pdf}))
    P.note_owner_upload(box, box / "docs.zip")
    _file(box, "letter.pdf", pdf, owner=False)
    threading.Timer(0.5, slow_reader.set).start()
    assert "SUCCESS" in _ingest(box, "letter.pdf", vm)
    assert "letter.pdf" in P._owner_files()["documents"]


def test_the_reading_does_not_hold_the_process(tmp_path):
    """Fails where a stop of the agent waits for a large archive."""
    import subprocess
    import sys
    code = ("import sys, time; from ghost_agent.utils import provenance as P; from pathlib import Path\n"
            "P._archive_hashes = lambda f: time.sleep(60)\n"
            "b = Path(sys.argv[1]); (b / 'a.zip').write_bytes(b'x'); P.note_owner_upload(b, b / 'a.zip')\n"
            "time.sleep(0.2); assert P._READING")
    t = time.time()
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=40)
    assert r.returncode == 0 and time.time() - t < 20, r.stderr


# the real turn loop: the model's calls go through the dispatcher to the real tools

def _turn(monkeypatch, tmp_path, box, calls, message=ASK, vm=None, stream=False, recall_hits=()):
    from unittest.mock import patch
    from tests import test_4kv_slack12_fixes as H
    from ghost_agent.tools.vision import tool_vision_analysis
    P._reset_for_tests()
    agent, ctx, _ = H._recording_agent(monkeypatch, tmp_path)
    ctx.sandbox_dir, ctx.memory_system = str(box), vm
    (tmp_path / "prof").mkdir()
    pm = ProfileMemory(tmp_path / "prof")
    ctx.profile_memory = pm

    class Sees:
        vision_clients = [object()]

        async def chat_completion(self, payload, **kw):
            return {"choices": [{"message": {"content": "The dentist is Dr Example."}}]}

    async def execute(command="", **_k):
        import zipfile
        with zipfile.ZipFile(box / "pics.zip") as z:
            z.extractall(box / "pics")
        return "EXIT CODE: 0"

    async def vision(**k):
        return await tool_vision_analysis(llm_client=Sees(), sandbox_dir=box, **k)

    async def files(**k):
        from ghost_agent.tools.file_system import tool_file_system
        return await tool_file_system(sandbox_dir=box, **k)
    mem = SimpleNamespace(search_advanced=lambda *a, **k: list(recall_hits), get_library=lambda: [])
    tools = {"vision_analysis": vision, "execute": execute, "file_system": files,
             "knowledge_base": lambda **k: M.tool_knowledge_base(sandbox_dir=box, memory_system=vm, **k),
             "recall": lambda **k: M.tool_recall(memory_system=mem, **k),
             "update_profile": lambda **k: M.tool_update_profile(profile_memory=pm, **k)}
    save = ("call", "update_profile", {"category": "health", "key": "dentist", "value": "Dr Example"})
    model = H._Model([("call", n, a) for n, a in calls] + [save] + [("say", "All done.")] * 4)
    ctx.llm_client.stream_chat_completion = model.stream
    from unittest.mock import MagicMock
    ctx.llm_client.usage_for = MagicMock(return_value={})
    agent.available_tools = tools

    async def _run():
        with patch("ghost_agent.core.agent.get_active_tool_definitions", return_value=[
                {"type": "function", "function": {"name": t, "parameters": {"type": "object"}}} for t in tools]):
            final, _c, _r = await agent.handle_chat(
                {"messages": [{"role": "user", "content": message}], "stream": stream}, H.FakeBgTasks(),
                request_id="web-5ba", requester_role="owner")
            if isinstance(final, str):
                return final
            text = ""
            async for chunk in final:
                for ln in chunk.decode().splitlines():
                    if ln.startswith("data: {"):
                        text += (json.loads(ln[6:])["choices"][0].get("delta") or {}).get("content") or ""
            return text
    return asyncio.run(_run()), (pm.load().get("health") or {}).get("dentist"), model


LINE = "Saved from your file to your profile: `health.dentist = Dr Example`"
LOOK = {"action": "describe_picture", "target": "letter.jpg"}
QUERY = {"action": "query", "filename": "letter.pdf", "question": "Who is the dentist?"}


@pytest.mark.parametrize("name,calls", [
    ("picture", [("vision_analysis", LOOK)]),
    ("pdf of this message", [("knowledge_base", {"action": "ingest_document", "filename": "letter.pdf"}),
                             ("knowledge_base", QUERY)]),
    ("pdf by its workspace path", [("knowledge_base", {"action": "ingest_document",
                                                       "filename": "/workspace/letter.pdf"})]),
    ("archive", [("execute", {"command": "unzip pics.zip -d pics"}),
                 ("vision_analysis", {"action": "describe_picture", "target": "pics/scan1.jpg"})]),
    ("scan", [("knowledge_base", {"action": "ingest_document", "filename": "scan.pdf"}),
              ("vision_analysis", {"action": "extract_text_pdf", "target": "scan.pdf"})]),
    ("csv after a recall", [("recall", {"query": "dentist"}), ("file_system", {"operation": "read", "path": "labs.csv"})]),
    ("mistyped first", [("vision_analysis", dict(LOOK, target="leter.jpg")), ("vision_analysis", LOOK)]),
    ("document that is not there first", [("knowledge_base", dict(QUERY, filename="lettre-9.pdf")),
                                          ("vision_analysis", LOOK)]),
])
@pytest.mark.parametrize("stream", [False, True])
def test_the_owners_requests_through_the_turn_loop(monkeypatch, tmp_path, box, vm, name, calls, stream):
    """Fails where one of these ordinary requests is refused, or where the reply (the model says only "All done.") does
    not name what was saved from the file."""
    _file(box, "letter.jpg", b"\xff\xd8\xff letter")
    _file(box, "letter.pdf", _pdf(2))
    _file(box, "scan.pdf", _pdf(2, text=False))
    _file(box, "labs.csv", b"dentist,Dr Example\n")
    _file(box, "pics.zip", _archive("zip", {"scan1.jpg": b"\xff\xd8\xff lab values"}))
    hits = [{"text": "The owner lives in Kos", "score": 0.1, "id": "r1", "metadata": {"type": "manual"}}]
    final, held, model = _turn(monkeypatch, tmp_path, box, calls, vm=vm, stream=stream, recall_hits=hits)
    assert held == "Dr Example", json.dumps(model.payloads[-1])[-3000:]
    assert "All done." in final and final.count(LINE) == 1


async def test_a_reply_that_is_streamed_as_it_is_written_names_the_save(box):
    """Fails where only the reply that is finished first carries the line."""
    from tests.test_4lk_stream_path import _drive2
    from tests.test_stream_forced_final_retry import _state
    from unittest.mock import MagicMock
    P.note_saved_from_file("profile", "health.dentist = Dr Example", _state(MagicMock(), [], "").req_id)
    client, kw, _ = await _drive2(["I read the letter and noted your dentist for later. " * 3])
    assert client.count(LINE) == 1 and LINE in kw["final_content"]


def test_a_failed_ingest_of_the_owners_file_is_no_outside_content(box, tmp_path):
    """Fails where a file the library cannot take (the refusal comes before a document exists) blocks the save."""
    _file(box, "letter.jpg", b"letter")
    P.note_user_message(ASK)
    P.note_tool_result("knowledge_base", {"action": "ingest_document", "filename": "/workspace/letter.jpg"}, ok=False)
    P.note_tool_result("vision_analysis", LOOK)
    assert _save(tmp_path)[1] == "Dr Example"


def test_a_document_of_an_earlier_turn_through_the_turn_loop(monkeypatch, tmp_path, box, vm):
    """Fails where the origin of a document is forgotten with the turn that put it in the library."""
    _file(box, "letter.pdf", _pdf(2))
    assert "SUCCESS" in _ingest(box, "letter.pdf", vm)
    final, held, _m = _turn(monkeypatch, tmp_path, box, [("knowledge_base", QUERY)], vm=vm)
    assert held == "Dr Example" and LINE in final


def test_a_file_of_unknown_origin_through_the_turn_loop(monkeypatch, tmp_path, box, vm):
    """Fails where the loop lets a file nobody uploaded save, or where the line claims a save that was refused."""
    _file(box, "letter.jpg", b"\xff\xd8\xff letter", owner=False)
    final, held, model = _turn(monkeypatch, tmp_path, box, [("vision_analysis", LOOK)], vm=vm)
    assert held is None and "Saved from your file" not in final
    assert "uploading that file works too" in json.dumps(model.payloads[-1])


# the library: a document made from the owner's upload

def _pdf(pages, text=True):
    import pymupdf
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), f"Letter page {i}. The dentist is Dr Example, on Harbour Street in Kos.")
        else:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40))
            pix.clear_with(200)
            page.insert_image(pymupdf.Rect(50, 50, 300, 300), pixmap=pix)
    return doc.tobytes()


def _ingest(box, name, vm):
    return str(asyncio.run(M.tool_knowledge_base(action="ingest_document", filename=name, sandbox_dir=box,
                                                 memory_system=vm)))


def test_a_document_is_the_owners_only_when_it_was_made_from_their_upload(box, tmp_path, vm):
    """Fails where a downloaded PDF becomes the owner's by going through the library, where the owner's own does not,
    and where a deleted document leaves its good name to the next one."""
    _file(box, "letter.pdf", _pdf(2))
    P.note_outside_file(_file(box, "web.pdf", _pdf(3), owner=False), "download https://example.org")
    for name in ("letter.pdf", "web.pdf"):
        assert "SUCCESS" in _ingest(box, name, vm)

    def _ask(name):
        P._reset_for_tests()
        P.note_user_message(ASK)
        P.note_tool_result("knowledge_base", {"action": "query", "filename": name, "question": "dentist"})
        return P.refuse_unless_user_said("the profile change", "Dr Example") is None
    assert _ask("letter.pdf") and _ask("/workspace/letter.pdf") and not _ask("web.pdf")
    vm.delete_document_by_name("letter.pdf")
    assert not _ask("letter.pdf")


def test_the_upload_route_records_the_owners_file_and_not_a_members(tmp_path):
    """Fails where the upload leaves no record (every uploaded file is of unknown origin), or a channel member's file
    counts as the owner's."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from unittest.mock import MagicMock
    from ghost_agent.api import routes as R
    from ghost_agent.api.routes import router, verify_api_key
    (tmp_path / "box").mkdir()
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_api_key] = lambda: True
    agent = MagicMock()
    agent.context = SimpleNamespace(sandbox_dir=tmp_path / "box", current_project_id=None, project_store=None)
    app.state.agent = agent
    c = TestClient(app)
    sent = {}
    for who, body in (("owner", b"mine"), ("member", b"theirs")):
        r = c.post("/api/upload", files={"file": (f"{who}.txt", body)},
                   headers={"X-Ghost-Requester": "member"} if who == "member" else {})
        assert r.status_code == 200, r.text
        sent[who] = tmp_path / "box" / r.json()["filename"]
    assert R is not None
    asyncio.run(P.uploads_read())
    assert P.is_owner_file(sent["owner"], tmp_path / "box") and not P.is_owner_file(sent["member"], tmp_path / "box")


# ── 3: a scanned PDF ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("pages", [2, 12])
def test_a_scanned_pdf_names_the_call_that_reads_it_and_that_call_works(box, vm, pages):
    """Fails where the owner's scan ends at "Extracted text is empty", or the call it names does not find the file."""
    import re
    _file(box, "scan.pdf", _pdf(pages, text=False))
    out = _ingest(box, "scan.pdf", vm)
    call = re.search(r"vision_analysis\(action='(\w+)', target='([^']+)'\)", out)
    assert "Extracted text is empty" in out and call, out
    assert ("5 of the 12 pages" in out and "page=6" in out) == (pages == 12)       # §5BG
    seen = []

    class LLM:
        async def chat_completion(self, payload, **kw):
            seen.append(sum(1 for p in payload["messages"][1]["content"] if p["type"] == "image_url"))
            return {"choices": [{"message": {"content": "Dear Elena"}}]}
    from ghost_agent.tools.vision import tool_vision_analysis
    got = asyncio.run(tool_vision_analysis(action=call[1], target=call[2], llm_client=LLM(), sandbox_dir=box))
    assert "Dear Elena" in got and seen == [min(pages, 5)]


# ── 4: the profile in the prompt ─────────────────────────────────────────────

def _profile(tmp_path, notes, extra=None):
    pm = ProfileMemory(tmp_path)
    data = {"root": {"name": "Elena", "birthdate": "1980-01-26"},
            "preferences": {f"p{i}": "tea, no sugar " * 3 for i in range(20)},
            "relationships": {"husband_name": "Markos", "son_name": "Kosmas"},
            "boats": {"dinghy": "blue"},
            "notes": {f"entry_{i:04d}": f"harbour note number {i} " + "x" * 60 for i in range(notes)}}
    data.update(extra or {})
    pm.file_path.write_text(json.dumps(data))
    return pm


def _as_before(pm):
    """The block as it was rendered before the bound (plain values, no hidden field)."""
    out = []
    for cat, sub in pm.load_raw().items():
        if sub:
            out.append(f"## {cat.capitalize()}:")
            out += [f"- {k}: " + (", ".join(pm._render_item(k, i) for i in v) if isinstance(v, list)
                                  else pm._render_item(k, v)) for k, v in sub.items()]
    return "\n".join(out)


def test_a_profile_of_normal_size_is_rendered_as_before(tmp_path):
    """Fails where the bound changes a byte of an ordinary prompt."""
    pm = _profile(tmp_path, 100, {"hobbies": {"list": ["sailing", "chess"]}})
    got = pm.get_context_string()
    assert 9000 < len(got) <= PROMPT_PROFILE_CHARS and got == _as_before(pm)


@pytest.mark.parametrize("prefs", [20, 160])                           # 160: more than an equal share
def test_an_oversized_section_is_shown_in_part_and_the_rest_whole(tmp_path, prefs):
    """Fails in the world of the 94 KB profile in every prompt; and where the cut takes the owner's preferences or a
    small section, or says nothing about what is missing."""
    pm = _profile(tmp_path, 1000, {"preferences": {f"p{i}": "tea, no sugar " * 3 for i in range(prefs)}})
    got, full = pm.get_context_string(), pm.get_context_string(full=True)
    assert len(full) > 90_000 and 8_000 < len(got) <= PROMPT_PROFILE_CHARS
    want = pm.load()
    for cat in ("root", "preferences", "relationships", "boats"):
        for k in want[cat]:
            assert f"- {k}: " in got, (cat, k)
    assert "entry_0000" in got and "entry_0999" not in got
    assert "further entries of `notes` are ON FILE" in got and "`recall`" in got
    assert len(pm.load()["notes"]) == 1000                             # nothing is deleted
    shown = got.count("- entry_")
    said = int(got.split("more than ")[1].split()[0])
    assert said < 1000 - shown <= said + 100


def test_recall_finds_an_entry_that_is_not_shown(tmp_path):
    """Fails where the line in the prompt names a call that does not bring the entry."""
    pm = _profile(tmp_path, 1000, {"garden": {"olive_harvest": "early November"}})
    pm.update("notes", "lighthouse_keeper", "Stavros")
    assert "Stavros" not in pm.get_context_string()
    mem = SimpleNamespace(search_advanced=lambda *a, **k: [], get_library=lambda: [])
    assert "Stavros" in asyncio.run(M.tool_recall(query="user lighthouse keeper", memory_system=mem,
                                                  profile_memory=pm))


@pytest.mark.parametrize("notes", [150, 1010])
def test_the_short_form_keeps_its_bytes(tmp_path, notes):
    """Fails where each new note rewrites the head of every prompt (the prompt cache is lost): two renders are equal,
    and so is the one after a new entry behind the cut."""
    pm = _profile(tmp_path, notes)
    first = pm.get_context_string()
    assert "further entries of `notes`" in first
    assert pm.get_context_string() == first
    pm.update("notes", "one_more", "a new note")
    assert pm.load()["notes"]["one_more"] and pm.get_context_string() == first


def test_one_huge_value_and_one_huge_list_are_bounded_too(tmp_path):
    """Fails where only the number of fields is counted: the text sat in one field."""
    for val, sign in (("word " * 20000, "… (cut)"), ([f"item number {i}" for i in range(5000)], "… (list goes on)")):
        pm = _profile(tmp_path, 3, {"archive": {"log": val}})
        got = pm.get_context_string()
        assert 8_000 < len(got) <= PROMPT_PROFILE_CHARS and "- log: " in got and sign in got
        assert "of `archive` are ON FILE" in got and "harbour note number 2" in got


# ── 5: a merge that was undone and done again ────────────────────────────────

def _cleanup(ctx):
    async def _run():
        await M.resync_all_owner_mirrors(ctx.profile_memory, ctx.graph_memory, None)
        return await D.Dreamer(ctx)._compress_graph_nodes("m")
    return asyncio.run(_run())


@pytest.mark.parametrize("confirmed", [False, True])
def test_a_merge_does_not_fight_the_profile(tmp_path, confirmed):
    """Fails in the world of the seven merges: the profile holds "sailing boats", the graph folds it into "sailing
    boat", and the resync at the start of the next cleanup writes the profile's spelling back. Now the profile's
    spelling is the one that stays, also over an earlier decision; the second cleanup has nothing to do."""
    pm, g = ProfileMemory(tmp_path), GraphMemory(tmp_path)
    pm.update("hobbies", "summer", "sailing boats")
    for o in ("wind", "sea", "harbour"):
        g.add_triplets([{"subject": "sailing boat", "predicate": "NEEDS", "object": o}])
    if confirmed:
        g.record_decided_merge_pairs([("sailing boats", "sailing boat")])

    class LLM:
        async def chat_completion(self, *a, **k):
            return {"choices": [{"message": {"content": '{"same_entity": [1]}'}}]}
    ctx = SimpleNamespace(memory_system=None, profile_memory=pm, graph_memory=g, llm_client=LLM())
    assert [_cleanup(ctx) for _ in range(4)] == [1, 0, 0, 0]
    with sqlite3.connect(g.db_path) as c:
        rows = set(c.execute("SELECT subject, predicate, object FROM triplets WHERE valid_until IS NULL"))
    assert ("user", "HAS_HOBBIES_SUMMER", "sailing boats") in rows and ("sailing boats", "NEEDS", "sea") in rows
    assert not any("sailing boat" in (s, o) for s, _p, o in rows)


def test_two_profile_values_are_never_a_pair(tmp_path):
    """Fails where two values the owner keeps side by side are folded into one, then restored, at each cleanup."""
    pm, g = ProfileMemory(tmp_path), GraphMemory(tmp_path)
    pm.update("hobbies", "summer", "new-york")
    pm.update("hobbies", "winter", "new york")
    ctx = SimpleNamespace(memory_system=None, profile_memory=pm, graph_memory=g, llm_client=None)
    assert [_cleanup(ctx) for _ in range(2)] == [0, 0]


@pytest.mark.parametrize("ending", ["whole", "breaks", "client gone", "no id, client gone"])
def test_the_stored_conversation_names_the_save_however_the_stream_ends(ending, box, tmp_path):
    """Fails where a reply that broke off before its end left no word, anywhere, of what was saved from the file."""
    from tests.test_5au_ending import DONE, LONG, OWNER, REPORT_TURNS, Env, call, frames, httpx, shown, sse, text, until

    async def go():
        last = (frames(sse({"content": "Saved the "}), exc=httpx.ReadError("x")) if "breaks" in ending
                else text(LONG, 0.02) if "client gone" in ending else text("Saved the dentist."))
        env = Env(tmp_path, [last]).forced_final()
        await asyncio.to_thread(_file, tmp_path / "sandbox", "letter.jpg", b"\xff\xd8 letter")
        (tmp_path / "pm").mkdir()
        pm = env.ctx.profile_memory = ProfileMemory(tmp_path / "pm")

        async def look(**k):
            return "Dentist: Dr Example"

        async def save(**k):
            return await M.tool_update_profile(profile_memory=pm, **{"category": "root", **k})
        env.agent.available_tools.update(vision_analysis=look, update_profile=save)
        env.llm.script[0] = call("vision_analysis", {"action": "describe_picture", "target": "letter.jpg"}, "c0")
        env.llm.script[1] = call("update_profile", {"key": "dentist", "value": "Dr Example"}, "c1")
        headers = {**OWNER, "X-Ghost-Stream": "final"} if ending.startswith("no id") else None
        r = env.req(ASK, rid="" if headers else "r1", headers=headers)
        if "client gone" in ending:
            await until(lambda: "Sentence" in shown(r)[0])
            r.gone.set()
        await r.task
        await env.settled()
        assert "Dr Example" in str(pm.load())
        return env.store()
    stored = asyncio.run(go())
    assert stored[0] == ("user", ASK)
    assert stored[-1][0] == "assistant" and stored[-1][1].count("Saved from your file to your profile: ") == 1, stored


def test_an_undone_erase_joins_the_records_of_uploads(tmp_path, monkeypatch):
    """Fails where the undo of an erase that kept the files brings the old record back and leaves the newer one aside:
    what was uploaded in between is then of unknown origin."""
    from ghost_agent.core import erase_all, erased_copies
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    monkeypatch.setattr(erase_all, "_discard_container", lambda b: None)
    monkeypatch.setattr(P, "_OWNER_FILES_KEPT", 3)
    box = tmp_path / "sandbox"
    box.mkdir()
    (tmp_path / "system" / "memory").mkdir(parents=True)
    P._reset_for_tests()
    first, old = _file(box, "first.csv", b"1"), _file(box, "old.csv", b"dentist,Dr Example")
    P.note_document_origin("old.pdf", True)
    erase_all.request(tmp_path, False)
    erase_all.run_if_requested(tmp_path)
    assert not P.is_owner_file(old, box)
    new = [_file(box, f"new{i}.csv", b"new %d" % i) for i in range(2)]
    P.note_document_origin("new.pdf", True)
    erased_copies.request_restore(tmp_path, erased_copies.choose(tmp_path)[0]["id"])
    erase_all.run_if_requested(tmp_path)
    assert all(P.is_owner_file(p, box) for p in [old, *new]) and not P.is_owner_file(first, box)
    assert set(P._owner_files()["documents"]) == {"old.pdf", "new.pdf"}
    assert not list((tmp_path / "erased_copies").rglob("owner_files.json"))


def test_bytes_written_while_an_upload_waits_are_not_the_owners(box, slow_reader):
    """Fails where a download over an upload that waits behind a large archive is recorded as the owner's upload."""
    (box / "big.zip").write_bytes(_archive("zip", {"a.txt": b"a"}))
    P.note_owner_upload(box, box / "big.zip")
    (box / "letter.txt").write_bytes(b"mine")
    P.note_owner_upload(box, box / "letter.txt")
    (box / "letter.txt").write_bytes(b"page")                          # the same size, in place
    slow_reader.set()
    asyncio.run(P.uploads_read())
    assert P.is_owner_file(_file(box, "a.txt", b"a", owner=False), box)
    assert not P.is_owner_file(box / "letter.txt", box)


def test_project_calls_leave_no_file_open(tmp_path):
    """Fails where a call's connection stays open until the garbage collector runs: under Python 3.13 a few hundred
    calls reach the limit of 256 open files a service starts with."""
    import gc
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path)
    gc.collect()
    before, seen = len(os.listdir("/dev/fd")), []
    gc.disable()
    try:
        for _ in range(40):
            store.list_projects()
        seen = len(os.listdir("/dev/fd"))
        with pytest.raises(RuntimeError), store._connect() as conn:
            conn.execute("SELECT 1")
            raise RuntimeError("a call that fails")
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
    finally:
        gc.enable()
    assert seen <= before + 1
