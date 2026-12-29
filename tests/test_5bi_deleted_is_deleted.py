"""§5BI — a deletion is a deletion, a replacement is a replacement. "Forget everything about the boat, its name and its
berth" was answered with "forgotten", and a new conversation said "a past value: Vesper, berth 41". Everything invented."""
import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest

from ghost_agent.core.sessions import Session, SessionStore
from ghost_agent.core.turns import TurnRegistry
from ghost_agent.memory import forgotten as FG
from ghost_agent.memory.episodes import EpisodicMemory
from ghost_agent.memory.fact_ledger import FactLedger
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.journal import MemoryJournal
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.vector import VectorMemory
from ghost_agent.selfhood.model import SelfModel
from ghost_agent.tools import forget_said as FS
from ghost_agent.tools import memory as M
from ghost_agent.tools.introspect import tool_introspect
from ghost_agent.utils.logging import request_id_context

SAID = "Remember: my sister's boat is called Vesper and lies in berth 41."
ASKED = "Which berth is the boat in?"
NOTE = "The user's sister has a boat called Vesper, in berth 41."
FORGET = "Forget everything about the boat, its name and its berth."
ASKED_AGAIN = "Search your memory: what is my sister's boat called, and where does it lie?"
FIELDS = ("sister_boat_name", "sister_boat_berth")


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_FACT_HISTORY", "1")
    pm, gm, led = ProfileMemory(tmp_path), GraphMemory(tmp_path), FactLedger(tmp_path)
    pm.ledger = gm.ledger = led
    return SimpleNamespace(root=tmp_path, pm=pm, gm=gm, led=led, vm=VectorMemory(tmp_path / "v", "http://x"),
                           sm=SelfModel(root=tmp_path / "self"), journal=MemoryJournal(tmp_path), ep=EpisodicMemory(tmp_path),
                           ss=SessionStore(tmp_path / "sessions"))


def _in(rid, make):
    token = request_id_context.set(rid)
    try:
        return asyncio.run(make())
    finally:
        request_id_context.reset(token)


def _agent(w):
    context = SimpleNamespace(profile_memory=w.pm, self_model=w.sm, journal=w.journal, session_store=w.ss,
                              episodic_memory=w.ep, memory_system=w.vm, graph_memory=w.gm)
    return SimpleNamespace(context=context, turn_registry=TurnRegistry())


def _write(w, key, value, agent=None):
    return M.tool_update_profile("relationships", key, value, profile_memory=w.pm, memory_system=w.vm, graph_memory=w.gm,
                                 owner_agent=agent)


async def _over(w, agent, turn):
    """The request ends, and what it deleted is taken out of the stores."""
    agent.turn_registry.unregister("req-3", turn)
    await _until(lambda: "req-3" not in FS._SETTLING and all(r["settled"] for r in FG.standing(w.pm).rules))


async def _until(done, tries=200):
    for _ in range(tries):
        if done():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("not settled")


def _tell(w):
    """What steps 1 and 2 leave in the stores."""
    w.pm.update("relationships", "sister_boat_name", "Vesper")
    w.pm.update("relationships", "sister_boat_berth", "41")
    for k, v in zip(FIELDS, ("Vesper", "41")):
        _in("req-1", lambda k=k: M.sync_owner_mirrors("relationships", k, w.pm, w.gm, w.vm))
    w.vm.add(NOTE, {"type": "auto", "timestamp": "2026-12-29T10:00:00Z", "field": "relationships.sister_boat_name"})
    w.sm.capture_turn(trajectory_id="a", user_request=SAID, tool_names=[], outcome="unknown",
                      final_response="Noted: Vesper, berth 41.")
    w.sm.capture_turn(trajectory_id="b", user_request=ASKED, tool_names=[], outcome="unknown", final_response="Berth 41.")
    w.ep.record_episode(trigger=SAID, context="", outcome="Noted Vesper, berth 41", success=True, vector_memory=w.vm)
    w.ep.record_episode(trigger=ASKED, context="", outcome="Berth 41.", success=True, vector_memory=w.vm)
    w.journal.append("smart_memory", {"text": f"USER: {SAID}\nAI: Noted", "model": "m", "user": SAID, "req_id": "req-1"})
    w.ss._write(Session(id="conv1", title=SAID[:80], messages=[
        {"role": "user", "content": SAID}, {"role": "assistant", "content": "Noted: Vesper, berth 41."},
        {"role": "user", "content": ASKED}, {"role": "assistant", "content": "Berth 41."},
        {"role": "user", "content": FORGET}, {"role": "assistant", "content": "Forgotten."},
        {"role": "user", "content": ASKED_AGAIN},
        {"role": "assistant", "content": "The name Vesper was stored, but it is now only a past value."}]))


def _delete(w):
    """The owner's request that empties both entries, to its end. The results' text."""
    async def go():
        agent = _agent(w)
        turn = agent.turn_registry.register("req-3")
        out = "\n".join([str(await _write(w, k, "", agent)) for k in FIELDS])
        await _over(w, agent, turn)
        return out
    return _in("req-3", go)


def _forget_the_boat(w):
    """`forget 'boat'`, then the listed profile entries (they are not the boat by name, so the model picks them)."""
    import re
    out = _forget(w, "boat")
    items = ",".join(re.findall(r"(?m)^(\d+)\. profile", out))
    return _forget(w, None, confirm=re.search(r"confirm='(\w+)'", out).group(1), items=items)


def _forget(w, target, **kw):
    return str(_in("req-3", lambda: M.tool_knowledge_base(
        action="forget", target=target, sandbox_dir=w.root / "box", memory_system=w.vm, profile_memory=w.pm,
        graph_memory=w.gm, self_model=w.sm, journal=w.journal, session_store=w.ss, episodic_memory=w.ep, **kw)))


def _recall(w, query="what do I know about my sister's boat"):
    return str(_in("req-5", lambda: M.tool_recall(query, memory_system=w.vm, graph_memory=w.gm, session_store=w.ss,
                                                  fact_ledger=w.led, profile_memory=w.pm, episodic_memory=w.ep)))


def _diary(w, action="recall", **kw):
    ctx = SimpleNamespace(memory_dir=None, args=None, activity_log=None, profile_memory=w.pm, self_model=w.sm)
    return str(_in("req-5", lambda: tool_introspect(self_model=w.sm, context=ctx, action=action, **kw)))


def _stored(w):
    """Every store that keeps facts or the owner's words, as one text (conversations and undo files are not in it)."""
    got = w.vm.collection.get(include=["documents"])["documents"]
    with sqlite3.connect(w.gm.db_path) as c:
        got += [" ".join(map(str, r)) for r in c.execute("SELECT subject, predicate, object FROM triplets")]
    with sqlite3.connect(w.led.path) as c:
        got += [" ".join(map(str, r)) for r in c.execute("SELECT key, value, prev_value, said FROM ledger")]
    with sqlite3.connect(w.ep.db_path) as c:
        got += [" ".join(map(str, r)) for r in c.execute("SELECT trigger, context, outcome, lesson, topic FROM episodes")]
    got += [json.dumps(w.pm.load()), w.sm.autobio.path.read_text(), json.dumps(w.journal.load())]
    return "\n".join(got)


def _holds(text):
    import re
    # (not the 41 of a time of day: "21:41:07" in a diary row failed the test now and then)
    return [v for v in ("Vesper", "41") if re.search(rf"(?<![\w:.\-+]){v}(?![\w:\-]|\.\d)", text)]


@pytest.mark.parametrize("way", ["update_profile", "forget"])
def test_a_deleted_entry_is_in_no_store_that_is_read_later(w, way):
    """Fails where the deletion took the profile entry only: the fact history, the notes, a past request and the diary
    still held it."""
    _tell(w)
    assert _holds(_stored(w)) == ["Vesper", "41"]
    _delete(w) if way == "update_profile" else _forget_the_boat(w)
    assert _holds(_stored(w)) == [], _stored(w)


@pytest.mark.parametrize("way", ["update_profile", "forget"])
def test_a_new_conversation_does_not_find_it(w, way):
    """Fails where recall quoted it from the earlier conversation as "a past value" (4 of 4 with the live model)."""
    _tell(w)
    assert _holds(_recall(w)) == ["Vesper", "41"]
    _delete(w) if way == "update_profile" else _forget_the_boat(w)
    for query in ("what do I know about my sister's boat", "which berth is the boat in", "Vesper"):
        assert "Vesper" not in _recall(w, query).replace(query, "") and not _holds(_recall(w, query).replace(query, "")), query
    for out in (_diary(w, query="sister boat"), _diary(w, action="recent"),
                str(_in("req-5", lambda: M.tool_expand_evidence("session:conv1", w.ep, w.ss, w.pm)))):
        assert _holds(out) == [], out


def test_the_value_it_had_before_goes_too(w):
    """Fails where the berth of last year, 12, came back after the berth was forgotten."""
    w.pm.update("relationships", "sister_boat_berth", "12")
    w.pm.delete("relationships", "sister_boat_berth")
    w.pm.update("relationships", "sister_boat_berth", "41")
    w.vm.add("The berth of the sister's boat was 12 last year.", {"type": "auto", "timestamp": "2026-01-01T10:00:00Z"})
    _in("req-3", lambda: _write(w, "sister_boat_berth", ""))
    assert "12" not in w.vm.collection.get(include=["documents"])["documents"].__str__()
    assert not w.led.history("relationships", "sister_boat_berth", limit=50)


def test_the_graphs_copy_of_a_replaced_value_goes_too(w):
    """Fails where the graph dropped the current relation and kept the expired one with the berth before it."""
    for v in ("12", "41"):
        w.pm.update("relationships", "sister_boat_berth", v)
        _in("req-1", lambda: M.sync_owner_mirrors("relationships", "sister_boat_berth", w.pm, w.gm, w.vm))
    assert w.gm.add_triplets([{"subject": "Oslo", "predicate": "HAS_TRAM", "object": "12"}]) == 1
    with sqlite3.connect(w.gm.db_path) as c:             # a relation that expired when the value was replaced
        c.execute("INSERT INTO triplets (subject, predicate, object, valid_until) VALUES "
                  "('user', 'HAS_RELATIONSHIPS_SISTER_BOAT_BERTH', '7', '2026-01-01 00:00:00')")
    _in("req-3", lambda: _write(w, "sister_boat_berth", ""))
    with sqlite3.connect(w.gm.db_path) as c:
        assert [r[0].lower() for r in c.execute("SELECT subject FROM triplets")] == ["oslo"]


def test_a_value_of_one_letter_goes_by_its_entry_and_the_rest_is_said(w):
    """Fails where the blood type "A" could not be looked for in texts, so its history stayed too and nobody was told."""
    for v in ("B", "A"):
        w.pm.update("health", "blood_type", v)
    out = str(_in("req-3", lambda: M.tool_update_profile("health", "blood_type", "", profile_memory=w.pm, memory_system=w.vm,
                                                         graph_memory=w.gm)))
    assert not w.led.history("health", "blood_type", limit=50)
    assert "too short to be looked for" in out


def test_a_diary_row_written_after_the_deletion_does_not_say_it_again(w):
    """Fails where the answer of step 4 ("the name Vesper was stored, but …") is told by the diary the next day."""
    _tell(w)
    _delete(w)
    w.sm.capture_turn(trajectory_id="c", user_request=ASKED_AGAIN, tool_names=[], outcome="unknown",
                      final_response="The name Vesper was stored, but it is now only a past value.")
    w.sm.capture_turn(trajectory_id="d", user_request="So my sister's boat was called Vesper before?", tool_names=[],
                      outcome="unknown", final_response="Yes.")
    out = _diary(w, action="recent")
    assert "what is my sister's boat called" in out and "Vesper" not in out


def test_a_stored_reply_is_read_with_the_question_before_it(w):
    """Fails where the search quotes "In berth 41, as you said." because the line itself does not name the boat."""
    _tell(w)
    w.ss._write(Session(id="conv2", title="Berths", messages=[
        {"role": "user", "content": ASKED}, {"role": "assistant", "content": "It lies in berth 41 there."},
        {"role": "user", "content": "Where is the bakery in Ostend?"}, {"role": "assistant", "content": "It lies in berth 41 there."}]))
    _delete(w)
    got = [h["text"] for h in w.ss.search_messages("lies berth", 20, skip=FG.standing(w.pm).says) if h["session_id"] == "conv2"]
    assert got == ["It lies in berth 41 there."], "the bakery's stays"


def test_a_replaced_value_stays_a_past_value(w):
    """Fails where a change is treated as a deletion: "what was it before" had no answer any more."""
    _tell(w)
    _in("req-3", lambda: _write(w, "sister_boat_name", "Aurora"))
    assert not FG.standing(w.pm)
    assert "Vesper" in " ".join(str(r["value"]) + str(r["prev_value"])
                                for r in w.led.history("relationships", "sister_boat_name", limit=50))
    assert "Vesper" in _recall(w)


def test_deleted_and_written_anew_in_one_request_is_a_change(w):
    """Fails where a model that corrects a value by deleting it first ("" and then 7) lost the past value for good."""
    _tell(w)
    agent = _agent(w)

    async def go():
        turn = agent.turn_registry.register("req-3")
        await _write(w, "sister_boat_berth", "", agent)
        await _write(w, "sister_boat_berth", "7", agent)
        await _over(w, agent, turn)
        await asyncio.sleep(0.3)
    _in("req-3", go)
    assert not FG.standing(w.pm)
    assert "41" in " ".join(str(r["value"]) for r in w.led.history("relationships", "sister_boat_berth", limit=50))
    assert "41" in w.sm.autobio.path.read_text()


def test_in_a_running_request_it_is_hidden_at_once_and_removed_when_it_ends(w):
    """Fails where recall of the same request still quoted it, or where nothing removed it after the request."""
    _tell(w)
    agent = _agent(w)

    async def go():
        turn = agent.turn_registry.register("req-3")
        out = "\n".join([str(await _write(w, k, "", agent)) for k in FIELDS])
        during = str(await M.tool_recall("my sister's boat", memory_system=w.vm, graph_memory=w.gm, session_store=w.ss,
                                         fact_ledger=w.led, profile_memory=w.pm, episodic_memory=w.ep))
        kept = _holds(w.sm.autobio.path.read_text())
        await _over(w, agent, turn)
        assert not _holds(_stored(w))
        return out, during, kept
    out, during, kept = _in("req-3", go)
    assert _holds(during) == [] and kept == ["Vesper", "41"]
    assert "When this request ends" in out and "Still there: the text of this conversation" in out


def test_other_things_with_the_same_words_stay(w):
    """Fails where "41" or "Vesper" alone was taken for the boat: a bakery, a neighbour's boat and a bus went with it."""
    _tell(w)
    others = ["The bakery in Ostend is at berth 41 of the old harbour.", "The neighbour's boat Vesper is painted red.",
              "Bus 41 stops at the museum.", "The film Vesper runs for two hours."]
    for t in others:
        w.vm.add(t, {"type": "auto", "timestamp": "2026-12-29T10:00:00Z"})
        w.ep.record_episode(trigger=t, context="", outcome="ok", success=True)
    w.pm.update("work", "bus_line", "41")
    _in("req-1", lambda: M.sync_owner_mirrors("work", "bus_line", w.pm, w.gm, w.vm))
    out = _delete(w)
    docs = w.vm.collection.get(include=["documents"])["documents"]
    with sqlite3.connect(w.ep.db_path) as c:
        asked = [r[0] for r in c.execute("SELECT trigger FROM episodes")]
    for t in others:
        assert t in docs and t in asked, t
    assert w.pm.load()["work"]["bus_line"] == "41"
    with sqlite3.connect(w.gm.db_path) as c:
        assert c.execute("SELECT count(*) FROM triplets WHERE object = '41'").fetchone()[0] == 1
    assert "not clear that this is the same thing" in out and "bakery" in out


def test_a_value_the_profile_holds_under_another_key_is_no_deletion(w):
    """Fails where moving a value to a better key ("boat_berth" to "sister_boat_berth") removed it everywhere."""
    w.pm.update("relationships", "boat_berth", "41")
    w.pm.update("relationships", "sister_boat_berth", "41")
    w.vm.add("The berth of the sister's boat is 41.", {"type": "auto", "timestamp": "2026-12-29T10:00:00Z"})
    out = str(_in("req-3", lambda: _write(w, "boat_berth", "")))
    assert "still holds that value under another key" in out
    assert "The berth of the sister's boat is 41." in w.vm.collection.get(include=["documents"])["documents"]


def test_the_waiting_messages_of_that_conversation_teach_nothing_back(w):
    """Fails where the background extraction read steps 1 to 4 after the deletion and stored the boat again."""
    _tell(w)
    items = [{"ts": 1.0, "data": {"user": t, "text": f"USER: {t}\nAI: ok", "req_id": r}}
             for t, r in ((SAID, "req-1"), ("Forget that my sister's boat is called Vesper.", "req-3"))]
    late = {"ts": 9e12, "data": dict(items[1]["data"])}
    other = {"ts": 9e12, "data": {"user": "The dentist moved to Monday.", "text": "", "req_id": "req-3"}}
    _delete(w)
    assert w.journal.load() == []
    assert [w.journal.after_forgets(i) for i in items] == [None, None]
    assert w.journal.after_forgets(late) is None
    assert w.journal.after_forgets(other) == other
    anew = {"ts": 9e12, "data": {"user": "My sister's boat is called Vesper again.", "text": "", "req_id": "req-9"}}
    assert w.journal.after_forgets(anew) == anew, "a later request may tell it again"


@pytest.mark.parametrize("again", ["remember", "profile"])
def test_told_again_later_it_is_known_again(w, again):
    """Fails where a deletion was for ever: the owner tells the name anew and recall goes on hiding it."""
    _tell(w)
    _delete(w)
    if again == "profile":
        _in("req-6", lambda: _write(w, "sister_boat_name", "Vesper"))
    else:
        _in("req-6", lambda: M.tool_knowledge_base(action="insert_fact", content="The sister's boat is called Vesper.",
                                                   memory_system=w.vm, profile_memory=w.pm, graph_memory=w.gm,
                                                   sandbox_dir=w.root / "box"))
    assert not FG.standing(w.pm).says("The sister's boat is called Vesper.")
    assert "Vesper" in _recall(w)
    assert "41" not in _recall(w)


def test_only_the_owners_own_request_removes_more_than_the_entry(w):
    """Fails where a program that empties a key outside any request of the owner wiped the owner's diary and notes."""
    _tell(w)
    _in("", lambda: _write(w, "sister_boat_name", ""))
    assert "sister_boat_name" not in w.pm.load()["relationships"]
    assert not FG.standing(w.pm) and "Vesper" in w.sm.autobio.path.read_text()


def test_the_rules_hold_no_plain_text(w):
    """Fails where the list of forgotten things was itself the place that still said it."""
    _tell(w)
    _delete(w)
    text = (w.root / FG.FILENAME).read_text()
    assert _holds(text) == [] and "boat" not in text and "berth" not in text


def test_a_damaged_rules_file_is_set_aside(w):
    """Fails where a cut-off file broke every recall."""
    _tell(w)
    (w.root / FG.FILENAME).write_text("{cut")
    assert "Vesper" in _recall(w)
    _delete(w)
    assert _holds(_recall(w)) == []


def test_a_store_that_fails_is_said(w, monkeypatch):
    """Fails where the result said "gone" although the fact history could not be cleaned."""
    _tell(w)
    monkeypatch.setattr(w.led, "forget_entries", lambda *a: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
    out = str(_in("req-3", lambda: _write(w, "sister_boat_name", "")))
    assert "Fact history: could not be cleaned" in out
    _delete(w)
    assert _holds(_recall(w)) == []


def test_a_summary_loses_only_the_sentence(w):
    """Fails where a summary that tells other things too was deleted whole, or kept whole."""
    _tell(w)
    w.vm.add("The user plants tomatoes in April. The sister's boat Vesper lies in berth 41. The dentist is on Monday.",
             {"type": "synthesis", "timestamp": "2026-12-29T10:00:00Z"})
    _delete(w)
    docs = " ".join(w.vm.collection.get(include=["documents"])["documents"])
    assert "tomatoes" in docs and "dentist" in docs and _holds(docs) == []


def test_the_dashboards_delete_takes_what_was_said_of_that_note(w):
    """Fails where the note was deleted on the page and the next answer quoted it from an earlier conversation."""
    _tell(w)
    w.pm.delete("relationships", "sister_boat_name")
    ok, _ = w.vm.delete_fragment(NOTE)
    assert ok
    _in("req-3", lambda: FS.deleted_note(_agent(w).context, NOTE))
    assert SAID not in w.sm.autobio.path.read_text() and w.journal.load() == []
    assert "called Vesper and lies" not in _recall(w)


def test_a_reset_leaves_no_history_and_no_waiting_message(w):
    """Fails where "wipe everything" left the graph's history rows and a waiting message that taught it again."""
    _tell(w)
    assert w.gm.add_triplets([{"subject": "user", "predicate": "OWNS", "object": "a kayak"}]) == 1
    with sqlite3.connect(w.led.path) as c:
        assert c.execute("SELECT count(*) FROM ledger WHERE store = 'graph'").fetchone()[0]
    out = str(_in("req-3", lambda: M.tool_knowledge_base(action="reset_all", memory_system=w.vm, profile_memory=w.pm,
                                                         graph_memory=w.gm, journal=w.journal, sandbox_dir=w.root / "box")))
    with sqlite3.connect(w.led.path) as c:
        stores = {r[0] for r in c.execute("SELECT DISTINCT store FROM ledger")}
    assert w.journal.load() == [] and "graph" not in stores
    assert "KEPT: the profile, the diary and the conversations" in out


@pytest.mark.parametrize("text, about, said", [
    (SAID, "", True), ("Berth 41.", ASKED, True), ("My sister has a boat. It is called Vesper.", "", True),
    ("The name Vesper was stored, but it is now only a past value.", ASKED_AGAIN, True),
    ("Berth 41.", "", False), ("My neighbour's boat is called Vesper.", "", False), ("My sister's boat needs paint.", "", False),
    ("Bus 41 is late.", "", False), ("Bus 41 to the museum was late again this morning.", ASKED, False),
    ("Vesper sold 41 tickets.", "", False), ("Our cat Vesper sleeps.", "", False)])
def test_what_says_a_deleted_entry(w, text, about, said):
    """Fails where one word was enough, or where a short answer lost the question that says what it is about."""
    FG.add(w.pm, [("relationships", "sister_boat_name", ["Vesper"]), ("relationships", "sister_boat_berth", ["41", "12"])])
    assert FG.standing(w.pm).says(text, about) is said
